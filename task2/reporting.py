
"""CSV and figures for completed or partial Task 2 runs."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = {
    "attention_checks": ("operator", "tile", "dtype"),
    "attention_benchmarks": ("operator", "length", "dtype", "phase"),
    "mqar_invariants": ("load", "regime"),
    "mqar_test_queries": ("load", "regime", "sequence", "query"),
    "mqar_resources": ("operator",),
    "mqar_intervention": ("run",),
    "mqar_training": ("run", "update"),
    "mqar_runs_completed": ("run",),
    "mqar_learning": ("run", "update", "regime"),
    "mqar_final": ("run", "eval_load", "regime", "test_mask", "bin_start", "bin_end"),
    "mqar_inference": ("operator", "length"),
    "kv_model": ("model",),
    "kv_validation": ("id",),
    "kv_cases": ("id", "method"),
    "kv_fixed_generations": ("id", "method"),
    "kv_systems": ("batch", "context", "method", "phase"),
}


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def read_tables(root):
    tables = defaultdict(list)
    linear_recovery = (root / "part_B_previous_config.json").is_file()
    for path in sorted(root.glob("*/*.jsonl")):
        if path.parent.name not in "ABC" or len(path.parent.name) != 1:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            try:
                row = json.loads(line)
                if linear_recovery and row.get("architecture") == "linear" and row.get("linear_accumulation") != "fp32":
                    continue  # Keep the failed attempt in the raw log, outside the report tables.
                tables[path.stem].append(row)
            except json.JSONDecodeError:
                if idx != len(lines) - 1:
                    raise
    for name, fields in KEYS.items():
        if name in tables:
            tables[name] = list({tuple(r.get(f) for f in fields): r for r in tables[name]}.values())
    return tables


def metrics(rows):
    values = {}
    for key in rows[0]:
        if key in ("context_tokens", "distractors", "id", "gold", "prediction"):
            continue
        nums = [r.get(key) for r in rows if isinstance(r.get(key), (float, int))]
        if nums:
            values[f"mean_{key}"] = float(np.mean(nums))
    values["pooled_answer_nll"] = sum(r["answer_nll_sum"] for r in rows) / sum(r["answer_tokens"] for r in rows)
    return values


def kv_tables(rows, out):
    by_method = defaultdict(dict)
    for row in rows:
        by_method[row["method"]][row["id"]] = row
    ref = by_method.get("fp16", {})
    overview, cells, comparisons = [], [], []
    for method, cases in by_method.items():
        bucket = defaultdict(list)
        for item in cases.values():
            bucket[item["context_tokens"], item["evidence_position"], item["distractors"]].append(item)
        conditioned = [r["correct"] for i, r in cases.items() if i in ref and ref[i]["correct"]]
        overview.append({"method": method, "n": len(cases),
                         "correct_given_fp16_correct": np.mean(conditioned) if conditioned else None,
                         "n_fp16_correct": len(conditioned), **metrics(list(cases.values()))})
        for (length, position, distractors), cell in sorted(bucket.items()):
            cells.append({"method": method, "context_tokens": length, "evidence_position": position,
                          "distractors": distractors, "n": len(cell), **metrics(cell)})
    rng = np.random.default_rng(6304)
    names = list(by_method)
    for i, first in enumerate(names):
        for second in names[:i]:
            a, b = by_method[first], by_method[second]
            ids = sorted(a.keys() & b.keys(), key=str)
            if not ids:
                continue
            diff = np.array([a[i]["correct"] - b[i]["correct"] for i in ids]) * 100
            boot = diff[rng.integers(len(ids), size=(2000, len(ids)))].mean(1)
            lo, hi = np.quantile(boot, (.025, .975))
            comparisons.append({"method": first, "reference": second, "pairs": len(ids), "delta_pp": diff.mean(),
                                "lower_95_pp": lo, "upper_95_pp": hi, "replicates": 2000})
    write(out / "kv_summary.csv", overview)
    write(out / "kv_factorial_cells.csv", cells)
    write(out / "kv_paired_bootstrap.csv", comparisons)
    return overview


def plot_attention(rows, path, plt):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
    for ax, key, phase in zip(axes.flat, ("seconds", "peak_allocated_bytes", "output_max_abs",
                                         "seconds", "peak_allocated_bytes", "gradient_max_abs"),
                              ("forward",)*3 + ("forward_backward",)*3):
        groups = defaultdict(list)
        for r in rows:
            if r.get("phase") == phase and r.get(key) is not None:
                groups[r["operator"], r["dtype"]].append((r["length"], max(r[key], 1e-12)))
        for label, points in groups.items():
            ax.plot(*zip(*sorted(points)), marker=".", label=" ".join(label).replace("torch.", ""))
        ax.set(xscale="log", yscale="log", xlabel="Sequence length", ylabel=key.replace("_", " "), title=phase)
        if groups:
            ax.legend(fontsize=7)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def mqar_figures(tables, out, plt):
    learning = tables.get("mqar_learning")
    if learning:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        for ax, regime in zip(axes, ("near", "far", "mixed")):
            curves = defaultdict(list)
            for r in learning:
                if r["regime"] == regime:
                    tag = (r["architecture"], r["train_load"], r["train_regime"], r["update"])
                    curves[tag].append(r["correct"]/r["queries"])
            grouped = defaultdict(list)
            for (*tag, update), values in curves.items():
                grouped[tuple(tag)].append((update, np.mean(values)))
            for tag, points in grouped.items():
                ax.plot(*zip(*sorted(points)), marker=".", label=" ".join(map(str, tag)))
            ax.set(xlabel="Optimizer update", ylabel="Development accuracy", title=regime, ylim=(0, 1))
        axes[-1].legend(fontsize=6)
        fig.savefig(out / "mqar_learning.png", dpi=160)
        plt.close(fig)
    final = tables.get("mqar_final")
    if not final:
        return
    grouped = defaultdict(list)
    for r in final:
        key = tuple(r[k] for k in ("architecture", "train_load", "train_regime", "test_mask",
                                    "eval_load", "regime", "bin_start", "bin_end"))
        if r["queries"]:
            grouped[key].append(r)
    summary = []
    for tag, values in grouped.items():
        # Each seed sees identical examples. Retain seed dispersion as well as mean performance.
        acc = [r["correct"]/r["queries"] for r in values]
        summary.append(dict(zip(("architecture", "train_load", "train_regime", "test_mask", "eval_load",
                                 "regime", "bin_start", "bin_end"), tag), accuracy=np.mean(acc),
                            seed_sd=np.std(acc, ddof=1) if len(acc) > 1 else None, seeds=len(acc),
                            queries_per_seed=values[0]["queries"], mean_loss=np.mean(
                                [r["loss_sum"]/r["queries"] for r in values])))
    write(out / "mqar_aggregate.csv", summary)
    tags = sorted({(r["architecture"], r["train_load"], r["train_regime"], r["test_mask"]) for r in summary})
    fig, axes = plt.subplots(1, 3, figsize=(14, max(5, len(tags)*.32)), layout="constrained")
    for k, ax in zip((4, 8, 16), axes):
        bins = (0, 32, 64, 128)
        values = np.full((len(tags), len(bins)), np.nan)
        for r in summary:
            if r["eval_load"] == k and r["regime"] == "mixed" and r["bin_end"] - r["bin_start"] < 256:
                tag = tuple(r[key] for key in ("architecture", "train_load", "train_regime", "test_mask"))
                values[tags.index(tag), bins.index(r["bin_start"])] = r["accuracy"]
        image = ax.imshow(values, aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(4), labels=("0–31", "32–63", "64–127", "128–255"), rotation=30)
        ax.set_yticks(range(len(tags)), labels=[" / ".join(map(str, t)) for t in tags] if k == 4 else [])
        ax.set(title=f"Test load K = {k}", xlabel="Source–query distance")
    fig.colorbar(image, ax=axes, label="Mixed-regime accuracy")
    fig.savefig(out / "mqar_distance_load.png", dpi=160)
    plt.close(fig)


def export(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    tables = read_tables(root)
    for name, rows in tables.items():
        write(out / f"{name}.csv", rows)
    if tables.get("attention_benchmarks"):
        plot_attention(tables["attention_benchmarks"], out / "attention_cost_and_error.png", plt)
    mqar_figures(tables, out, plt)
    if tables.get("mqar_inference"):
        data = [r for r in tables["mqar_inference"] if "seconds" in r]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, key in zip(axes, ("seconds", "peak_allocated_bytes")):
            for name in sorted({r["operator"] for r in data}):
                ax.plot(*zip(*sorted((r["length"], r[key]) for r in data if r["operator"] == name)),
                        label=name, marker=".")
            ax.set(xscale="log", yscale="log", xlabel="Sequence length", ylabel=key)
            if data:
                ax.legend()
        fig.savefig(out / "mqar_inference_cost.png", dpi=160)
        plt.close(fig)
    if tables.get("kv_cases"):
        overview = kv_tables(tables["kv_cases"], out)
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for row in overview:
            x, y = row["mean_fp16_fraction"] * 100, row["mean_correct"] * 100
            ax.scatter(x, y)
            ax.annotate(row["method"], (x, y), xytext=(4, 3), textcoords="offset points")
        ax.set(xlabel="Stored context bytes (% of full FP16)", ylabel="Exact match (%)")
        fig.savefig(out / "kv_quality_storage.png", dpi=160)
        plt.close(fig)
    if tables.get("kv_systems"):
        data = [r for r in tables["kv_systems"] if r.get("phase") == "decode_step" and "seconds" in r]
        if data:
            fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
            labels = sorted({(r["batch"], r["context"]) for r in data})
            for method in sorted({r["method"] for r in data}):
                entries = [(labels.index((r["batch"], r["context"])), 1000*r["seconds"])
                           for r in data if r["method"] == method]
                ax.plot(*zip(*sorted(entries)), marker="o", label=method)
            ax.set_xticks(range(len(labels)), labels=[f"B={b}, L={s}" for b, s in labels])
            ax.set(ylabel="Decode step with unpacking (ms)")
            ax.legend()
            fig.savefig(out / "kv_decode_cost.png", dpi=160)
            plt.close(fig)
