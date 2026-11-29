"""Export report tables and figures from saved metrics without a GPU."""

import csv
import json
from pathlib import Path


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def first_512_accuracy(result):
    examples = result["hellaswag"]["examples"][:512]
    return 100 * sum(e["prediction_char_norm"] == e["label"] for e in examples) / len(examples)


def paired_intervals(records, np):
    by_name = {record["condition"]: record for record in records}
    rng = np.random.default_rng(6304)
    rows = []
    for adaptive, uniform in (("p3_s50", "p2_s50"), ("p3_s75", "p2_s75"),
                              ("q3_budget_int4", "q2_int4"), ("q3_budget_int3", "q2_int3")):
        if adaptive not in by_name or uniform not in by_name:
            continue
        a, b = by_name[adaptive], by_name[uniform]
        n = min(a["hellaswag"]["n"], b["hellaswag"]["n"])
        left, right = (r["hellaswag"]["examples"][:n] for r in (a, b))
        if [e["id"] for e in left] != [e["id"] for e in right]:
            raise ValueError(f"HellaSwag IDs differ for {adaptive} and {uniform}")
        metrics = []
        for key in ("prediction", "prediction_char_norm"):
            diffs = np.array([int(x[key] == x["label"]) - int(y[key] == y["label"])
                              for x, y in zip(left, right)]) * 100
            idx = rng.integers(n, size=(2000, n), dtype=np.int32)
            metrics.append((f"hellaswag_{key}_pp", n, diffs.mean(), diffs[idx].mean(axis=1)))
        for dataset in ("wikitext", "c4"):
            left, right = (r["perplexity"][dataset]["windows"] for r in (a, b))
            keys = lambda items: [(w["id"], w["start"], w["tokens"]) for w in items]
            if keys(left) != keys(right):
                raise ValueError(f"{dataset} evaluation windows differ for {adaptive} and {uniform}")
            counts = np.array([w["tokens"] for w in left])
            lhs, rhs = (np.array([w["nll_sum"] for w in group]) for group in (left, right))
            idx = rng.integers(len(counts), size=(2000, len(counts)), dtype=np.int32)
            totals = counts[idx].sum(axis=1)
            boot = np.exp(lhs[idx].sum(axis=1) / totals) - np.exp(rhs[idx].sum(axis=1) / totals)
            metrics.append((f"{dataset}_delta_ppl", len(counts),
                            np.exp(lhs.sum() / counts.sum()) - np.exp(rhs.sum() / counts.sum()), boot))
        for metric, units, point, boot in metrics:
            lower, upper = np.quantile(boot, [.025, .975])
            rows.append({"adaptive": adaptive, "uniform": uniform, "metric": metric, "paired_units": units,
                         "difference": point, "lower_95": lower, "upper_95": upper,
                         "bootstrap_replicates": 2000, "seed": 6304})
    return rows


def export_results(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import numpy as np

    out = Path(out)
    records = []
    for path in sorted(out.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "condition" in record and "perplexity" in record:
            records.append(record)
    if not records:
        return
    baseline = next(r for r in records if r["condition"] == "baseline")
    summary, examples, windows, projections = [], [], [], []
    for result in records:
        name = result["condition"]
        storage = result["storage"]
        resource = result["resources"]
        hs = result["hellaswag"]
        row = {
            "condition": name,
            "sparsity": result.get("achieved_eligible_sparsity", 0),
            "nominal_bits": result.get("nominal_bits_per_eligible_weight"),
            "eligible_nonzeros": result.get("eligible_weights", 0) - result.get("eligible_zeros", 0),
            "representation_bytes": storage.get("packed_total_bytes", storage.get(
                "sparse_estimate_total_bytes", storage["dense_fp16_bytes"])),
            "hellaswag_n": hs["n"],
            "hellaswag_accuracy_pct": 100 * hs["accuracy"],
            "hellaswag_char_norm_pct": 100 * hs["accuracy_char_norm"],
            "hellaswag_paired_char_norm_pct": first_512_accuracy(result),
            "hellaswag_paired_delta_pp": first_512_accuracy(result) - first_512_accuracy(baseline),
            "prefill_512_s": resource.get("prefill_512_seconds_median"),
            "prefill_2048_s": resource.get("prefill_2048_seconds_median"),
            "decode_64_s": resource.get("decode_64_after_512_seconds_median"),
            "peak_gpu_bytes": resource.get("peak_allocated_gpu_bytes"),
            "compression_seconds": result.get("compression_wall_seconds"),
            "wall_seconds": result.get("condition_wall_seconds", result.get("baseline_measurement_wall_seconds")),
        }
        for dataset, values in result["perplexity"].items():
            for metric in ("n", "mean_nll", "perplexity"):
                row[f"{dataset}_{metric}"] = values[metric]
            row[f"{dataset}_delta_ppl"] = values["perplexity"] - baseline["perplexity"][dataset]["perplexity"]
            windows.extend({"condition": name, "dataset": dataset, "id": w["id"], "start": w["start"],
                            "tokens": w["tokens"], "nll_sum": w.get("nll_sum")} for w in values["windows"])
        summary.append(row)
        for e in hs["examples"]:
            for candidate, score in enumerate(e["scores"]):
                examples.append({"condition": name, "id": e["id"], "candidate": candidate, "label": e["label"],
                                 "log_likelihood": score, "char_normalized": e["char_normalized_scores"][candidate],
                                 "prediction": e["prediction"], "prediction_char_norm": e["prediction_char_norm"]})
        for projection, error in (result.get("calibration_output_mse_by_projection") or {}).items():
            mask = (result.get("mask_counts") or {}).get(projection)
            projections.append({"condition": name, "projection": projection, "output_mse": error,
                                "sparsity": mask["zeros"] / mask["weights"] if mask else None,
                                "bits": (result.get("bit_assignment") or {}).get(projection),
                                "awq_alpha": (result.get("awq_alpha_by_projection") or {}).get(projection)})

    write_csv(out / "summary.csv", summary)
    write_csv(out / "hellaswag_scores.csv", examples)
    fixed_ids = {e["id"] for e in baseline["hellaswag"]["examples"][:8]}
    write_csv(out / "hellaswag_fixed_cases.csv", [e for e in examples if e["id"] in fixed_ids])
    write_csv(out / "perplexity_windows.csv", windows)
    write_csv(out / "projection_diagnostics.csv", projections)
    write_csv(out / "paired_bootstrap_intervals.csv", paired_intervals(records, np))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for kind, panels in zip(("p", "q"), axes):
        subset = [r for r in summary if r["condition"] == "baseline" or r["condition"].startswith(kind)]
        for ax, metric, label in zip(panels, ("wikitext_perplexity", "c4_perplexity",
                                               "hellaswag_paired_char_norm_pct"),
                                      ("WikiText-2 perplexity", "C4 perplexity", "HellaSwag accuracy (%)")):
            for r in subset:
                name = r["condition"]
                x = r["sparsity"] * 100 if kind == "p" else r["representation_bytes"] / 2**30
                ax.scatter(x, r[metric])
                ax.annotate(name, (x, r[metric]), xytext=(3, 3), textcoords="offset points", fontsize=7)
            if "perplexity" in metric:
                ax.set_yscale("log")
            ax.margins(x=0.18, y=0.18)
            ax.set(xlabel="Eligible sparsity (%)" if kind == "p" else "Estimated model storage (GiB)", ylabel=label)
            ax.grid(alpha=0.2)
    fig.savefig(out / "quality_tradeoffs.png", dpi=180)
    plt.close(fig)

    if projections:
        errors = {}
        for row in projections:
            errors.setdefault(row["condition"], []).append(row["output_mse"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        for ax, metric in zip(axes, ("wikitext_delta_ppl", "c4_delta_ppl")):
            for row in summary:
                name = row["condition"]
                if name in errors:
                    x = max(float(np.mean(errors[name])), 1e-12)
                    ax.scatter(x, row[metric])
                    ax.annotate(name, (x, row[metric]), fontsize=7)
            ax.set(xscale="log", xlabel="Mean projection calibration output MSE", ylabel=metric)
        fig.savefig(out / "calibration_vs_heldout.png", dpi=180)
        plt.close(fig)

    allocation = out / "adaptive_allocations.json"
    if not allocation.exists():
        return
    info = json.loads(allocation.read_text(encoding="utf-8"))
    pruning = info["p3_calibration_output_mse_curves"]
    quant = info["q3_calibration_output_mse_curves"]
    names = list(pruning)
    settings = info["sparsity_grid"]
    bits = (2, 3, 4, 8)
    pruning_maps = info["p3_sparsity_rates"]
    quant_maps = info["q3_bits"]
    write_csv(out / "adaptive_sensitivity.csv", [
        {"projection": name, "method": method, "candidate": candidate, "output_mse": error}
        for name in names
        for method, pairs in (("P3", zip(settings, pruning[name])),
                              ("Q3", ((bit, quant[name][str(bit)]) for bit in bits)))
        for candidate, error in pairs
    ])
    write_csv(out / "adaptive_allocations.csv", [
        {"projection": name, "p3_s50": pruning_maps["0.5"][name], "p3_s75": pruning_maps["0.75"][name],
         "q3_int3_budget": quant_maps["3"][name], "q3_int4_budget": quant_maps["4"][name]}
        for name in names
    ])
    for method, candidates, errors, maps in (
        ("p3", settings, [pruning[n] for n in names], pruning_maps),
        ("q3", bits, [[quant[n][str(bit)] for bit in bits] for n in names], quant_maps),
    ):
        fig, (ax, assignment) = plt.subplots(1, 2, figsize=(10, 6), width_ratios=[3, 1], layout="constrained")
        image = ax.imshow(np.maximum(errors, 1e-12), norm=LogNorm(), aspect="auto", interpolation="nearest")
        fig.colorbar(image, ax=ax, label="Calibration output MSE")
        ax.set_xticks(range(len(candidates)), labels=candidates, rotation=45)
        ax.set(xlabel="Sparsity" if method == "p3" else "Bits", ylabel="Projection index (CSV order)")
        image = assignment.imshow([[maps[key][n] for key in maps] for n in names], aspect="auto",
                                  interpolation="nearest")
        fig.colorbar(image, ax=assignment, label="Assigned sparsity" if method == "p3" else "Assigned bits")
        assignment.set_xticks(range(len(maps)), labels=list(maps))
        assignment.set(xlabel="Budget", title="Allocation")
        fig.savefig(out / f"{method}_sensitivity_and_allocation.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    import sys

    export_results(sys.argv[1])
