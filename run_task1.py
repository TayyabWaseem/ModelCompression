"""End-to-end Task 1 runner. Outputs metrics only; never writes model checkpoints."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import transformers
import huggingface_hub
from transformers import AutoModelForCausalLM, AutoTokenizer

from task1.compression import (
    BITS, GROUP, SPARSITY_GRID, Unit, allocate_bits, allocate_sparsity,
    apply_awq_quant, apply_pruning, apply_uniform_quant, collect_calibration,
    eligible_modules, packed_model_bytes, pruning_curves, quant_error_curves,
    wanda_score_histograms,
)
from task1.data import find_manifest, read_rows, tokens_for_row
from task1.evaluate import hellaswag, latency_profile, perplexity

MODEL_ID = "Qwen/Qwen2.5-1.5B"


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def file_sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_id, revision, device):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, attn_implementation="sdpa",
    )
    model.to(device).eval()
    return model


def fresh_units(model, saved):
    module_rows = {name: (module, block) for name, module, block in eligible_modules(model)}
    return [Unit(name, module_rows[name][0], module_rows[name][1], saved[name]["samples"], saved[name]["rms"])
            for name in saved]


def make_conditions(p3, q3):
    # Baseline is measured once before allocation profiling; do not repeat its costly evaluation here.
    cond = []
    for kind, prefix in (("magnitude", "p1"), ("wanda", "p2")):
        for s in (0.25, 0.50, 0.75):
            cond.append({"name": f"{prefix}_s{int(s*100)}", "kind": "prune", "method": kind, "sparsity": s})
    for s in (0.50, 0.75):
        cond.append({"name": f"p3_s{int(s*100)}", "kind": "p3", "rates": p3[str(s)]})
    for bits in (8, 4, 3):
        cond.append({"name": f"q1_int{bits}", "kind": "q1", "bits": bits})
    for bits in (8, 4, 3):
        cond.append({"name": f"q2_int{bits}", "kind": "q2", "bits": bits})
    for cap in (4, 3):
        cond.append({"name": f"q3_budget_int{cap}", "kind": "q3", "budget": cap,
                     "bits_by_name": q3[str(cap)]})
    cond.append({"name": "p2_2to4_s50", "kind": "2to4", "method": "wanda", "sparsity": 0.5})
    return cond


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=os.environ.get("PA4_DATA_ROOT", "data/atml-pa4-datasets"))
    parser.add_argument("--output-dir", default=os.environ.get("PA4_OUTPUT_DIR", "outputs/task1"))
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=os.environ.get("PA4_MODEL_REVISION", "main"))
    parser.add_argument("--seed", type=int, default=6304)
    parser.add_argument("--only", default="", help="Comma-separated condition names; default runs every required condition")
    parser.add_argument("--resume", action="store_true", help="Skip conditions with an existing completed result JSON")
    parser.add_argument("--limit-hellaswag", type=int, default=2000)
    parser.add_argument("--latency-repetitions", type=int, default=5)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prior_config_path = out / "run_config.json"
    prior_config = json.loads(prior_config_path.read_text(encoding="utf-8")) if prior_config_path.exists() else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Task 1 full workflow requires a CUDA GPU; select a Kaggle GPU accelerator.")
    seed_all(args.seed)

    paths = {k: find_manifest(data_root, k) for k in ("calibration", "development", "wikitext", "c4", "hellaswag")}
    rows = {k: read_rows(v) for k, v in paths.items()}
    if len(rows["calibration"]) < 128:
        raise ValueError(f"Calibration manifest has {len(rows['calibration'])} rows; assignment requires 128")
    if len(rows["development"]) < 32:
        raise ValueError(f"Development manifest has {len(rows['development'])} rows; assignment requires 32")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision, use_fast=True)
    try:
        code_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        code_revision = "unavailable"
    selected = {"seed": args.seed, "calibration": [], "development": []}
    for key, limit in (("calibration", 128), ("development", 32)):
        for i, row in enumerate(rows[key][:limit]):
            ids = tokens_for_row(row, tokenizer)
            selected[key].append({"id": str(row.get("id", row.get("example_id", i))),
                                  "source_id": str(row.get("source_id", row.get("document_id", ""))),
                                  "token_count": len(ids), "used_window": [0, min(512, len(ids))]})
    write_json(out / "selected_data_ids.json", selected)
    model = load_model(args.model_id, args.revision, device)
    config = {
        "model_id": args.model_id, "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None), "tokenizer_name": tokenizer.name_or_path,
        "tokenizer_resolved_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "code_git_revision": code_revision,
        "seed": args.seed, "device": torch.cuda.get_device_name(device), "dtype": "float16",
        "limit_hellaswag": args.limit_hellaswag, "latency_repetitions": args.latency_repetitions,
        "attention_backend": "sdpa", "torch": torch.__version__, "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__, "data_files": {k: str(v) for k, v in paths.items()},
        "data_sha256": {k: file_sha(v) for k, v in paths.items()},
        "calibration_rows_used": 128, "development_rows_available": len(rows["development"]),
        "calibration_probe_sampling": "one deterministic token activation per each of the 128 fixed calibration sequences; Wanda feature RMS accumulates every token",
        "allocation_rule": "projection-level greedy minimum calibration output-MSE increase per added zero/packed byte",
        "calibration_sample_vectors_per_projection": 128,
        "quantizer": {"method": "asymmetric min-max, round-to-nearest, uint8 zero point, FP16 scale",
                      "group_size": GROUP, "group_axis": "input columns", "packing": "little-endian contiguous bitstream, each 128-value group byte-aligned", "scale_bytes": 2, "zero_point_bytes": 1},
        "hellaswag_scoring": "provided validation IDs; tokenize ctx+ending, score continuation conditional log likelihood; acc_norm divides by character length",
        "perplexity_scoring": "documents/windows separately; nonoverlapping 512-token windows; first token per window excluded; score up to 50,000 targets and report N, mean NLL, PPL",
        "execution_caveat": "compressed weights are reconstructed to FP16 for evaluation; latency and GPU memory are dense FP16 execution, not compressed-kernel performance",
        "checkpoint_policy": "no compressed model checkpoints written; HF cache contains the one source checkpoint",
    }
    resume_compatible = bool(
        args.resume
        and prior_config.get("code_git_revision") == config["code_git_revision"]
        and prior_config.get("model_id") == config["model_id"]
        and prior_config.get("resolved_revision") == config["resolved_revision"]
        and prior_config.get("seed") == config["seed"]
        and prior_config.get("device") == config["device"]
        and prior_config.get("torch") == config["torch"]
        and prior_config.get("transformers") == config["transformers"]
        and prior_config.get("huggingface_hub") == config["huggingface_hub"]
        and prior_config.get("data_sha256") == config["data_sha256"]
        and prior_config.get("limit_hellaswag") == config["limit_hellaswag"]
        and prior_config.get("latency_repetitions") == config["latency_repetitions"]
    )
    if args.resume and prior_config and not resume_compatible:
        raise RuntimeError(
            "Existing outputs were produced with different code/model/data/settings. "
            "Use a fresh --output-dir so result files are not mixed."
        )
    write_json(out / "run_config.json", config)

    # Baseline and calibration profile use one loaded source model; samples are small and held in host memory.
    calibration_rows = rows["calibration"][:128]
    calibration_started = time.perf_counter()
    units = collect_calibration(model, tokenizer, calibration_rows, device, max_sequences=128,
                                sample_per_unit=128, seed=args.seed)
    calibration_seconds = time.perf_counter() - calibration_started
    parameter_aliases = {}
    for pname, param in model.named_parameters(remove_duplicate=False):
        parameter_aliases.setdefault(param.data_ptr(), []).append(pname)
    unique_params_for_inventory = {p.data_ptr(): p for p in model.parameters()}
    config["total_unique_parameters"] = sum(p.numel() for p in unique_params_for_inventory.values())
    config["tied_parameter_name_groups"] = [names for names in parameter_aliases.values() if len(names) > 1]
    config["eligible_projection_inventory"] = [
        {"name": u.name, "block": u.block, "shape_out_in": list(u.weight.shape),
         "parameter_count": u.weight.numel()} for u in units
    ]
    write_json(out / "run_config.json", config)
    saved = {u.name: {"samples": u.x_sample.cpu(), "rms": u.input_rms.cpu(), "block": u.block}
             for u in units}
    eligible_n = sum(u.weight.numel() for u in units)
    baseline_storage = packed_model_bytes(model, units)
    baseline_path = out / "baseline.json"
    if resume_compatible and baseline_path.exists():
        baseline_result = json.loads(baseline_path.read_text(encoding="utf-8"))
        print("Reusing compatible baseline result", flush=True)
    else:
        baseline_started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        baseline_ppl = {
            "wikitext": perplexity(model, tokenizer, rows["wikitext"], device),
            "c4": perplexity(model, tokenizer, rows["c4"], device),
        }
        baseline_hs = hellaswag(model, tokenizer, rows["hellaswag"], device, limit=args.limit_hellaswag)
        eval_peak = int(torch.cuda.max_memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
        baseline_latency = latency_profile(model, tokenizer, device, args.latency_repetitions)
        baseline_latency["peak_allocated_gpu_bytes"] = max(eval_peak, baseline_latency["peak_allocated_gpu_bytes"])
        baseline_result = {
            "condition": "baseline", "eligible_weights": eligible_n, "sparsity": 0.0,
            "nominal_bits_per_eligible_weight": 16.0,
            "storage": baseline_storage, "perplexity": baseline_ppl, "hellaswag": baseline_hs,
            "resources": baseline_latency, "projections": len(units),
            "baseline_measurement_wall_seconds": time.perf_counter() - baseline_started,
            "calibration_collection_wall_seconds": calibration_seconds,
        }
        write_json(baseline_path, baseline_result)

    allocations_path = out / "adaptive_allocations.json"
    if resume_compatible and allocations_path.exists():
        alloc_record = json.loads(allocations_path.read_text(encoding="utf-8"))
        pcurve = alloc_record["p3_calibration_output_mse_curves"]
        p3_rates = alloc_record["p3_sparsity_rates"]
        qcurve = alloc_record["q3_calibration_output_mse_curves"]
        q3_assignments = alloc_record["q3_bits"]
        q3_budget_bytes = alloc_record["q3_uniform_awq_byte_budgets"]
        print("Reusing compatible adaptive allocation results", flush=True)
    else:
        allocation_started = time.perf_counter()
        wanda_histograms = wanda_score_histograms(units)
        pcurve = pruning_curves(units)
        p3_rates = {str(s): allocate_sparsity(units, pcurve, s) for s in (0.50, 0.75)}
        qcurve = quant_error_curves(units)
        unique_params = list(model.parameters())
        dense_total = sum(p.numel() * p.element_size() for p in {p.data_ptr(): p for p in unique_params}.values())
        eligible_dense = sum(u.weight.numel() * u.weight.element_size() for u in units)
        noneligible = dense_total - eligible_dense
        q3_assignments = {}
        q3_budget_bytes = {}
        q3_expected_bytes = {}
        for cap in (4, 3):
            uniform_map = {u.name: cap for u in units}
            uniform_bytes = packed_model_bytes(model, units, uniform_map, awq_scales=True)["packed_total_bytes"]
            q3_budget_bytes[str(cap)] = uniform_bytes
            q3_assignments[str(cap)] = allocate_bits(units, qcurve, uniform_bytes, noneligible)
            q3_expected_bytes[str(cap)] = packed_model_bytes(
                model, units, q3_assignments[str(cap)], awq_scales=True
            )["packed_total_bytes"]
        alloc_record = {
            "p3_sparsity_rates": p3_rates, "p3_calibration_output_mse_curves": pcurve,
            "wanda_score_distributions": wanda_histograms,
            "q3_bits": q3_assignments, "q3_uniform_awq_byte_budgets": q3_budget_bytes,
            "q3_allocated_packed_bytes": q3_expected_bytes,
            "q3_calibration_output_mse_curves": qcurve,
            "sparsity_grid": SPARSITY_GRID, "awq_alpha_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
            "allocation_unit": "individual eligible projection",
            "allocation_note": "local single-projection perturbation; interactions among compressed layers are not captured",
            "development_manifest_role": "not used to tune a free parameter; allocation rule and candidate grids fixed a priori, as recorded before held-out evaluation",
            "adaptive_probe_and_allocation_wall_seconds": time.perf_counter() - allocation_started,
        }
        write_json(allocations_path, alloc_record)

    # Remove large parameter storage before reloading the source checkpoint for each independent condition.
    del model, units
    gc.collect()
    torch.cuda.empty_cache()
    conditions = make_conditions(p3_rates, q3_assignments)
    if args.only:
        wanted = set(args.only.split(","))
        conditions = [c for c in conditions if c["name"] in wanted]
        unknown = wanted - {c["name"] for c in conditions}
        if unknown:
            raise ValueError(f"Unknown condition name(s): {sorted(unknown)}")

    for ci, condition in enumerate(conditions, 1):
        name = condition["name"]
        condition_started = time.perf_counter()
        result_path = out / f"{name}.json"
        if resume_compatible and result_path.exists():
            print(f"[{ci}/{len(conditions)}] skip completed {name}", flush=True)
            continue
        print(f"[{ci}/{len(conditions)}] running {name}", flush=True)
        model = load_model(args.model_id, args.revision, device)
        units = fresh_units(model, saved)
        mask_counts = None
        bit_map = None
        awq_alpha = None
        calibration_errors = None
        quant_details = None
        if condition["kind"] == "prune":
            mask_counts = apply_pruning(units, condition["method"], sparsity=condition["sparsity"])
        elif condition["kind"] == "p3":
            mask_counts = apply_pruning(units, "wanda", rates=condition["rates"])
        elif condition["kind"] == "2to4":
            mask_counts = apply_pruning(units, "wanda", sparsity=0.5, structured_2to4=True)
        elif condition["kind"] == "q1":
            bit_map = {u.name: condition["bits"] for u in units}
            qstats = apply_uniform_quant(units, condition["bits"])
            quant_details = qstats
            calibration_errors = {k: v["calibration_output_mse"] for k, v in qstats.items()}
        elif condition["kind"] == "q2":
            bit_map = {u.name: condition["bits"] for u in units}
            awq_alpha = {u.name: qcurve[u.name][f"alpha_{condition['bits']}"] for u in units}
            qstats = apply_awq_quant(units, bit_map, awq_alpha)
            quant_details = qstats
            calibration_errors = {k: v["calibration_output_mse"] for k, v in qstats.items()}
        elif condition["kind"] == "q3":
            bit_map = condition["bits_by_name"]
            awq_alpha = {u.name: qcurve[u.name][f"alpha_{bit_map[u.name]}"] for u in units}
            qstats = apply_awq_quant(units, bit_map, awq_alpha)
            quant_details = qstats
            calibration_errors = {k: v["calibration_output_mse"] for k, v in qstats.items()}

        if mask_counts is not None:
            zero_counts = {k: v["zeros"] for k, v in mask_counts.items()}
            storage = packed_model_bytes(model, units, sparse_zeros=zero_counts,
                                         structured_2to4=condition["kind"] == "2to4")
            zero_n = sum(zero_counts.values())
            achieved = zero_n / eligible_n
        elif bit_map is not None:
            storage = packed_model_bytes(model, units, bits_by_name=bit_map, awq_scales=condition["kind"] in ("q2", "q3"))
            if condition["kind"] == "q3" and storage["packed_total_bytes"] > q3_budget_bytes[str(condition["budget"])]:
                raise RuntimeError(f"Q3 allocation exceeded the matched byte budget for {name}")
            zero_n = 0
            achieved = 0.0
        else:
            storage = baseline_storage
            zero_n = 0
            achieved = 0.0

        del units
        torch.cuda.reset_peak_memory_stats(device)
        ppl = {"wikitext": perplexity(model, tokenizer, rows["wikitext"], device),
               "c4": perplexity(model, tokenizer, rows["c4"], device)}
        full_hellaswag = (condition["kind"] == "baseline" or
                          condition["name"] in {"p1_s50", "p2_s50", "q1_int4", "q1_int3", "q2_int4", "q2_int3"})
        hs_limit = min(args.limit_hellaswag, 2000 if full_hellaswag else 512)
        hs = hellaswag(model, tokenizer, rows["hellaswag"], device, limit=hs_limit)
        eval_peak = int(torch.cuda.max_memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
        latency = latency_profile(model, tokenizer, device, args.latency_repetitions)
        latency["peak_allocated_gpu_bytes"] = max(eval_peak, latency["peak_allocated_gpu_bytes"])
        result = {
            "condition": name, "condition_spec": condition, "eligible_weights": eligible_n,
            "eligible_zeros": zero_n, "achieved_eligible_sparsity": achieved,
            "nominal_bits_per_eligible_weight": (
                sum(u.weight.numel() * bit_map[u.name] for u in fresh_units(model, saved)) / eligible_n
                if bit_map is not None else 16.0
            ),
            "sparse_representation_bits_per_eligible_weight": (
                storage.get("sparse_eligible_bytes", 0) * 8 / eligible_n if mask_counts is not None else None
            ),
            "storage": storage, "perplexity": ppl, "hellaswag": hs,
            "resources": latency, "mask_counts": mask_counts, "bit_assignment": bit_map,
            "awq_alpha_by_projection": awq_alpha,
            "calibration_output_mse_by_projection": calibration_errors or
                ({k: v["calibration_output_mse"] for k, v in mask_counts.items()} if mask_counts else None),
            "quantization_details_by_projection": quant_details,
            "condition_wall_seconds": time.perf_counter() - condition_started,
        }
        write_json(result_path, result)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Compact index; per-example candidate scores and exact PPL counts remain in individual JSON files.
    summary = []
    for path in sorted(out.glob("*.json")):
        if path.name in {"run_config.json", "adaptive_allocations.json"}:
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        if "condition" not in obj:
            continue
        summary.append({
            "condition": obj.get("condition"),
            "eligible_sparsity": obj.get("achieved_eligible_sparsity", 0.0),
            "nominal_bits_per_eligible_weight": obj.get("nominal_bits_per_eligible_weight"),
            "sparse_representation_bits_per_eligible_weight": obj.get("sparse_representation_bits_per_eligible_weight"),
            "packed_or_sparse_bytes": obj.get("storage", {}).get("packed_total_bytes",
                obj.get("storage", {}).get("sparse_estimate_total_bytes", obj.get("storage", {}).get("dense_fp16_bytes"))),
            "wikitext_n": obj.get("perplexity", {}).get("wikitext", {}).get("n"),
            "wikitext_ppl": obj.get("perplexity", {}).get("wikitext", {}).get("perplexity"),
            "c4_n": obj.get("perplexity", {}).get("c4", {}).get("n"),
            "c4_ppl": obj.get("perplexity", {}).get("c4", {}).get("perplexity"),
            "hellaswag_n": obj.get("hellaswag", {}).get("n"),
            "hellaswag_accuracy": obj.get("hellaswag", {}).get("accuracy"),
            "hellaswag_char_norm_accuracy": obj.get("hellaswag", {}).get("accuracy_char_norm"),
            "decode_64_seconds": obj.get("resources", {}).get("decode_64_after_512_seconds_median"),
        })
    if summary:
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        try:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            for row in summary:
                name = row["condition"] or ""
                if name == "baseline":
                    color, marker = "black", "*"
                elif name.startswith(("p1", "p2", "p3")):
                    color, marker = "tab:blue", "o"
                elif name.startswith(("q1", "q2", "q3")):
                    color, marker = "tab:orange", "s"
                else:
                    color, marker = "tab:green", "^"
                size = row.get("packed_or_sparse_bytes")
                ppl = row.get("wikitext_ppl")
                sparsity = row.get("eligible_sparsity")
                if size and ppl:
                    axes[0].scatter(size / (1024 ** 3), ppl, color=color, marker=marker)
                    axes[0].annotate(name, (size / (1024 ** 3), ppl), fontsize=6, xytext=(3, 3), textcoords="offset points")
                if sparsity is not None and ppl and (name == "baseline" or name.startswith(("p1", "p2", "p3"))):
                    axes[1].scatter(sparsity * 100, ppl, color=color, marker=marker)
                    axes[1].annotate(name, (sparsity * 100, ppl), fontsize=6, xytext=(3, 3), textcoords="offset points")
            axes[0].set(xlabel="Serialized/estimated model storage (GiB)", ylabel="WikiText-2 perplexity", title="Quality vs storage")
            axes[1].set(xlabel="Eligible-weight sparsity (%)", ylabel="WikiText-2 perplexity", title="Pruning quality vs sparsity")
            for ax in axes:
                ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(out / "quality_tradeoffs.png", dpi=160)
            plt.close(fig)
        except ImportError:
            print("matplotlib unavailable; skipped optional quality plot", flush=True)
    print(f"Done. Results: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
