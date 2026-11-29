
"""Task 2 CUDA entry point. Each stage writes resumable compact artifacts."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import transformers

from task2 import attention, mqar
from task2.reporting import export, read_tables


LINEAR_OVERFLOW_REVISION = "9911dcccf08df5e0f40a15c32e26b5d786b95fcb"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("A", "B", "C", "all", "export"), default="all")
    parser.add_argument("--out", default="outputs/task2")
    parser.add_argument("--course-root", default="data/atml-pa4-datasets")
    parser.add_argument("--max-new-runs", type=int, default=0, help="Part B runs to finish this session, 0 for all")
    parser.add_argument("--retrieval")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    if args.part == "export":
        export(root)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a CUDA GPU in Kaggle")
    course_root = Path(args.course_root)
    args.course_generator = course_root / "scripts" / "mqar_generator.py"
    args.course_dev = course_root / "data" / "mqar" / "mqar_development.jsonl.gz"
    args.course_test = course_root / "data" / "mqar" / "mqar_test.jsonl.gz"
    args.retrieval = args.retrieval or course_root / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz"
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    config = {"code_revision": revision, "python": platform.python_version(), "torch": torch.__version__,
              "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
              "smoke": args.smoke, "cuda": torch.version.cuda}
    signatures = {
        "A": lambda: {},
        "B": lambda: {"generator_sha256": sha(args.course_generator), "dev_sha256": sha(args.course_dev),
                      "test_sha256": sha(args.course_test), "course_master_seed": 6304,
                      "training_index_stride_per_seed": 1_000_000, "linear_accumulation": "fp32"},
        "C": lambda: {"retrieval_sha256": sha(args.retrieval), "model": args.model, "revision": args.revision,
                      "answer_scoring_format": "bare_digits"},
    }
    for part in ("ABC" if args.part == "all" else args.part):
        cfg_path = root / f"part_{part}_config.json"
        effective = dict(config, **signatures[part]())
        marker = root / f"part_{part}_complete.json"
        if cfg_path.exists():
            prior = json.loads(cfg_path.read_text(encoding="utf-8"))
            if prior != effective:
                comparable = dict(effective, code_revision=LINEAR_OVERFLOW_REVISION)
                if part == "B":
                    comparable.pop("linear_accumulation")
                if part != "B" or prior != comparable or marker.exists():
                    raise RuntimeError(f"Part {part} settings changed. Use a fresh output folder.")
                completed = read_tables(root).get("mqar_runs_completed", [])
                if any(r["architecture"] == "linear" for r in completed):
                    raise RuntimeError("This archive already contains old linear runs. Use a fresh output folder.")
                (root / "part_B_previous_config.json").write_text(json.dumps(prior, indent=2), encoding="utf-8")
                print("Resuming the old Part B archive with FP32 linear attention; completed runs will be reused.",
                      flush=True)
        cfg_path.write_text(json.dumps(effective, indent=2), encoding="utf-8")
        if marker.exists():
            print(f"Part {part} already complete", flush=True)
            continue
        stage = root / part
        stage.mkdir(exist_ok=True)
        def emit(table, row):
            with (stage / f"{table}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
        try:
            started = time.perf_counter()
            if part == "A":
                attention.edge_checks(lambda row: emit("attention_checks", row))
                attention.parts_a_sweep(lambda row: emit("attention_benchmarks", row), args.smoke)
            elif part == "B":
                finished = {r["run"] for r in read_tables(root).get("mqar_runs_completed", [])}
                if not mqar.run(emit, root, args, finished):
                    print("Part B batch finished. Results are saved and ready to archive.", flush=True)
                    break
                attention.inference_sweep(lambda row: emit("mqar_inference", row), args.smoke)
            else:
                from task2 import kv

                from collections import Counter

                counts = Counter(row["id"] for row in read_tables(root).get("kv_cases", []))
                kv.run(emit, args, {case for case, count in counts.items() if count == len(kv.METHODS)})
        except Exception as exc:
            emit("errors", {"part": part, "type": type(exc).__name__, "error": str(exc)})
            raise
        marker.write_text(json.dumps({"part": part, "complete": True,
                                      "final_session_wall_seconds": time.perf_counter()-started}), encoding="utf-8")
    export(root)


if __name__ == "__main__":
    main()
