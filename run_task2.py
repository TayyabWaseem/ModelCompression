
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("A", "B", "C", "all", "export"), default="all")
    parser.add_argument("--out", default="outputs/task2")
    parser.add_argument("--mqar-adapter")
    parser.add_argument("--test-seed", type=int)
    parser.add_argument("--dev-seed", type=int, default=8304)
    parser.add_argument("--max-new-runs", type=int, default=0, help="Part B runs to finish this session, 0 for all")
    parser.add_argument("--allow-reference-mqar", action="store_true")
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
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    config = {"code_revision": revision, "python": platform.python_version(), "torch": torch.__version__,
              "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
              "smoke": args.smoke, "cuda": torch.version.cuda}
    signatures = {
        "A": {},
        "B": {"adapter_sha256": sha(args.mqar_adapter), "test_seed": args.test_seed,
              "reference_generator": args.allow_reference_mqar, "dev_seed": args.dev_seed},
        "C": {"retrieval_sha256": sha(args.retrieval), "model": args.model, "revision": args.revision},
    }
    for part in ("ABC" if args.part == "all" else args.part):
        cfg_path = root / f"part_{part}_config.json"
        effective = dict(config, **signatures[part])
        if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8")) != effective:
            raise RuntimeError(f"Part {part} settings changed. Use a fresh output folder.")
        cfg_path.write_text(json.dumps(effective, indent=2), encoding="utf-8")
        marker = root / f"part_{part}_complete.json"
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
