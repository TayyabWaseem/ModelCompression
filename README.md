# ATML PA4 - Task 1

Task 2 setup and Kaggle instructions are in [README_Task2.md](README_Task2.md).
Task 3 setup and Kaggle instructions are in [README_Task3.md](README_Task3.md).

Compact Kaggle-first implementation for Task 1 of `ATML_PA4.pdf`. It evaluates the required pruning/quantization conditions and writes metrics only. It does **not** save compressed model checkpoints or copy dataset/model files into this repository.

## Run in Kaggle

1. Import `kaggle_task1.ipynb` in Kaggle, select a T4 and enable Internet.
2. The notebook clones the pinned [course data repository](https://github.com/AbDu11aHHH/atml-pa4-datasets) and runs its `scripts/setup_data.py --public` and `scripts/check_setup.py`. To use already prepared data, set `DATA_ROOT` to the course checkout or the prepared data folder. Include `local_source_revisions.json` alongside the assets.
3. Run the remaining cells and download `PA4_Task1_results.zip`. It contains the source lock, selected IDs, metrics, detailed and summary CSVs, and figures.

Allow roughly **35–105 min on one Kaggle T4** for the full experiment grid. Budget **5–30 min or longer** for first-time data preparation and downloads, depending on the network and C4 streaming speed. The runner prints a scoring estimate after the baseline. If you attach the public Qwen checkpoint as a Kaggle Input, point `LOCAL_MODEL_DIR` to it, confirm it matches the tokenizer revision in the source lock, and set `USE_LOCAL_MODEL=True`.

## Runtime and interruption recovery

The full assignment is compute-heavy. The notebook defaults to all conditions. If a Kaggle session expires, download the result ZIP, attach it as an input to a new session, set `PREVIOUS_RESULTS_DIR` to its extracted folder (or ZIP path); the notebook passes `--resume` automatically. Completed condition JSONs, the baseline, and adaptive allocations are reused when code/model/data/settings match. The runner still reloads the source checkpoint and re-collects calibration activation statistics needed to apply each condition. If you want to run selected conditions, set `ONLY_CONDITIONS` to names shown below and rerun the execution cell; subsequent calls with the same setup reuse completed work. Use a fresh output folder when changing model, data, seed, or code revision so results are not mixed.

Condition names: `baseline`; `p1_s25`, `p1_s50`, `p1_s75`; `p2_s25`, `p2_s50`, `p2_s75`; `p3_s50`, `p3_s75`; `q1_int8`, `q1_int4`, `q1_int3`; `q2_int8`, `q2_int4`, `q2_int3`; `q3_budget_int4`, `q3_budget_int3`; `p2_2to4_s50`.

Command-line equivalent:

```bash
python run_task1.py --data-root /path/to/course-data --output-dir outputs/task1 --resume
```

Use `--only p1_s50,p2_s50` for a subset. Each condition independently reloads the unchanged source checkpoint from the local model cache. Only the source checkpoint is cached; no compressed checkpoints are written. Results are written after each condition so an interrupted run can resume.

## Course data and attribution

The runner loads the staff's gzip-compressed manifests directly, scores the supplied target offsets, and preserves source row IDs and token offsets. HellaSwag rows are sorted by the staff's `order` field. Prompt formatting and WikiHow artifact normalization follow [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/utils.py). The first 512 ordered IDs are the diagnostic subset. The source revision lock is included in the archive and reused when materializing data again for a resumed run.

## Method and measurement notes

- Pruning is per-output-row magnitude/Wanda ranking. P3 allocates across individual projections using local calibration output MSE curves and greedy marginal damage per added zero.
- Q1 uses asymmetric groupwise min/max PTQ. Q2/Q3 use a small AWQ-style activation scale grid, inverse input scaling in a wrapper, and the same group quantizer. Since scales are not folded into neighboring modules, their FP16 bytes are counted.
- Q3 greedily upgrades projection precisions to reduce local calibration output error under the actual packed-byte ceilings of uniform AWQ INT4/INT3.
- Quantized weights are reconstructed as FP16 for evaluation. Unstructured sparse storage uses one mask bit per eligible weight plus 16 bits per nonzero, with byte alignment. The 2:4 diagnostic estimates a packed 3-bit two-of-four pattern index plus two FP16 values per four eligible weights. Reported model latency and allocated memory are dense FP16 execution; these results do not claim compressed-kernel speedups.
- The adaptive sensitivities are one-projection-at-a-time local probes; they do not include accumulated cross-layer interactions. Fixed candidate grids and allocation rules are recorded in `journal.md`.

The machine-readable results and your personal journal should not be committed. `.gitignore` excludes them.
