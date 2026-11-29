
# ATML PA4 Task 2

Import `kaggle_task2.ipynb`, select a GPU, and set the inputs in the configuration cell. The notebook clones this repository and produces `PA4_Task2_results.zip` in the Kaggle output files. It includes CSVs, figures, raw metric logs, settings, file hashes, and the final MQAR weights required by the manual. Archive results before ending a session. A resumed run reuses completed MQAR runs and completed retrieval prompts. An interrupted MQAR run starts again from its seed unless its final weights were already saved.

## Course inputs for the full run

- Part A generates its prescribed tensors locally and needs no data input.
- Part B needs the staff MQAR generator and its development and final-test seed configuration. Set `MQAR_ADAPTER` to a Kaggle input Python module that imports the staff generator and exposes `generate(rng, n, k, regime)`. It must return four arrays: token IDs of shape `(n, 256)`, query positions, source-value positions, and answer IDs of shape `(n, k)`. Positions are zero-based and regimes are `near`, `far`, and `mixed`. Set `DEV_SEED` and `TEST_SEED` to the course values. The in-repo generator is for smoke runs or an explicitly labeled protocol reproduction.
- Part C needs the staff retrieval JSONL. Point `RETRIEVAL_JSONL` to it. The reader expects one row per prompt with `id`, `context`, `question`, `answer` (a five-digit string), `evidence_span` (zero-based half-open character offsets in context), `context_tokens` (the 2048 or 4096 factor), `evidence_position` (start, middle, end), and `distractors` (0, 2, or 8). Preserve staff formatting by passing `formatted_prompt`, `messages`, or `user_content` when provided. If staff field names differ or evidence is in a separate file, adapt the schema and preserve the original prompt wording, IDs, and span coordinates. No staff files were available here to verify their schema.
- Part C defaults to the public Qwen2.5-1.5B-Instruct source checkpoint. Set `MODEL` to the directory of an attached copy to load locally. One source checkpoint is sufficient.

## Runtime on a single T4

Allow roughly **3–8 hours** after setup as a planning estimate. Part A is roughly 5–20 minutes. Part B is roughly 2–6.5 hours across 42 training runs (189,000 updates) and evaluations, assuming approximately 35–100 ms per update on average. Part C is roughly 20–60 minutes for 180 paired prompts with six policies and packed-cache microbenchmarks. Actual times depend on SDPA dispatch, the staff generator, cache packing, and generated lengths. Each MQAR run prints a time estimate at update 100 and records wall time in its training CSV.

If the session window is short, set `PARTS` to `A`, `B`, or `C`. Set `MAX_NEW_MQAR_RUNS` to a positive number to stop after that many additional training runs and archive progress. Reattach the ZIP as a Kaggle Input and set `PREVIOUS_ZIP` to use it in another session with the same inputs, code revision, GPU type and package versions. Smoke runs use a separate output folder and reduce lengths, repetitions and updates.

## Measurements and implementation

Part A records actual PyTorch SDPA dispatch from its profiler, full forward/backward cost, and feasible FP32 reference comparisons. The Python tiling implementation uses autograd and can retain intermediates in backward. Part B uses dense masked SDPA for local/dilated attention and computes ELU+1 kernel attention using block prefix states. The curriculum uses the worse near/far development regime of the matching dense K=16 seed for its first 1,500 updates, then the usual mixed stream. It adds no model parameters or persistent state.

Part C shares question-based token rankings across heads and layers, averages rotary-aware suffix attention, and keeps absolute RoPE positions when remapping the physical cache. Integer payloads are packed into uint8 buffers with FP16 scale and offset. Retained indices are stored as 16-bit integers, shared across layers. The packed/dequantize measurements use ordinary SDPA and include dequantization overhead. The reported CUDA peak during retrieval includes the working copies used for paired evaluation. SnapKV motivates question scoring and KIVI motivates the asymmetric K/V grouping. Neither reference implementation is copied.
