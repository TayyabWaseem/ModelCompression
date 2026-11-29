
# ATML PA4 Task 2

Import `kaggle_task2.ipynb`, select a GPU, and set the inputs in the configuration cell. The notebook clones this repository and produces `PA4_Task2_results.zip` in the Kaggle output files. It includes CSVs, figures, raw metric logs, settings, file hashes, and the final MQAR weights required by the manual. Archive results before ending a session. A resumed run reuses completed MQAR runs and completed retrieval prompts. An interrupted MQAR run starts again from its seed unless its final weights were already saved.

## Course inputs

The notebook checks out the [staff data repository](https://github.com/AbDu11aHHH/atml-pa4-datasets) at `6a0a9ec`. Part A uses synthetic Q/K/V tensors. Part B calls the staff generator for training and loads all 2,304 frozen development and 9,216 frozen test sequences. Training seed offsets partition the indexed training stream, with the same index schedule for matched architectures. Part C reads all 180 bundled retrieval prompts and splits off the question at `QUESTION_BEGIN` while preserving the complete user text and character evidence spans. The notebook needs no manually uploaded manifests or MQAR seeds.

Part C downloads the public Qwen2.5-1.5B-Instruct checkpoint by default. Set `MODEL` to an attached copy to reuse local weights. `COURSE_ROOT` can point to a previously cloned course repository.

## Runtime on a single T4

| Part | Planning estimate after setup |
|---|---:|
| A: exact attention | 5–20 min |
| B: MQAR training, evaluation and operator sweep | About 1.5–2.5 hr if trained updates average 25–40 ms including data waits |
| C: KV retrieval and packed-cache microbenchmarks | 20–60 min |
| Full Task 2 | 2–3 hr is plausible with 30–40 ms updates and about 30–45 min for the other work |

Part B requires 42 runs and 189,000 optimizer updates. On the local CPU, the staff generator took about 1.2 ms per example over a mixed sample of the three loads, equivalent to roughly 38 ms per 32-example batch before overlap. The runner prefetches and reuses deterministic examples in compact RAM for the current seed. With all runs in one session, that reduces generator calls from about 6 million to 2.6–2.8 million and uses up to about 250 MiB of host RAM. A 50 ms average update alone adds about 2 hr 38 min before evaluation and Parts A/C. Use the estimates at update 100 and the training CSV to check actual throughput. Cold streams may take longer than the matching runs that reuse them.

If the session window is short, set `PARTS` to `A`, `B`, or `C`. Set `MAX_NEW_MQAR_RUNS=14` to finish one seed per fresh session and retain within-seed reuse. Reattach the ZIP as a Kaggle Input and set `PREVIOUS_ZIP` to use it in another session with the same inputs, code revision, GPU type and package versions. Smoke runs use a separate output folder and reduce lengths, repetitions and updates.

### Recover the incomplete Part B archive from revision `9911dcc`

Set `PARTS='B'` and point `PREVIOUS_ZIP` at the original results archive. The runner accepts that specific incomplete Part B config when the data hashes, device and package versions still match and the archive has no completed old linear runs. It reuses completed dense and local checkpoints, restarts the failed linear run from its initial seed, and preserves the original logs and config as evidence. Old partial linear measurements are excluded from the refreshed report tables. Completed A and C files stay in the archive.

Revision `9911dcc` scored the Part C answer likelihood on a space followed by the five digits. The corrected runner uses the bare five digits. If you need corrected Part C NLL and teacher-forced KL, run `PARTS='C'` in a separate fresh output directory. Existing retrieval accuracy, storage, and timing measurements are unaffected by that teacher-forcing string.

## Measurements and implementation

Part A records actual PyTorch SDPA dispatch from its profiler, full forward/backward cost, and feasible FP32 reference comparisons. The Python tiling implementation uses autograd and can retain intermediates in backward. Part B uses dense masked SDPA for local/dilated attention and computes ELU+1 kernel attention using block prefix states. The curriculum uses the worse near/far development regime of the matching dense K=16 seed for its first 1,500 updates, then the usual mixed stream. It adds no model parameters or persistent state.

Part C shares question-based token rankings across heads and layers, averages rotary-aware suffix attention, and keeps absolute RoPE positions when remapping the physical cache. Integer payloads are packed into uint8 buffers with FP16 scale and offset. Retained indices are stored as 16-bit integers, shared across layers. The packed/dequantize measurements use ordinary SDPA and include dequantization overhead. The reported CUDA peak during retrieval includes the working copies used for paired evaluation. SnapKV motivates question scoring and KIVI motivates the asymmetric K/V grouping. Neither reference implementation is copied.
