
# ATML PA4 Task 3

Use [kaggle_task3.ipynb](kaggle_task3.ipynb) on a T4 with Internet enabled. The notebook pins the course repository and prepares only the selected GSM8K rows missing from the checkout. It reuses Task 1's source revision lock if present. The two public Qwen checkpoints can also be supplied as local Kaggle inputs, with the tokenizer and weights matching the locked revisions.

## Running and recovering

1. Run with `SMOKE=True` first to exercise the stages on three held-out prompts and reduced quotas. This uses a separate output folder and is for debugging.
2. Set `SMOKE=False`, `STAGE='all'`, and leave `ONLY_CHECKPOINT` empty for the assignment grid. The runner writes each completed stage and saves each trained adapter. If you want early timing, run `STAGE='validate'`, then `STAGE='benchmark'` with `ONLY_CHECKPOINT='original'`. The full benchmark reuses those pairs.
3. Run the last cell to assemble `PA4_Task3_results.zip`. If the inline link fails, download from Kaggle's Output panel. Use Quick Save with outputs if you need to persist an interactive run.
4. To resume in another session, attach the previous Task 3 ZIP and set `PREVIOUS_ZIP`. Use the same code revision, GPU type, packages, and course inputs. Use `STAGE='all'` to resume incomplete stages or select the stage you want. Training resumes from completed adapters. An interrupted adapter training run is restarted at that seed. Completed teacher rollouts, bank/answer prompts, alignment groups, and latency pairs are reused.

The ZIP contains report CSVs, five figures, raw metric logs, data/prompt IDs, source revision locks, and LoRA parameters. Each exact merged checkpoint stores just the changed FP16 projections and refers to the shared locked draft base. If download size matters, set `INCLUDE_MERGED_CHECKPOINTS=False` to omit merged tensors from the ZIP and recreate them from the saved adapters and base when needed. No frozen backbone is copied into the archive.

Key outputs include `report/markov_test.csv`, `training_curve.csv`, `training_costs.csv`, `prefix_alignment_summary.csv`, `prefix_distribution_consistency.csv`, `speculative_summary.csv`, `paired_bootstrap_intervals.csv`, and `standalone_summary.csv`. The per-round table contains the timed components and the aligned continuation table contains fixed representative cases.

## One T4 planning estimate

| Stage | Estimate |
|---|---:|
| First setup, GSM8K, checkpoint downloads | 5–20 min or longer on a slow network |
| Sampler validation | 1–3 min |
| Teacher pool and four distillation runs | 35–100 min |
| Shared/own prefix banks, standalone answers, and scoring | 15–45 min |
| Paired speculative timing grid and unmerged control | 1.5–4 hr |
| Full run after setup | About 2.5–6.5 hr |

These are planning estimates. Benchmarking dominates because the manual requires adjacent target-only sampling for every comparison. The full grid has 2,400 EOS-aware pairs across five drafts, plus 480 fixed-length diagnostic pairs and a small unmerged control. Actual EOS lengths and serial decode speed drive wall time. The training stage prints a remaining-time estimate after each 20 optimizer updates.

## Method and interpretation

- All sampling uses temperature 1, top-p 1, no top-k filter and no repetition penalty. The same unmodified Qwen chat template and EOS IDs are used in both models. The exact sampler verifies a proposal block once, uses the positive residual on rejection, and emits a target bonus on full acceptance if space remains. Cache updates for the new target token are deferred to the next round. Both the logical proposal count and the actual verification width are logged.
- Distillation uses full-vocabulary forward KL and an adapter-only optimizer with FP32 weights, FP16 autocast and dynamic loss scaling. The frozen teacher's response pool is shared across the two off-policy seeds; each on-policy rollout comes from the current student. A response can straddle the 256-token update boundary. The source policy is the one at the start of the rollout. Training logs report overflow-skipped updates and each workload's scored-token total.
- The staff checkout has the prefix generation recipe and no pregenerated banks. The notebook builds teacher and original-draft banks with its per-prompt seed/position recipe and explicit unfiltered sampling, then freezes them. If an official, compatible materialized bank already exists in the checkout, the runner validates and uses it. The original-draft speculative bank uses the submitted exact sampler. The own-policy banks reuse standalone rollouts up to the first 192 tokens. Standalone short-form accuracy always scores only the first 32 tokens.
- Timed runs use adjacent target-only measurement, counterbalanced order, warmed paths, and CUDA events for the four speculative stages. Host overhead is estimated from decode wall time less the event intervals. Both models stay resident during paired timing. The CSV reports total allocated peak and the target-only allocation increase above its idle baseline. The projected speedup uses isolated forward measurements; the observed verification width/timing and end-to-end speedup are reported separately.
- Bootstrap intervals resample prompts after averaging repetitions. Deployment amortization reports paired measured time savings, with and without accounting for the teacher pool shared across the off-policy seeds.
