
"""MQAR training, controls, and final evaluation."""
import importlib.util
import gzip
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .attention import attention_mask, operator

REGIMES = ("near", "far", "mixed")
LOADS = (4, 8, 16)
SEEDS = (6304, 6305, 6306)
SETTINGS = (500, 1000, 1500, 2000, 3000, 4500)
RUNS = ([("dense", k, "mixed") for k in LOADS] + [("dense", 16, "near")]
        + [("local", k, "near") for k in LOADS] + [("local", 16, "mixed")]
        + [("linear", k, "mixed") for k in LOADS]
        + [("dilated", k, "mixed") for k in (4, 16)] + [("curriculum", 16, "mixed")])


def generator(path):
    spec = importlib.util.spec_from_file_location("course_mqar_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def course_arrays(rows):
    return tuple(np.asarray([row[field] for row in rows], dtype=np.int64)
                 for field in ("tokens", "query_positions", "source_positions", "answer_ids"))


def course_split(path, split, validate, smoke=False):
    grouped = {(k, r): [] for k in LOADS for r in REGIMES}
    expected = 1024 if split == "test" else 256
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != split or row["id"] in seen:
                raise ValueError(f"Unexpected or duplicate MQAR row {row['id']}")
            seen.add(row["id"])
            validate(row)
            grouped[row["K"], row["regime"]].append(row)
    result = {}
    for (k, regime), rows in grouped.items():
        if len(rows) != expected:
            raise ValueError(f"{split} K={k} {regime}: expected {expected} rows, found {len(rows)}")
        rows = rows[:32] if smoke else rows
        result[k, regime] = ([r["id"] for r in rows], validated(course_arrays(rows), len(rows), k, regime))
    return result


def training_batches(course, seed, k, regime, direction, steps, cache):
    """Keep the official examples in compact RAM for reuse by matched runs."""
    block_steps = 32

    def build(block, current):
        key = (k, current, block)
        if key not in cache:
            start = block * block_steps
            stop = min(start + block_steps, steps)
            first = (seed - SEEDS[0]) * 1_000_000 + start * 32
            examples = [course.make_example("train", k, current, i)
                        for i in range(first, first + (stop-start)*32)]
            cache[key] = tuple(np.asarray([row[field] for row in examples], dtype=np.uint8)
                               for field in ("tokens", "query_positions", "answer_ids"))
        return cache[key]

    chunks = []
    start = 0
    while start < steps:
        early = direction and start < 1500
        block, position = divmod(start, block_steps)
        stop = min((block+1)*block_steps, 1500 if early else steps, steps)
        chunks.append((block, direction if early else regime, position*32, (position+stop-start)*32))
        start = stop

    def get(chunk):
        block, current, lo, hi = chunk
        return (values[lo:hi] for values in build(block, current))

    def prefetched():
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(get, chunks[0])
            for i in range(len(chunks)):
                batch = pending.result()
                if i + 1 < len(chunks):
                    pending = worker.submit(get, chunks[i+1])
                yield batch

    # Skip the worker entirely when every block is already in RAM.
    batches = (map(get, chunks) if all((k, current, block) in cache for block, current, _, _ in chunks)
               else prefetched())
    for batch in batches:
        x, q, y = (torch.as_tensor(values, device="cuda", dtype=torch.long) for values in batch)
        yield from zip(x.split(32), q.split(32), y.split(32))


def validated(batch, n, k, regime):
    x, query, source, y = (np.asarray(a, dtype=np.int64) for a in batch)
    ix = np.arange(n)[:, None]
    d = query - source
    query_mask = np.zeros_like(x, dtype=bool)
    query_mask[ix, query] = True
    keys, values = x[:, :2*k:2], x[:, 1:2*k:2]
    checks = {
        "shapes": x.shape == (n, 256) and query.shape == source.shape == y.shape == (n, k),
        "query_slots": ((query >= 2*k) & (query < 256)).all() and (query_mask.sum(1) == k).all(),
        "source_slots": (np.sort(source, axis=1) == np.arange(0, 2*k, 2)).all(),
        "key_value_ranges": ((keys >= 64) & (keys < 128)).all() and ((values >= 128) & (values < 192)).all(),
        "unique_pairs": (np.diff(np.sort(keys, axis=1), axis=1) != 0).all()
                        and (np.diff(np.sort(values, axis=1), axis=1) != 0).all(),
        "query_answers": (x[ix, query] == x[ix, source]).all() and (x[ix, source + 1] == y).all(),
        "filler_range": ((x[:, 2*k:][~query_mask[:, 2*k:]] >= 2) &
                         (x[:, 2*k:][~query_mask[:, 2*k:]] <= 63)).all(),
        "distance": (d > 0).all() and (regime != "near" or (d < 64).all())
                    and (regime != "far" or ((d >= 128).all() and (d <= 250).all() and (d % 4 != 0).any())),
    }
    if not all(checks.values()):
        raise ValueError(f"Invalid MQAR generator output: {checks}")
    return x, query, source, y


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(128)
        self.ln2 = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.proj = nn.Linear(128, 128)
        self.mlp = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, x, kind, mask):
        b, length, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(b, length, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind()
        x = x + self.proj(operator(q, k, v, kind, mask).transpose(1, 2).reshape(b, length, 128))
        return x + self.mlp(self.ln2(x))


class Recall(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 128)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 256)
        angles = torch.arange(256)[:, None] * torch.exp(-math.log(10000) * torch.arange(0, 128, 2) / 128)
        self.register_buffer("pos", torch.stack((angles.sin(), angles.cos()), -1).flatten(1), persistent=False)
        for kind in ("local", "dilated"):
            self.register_buffer(kind, attention_mask(kind, 256, "cpu"), persistent=False)

    def forward(self, x, query, kind):
        h = self.emb(x) + self.pos[:x.size(1)]
        mask = getattr(self, kind, None)
        for block in self.blocks:
            h = block(h, kind, mask)
        return self.head(self.norm(h.gather(1, query[..., None].expand(-1, -1, 128))))


def tensors(batch):
    return tuple(torch.as_tensor(x, device="cuda") for x in batch)


@torch.inference_mode()
def assess(model, dataset, kind):
    x, q, source, y = dataset
    predictions, losses = [], []
    for a, b, target in zip(x.split(64), q.split(64), y.split(64)):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(a, b, kind)
        predictions.append(logits.argmax(-1))
        losses.append(F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction="none")
                      .reshape_as(target))
    correct = torch.cat(predictions) == y
    loss = torch.cat(losses)
    distances = q - source
    rows = []
    for lo, hi in ((0, 256), (0, 32), (32, 64), (64, 128), (128, 256)):
        mask = (distances >= lo) & (distances < hi)
        rows.append({"bin_start": lo, "bin_end": hi, "queries": int(mask.sum()), "correct": int((correct & mask).sum()),
                     "loss_sum": float(loss[mask].sum())})
    return rows


def run(output, root, args, finished=()):
    course = generator(args.course_generator)
    dev_rows = course_split(args.course_dev, "development", course.validate, args.smoke)
    test_rows = course_split(args.course_test, "test", course.validate, args.smoke)
    dev = {key: tensors(batch) for key, (_, batch) in dev_rows.items()}
    test = {key: tensors(batch) for key, (_, batch) in test_rows.items()}
    for k in LOADS:
        for regime in REGIMES:
            x, query, source, y = validated(course_arrays([course.make_example("train", k, regime, i)
                                        for i in range(128)]), 128, k, regime)
            output("mqar_invariants", {"load": k, "regime": regime, "distance_min": int((query-source).min()),
                                       "distance_max": int((query-source).max()), "valid": True})
    for (k, regime), (ids, (_, q, s, y)) in test_rows.items():
        for case_id, queries, sources, values in zip(ids, q, s, y):
            for query, source, value in zip(queries, sources, values):
                output("mqar_test_queries", {"load": k, "regime": regime, "sequence": case_id,
                                             "source": int(source), "query": int(query), "answer": int(value),
                                             "distance": int(query-source)})
    root = Path(root)
    weights = root / "checkpoints"
    weights.mkdir(exist_ok=True)
    counts = {kind: sum(min(i+1, 64) for i in range(256)) * 4 for kind in ("local", "topk")}
    counts["dense"] = 4 * 256 * 257 // 2
    counts["dilated"] = counts["local"] // 2 + 2 * sum(i//4+1 for i in range(256))
    for kind in ("dense", "local", "linear", "dilated", "topk", "curriculum"):
        output("mqar_resources", {"operator": kind, "pairs_per_layer_at_256": counts.get(kind, counts["dense"] if kind == "curriculum" else None),
                                 "persistent_state_fp32_bytes_per_layer": 4*(32*32+32)*4 if kind == "linear" else None,
                                 "kv_history_fp16_bytes_per_layer": None if kind == "linear" else
                                 2*4*32*(64 if kind == "local" else 256)*2,
                                 "implementation": {"local":"dense boolean mask", "dilated":"dense boolean mask",
                                                    "linear":"block prefix states and causal intra-block scores",
                                                    "topk":"dense scores then content selection", "curriculum":"dense SDPA"}.get(kind, "causal SDPA")})
    steps = 2 if args.smoke else 4500
    baseline_dev = {}
    new_runs = 0
    for seed in (SEEDS[:1] if args.smoke else SEEDS):
        cache = {}
        for arch, k, train_regime in (RUNS[:1] if args.smoke else RUNS):
            tag = f"{arch}_k{k}_{train_regime}_{seed}"
            kind = "dense" if arch == "curriculum" else arch
            ckpt = weights / f"{tag}.pt"
            already_finished = tag in finished and ckpt.exists()
            is_intervention_baseline = arch == "dense" and k == 16 and train_regime == "mixed"
            if already_finished and not is_intervention_baseline:
                continue
            if not already_finished and args.max_new_runs and new_runs >= args.max_new_runs:
                return False
            torch.manual_seed(seed)
            model = Recall().cuda()
            meta = {"run": tag, "architecture": arch, "train_load": k, "train_regime": train_regime, "seed": seed}
            meta["trainable_parameters"] = sum(p.numel() for p in model.parameters())
            meta["linear_accumulation"] = "fp32" if kind == "linear" else None
            direction = None
            if arch == "curriculum":
                near, far = baseline_dev[seed]
                direction = "far" if far < near else "near"
                output("mqar_intervention", dict(meta, early_regime=direction, baseline_near=near, baseline_far=far,
                       prediction=f"Improve {direction} recall relative to dense mixed; no parameter or state increase"))
            final_dev = {}
            if not ckpt.exists():
                opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=.01, fused=True)
                scaler = torch.amp.GradScaler("cuda", init_scale=512)
                start = time.perf_counter()
                loss_acc = torch.zeros((), device="cuda")
                count = 0
                overflow_retries = 0
                previous_scale = scaler.get_scale()
                batches = training_batches(course, seed, k, train_regime, direction, steps, cache)
                for step, (x, q, y) in enumerate(batches, 1):
                    scale = step / 200 if step <= 200 else 1 - .85 * (step - 200) / 4300
                    opt.param_groups[0]["lr"] = 8e-4 * scale
                    for attempt in range(8):
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.float16):
                            loss = F.cross_entropy(model(x, q, kind).flatten(0, 1), y.flatten())
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                        current_scale = scaler.get_scale()
                        valid_update = current_scale >= previous_scale
                        previous_scale = current_scale
                        if valid_update:
                            break
                        overflow_retries += 1
                    else:
                        raise RuntimeError(f"Repeated loss-scale overflow in {tag} at update {step}")
                    loss_acc += loss.detach()
                    count += 1
                    if step % 100 == 0 or step == steps:
                        train_loss = float(loss_acc / count)
                        seconds = time.perf_counter() - start
                        output("mqar_training", dict(meta, update=step, train_loss=train_loss,
                                                     lr=opt.param_groups[0]["lr"], wall_seconds=seconds,
                                                     overflow_retries=overflow_retries,
                                                     seconds_per_update=seconds/step,
                                                     estimated_run_minutes=seconds/step*steps/60))
                        if step == 100:
                            print(f"{tag}: estimated {seconds/step*steps/60:.1f} min for this run", flush=True)
                        loss_acc.zero_()
                        count = 0
                    if step in SETTINGS or step == steps:
                        for r in REGIMES:
                            metrics = assess(model, dev[k, r], kind)[0]
                            output("mqar_learning", dict(meta, update=step, regime=r, **metrics))
                            if step == steps:
                                final_dev[r] = metrics
                        print(tag, step, f"{time.perf_counter()-start:.0f}s", flush=True)
                temp = ckpt.with_suffix(".tmp")
                torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp)
                temp.replace(ckpt)
            else:
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            if is_intervention_baseline:
                a, b = (final_dev[r] if r in final_dev else assess(model, dev[k, r], kind)[0]
                        for r in ("near", "far"))
                baseline_dev[seed] = (a["correct"]/a["queries"], b["correct"]/b["queries"])
            if already_finished:
                continue
            for (eval_k, regime), data in test.items():
                for mask in ((kind, "local") if arch == "dense" else (kind,)):
                    for row in assess(model, data, mask):
                        output("mqar_final", dict(meta, eval_load=eval_k, regime=regime, test_mask=mask,
                                                  chance_label=1/64, chance_present=1/eval_k, **row))
            output("mqar_runs_completed", meta)
            new_runs += 1
    return True
