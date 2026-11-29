
"""MQAR training, controls, and final evaluation."""
import importlib.util
import math
import sys
import time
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


def reference_generate(rng, n, k, regime):
    """Optional protocol implementation for smoke runs or explicitly labeled fallback runs."""
    tokens = rng.integers(2, 64, (n, 256))
    keys = rng.random((n, 64)).argsort(axis=1)[:, :k] + 64
    values = rng.random((n, 64)).argsort(axis=1)[:, :k] + 128
    tokens[:, :2*k:2], tokens[:, 1:2*k:2] = keys, values
    order = rng.random((n, k)).argsort(axis=1)
    source = 2 * order + 1
    lo = np.maximum(2*k, source + (128 if regime == "far" else 1))
    hi = np.minimum(255, source + (62 if regime == "near" else 250 if regime == "far" else 254))
    query = np.empty((n, k), dtype=np.int64)
    for i in range(k):
        pos = rng.integers(lo[:, i], hi[:, i] + 1)
        collision = (query[:, :i] == pos[:, None]).any(axis=1)
        while collision.any():
            pos[collision] = rng.integers(lo[collision, i], hi[collision, i] + 1)
            collision = (query[:, :i] == pos[:, None]).any(axis=1)
        query[:, i] = pos
    ix = np.arange(n)[:, None]
    tokens[ix, query] = keys[ix, order]
    return tokens, query, source, values[ix, order]


def generator(path, allow_reference):
    if not path:
        if not allow_reference:
            raise ValueError("Part B requires the course MQAR generator adapter. See README_Task2.md.")
        return reference_generate
    adapter = Path(path).resolve()
    sys.path.insert(0, str(adapter.parent))
    spec = importlib.util.spec_from_file_location("course_mqar_adapter", adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate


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
        "source_slots": (np.sort(source, axis=1) == np.arange(1, 2*k, 2)).all(),
        "key_value_ranges": ((keys >= 64) & (keys < 128)).all() and ((values >= 128) & (values < 192)).all(),
        "unique_pairs": (np.diff(np.sort(keys, axis=1), axis=1) != 0).all()
                        and (np.diff(np.sort(values, axis=1), axis=1) != 0).all(),
        "query_answers": (x[ix, query] == x[ix, source - 1]).all() and (x[ix, source] == y).all(),
        "filler_range": ((x[:, 2*k:][~query_mask[:, 2*k:]] >= 2) &
                         (x[:, 2*k:][~query_mask[:, 2*k:]] <= 63)).all(),
        "distance": (d > 0).all() and (regime != "near" or (d < 63).all())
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
    for a, b, target in zip(x.split(32), q.split(32), y.split(32)):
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
    gen = generator(args.mqar_adapter, args.smoke or args.allow_reference_mqar)
    if not args.smoke and args.test_seed is None:
        raise ValueError("Pass the course final-test seed with --test-seed")
    test_seed = args.test_seed if args.test_seed is not None else 9304
    if test_seed in (*SEEDS, args.dev_seed) or args.dev_seed in SEEDS:
        raise ValueError("Test seed overlaps the disjoint train/development streams")
    n = 32 if args.smoke else 1024
    def datasets(seed, count):
        rng = np.random.default_rng(seed)
        return {(k, r): tensors(validated(gen(rng, count, k, r), count, k, r)) for k in LOADS for r in REGIMES}
    for k in LOADS:
        for regime in REGIMES:
            x, query, source, y = validated(gen(np.random.default_rng(1304), 128, k, regime), 128, k, regime)
            output("mqar_invariants", {"load": k, "regime": regime, "distance_min": int((query-source).min()),
                                       "distance_max": int((query-source).max()), "valid": True})
    dev = datasets(args.dev_seed, 32 if args.smoke else 128)
    test = datasets(test_seed, n)
    for (k, regime), (_, q, s, y) in test.items():
        for i, (queries, sources, values) in enumerate(zip(q.tolist(), s.tolist(), y.tolist())):
            for query, source, value in zip(queries, sources, values):
                output("mqar_test_queries", {"load": k, "regime": regime, "sequence": i, "source": source,
                                             "query": query, "answer": value, "distance": query-source})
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
    for arch, k, train_regime in (RUNS[:1] if args.smoke else RUNS):
        for seed in (SEEDS[:1] if args.smoke else SEEDS):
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
            rng = np.random.default_rng(seed)
            model = Recall().cuda()
            meta = {"run": tag, "architecture": arch, "train_load": k, "train_regime": train_regime, "seed": seed}
            meta["trainable_parameters"] = sum(p.numel() for p in model.parameters())
            direction = None
            if arch == "curriculum":
                near, far = baseline_dev[seed]
                direction = "far" if far < near else "near"
                output("mqar_intervention", dict(meta, early_regime=direction, baseline_near=near, baseline_far=far,
                       prediction=f"Improve {direction} recall relative to dense mixed; no parameter or state increase"))
            if not ckpt.exists():
                opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=.01, fused=True)
                scaler = torch.amp.GradScaler("cuda", init_scale=512)
                start = time.perf_counter()
                loss_acc = torch.zeros((), device="cuda")
                count = 0
                overflow_retries = 0
                chunk = None
                for step in range(1, steps + 1):
                    regime = direction if direction and step <= 1500 else train_regime
                    if chunk is None or offset == len(chunk[0]) or regime != current:
                        chunk = tensors(gen(rng, 32 * 16, k, regime))
                        offset, current = 0, regime
                    x, q, _, y = (item[offset:offset+32] for item in chunk)
                    offset += 32
                    scale = step / 200 if step <= 200 else 1 - .85 * (step - 200) / 4300
                    opt.param_groups[0]["lr"] = 8e-4 * scale
                    for attempt in range(8):
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.float16):
                            loss = F.cross_entropy(model(x, q, kind).flatten(0, 1), y.flatten())
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        previous_scale = scaler.get_scale()
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() >= previous_scale:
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
                            output("mqar_learning", dict(meta, update=step, regime=r, **assess(model, dev[k, r], kind)[0]))
                        print(tag, step, f"{time.perf_counter()-start:.0f}s", flush=True)
                temp = ckpt.with_suffix(".tmp")
                torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp)
                temp.replace(ckpt)
            else:
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            if is_intervention_baseline:
                a, b = (assess(model, dev[k, r], kind)[0] for r in ("near", "far"))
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
