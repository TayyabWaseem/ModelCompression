
"""Exact reference operators and the MQAR attention alternatives."""
import math
import time
from statistics import median

import torch
from torch.nn import functional as F


def dense(q, k, v):
    length = q.size(-2)
    loc = torch.arange(length, device=q.device)
    score = (q @ k.transpose(-2, -1)).float() / math.sqrt(q.size(-1))
    return (score.masked_fill(loc[:, None] < loc, -torch.inf).softmax(-1).to(v.dtype)) @ v


def tiled(q, k, v, tile=512):
    length, dim = q.shape[-2:]
    outputs = []
    for i in range(0, length, tile):
        query = q[..., i:i + tile, :]
        positions = torch.arange(i, i + query.size(-2), device=q.device)
        shape = (*query.shape[:-1], 1)
        m = torch.full(shape, -torch.inf, device=q.device)
        z = torch.zeros_like(m)
        state = torch.zeros_like(query, dtype=torch.float32)
        for j in range(0, i + query.size(-2), tile):
            keys = k[..., j:j + tile, :]
            values = v[..., j:j + tile, :]
            score = (query @ keys.transpose(-2, -1)).float() / math.sqrt(dim)
            key_pos = torch.arange(j, j + keys.size(-2), device=q.device)
            score = score.masked_fill(positions[:, None] < key_pos, -torch.inf)
            new_m = torch.maximum(m, score.amax(-1, keepdim=True))
            old = (m - new_m).exp()
            prob = (score - new_m).exp()
            state = state * old + prob @ values.float()
            z = z * old + prob.sum(-1, keepdim=True)
            m = new_m
        outputs.append((state / z).to(v.dtype))
    return torch.cat(outputs, dim=-2)


def linear(q, k, v, block=32):
    """Exact ELU+1 kernel using block totals and causal within-block scores."""
    # Casting the inputs alone does not help inside an autocast region: matmul
    # would cast them back down, and the unnormalized numerator can overflow.
    with torch.autocast(device_type=q.device.type, enabled=False):
        length = q.shape[-2]
        padding = (-length) % block
        q, k = [F.elu(x.float()) + 1 for x in (q, k)]
        q, k, v = [F.pad(x, (0, 0, 0, padding)).unflatten(-2, (-1, block))
                   for x in (q, k, v.float())]
        totals = k.transpose(-2, -1) @ v
        prior = F.pad(totals.cumsum(-3)[..., :-1, :, :], (0, 0, 0, 0, 1, 0))
        sums = k.sum(-2)
        prior_z = F.pad(sums.cumsum(-2)[..., :-1, :], (0, 0, 1, 0))
        score = (q @ k.transpose(-2, -1)).tril()
        numerator = q @ prior + score @ v
        denominator = q @ prior_z.unsqueeze(-1) + score.sum(-1, keepdim=True)
        return (numerator / (denominator + 1e-6)).flatten(-3, -2)[..., :length, :]


def operator(q, k, v, kind, mask=None):
    if kind == "linear":
        return linear(q, k, v).to(v.dtype)
    if kind == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if kind == "topk":
        length = q.size(-2)
        loc = torch.arange(length, device=q.device)
        score = (q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))).masked_fill(loc[:, None] < loc, -torch.inf)
        best, idx = score.topk(min(64, length), dim=-1)
        sparse_scores = torch.full_like(score, -torch.inf).scatter_(-1, idx, best)
        return sparse_scores.softmax(-1) @ v
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def attention_mask(kind, length, device):
    pos = torch.arange(length, device=device)
    delta = pos[:, None] - pos
    local = (delta >= 0) & (delta < 64)
    if kind == "local":
        return local
    dilated = (delta >= 0) & (delta < 256) & (delta % 4 == 0)
    return torch.stack((local, local, dilated, dilated))


def benchmark(fn, repeats=10, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return {"seconds": median(times), "repeats": repeats, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def backend(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
        torch.cuda.synchronize()
    return ",".join(sorted({e.key for e in prof.key_averages() if "_scaled_dot_product" in e.key}))


def parts_a_sweep(output, smoke=False):
    sizes = (256,) if smoke else (256, 512, 1024, 2048, 4096, 8192)
    torch.manual_seed(6304)
    for length in sizes:
        base = tuple(torch.randn(2, 4, length, 64, device="cuda") for _ in range(3))
        upstream = torch.randn_like(base[0])
        reference, gradients = None, None
        if length <= 2048:
            source = tuple(x.detach().requires_grad_() for x in base)
            expected = dense(*source)
            gradients = torch.autograd.grad(expected, source, upstream)
            reference = expected.detach()
            del source, expected
        for dtype in (torch.float16, torch.float32):
            for name, fn in (("dense", dense), ("tiled", tiled), ("sdpa", torch.nn.functional.scaled_dot_product_attention)):
                if name == "sdpa":
                    fn = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)
                sample = tuple(x.to(dtype).detach().requires_grad_() for x in base)
                incoming = upstream.to(dtype)
                row = {"operator": name, "length": length, "dtype": str(dtype)}
                for phase in ("forward", "forward_backward"):
                    entry = dict(row, phase=phase)
                    if length >= 8192 and name == "dense":
                        output(dict(entry, status="skipped_large_dense"))
                        continue
                    def operation():
                        if phase == "forward":
                            with torch.no_grad():
                                return fn(*sample)
                        result = fn(*sample)
                        return torch.autograd.grad(result, sample, incoming)
                    try:
                        if name == "sdpa":
                            entry["backend"] = backend(operation)
                        entry.update(benchmark(operation, 2 if smoke else 10))
                        if reference is not None:
                            if phase == "forward":
                                entry["output_max_abs"] = (operation().float() - reference).abs().max().item()
                            else:
                                entry["gradient_max_abs"] = max((a.float() - b).abs().max().item()
                                                                for a, b in zip(operation(), gradients))
                        output(dict(entry, status="ok"))
                    except (RuntimeError, NotImplementedError) as exc:
                        output(dict(entry, status="unsupported_or_oom", error=str(exc)))
                del sample, incoming
                torch.cuda.empty_cache()


def edge_checks(output):
    torch.manual_seed(6304)
    sample = tuple(torch.randn(1, 2, 129, 64, device="cuda") for _ in range(3))
    expected = dense(*sample)
    extreme = (sample[0] * 30, sample[1] * 30, sample[2])
    for name, fn in (("dense", dense), ("sdpa", lambda q, k, v: F.scaled_dot_product_attention(q,k,v,is_causal=True))):
        q, k, v = sample
        future_k, future_v = k.clone(), v.clone()
        future_k[..., 64:, :] += 10
        future_v[..., 64:, :] += 10
        y = fn(q, k, v)
        error = (fn(q, future_k, future_v)[..., :64, :] - y[..., :64, :]).abs().max().item()
        if error > 1e-5 or not bool(fn(*extreme).isfinite().all()):
            raise RuntimeError(f"{name} failed causality or extreme-score checks")
        output({"operator": name, "dtype": "torch.float32", "future_max_abs": error,
                "output_max_abs": (y-expected).abs().max().item(), "extreme_finite": True})
    for width in (32, 64, 128):
        for dtype in (torch.float16, torch.float32):
            q, k, v = [x.to(dtype) for x in sample]
            y = tiled(q, k, v, width)
            changed = tiled(q, torch.cat((k[..., :64, :], k[..., 64:, :] + 10), -2),
                            torch.cat((v[..., :64, :], v[..., 64:, :] + 10), -2), width)
            error = (y.float() - expected).abs().max().item()
            causal_error = (y[..., :64, :] - changed[..., :64, :]).abs().max().item()
            stress = tiled(*(x.to(dtype) for x in extreme), width)
            finite = bool(stress.isfinite().all())
            if not finite or causal_error > 1e-5 or error > (0.02 if dtype == torch.float16 else 1e-4):
                raise RuntimeError("Tiled attention failed its numerical check")
            output({"operator": "tiled", "tile": width, "dtype": str(dtype), "output_max_abs": error, "future_max_abs": causal_error,
                    "extreme_finite": finite, "all_masked": "not applicable: causal self-attention includes self"})


def inference_sweep(output, smoke=False):
    torch.manual_seed(6304)
    for length in ((256,) if smoke else (256, 1024, 4096, 8192)):
        sample = tuple(torch.randn(2, 4, length, 32, device="cuda", dtype=torch.float16) for _ in range(3))
        for kind in ("dense", "local", "dilated", "linear", "topk"):
            row = {"operator": kind, "length": length, "dtype": "float16"}
            if kind == "topk" and length == 8192:
                output(dict(row, status="skipped_large_dense_topk"))
                continue
            mask = None
            try:
                if kind in ("local", "dilated"):
                    mask = attention_mask(kind, length, "cuda")
                with torch.no_grad():
                    result = benchmark(lambda: operator(*sample, kind, mask), 2 if smoke else 10)
                output(dict(row, **result, status="ok"))
            except (RuntimeError, NotImplementedError) as exc:
                output(dict(row, status="unsupported_or_oom", error=str(exc)))
            del mask
            torch.cuda.empty_cache()
