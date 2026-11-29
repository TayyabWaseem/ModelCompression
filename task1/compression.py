"""Pruning, AWQ-style groupwise PTQ, and calibration-only allocation helpers."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from .data import tokens_for_row

ELIGIBLE = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
GROUP = 128
SPARSITY_GRID = [round(x, 2) for x in torch.arange(0.10, 0.851, 0.05).tolist()]
AWQ_ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
BITS = (2, 3, 4, 8)


@dataclass
class Unit:
    name: str
    module: torch.nn.Linear
    block: int
    x_sample: torch.Tensor
    input_rms: torch.Tensor

    @property
    def weight(self):
        return self.module.weight


def eligible_modules(model) -> list[tuple[str, torch.nn.Linear, int]]:
    found = []
    seen = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name.rsplit(".", 1)[-1] not in ELIGIBLE:
            continue
        if id(module) in seen:
            continue
        seen.add(id(module))
        match = re.search(r"(?:layers|h|blocks)\.(\d+)\.", name)
        block = int(match.group(1)) if match else -1
        found.append((name, module, block))
    if not found:
        raise RuntimeError("No eligible Qwen projection layers found. Check model architecture and Transformers version.")
    return found


def collect_calibration(model, tokenizer, rows, device, max_sequences=128, sample_per_unit=64, seed=6304):
    """Collect per-channel RMS and a small seeded activation reservoir per projection."""
    torch.manual_seed(seed)
    modules = eligible_modules(model)
    accum: dict[str, dict[str, Any]] = {}
    handles = []
    for name, module, block in modules:
        accum[name] = {"sum_sq": torch.zeros(module.in_features, dtype=torch.float64), "n": 0,
                       "calls": 0, "samples": []}

        def hook(_module, args, _name=name):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            a = accum[_name]
            a["sum_sq"] += x.square().sum(dim=0).cpu().double()
            a["n"] += x.shape[0]
            if len(a["samples"]) < sample_per_unit:
                # Keep one deterministic token vector from each calibration sequence.
                idx = (a["calls"] * 31 + x.shape[0] // 2) % x.shape[0]
                a["samples"].append(x[idx:idx + 1].cpu().half())
            a["calls"] += 1

        handles.append(module.register_forward_pre_hook(hook))
    model.eval()
    try:
        for i, row in enumerate(rows[:max_sequences]):
            ids = tokens_for_row(row, tokenizer)
            ids = list(map(int, ids))[:512]
            if len(ids) < 2:
                continue
            with torch.inference_mode():
                model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    units = []
    for name, module, block in modules:
        a = accum[name]
        if not a["n"]:
            raise RuntimeError(f"No calibration activations observed for {name}")
        sample = torch.cat(a["samples"], dim=0)[:sample_per_unit]
        rms = (a["sum_sq"] / a["n"]).clamp_min(1e-12).sqrt().float()
        units.append(Unit(name, module, block, sample, rms))
    return units


def wanda_scores(unit: Unit) -> torch.Tensor:
    return unit.weight.detach().float().abs() * unit.input_rms.to(unit.weight.device)[None, :]


def _row_mask(scores: torch.Tensor, sparsity: float, exact=False) -> torch.Tensor:
    rows, cols = scores.shape
    if exact:
        k, extra = divmod(round(sparsity * rows * cols), rows)
    else:
        k, extra = min(cols, max(0, round(sparsity * cols))), 0
    mask = torch.ones_like(scores, dtype=torch.bool)
    if extra:
        lowest = scores.topk(k + 1, dim=1, largest=False)
        mask.scatter_(1, lowest.indices[:, :k], False)
        extra_rows = lowest.values[:, k].topk(extra, largest=False).indices
        mask[extra_rows, lowest.indices[extra_rows, k]] = False
    elif k:
        mask.scatter_(1, scores.topk(k, dim=1, largest=False).indices, False)
    return mask


def _output_mse(unit: Unit, mask: torch.Tensor) -> float:
    x = unit.x_sample.to(device=unit.weight.device, dtype=torch.float32)
    w = unit.weight.detach().float()
    with torch.no_grad():
        ref = F.linear(x, w)
        pred = F.linear(x, w * mask.to(w.dtype))
        return float((pred - ref).square().mean().item())


def pruning_curves(units: list[Unit]) -> dict[str, list[float]]:
    curves = {}
    for unit in units:
        score = wanda_scores(unit)
        width = score.shape[1]
        counts = [round(s * width) for s in SPARSITY_GRID]
        order = score.argsort(dim=1, stable=True)[:, :max(counts)].contiguous()
        w = unit.weight.detach().float()
        x = unit.x_sample.to(device=w.device, dtype=w.dtype)
        reference = F.linear(x, w)
        errors = []
        for count in counts:
            masked = w.scatter(1, order[:, :count], 0)
            errors.append((F.linear(x, masked) - reference).square().mean())
        curves[unit.name] = torch.stack(errors).tolist()
    return curves


def wanda_score_histograms(units: list[Unit], bins=64):
    """Compact score-distribution record (log10 histogram plus key quantiles) per projection."""
    result = {}
    for unit in units:
        values = wanda_scores(unit).reshape(-1).clamp_min(1e-30)
        logs = values.log10()
        low, high = float(logs.min().item()), float(logs.max().item())
        if high <= low:
            counts = [int(values.numel())] + [0] * (bins - 1)
        else:
            counts = torch.histc(logs, bins=bins, min=low, max=high).to(torch.int64).cpu().tolist()
        stride = math.ceil(values.numel() / 65536)
        qs = torch.quantile(values[::stride], torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0], device=values.device))
        result[unit.name] = {"log10_min": low, "log10_max": high, "log10_histogram_counts": counts,
                             "quantile_sample_stride": stride,
                             "score_quantiles_0_10_25_50_75_90_99_100": qs.cpu().tolist()}
        del values, logs
    return result


def allocate_sparsity(units: list[Unit], curves: dict[str, list[float]], target: float) -> dict[str, float]:
    """Greedy projection-level allocation by least calibration error per additional zero."""
    counts = {u.name: u.weight.numel() for u in units}
    def zero_count(unit, rate):
        if rate == 0.10:
            return math.ceil(rate * counts[unit.name])
        if rate == 0.85:
            return math.floor(rate * counts[unit.name])
        return round(rate * counts[unit.name])
    rates = {u.name: zero_count(u, 0.10) / counts[u.name] for u in units}
    target_zeros = int(round(target * sum(counts.values())))
    current = sum(zero_count(u, rates[u.name]) for u in units)
    while current < target_zeros:
        candidates = []
        for u in units:
            r = rates[u.name]
            if r >= 0.85 - 1e-8:
                continue
            i = min(range(len(SPARSITY_GRID)), key=lambda j: abs(SPARSITY_GRID[j] - r))
            ni = min(i + 1, len(SPARSITY_GRID) - 1)
            nxt = SPARSITY_GRID[ni]
            delta = zero_count(u, nxt) - zero_count(u, r)
            if delta <= 0:
                continue
            damage = max(0.0, curves[u.name][ni] - curves[u.name][i])
            candidates.append((damage / delta, u, nxt, delta))
        if not candidates:
            break
        _, unit, nxt, delta = min(candidates, key=lambda z: z[0])
        remaining = target_zeros - current
        if delta <= remaining:
            rates[unit.name] = zero_count(unit, nxt) / counts[unit.name]
            current += delta
        else:
            rates[unit.name] = (zero_count(unit, rates[unit.name]) + remaining) / counts[unit.name]
            current = target_zeros
            break
    if current != target_zeros:
        raise ValueError("Unable to assign the requested number of zeroed weights")
    return rates


def apply_pruning(units: list[Unit], kind: str, sparsity: float | None = None,
                  rates: dict[str, float] | None = None, structured_2to4=False) -> dict[str, Any]:
    stats = {}
    with torch.no_grad():
        for unit in units:
            s = rates[unit.name] if rates is not None else float(sparsity)
            weight = unit.weight
            score = weight.detach().float().abs() if kind == "magnitude" else wanda_scores(unit)
            if structured_2to4:
                cols = weight.shape[1]
                if cols % 4:
                    raise ValueError(f"2:4 requires input dimension divisible by 4: {unit.name} has {cols}")
                grouped = score.reshape(score.shape[0], cols // 4, 4)
                keep = torch.zeros_like(grouped, dtype=torch.bool)
                keep.scatter_(2, grouped.topk(2, dim=2).indices, True)
                mask = keep.reshape_as(score)
            else:
                mask = _row_mask(score, s, exact=rates is not None)
            calibration_error = _output_mse(unit, mask)
            weight.mul_(mask.to(device=weight.device, dtype=weight.dtype))
            stats[unit.name] = {"sparsity_target": s, "zeros": int((~mask).sum()),
                                "weights": mask.numel(), "calibration_output_mse": calibration_error}
    return stats


def _quant_dequant(weight: torch.Tensor, bits: int, scale_in: torch.Tensor | None = None,
                   group_size=GROUP) -> tuple[torch.Tensor, int]:
    """Asymmetric per-output-row groups; uint8 zero point, FP16 scale, little-endian bitstream."""
    w = weight.float()
    if scale_in is not None:
        w = w * scale_in.to(w.device)[None, :]
    rows, cols = w.shape
    padded = math.ceil(cols / group_size) * group_size
    if padded != cols:
        w = F.pad(w, (0, padded - cols))
    blocks = w.reshape(rows, -1, group_size)
    qmax = (1 << bits) - 1
    lo = blocks.amin(dim=-1, keepdim=True)
    hi = blocks.amax(dim=-1, keepdim=True)
    scale = ((hi - lo) / qmax).clamp_min(2 ** -24).to(torch.float16).float()
    zero = torch.round(-lo / scale).clamp(0, qmax).to(torch.uint8).float()
    q = torch.round(blocks / scale + zero).clamp(0, qmax)
    restored = (q - zero) * scale
    restored = restored.reshape(rows, padded)[:, :cols]
    if scale_in is not None:
        # Stored weights represent W*S; inference wrapper applies S^-1 to the input.
        pass
    bytes_per_group = (group_size * bits + 7) // 8 + 2 + 1
    packed = rows * (padded // group_size) * bytes_per_group
    return restored.to(dtype=weight.dtype), packed


def _awq_scale(unit: Unit, alpha: float) -> torch.Tensor:
    activation = unit.input_rms.to(unit.weight.device).clamp_min(1e-6)
    weight_stat = unit.weight.detach().float().abs().mean(dim=0).clamp_min(1e-6)
    scale = activation.pow(alpha) / weight_stat.pow(1.0 - alpha)
    scale = scale / scale.mean().clamp_min(1e-6)
    return scale.clamp(1e-3, 1e3)


def choose_awq(unit: Unit, bits: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Small calibration-only alpha grid; minimize sampled projection output MSE."""
    original = unit.weight.detach()
    x = unit.x_sample.to(device=original.device, dtype=torch.float32)
    target = F.linear(x, original.float())
    best = None
    for alpha in AWQ_ALPHA_GRID:
        scale = _awq_scale(unit, alpha).to(dtype=original.dtype).float()
        quant, packed = _quant_dequant(original, bits, scale)
        y = F.linear(x / scale[None, :], quant.float())
        err = float((target - y).square().mean().item())
        if best is None or err < best[0]:
            best = (err, scale.detach(), quant.detach(), packed, alpha)
    assert best is not None
    return best[1], best[2], float(best[4])


def quant_error_curves(units: list[Unit]) -> dict[str, dict[str, float]]:
    curves = {}
    for unit in units:
        curves[unit.name] = {}
        x = unit.x_sample.to(unit.weight.device, dtype=torch.float32)
        reference = F.linear(x, unit.weight.detach().float())
        scales = [(alpha, _awq_scale(unit, alpha).to(dtype=unit.weight.dtype).float())
                  for alpha in AWQ_ALPHA_GRID]
        for bits in BITS:
            best_err = float("inf")
            best_alpha = AWQ_ALPHA_GRID[0]
            for alpha, scale in scales:
                q, _ = _quant_dequant(unit.weight.detach(), bits, scale)
                error = (F.linear(x / scale[None, :], q.float()) - reference).square().mean().item()
                if error < best_err:
                    best_err = error
                    best_alpha = alpha
            curves[unit.name][str(bits)] = best_err
            curves[unit.name][f"alpha_{bits}"] = best_alpha
    return curves


def allocate_bits(units: list[Unit], errors: dict[str, dict[str, float]], byte_budget: int,
                  noneligible_bytes: int) -> dict[str, int]:
    """Start at 2-bit and greedily buy the largest calibration-error reduction per actual byte."""
    assignment = {u.name: 2 for u in units}
    def packed(u, bit):
        cols = u.weight.shape[1]
        groups = math.ceil(cols / GROUP)
        return u.weight.shape[0] * groups * ((GROUP * bit + 7) // 8 + 3) + cols * 2
    used = noneligible_bytes + sum(packed(u, 2) for u in units)
    if used > byte_budget:
        raise ValueError(f"Even all-2-bit allocation exceeds budget: {used} > {byte_budget}")
    levels = (2, 3, 4, 8)
    while True:
        choices = []
        for u in units:
            b = assignment[u.name]
            if b == 8:
                continue
            nxt = levels[levels.index(b) + 1]
            extra = packed(u, nxt) - packed(u, b)
            if used + extra > byte_budget:
                continue
            gain = max(0.0, errors[u.name][str(b)] - errors[u.name][str(nxt)])
            choices.append((gain / max(1, extra), u, nxt, extra))
        if not choices:
            break
        _, u, nxt, extra = max(choices, key=lambda x: x[0])
        assignment[u.name] = nxt
        used += extra
    return assignment


def apply_awq_quant(units: list[Unit], bits_by_name: dict[str, int], alpha_by_name=None):
    """Replace weights with dequantized W*S and add a forward pre-hook applying S^-1."""
    meta = {}
    for unit in units:
        bits = bits_by_name[unit.name]
        alpha = (alpha_by_name or {}).get(unit.name)
        if alpha is None:
            scale, quant, alpha = choose_awq(unit, bits)
        else:
            scale = _awq_scale(unit, alpha).to(dtype=unit.weight.dtype).float()
            quant, _ = _quant_dequant(unit.weight.detach(), bits, scale)
        x = unit.x_sample.to(device=unit.weight.device, dtype=torch.float32)
        original = unit.weight.detach().float()
        reference = F.linear(x, original)
        full_precision_rescaled = F.linear(x / scale[None, :], original * scale[None, :])
        rescale_max_abs = float((reference - full_precision_rescaled).abs().max().item())
        quant_error = F.linear(x / scale[None, :], quant.float())
        calibration_error = float((reference - quant_error).square().mean().item())
        with torch.no_grad():
            unit.weight.copy_(quant)
        s = scale.detach().to(dtype=unit.weight.dtype)
        def prehook(_module, args, _s=s):
            return (args[0] / _s,) + tuple(args[1:])
        unit.module.register_forward_pre_hook(prehook)
        meta[unit.name] = {"bits": bits, "alpha": alpha, "group_size": GROUP,
                           "calibration_output_mse": calibration_error,
                           "full_precision_rescaling_max_abs_error": rescale_max_abs}
    return meta


def apply_uniform_quant(units: list[Unit], bits: int):
    packed = {}
    with torch.no_grad():
        for unit in units:
            x = unit.x_sample.to(device=unit.weight.device, dtype=torch.float32)
            reference = F.linear(x, unit.weight.detach().float())
            quant, nbytes = _quant_dequant(unit.weight.detach(), bits)
            error = float((F.linear(x, quant.float()) - reference).square().mean().item())
            unit.weight.copy_(quant)
            packed[unit.name] = {"packed_bytes": nbytes, "calibration_output_mse": error}
    return packed


def packed_model_bytes(model, units: list[Unit], bits_by_name: dict[str, int] | None = None,
                       sparse_zeros: dict[str, int] | None = None, awq_scales=False,
                       structured_2to4=False) -> dict[str, int]:
    eligible_ids = {id(u.weight) for u in units}
    all_params = list(model.parameters())
    unique = {}
    for p in all_params:
        unique.setdefault(p.data_ptr(), p)
    dense_bytes = sum(p.numel() * p.element_size() for p in unique.values())
    eligible_dense = sum(u.weight.numel() * u.weight.element_size() for u in units)
    rest = dense_bytes - eligible_dense
    if bits_by_name is not None:
        compressed = 0
        scales_bytes = 0
        for u in units:
            b = bits_by_name[u.name]
            cols = u.weight.shape[1]
            compressed += u.weight.shape[0] * math.ceil(cols / GROUP) * ((GROUP * b + 7) // 8 + 3)
            if awq_scales:
                scales_bytes += cols * 2
        return {"dense_fp16_bytes": dense_bytes, "eligible_dense_bytes": eligible_dense,
                "noneligible_bytes": rest, "awq_scale_bytes": scales_bytes,
                "packed_total_bytes": rest + compressed + scales_bytes,
                "eligible_packed_bytes": compressed + scales_bytes}
    if sparse_zeros is not None:
        eligible_count = sum(u.weight.numel() for u in units)
        zeros = sum(sparse_zeros[u.name] for u in units)
        nonzeros = eligible_count - zeros
        if structured_2to4:
            if eligible_count % 4:
                raise ValueError("2:4 packed estimate requires eligible weights to form complete groups of four")
            # Six possible two-of-four masks fit in 3 index bits per group.
            sparse = math.ceil((eligible_count // 4) * (3 + 2 * 16) / 8)
        else:
            mask_bytes = math.ceil(eligible_count / 8)
            sparse = mask_bytes + nonzeros * 2
        return {"dense_fp16_bytes": dense_bytes, "eligible_dense_bytes": eligible_dense,
                "noneligible_bytes": rest, "sparse_estimate_total_bytes": rest + sparse,
                "sparse_eligible_bytes": sparse, "eligible_nonzeros": nonzeros,
                "sparse_format": "2:4 packed 3-bit pattern index per group plus 16-bit nonzeros" if structured_2to4
                else "one mask bit per eligible weight plus 16-bit nonzeros"}
    return {"dense_fp16_bytes": dense_bytes, "eligible_dense_bytes": eligible_dense,
            "noneligible_bytes": rest}
