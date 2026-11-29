"""Paired perplexity/HellaSwag evaluation and explicit runtime measurements."""
from __future__ import annotations

import math
import time
from typing import Any

import torch

from .data import token_sequences


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def perplexity(model, tokenizer, rows, device, scored_limit=50_000, window=512):
    total_nll = 0.0
    total_tokens = 0
    used_sequences = []
    for doc_id, doc_ids in token_sequences(rows, tokenizer):
        for start in range(0, len(doc_ids), window):
            chunk = doc_ids[start:start + window]
            remaining = scored_limit - total_tokens
            if remaining <= 0:
                break
            # The first token of every independent, non-overlapping window is context only.
            chunk = chunk[: min(window, remaining + 1)]
            if len(chunk) < 2:
                continue
            x = torch.tensor(chunk, dtype=torch.long, device=device)[None, :]
            logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
            labels = x[:, 1:]
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"
            )
            n = labels.numel()
            total_nll += float(nll.item())
            total_tokens += n
            used_sequences.append({"id": doc_id, "start": start, "tokens": n})
        if total_tokens >= scored_limit:
            break
    if total_tokens == 0:
        raise ValueError("No target tokens were scored; inspect manifest rows and tokenizer inputs")
    mean_nll = total_nll / total_tokens
    return {"n": total_tokens, "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
            "windows": used_sequences}


def _hellaswag_fields(row):
    context = row.get("ctx", row.get("context", row.get("prompt")))
    endings = row.get("endings", row.get("choices"))
    label = row.get("label", row.get("answer", row.get("gold")))
    if isinstance(endings, dict):
        endings = endings.get("text", endings.get("choices"))
    if context is None or not isinstance(endings, (list, tuple)) or len(endings) != 4 or label is None:
        raise ValueError(f"HellaSwag row requires ctx/context, 4 endings, and label; got {list(row)}")
    return str(context), [str(x) for x in endings], int(label), str(row.get("ind", row.get("id", "")))


@torch.inference_mode()
def hellaswag(model, tokenizer, rows, device, limit=2000):
    records = []
    correct = norm_correct = n = 0
    for i, row in enumerate(rows[:limit]):
        context, endings, label, ex_id = _hellaswag_fields(row)
        context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
        candidates, boundaries = [], []
        for ending in endings:
            combined = context + ending
            all_ids = tokenizer(combined, add_special_tokens=False)["input_ids"]
            # Boundary merges can alter one token, so use the encoded context length as the continuation boundary.
            boundary = min(len(context_ids), max(1, len(all_ids) - 1))
            if len(all_ids) <= boundary:
                raise ValueError(f"Empty HellaSwag continuation for id={ex_id}")
            candidates.append(all_ids)
            boundaries.append(boundary)
        max_len = max(map(len, candidates))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
        batch = torch.full((4, max_len), int(pad_id), dtype=torch.long, device=device)
        attention = torch.zeros_like(batch)
        for j, ids in enumerate(candidates):
            batch[j, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attention[j, :len(ids)] = 1
        logits = model(input_ids=batch, attention_mask=attention, use_cache=False).logits.float()
        scores, char_norm = [], []
        log_probs = torch.log_softmax(logits, dim=-1)
        for j, (ids, boundary, ending) in enumerate(zip(candidates, boundaries, endings)):
            end = len(ids)
            target = batch[j, boundary:end]
            pred = log_probs[j, boundary - 1:end - 1]
            lp = pred.gather(-1, target.unsqueeze(-1)).sum().item()
            scores.append(float(lp))
            char_norm.append(float(lp) / max(1, len(ending)))
        pred = max(range(4), key=scores.__getitem__)
        pred_norm = max(range(4), key=char_norm.__getitem__)
        correct += int(pred == label)
        norm_correct += int(pred_norm == label)
        n += 1
        records.append({"id": ex_id or str(i), "label": label, "scores": scores,
                        "char_normalized_scores": char_norm, "prediction": pred,
                        "prediction_char_norm": pred_norm})
    return {"n": n, "accuracy": correct / max(1, n), "accuracy_char_norm": norm_correct / max(1, n),
            "examples": records}


@torch.inference_mode()
def latency_profile(model, tokenizer, device, repetitions=5):
    # Repeatable fixed shapes. Execution is dense FP16 unless the runtime supplies a real compressed kernel.
    eos = tokenizer.eos_token_id or 0
    token = tokenizer("The", add_special_tokens=False)["input_ids"]
    token_id = token[0] if token else eos
    result: dict[str, Any] = {"repetitions": repetitions, "execution": "measured dense model execution"}
    for length in (512, 2048):
        ids = torch.full((1, length), int(token_id), dtype=torch.long, device=device)
        for _ in range(1):
            model(input_ids=ids, use_cache=False)
        _sync(device)
        times = []
        for _ in range(repetitions):
            _sync(device)
            t0 = time.perf_counter()
            model(input_ids=ids, use_cache=False)
            _sync(device)
            times.append(time.perf_counter() - t0)
        result[f"prefill_{length}_seconds_median"] = sorted(times)[len(times) // 2]
    prompt = torch.full((1, 512), int(token_id), dtype=torch.long, device=device)
    # One prefill, followed by cached one-token decode steps. Never saves generated outputs.
    def prefill():
        out = model(input_ids=prompt, use_cache=True)
        return out.past_key_values, out.logits[:, -1].argmax(dim=-1, keepdim=True)

    def decode_steps(past, nxt):
        for _ in range(64):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    past, nxt = prefill()
    decode_steps(past, nxt)
    _sync(device)
    prefill_times, decode_times = [], []
    for _ in range(repetitions):
        _sync(device)
        t0 = time.perf_counter()
        past, nxt = prefill()
        _sync(device)
        prefill_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        decode_steps(past, nxt)
        _sync(device)
        decode_times.append(time.perf_counter() - t0)
    result["prefill_512_for_decode_seconds_median"] = sorted(prefill_times)[len(prefill_times) // 2]
    result["decode_64_after_512_seconds_median"] = sorted(decode_times)[len(decode_times) // 2]
    result["peak_allocated_gpu_bytes"] = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    result["peak_reserved_gpu_bytes"] = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    return result
