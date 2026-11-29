"""Paired perplexity/HellaSwag evaluation and explicit runtime measurements."""
from __future__ import annotations

import math
import re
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
    locked = bool(rows and "score_target_offsets" in rows[0])
    if locked:
        windows = []
        for row in rows:
            ids = row["token_ids"]
            lo, hi = row["score_target_offsets"]
            if not 1 <= lo < hi <= len(ids) <= window or hi - lo != row["scored_tokens"]:
                raise ValueError(f"Invalid locked target offsets for source row {row['source_row']}")
            windows.append((str(row["source_row"]), row["token_offset"], ids[:hi], lo))
        if sum(len(ids) - lo for _, _, ids, lo in windows) != scored_limit:
            raise ValueError("The locked windows do not provide the requested scored-token quota")
    else:
        windows = [(doc_id, start, ids[start:start + window], 1)
                   for doc_id, ids in token_sequences(rows, tokenizer)
                   for start in range(0, len(ids), window)]
    for doc_id, start, chunk, lo in windows:
        remaining = scored_limit - total_tokens
        if remaining <= 0:
            break
        chunk = chunk[:remaining + lo]
        if len(chunk) <= lo:
            continue
        x = torch.tensor(chunk, dtype=torch.long, device=device)[None, :]
        logits = model(input_ids=x, use_cache=False).logits[:, lo - 1:-1].float()
        labels = x[:, lo:]
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"
        ).item()
        n = labels.numel()
        total_nll += nll
        total_tokens += n
        used_sequences.append({"id": doc_id, "start": start, "tokens": n, "nll_sum": nll})
    if total_tokens != scored_limit:
        raise ValueError(f"Expected {scored_limit} scored tokens, found {total_tokens}; inspect the course manifest")
    mean_nll = total_nll / total_tokens
    return {"n": total_tokens, "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
            "windows": used_sequences}


def _hellaswag_fields(row):
    context = row.get("ctx", row.get("context", row.get("prompt")))
    endings = row.get("endings", row.get("choices"))
    if {"activity_label", "ctx_a", "ctx_b", "endings"} <= row.keys():
        # Prompt and WikiHow artifact normalization follow lm-evaluation-harness.
        def clean(value):
            value = value.strip().replace(" [title]", ". ")
            return re.sub(r"\[.*?\]", "", value).replace("  ", " ")
        context = clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        endings = [clean(choice) for choice in endings]
    label = row.get("label", row.get("answer", row.get("gold")))
    if isinstance(endings, dict):
        endings = endings.get("text", endings.get("choices"))
    if context is None or not isinstance(endings, (list, tuple)) or len(endings) != 4 or label is None:
        raise ValueError(f"HellaSwag row requires ctx/context, 4 endings, and label; got {list(row)}")
    return str(context), [str(x) for x in endings], int(label), str(row.get("ind", row.get("id", "")))


def prepare_hellaswag(tokenizer, rows, limit):
    examples = []
    if rows and "example" in rows[0]:
        rows = sorted(rows, key=lambda row: row["order"])
        if len({row["order"] for row in rows}) != len(rows):
            raise ValueError("Duplicate HellaSwag manifest order")
        rows = [dict(row["example"], ind=str(row["source_row_index"])) for row in rows]
    for i, row in enumerate(rows[:limit]):
        context, endings, label, ex_id = _hellaswag_fields(row)
        candidates, boundaries = [], []
        for ending in endings:
            prefix = context.rstrip()
            encoded = tokenizer(prefix + " " + ending.lstrip(), add_special_tokens=False,
                                return_offsets_mapping=True)
            all_ids = encoded["input_ids"]
            boundary = next((k for k, (_, end) in enumerate(encoded["offset_mapping"])
                             if end > len(prefix) + 1), len(all_ids))
            if not 0 < boundary < len(all_ids):
                raise ValueError(f"Empty HellaSwag continuation for id={ex_id}")
            candidates.append(all_ids)
            boundaries.append(boundary)
        examples.append((ex_id or str(i), label, candidates, boundaries, [max(1, len(e)) for e in endings]))
    return examples


@torch.inference_mode()
def hellaswag(model, tokenizer, examples, device, limit=2000):
    examples = examples[:limit]
    if len(examples) != limit:
        raise ValueError(f"HellaSwag requires {limit} examples, found {len(examples)}")
    requests = [(i, j, ids, boundary) for i, (_, _, candidates, boundaries, _) in enumerate(examples)
                for j, (ids, boundary) in enumerate(zip(candidates, boundaries))]
    requests.sort(key=lambda request: len(request[2]))
    all_scores = [[0.0] * 4 for _ in examples]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    offset = 0
    while offset < len(requests):
        longest = len(requests[min(offset + 31, len(requests) - 1)][2])
        group = requests[offset:offset + max(1, min(32, 2048 // longest))]
        offset += len(group)
        width = len(group[-1][2])
        ids_batch, attention, batch_indices, positions = [], [], [], []
        for k, (_, _, ids, boundary) in enumerate(group):
            ids_batch.append(ids + [pad] * (width - len(ids)))
            attention.append([1] * len(ids) + [0] * (width - len(ids)))
            batch_indices.extend([k] * (len(ids) - boundary))
            positions.extend(range(boundary - 1, len(ids) - 1))
        batch = torch.tensor(ids_batch, device=device)
        mask = torch.tensor(attention, device=device)
        hidden = model.model(input_ids=batch, attention_mask=mask, use_cache=False).last_hidden_state
        row_index = torch.tensor(batch_indices, device=device)
        token_index = torch.tensor(positions, device=device)
        # The language modeling head only needs to score the continuation positions.
        losses = []
        for start in range(0, len(positions), 256):
            selected = slice(start, start + 256)
            r, p = row_index[selected], token_index[selected]
            logits = model.lm_head(hidden[r, p]).float()
            losses.append(torch.nn.functional.cross_entropy(logits, batch[r, p + 1], reduction="none"))
        chunks = torch.cat(losses).split([len(ids) - boundary for _, _, ids, boundary in group])
        scores = torch.stack([-part.sum() for part in chunks]).tolist()
        for (i, j, _, _), score in zip(group, scores):
            all_scores[i][j] = score

    records = []
    correct = norm_correct = 0
    for (ex_id, label, _, _, lengths), scores in zip(examples, all_scores):
        char_norm = [score / length for score, length in zip(scores, lengths)]
        pred = max(range(4), key=scores.__getitem__)
        pred_norm = max(range(4), key=char_norm.__getitem__)
        correct += int(pred == label)
        norm_correct += int(pred_norm == label)
        records.append({"id": ex_id, "label": label, "scores": scores,
                        "char_normalized_scores": char_norm, "prediction": pred,
                        "prediction_char_norm": pred_norm})
    n = len(records)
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
            model(input_ids=ids, use_cache=True, logits_to_keep=1)
        _sync(device)
        times = []
        for _ in range(repetitions):
            _sync(device)
            t0 = time.perf_counter()
            model(input_ids=ids, use_cache=True, logits_to_keep=1)
            _sync(device)
            times.append(time.perf_counter() - t0)
        result[f"prefill_{length}_seconds_median"] = sorted(times)[len(times) // 2]
    prompt = torch.full((1, 512), int(token_id), dtype=torch.long, device=device)
    # One prefill, followed by cached one-token decode steps. Never saves generated outputs.
    def prefill():
        out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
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
