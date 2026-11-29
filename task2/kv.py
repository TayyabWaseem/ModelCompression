
"""Packed KV representations and Qwen retrieval experiments."""
import math
import gzip
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .attention import benchmark

METHODS = ("fp16", "recent", "question", "token_int4", "channel_int4", "hybrid")


def storage(tensor):
    return tensor.numel() * tensor.element_size()


@dataclass
class Packed:
    payload: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    bits: int
    channel: bool
    shape: tuple

    def decode(self):
        slots = torch.arange(0, 8, self.bits, device=self.payload.device)
        integers = ((self.payload[..., None].int() >> slots) & ((1 << self.bits)-1)).flatten(-2)
        x = (integers.float() * self.scale.float() + self.offset.float()).half().reshape(self.shape)
        return x.transpose(-1, -2).contiguous() if self.channel else x

    @property
    def nbytes(self):
        return sum(storage(x) for x in (self.payload, self.scale, self.offset))


def pack(tensor, bits, channel):
    x = tensor.transpose(-1, -2).contiguous() if channel else tensor
    group = x.unflatten(-1, (-1, 64)).float()
    minimum = group.amin(-1, keepdim=True).half()
    maximum = group.amax(-1, keepdim=True)
    levels = (1 << bits) - 1
    scale = ((maximum - minimum.float()) / levels).clamp_min(2**-24).half()
    values = ((group - minimum.float()) / scale.float()).round().clamp(0, levels).to(torch.uint8)
    shifts = torch.arange(0, 8, bits, device=x.device, dtype=torch.uint8)
    payload = (values.unflatten(-1, (-1, len(shifts))) << shifts).sum(-1, dtype=torch.int32).to(torch.uint8)
    return Packed(payload, scale, minimum, bits, channel, x.shape)


def cache_bytes(layers):
    return sum(storage(x) for layer in layers for x in layer)


def reference_budget(layers, length, bits=4):
    channels = sum(k.size(0) * k.size(1) * k.size(-1) * 2 for k, _ in layers)
    groups, tail = divmod(length, 64)
    return channels * (groups*(64*bits//8+4) + 2*tail)


def gather(x, idx):
    return x.index_select(-2, idx)


class Representation:
    def __init__(self, layers, method, importance=None):
        self.method = method
        self.length = layers[0][0].size(-2)
        self.blocks = []
        self.indices = None
        self.low = None
        self.live_tail = None
        self.high_ids = None
        self.budget = reference_budget(layers, self.length)
        length = self.length
        device = layers[0][0].device
        positions = torch.arange(length, device=device)
        fp16_per_token = cache_bytes(layers) // length
        if method in ("recent", "question", "hybrid"):
            safeguards = min(8, length) + min(64, max(0, length-8))
            fixed = torch.cat((positions[:min(8, length)], positions[length-(safeguards-min(8, length)):]))
            if method == "recent":
                order = torch.cat((fixed, positions[8:length-64].flip(0)))
            else:
                other = positions[8:length-64]
                order = torch.cat((fixed, other[importance[other].argsort(descending=True, stable=True)]))
            if method == "hybrid":
                channels = fp16_per_token // 2
                legal = [h for h in range(safeguards, length+1)
                         if h * fp16_per_token + channels * ((length-h)//64*20 + 2*((length-h)%64))
                         + 2*length <= self.budget]
                if not legal:
                    raise ValueError("INT4 budget cannot hold hybrid safeguards")
                count = max(legal)
            else:
                count = self.budget // (fp16_per_token + 2)
                if count < safeguards:
                    raise ValueError("INT4 budget cannot hold the mandated FP16 safeguards")
            high = order[:count].sort().values
            self.indices = high.to(torch.int16)
            self.high_ids = self.indices
            self.fp = [(gather(k, high), gather(v, high)) for k, v in layers]
            if method != "hybrid":
                return
            mask = torch.ones(length, device=device, dtype=torch.bool)
            mask[high] = False
            low = positions[mask]
            self.low = low.to(torch.int16)
            grouped = [(gather(k, low), gather(v, low)) for k, v in layers]
        elif method == "fp16":
            self.fp = layers
            return
        else:
            self.fp = None
            grouped = layers
        self.bits = 2 if method == "hybrid" else 4
        self.channel = method != "token_int4"
        self.blocks = [[] for _ in layers]
        self._add_groups(grouped)

    def _add_groups(self, pairs):
        n = pairs[0][0].size(-2) // 64 * 64
        if n:
            for blocks, (k, v) in zip(self.blocks, pairs):
                blocks.append((pack(k[..., :n, :], self.bits, self.channel), pack(v[..., :n, :], self.bits, False)))
        self.live_tail = [(k[..., n:, :].clone(), v[..., n:, :].clone()) for k, v in pairs]

    def body(self):
        if not self.blocks:
            return self.fp
        results = []
        positions = torch.cat((self.indices, self.low)).argsort().long() if self.method == "hybrid" else None
        for i, (blocks, tail) in enumerate(zip(self.blocks, self.live_tail)):
            pair = [torch.cat([block[j].decode() for block in blocks] + [tail[j]], dim=-2) for j in range(2)]
            if self.method == "hybrid":
                pair = [torch.cat((self.fp[i][j], pair[j]), dim=-2) for j in range(2)]
                pair = [torch.cat((gather(x[..., :self.length, :], positions), x[..., self.length:, :]), dim=-2)
                        for x in pair]
            results.append(tuple(pair))
        return results

    def append_quantized(self, new):
        merged = [(torch.cat((a, c), -2), torch.cat((b, d), -2))
                  for (a, b), (c, d) in zip(self.live_tail, new)]
        self._add_groups(merged)

    @property
    def nbytes(self):
        fp = cache_bytes(self.fp) if self.fp is not None else 0
        idx = sum(storage(x) for x in (self.indices, self.low) if x is not None)
        quant = sum(k.nbytes + v.nbytes for layer in self.blocks for k, v in layer)
        return fp + idx + quant + (cache_bytes(self.live_tail) if self.live_tail is not None else 0)


def layers_from(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def dynamic(layers):
    cache = DynamicCache()
    for i, (k, v) in enumerate(layers):
        cache.update(k, v, i)
    return cache


def forward(model, ids, absolute, past=None, all_logits=False):
    physical = 0 if past is None else past.get_seq_length()
    return model(input_ids=ids, past_key_values=past, use_cache=True,
                 position_ids=torch.arange(absolute, absolute+ids.size(-1), device=ids.device)[None, :],
                 cache_position=torch.arange(physical, physical+ids.size(-1), device=ids.device),
                 logits_to_keep=0 if all_logits else 1)


def start_clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def elapsed(start):
    torch.cuda.synchronize()
    return time.perf_counter() - start


def rank_question(model, context, question, length):
    query_vectors = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        def hook(_module, _args, result, i=i):
            query_vectors[i] = result
        hooks.append(layer.self_attn.q_proj.register_forward_hook(hook))
    try:
        suffix = forward(model, question, length, dynamic(context))
    finally:
        for handle in hooks:
            handle.remove()
    combined = layers_from(suffix.past_key_values)
    scores = torch.zeros(length, device=question.device)
    qpos = torch.arange(length, length + question.size(-1), device=question.device)[None, :]
    for i, (k, _) in enumerate(combined):
        q = query_vectors[i].reshape(1, question.size(-1), -1, k.size(-1)).transpose(1, 2)
        cos, sin = model.model.rotary_emb(q, qpos)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        full_k = k.repeat_interleave(q.size(1)//k.size(1), dim=1)
        dot = q.float() @ full_k.float().transpose(-1, -2) / math.sqrt(k.size(-1))
        positions = torch.arange(full_k.size(-2), device=k.device)
        dot = dot.masked_fill(positions[None, :] > qpos.flatten()[:, None], -torch.inf)
        scores += dot.softmax(-1)[..., :length].mean(dim=(0, 1, 2))
    return scores, suffix.logits[:, -1]


def concatenate(first, second):
    return [(torch.cat((a, c), -2), torch.cat((b, d), -2)) for (a, b), (c, d) in zip(first, second)]


def decode_body(rep, suffix):
    body = rep.body()
    if rep.method not in ("token_int4", "channel_int4"):
        return concatenate(body, suffix)
    # Tokens packed after the question still logically follow the question.
    return [tuple(torch.cat((x[..., :rep.length, :], q, x[..., rep.length:, :]), -2)
                  for x, q in zip(pair, extra)) for pair, extra in zip(body, suffix)]


def max_cache_error(before, after):
    sums = [torch.zeros((), device=before[0][0].device) for _ in range(2)]
    counts = [0, 0]
    for pair, restored in zip(before, after):
        for i, (x, y) in enumerate(zip(pair, restored)):
            sums[i] += (x.float() - y.float()).square().sum()
            counts[i] += x.numel()
    return [(x/n).item() for x, n in zip(sums, counts)]


def encode_case(tokenizer, row):
    """Canonical row maps source character spans to the actual chat-token positions."""
    context = row["context"]
    if "formatted_prompt" in row:
        prompt = row["formatted_prompt"]
    else:
        messages = row.get("messages")
        if messages is None:
            content = row["user_content"] if "user_content" in row else context + "\n\n" + row["question"]
            messages = [{"role": "user", "content": content}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    start = prompt.index(context)
    cut = start + len(context)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    split = next(i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > cut)
    span = row["evidence_span"]
    left, right = start + int(span[0]), start + int(span[1])
    if not (start <= left < right <= cut):
        raise ValueError(f"Invalid evidence span for {row['id']}")
    evidence = [i for i, (a, b) in enumerate(encoded["offset_mapping"][:split]) if a < right and b > left]
    if not evidence:
        raise ValueError(f"No tokenized gold evidence for {row['id']}")
    return ids[:split], ids[split:], evidence


def load_cases(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        if "user_text" not in row:
            yield row
            continue
        prompt = row["user_text"]
        context, marker, question = prompt.rpartition("\nQUESTION_BEGIN\n")
        if not marker or not question.strip():
            raise ValueError(f"Missing QUESTION_BEGIN marker in {row['id']}")
        start, end = row["evidence_char_start"], row["evidence_char_end"]
        if not 0 <= start < end <= len(context) or prompt[start:end] != row["evidence_text"]:
            raise ValueError(f"Invalid frozen evidence span in {row['id']}")
        yield {"id": row["id"], "context": context, "user_content": prompt, "answer": row["code"],
               "evidence_span": (start, end), "context_tokens": row["target_tokens"],
               "evidence_position": row["position"], "distractors": row["distractors"]}


def pack_benchmarks(model, output, smoke):
    heads = model.config.num_key_value_heads
    dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    layers = model.config.num_hidden_layers
    for batch in ((1,) if smoke else (1, 8)):
        for length in ((1024,) if smoke else (2048, 4096)):
            data = [(torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.float16),
                     torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.float16)) for _ in range(layers)]
            query = torch.ones(batch, 1, dtype=torch.long, device="cuda")
            scores = torch.linspace(0, 1, length, device="cuda")
            for method in ("fp16", "token_int4", "channel_int4", "hybrid"):
                header = {"batch": batch, "context": length, "method": method}
                try:
                    packed = Representation(data, method, scores)
                    for phase, fn in (("encode", lambda: Representation(data, method, scores)),
                                      ("decode", packed.body),
                                      ("decode_step", lambda: forward(model, query, length, dynamic(packed.body())))):
                        output("kv_systems", dict(header, phase=phase, serialized_bytes=packed.nbytes,
                                                 status="ok", **benchmark(fn, 2 if smoke else 10)))
                    del packed
                except (RuntimeError, NotImplementedError) as exc:
                    output("kv_systems", dict(header, status="unsupported_or_oom", error=str(exc)))
                torch.cuda.empty_cache()
            del data


@torch.inference_mode()
def run(output, args, completed=()):
    from collections import Counter
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not args.retrieval:
        raise ValueError("Part C requires the staff retrieval JSONL and evidence annotations")
    rows = list(load_cases(args.retrieval))
    cells = Counter((int(r["context_tokens"]), r["evidence_position"], int(r["distractors"])) for r in rows)
    expected = {(length, pos, n): 10 for length in (2048, 4096) for pos in ("start", "middle", "end") for n in (0, 2, 8)}
    if not args.smoke and (cells != expected or len({r["id"] for r in rows}) != 180):
        raise ValueError(f"Staff factorial grid should have 180 unique prompts with 10 per cell; got {cells}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float16,
                                                 attn_implementation="sdpa", low_cpu_mem_usage=True).cuda().eval()
    output("kv_model", {"model": args.model, "requested_revision": args.revision,
                        "resolved_revision": getattr(model.config, "_commit_hash", None),
                        "attention": "sdpa", "dtype": "FP16", "generation_cap": 16})
    tensor = lambda ids: torch.tensor([ids], device="cuda", dtype=torch.long)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    started = time.perf_counter()
    processed = 0
    for index, row in enumerate(rows[:1] if args.smoke else rows):
        if row["id"] in completed:
            continue
        tokenize_start = time.perf_counter()
        ctx, q, evidence = encode_case(tokenizer, row)
        length = len(ctx)
        absolute = length + len(q)
        question = tensor(q)
        answer = str(row["answer"])
        if not re.fullmatch(r"\d{5}", answer):
            raise ValueError(f"Expected a five-digit gold string for {row['id']}")
        target = tokenizer(" " + answer, add_special_tokens=False)["input_ids"]
        tokenization_seconds = time.perf_counter() - tokenize_start
        torch.cuda.reset_peak_memory_stats()
        start = start_clock()
        original = layers_from(forward(model, tensor(ctx), 0).past_key_values)
        prefill_seconds = elapsed(start)
        prefill_peak = torch.cuda.max_memory_allocated()
        start = start_clock()
        importance, full = rank_question(model, original, question, length)
        score_seconds = elapsed(start)
        if index < 6:
            ordinary = forward(model, tensor(ctx+q), 0)
            edited_reference = forward(model, question, length, dynamic(
                [(k.clone(), v.clone()) for k, v in original]))
            direct = ordinary.logits[:, -1]
            reference_edit = edited_reference.logits[:, -1]
            error = (direct.float()-full.float()).abs().max().item()
            edit_error = (reference_edit.float()-full.float()).abs().max().item()
            finite = bool(direct.isfinite().all() and full.isfinite().all() and reference_edit.isfinite().all())
            agreement = bool(direct.argmax() == reference_edit.argmax())
            max_decode_error = 0.0
            for step in range(3):
                next_token = ordinary.logits[:, -1].argmax(-1, keepdim=True)
                ordinary = forward(model, next_token, absolute+step, ordinary.past_key_values)
                edited_reference = forward(model, next_token, absolute+step, edited_reference.past_key_values)
                a, b = ordinary.logits[:, -1].float(), edited_reference.logits[:, -1].float()
                max_decode_error = max(max_decode_error, float((a-b).abs().max()))
                agreement &= bool(a.argmax() == b.argmax())
                finite &= bool(a.isfinite().all() and b.isfinite().all())
            del ordinary, edited_reference
            output("kv_validation", {"id": row["id"], "full_vs_split_max_abs": error,
                                     "edit_100pct_max_abs": edit_error, "finite": finite,
                                     "greedy_four_steps_equal": agreement, "decode_max_abs": max_decode_error})
            if not finite or max(error, max_decode_error) > .25 or edit_error > .01:
                raise RuntimeError("Qwen split-prefill or 100% retention failed its tolerance")
        teacher_reference = None
        for method in METHODS:
            torch.cuda.reset_peak_memory_stats()
            start = start_clock()
            rep = Representation(original, method, importance)
            packed_bytes = rep.nbytes
            if method != "fp16" and (packed_bytes > rep.budget or
                    (method.endswith("int4") and packed_bytes != rep.budget)):
                raise RuntimeError(f"KV budget mismatch for {method}: {packed_bytes} versus {rep.budget}")
            encoding = elapsed(start)
            body = rep.body()
            reconstruction = max_cache_error(original, body) if rep.blocks else [None, None]
            suffix_started = start_clock()
            out = forward(model, question, length, dynamic(body))
            suffix_seconds = elapsed(suffix_started)
            logits = out.logits[:, -1]
            log_ref = full.float().log_softmax(-1)
            kl = float((log_ref.exp() * (log_ref - logits.float().log_softmax(-1))).sum().clamp_min(0))
            qcache = [(k[..., -len(q):, :].clone(), v[..., -len(q):, :].clone())
                      for k, v in layers_from(out.past_key_values)]
            teacher = forward(model, tensor(target[:-1]), absolute, out.past_key_values, all_logits=True).logits if len(target) > 1 else None
            sequence = torch.cat((logits[:, None, :], teacher), 1) if teacher is not None else logits[:, None, :]
            nll = F.cross_entropy(sequence.float().flatten(0, 1), tensor(target).flatten(), reduction="sum").item()
            teacher_log = sequence.float().log_softmax(-1)
            if method == "fp16":
                teacher_reference = teacher_log
            teacher_kl = float((teacher_reference.exp() * (teacher_reference-teacher_log)).sum(-1).mean().clamp_min(0))
            del out, body, teacher, sequence
            start = start_clock()
            generated = []
            live = qcache
            persistent = dynamic(concatenate(rep.body(), live)) if not rep.blocks else None
            peak_cache = packed_bytes + cache_bytes(live)
            for step in range(16):
                token = int(logits.argmax(-1))
                if token in eos:
                    break
                generated.append(token)
                if step == 15:
                    break
                edited = persistent if persistent is not None else dynamic(decode_body(rep, live))
                out = forward(model, tensor([token]), absolute + step, edited)
                logits = out.logits[:, -1]
                if persistent is not None:
                    peak_cache = max(peak_cache, packed_bytes + cache_bytes(qcache) +
                                     (step+1)*(cache_bytes(original)//length))
                    del edited, out
                    continue
                appended = [(k[..., -1:, :].clone(), v[..., -1:, :].clone())
                            for k, v in layers_from(out.past_key_values)]
                del edited, out
                if method in ("token_int4", "channel_int4"):
                    rep.append_quantized(appended)
                else:
                    live = concatenate(live, appended)
                peak_cache = max(peak_cache, rep.nbytes + cache_bytes(live))
            decode_seconds = elapsed(start)
            completion = tokenizer.decode(generated, skip_special_tokens=True)
            extracted = re.search(r"(?<!\d)\d{5}(?!\d)", completion)
            predicted = extracted.group() if extracted else ""
            kept = None if rep.high_ids is None else set(rep.high_ids.tolist())
            result = {"id": row["id"], "method": method, "context_tokens": row["context_tokens"],
                      "evidence_position": row["evidence_position"], "distractors": row["distractors"],
                      "actual_context_tokens": length, "question_tokens": len(q), "generated_tokens": len(generated),
                      "correct": int(answer == predicted), "gold": answer, "prediction": predicted,
                      "answer_nll_sum": nll, "answer_tokens": len(target), "post_prefill_kl": kl,
                      "teacher_forced_kl": teacher_kl,
                      "key_mse": reconstruction[0], "value_mse": reconstruction[1],
                      "context_bytes": packed_bytes, "int4_budget_bytes": rep.budget,
                      "fp16_fraction": packed_bytes / cache_bytes(original),
                      "peak_live_cache_bytes": peak_cache, "question_fp16_bytes": cache_bytes(qcache),
                      "generated_fp16_equivalent_bytes": len(generated) * (cache_bytes(original)//length),
                      "peak_allocated_gpu_bytes": max(prefill_peak, torch.cuda.max_memory_allocated()),
                      "tokenization_seconds": tokenization_seconds,
                      "context_prefill_seconds": prefill_seconds, "importance_seconds": score_seconds if
                      method in ("question", "hybrid") else 0, "encoding_seconds": encoding,
                      "question_prefill_seconds": suffix_seconds,
                      "decode_seconds": decode_seconds, "evidence_fraction_in_fp16": None if kept is None else
                      sum(i in kept for i in evidence)/len(evidence), "fp16_selected_count": None if kept is None else len(kept)}
            output("kv_cases", result)
            if index < 6:
                output("kv_fixed_generations", dict(result, generation=completion, evidence_tokens=evidence,
                                                      evidence_span=row["evidence_span"],
                                                      fp16_positions=sorted(kept) if kept is not None else None))
            del rep, live, qcache, persistent
        del original
        processed += 1
        if processed == 1 or processed % 10 == 0:
            remaining = max(0, len(rows)-len(completed)-processed)
            eta = (time.perf_counter()-started) / processed * remaining / 60
            print(f"Retrieval {processed + len(completed)}/{len(rows)}, about {eta:.1f} min remaining "
                  "for prompts at current throughput", flush=True)
    pack_benchmarks(model, output, args.smoke)
