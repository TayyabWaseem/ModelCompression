
"""Exact temperature-one sampling and cache-controlled decoding."""
import time
from collections import defaultdict

import torch


def forward(model, ids, cache=None):
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=0)


def logits_distribution(logits):
    return logits.float().softmax(-1)


def draw(prob, rng):
    # Exponential race, including exact zero-probability entries.
    noise = torch.empty_like(prob).exponential_(generator=rng)
    return (prob / noise.clamp_min(torch.finfo(noise.dtype).tiny)).argmax(-1)


def positive_residual(p, q):
    return (p-q).clamp_min(0)


def accepts(p, q, token, uniform):
    ix = token.unsqueeze(-1)
    p_token = p.gather(-1, ix).squeeze(-1)
    q_token = q.gather(-1, ix).squeeze(-1)
    return uniform < p_token / q_token


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timings:
    def __init__(self, device, enabled):
        self.device = device
        self.enabled = enabled
        self.events = []

    def start(self):
        if not self.enabled:
            return None
        event = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        if event:
            event.record()
            return event
        return time.perf_counter()

    def end(self, label, start):
        if not self.enabled:
            return
        if self.device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        else:
            end = time.perf_counter()
        self.events.append((label, start, end))

    def totals(self):
        aggregate = defaultdict(float)
        for name, start, end in self.events:
            aggregate[name] += start.elapsed_time(end)/1000 if self.device.type == "cuda" else end-start
        return dict(aggregate)


def prefill(model, ids):
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    return out.past_key_values, out.logits[0, -1]


@torch.inference_mode()
def ordinary(model, ids, cap, eos, seed, timed=True):
    device = ids.device
    rng = torch.Generator(device=device).manual_seed(seed)
    if timed:
        sync(device)
    start = time.perf_counter()
    cache, logit = prefill(model, ids)
    if timed:
        sync(device)
    prefill_s = time.perf_counter()-start
    start = time.perf_counter()
    output = []
    passes = 0
    for step in range(cap):
        token = draw(logits_distribution(logit), rng)
        index = int(token)
        output.append(index)
        if index in eos or step + 1 == cap:
            break
        out = forward(model, token.view(1, 1), cache)
        logit = out.logits[0, -1]
        passes += 1
    if timed:
        sync(device)
    return output, {"prefill_s": prefill_s, "decode_s": time.perf_counter()-start,
                    "target_passes": passes, "eos": bool(output and output[-1] in eos)}


@torch.inference_mode()
def exact(target, draft, ids, cap, eos, seed, gamma, timed=True, audit=False):
    if cap < 1 or gamma < 1 or ids.ndim != 2 or ids.size(0) != 1:
        raise ValueError("Exact sampling expects one unpadded prompt and positive cap and gamma")
    device = ids.device
    rng = torch.Generator(device=device).manual_seed(seed)
    if timed:
        sync(device)
    start = time.perf_counter()
    tc, target_next = prefill(target, ids)
    dc, draft_next = prefill(draft, ids)
    if timed:
        sync(device)
    prefill_s = time.perf_counter()-start
    timers = Timings(device, timed)
    start = time.perf_counter()
    output, rounds = [], []
    proposed = examined = accepted = draft_passes = 0
    pending_t = pending_d = None
    while len(output) < cap:
        remaining = cap-len(output)
        n = min(remaining, gamma)
        committed = ids.size(1)+len(output)
        mark = timers.start()
        draft_round_passes = 0
        if pending_d is not None:
            out = forward(draft, pending_d.view(1,-1), dc)
            draft_next = out.logits[0, -1]
            draft_round_passes += 1
        proposals, probabilities = [], []
        for i in range(n):
            q = logits_distribution(draft_next)
            token = draw(q, rng)
            proposals.append(token)
            probabilities.append(q)
            if i+1 < n:
                out = forward(draft, token.view(1,1), dc)
                draft_next = out.logits[0,-1]
                draft_round_passes += 1
        tokens = torch.stack(proposals)
        timers.end("draft_s", mark)
        draft_passes += draft_round_passes

        mark = timers.start()
        verify = tokens if pending_t is None else torch.cat((pending_t.view(-1), tokens))
        verified = forward(target, verify.view(1,-1), tc).logits[0]
        aligned = (torch.cat((target_next.view(1,-1), verified), dim=0)
                   if pending_t is None else verified[-(n+1):])
        timers.end("verify_s", mark)
        if audit:
            replay = torch.cat((ids, ids.new_tensor([output])), dim=1)
            _, expected = prefill(target, replay)
            error = float((aligned[0].float()-expected.float()).abs().max())
            if error > .5 or not bool(aligned.isfinite().all()):
                raise RuntimeError(f"Cached target logits disagree with a full prefix replay ({error})")

        mark = timers.start()
        p = logits_distribution(aligned)
        q = torch.stack(probabilities)
        uniform = torch.rand(n, device=device, generator=rng)
        pass_mask = accepts(p[:-1], q, tokens, uniform)
        # One compact GPU-to-host transfer per round for the first rejection/EOS decision.
        decisions = torch.stack((tokens, pass_mask.long()), -1).tolist()
        kept, used, reason = 0, 0, "all_accepted"
        for token, ok in decisions:
            used += 1
            if not ok:
                reason = "rejected"
                break
            output.append(token)
            kept += 1
            if token in eos:
                reason = "eos"
                break
        inserted = None
        if reason == "rejected":
            inserted = draw(positive_residual(p[kept], q[kept]), rng).view(1)
            output.append(int(inserted))
        elif reason == "all_accepted" and len(output) < cap:
            inserted = draw(p[-1], rng).view(1)
            output.append(int(inserted))
        timers.end("accept_s", mark)

        mark = timers.start()
        target_keep = committed + kept
        draft_keep = committed + min(kept, n-1)
        tc.crop(target_keep)
        dc.crop(draft_keep)
        pending_t = inserted
        if kept == n:
            pending_d = tokens[-1:] if inserted is None else torch.cat((tokens[-1:], inserted))
        else:
            pending_d = inserted
        if audit:
            assert tc.get_seq_length() == target_keep
            assert dc.get_seq_length() == draft_keep
            if reason != "eos":
                assert tc.get_seq_length() + (0 if pending_t is None else pending_t.numel()) == ids.size(1)+len(output)
                assert dc.get_seq_length() + (0 if pending_d is None else pending_d.numel()) == ids.size(1)+len(output)
        timers.end("cache_s", mark)
        proposed += n
        examined += used
        accepted += kept
        rounds.append({"proposed": n, "examined": used, "accepted": kept, "reason": reason,
                       "verify_tokens": verify.numel(), "draft_passes": draft_round_passes,
                       "bonus": int(reason == "all_accepted" and inserted is not None)})
        if output[-1] in eos:
            break
    if timed:
        sync(device)
    decode_s = time.perf_counter()-start
    components = timers.totals()
    if timed:
        events = timers.events
        for i, row in enumerate(rounds):
            for label, a, b in events[4*i:4*i+4]:
                row[label] = a.elapsed_time(b)/1000 if device.type == "cuda" else b-a
    return output, {"prefill_s": prefill_s, "decode_s": decode_s, **components,
                    "host_s": max(0., decode_s-sum(components.values())) if timed else None,
                    "target_passes": len(rounds), "draft_passes": draft_passes, "rounds": rounds,
                    "proposed": proposed, "examined": examined, "accepted": accepted,
                    "eos": bool(output and output[-1] in eos)}


@torch.inference_mode()
def batched_rollout(model, sequences, seeds, cap, eos, pad, device):
    """Untimed generation in a batch with per-prompt streams and explicit left padding."""
    width = max(map(len, sequences))
    ids = torch.tensor([[pad]*(width-len(s))+s for s in sequences], device=device)
    attention = torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in sequences], device=device)
    positions = attention.cumsum(-1).sub(1).clamp_min(0)
    rngs = [torch.Generator().manual_seed(seed) for seed in seeds]
    uniforms = torch.stack([torch.rand(cap, generator=rng) for rng in rngs]).to(device)
    out = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                use_cache=True, logits_to_keep=1)
    active = torch.ones(len(sequences), device=device, dtype=torch.bool)
    emitted = []
    for step in range(cap):
        cumulative = logits_distribution(out.logits[:, -1]).cumsum(-1).contiguous()
        token = torch.searchsorted(cumulative, uniforms[:, step:step+1].contiguous()).flatten()
        token = token.clamp_max(cumulative.size(-1)-1)
        token = torch.where(active, token, pad)
        emitted.append(token)
        for stop in eos:
            active = active & (token != stop)
        # Check in small intervals to keep the host out of most of the decode steps.
        if (step+1)%8 == 0 and not bool(active.any()):
            break
        if step+1 < cap:
            attention = F_pad(attention)
            pos = positions[:, -1:] + step + 1
            out = model(input_ids=token[:,None], past_key_values=out.past_key_values,
                        attention_mask=attention, position_ids=pos, use_cache=True, logits_to_keep=1)
    result = []
    for row in torch.stack(emitted, 1).tolist():
        end = next((i+1 for i, t in enumerate(row) if t in eos), len(row))
        result.append(row[:end])
    return result


def F_pad(mask):
    return torch.nn.functional.pad(mask, (0,1), value=1)
