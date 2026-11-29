
"""Distribution and cache correctness gates for the speculative sampler."""
import itertools
import math

import torch

from .sampling import accepts, draw, exact, forward, positive_residual, prefill


def markov(output, trials=100000):
    # Rows 0–2 condition on the last symbol; row 3 is the initial distribution.
    target = torch.tensor([[.55,.30,.15], [.20,.35,.45], [.25,.20,.55], [.40,.25,.35]], dtype=torch.float64)
    draft = torch.tensor([[.15,.20,.65], [.65,.25,.10], [.15,.70,.15], [.20,.65,.15]], dtype=torch.float64)
    expected = torch.tensor([target[3,a]*target[a,b]*target[b,c] for a,b,c in itertools.product(range(3), repeat=3)])
    assert float(expected.min())*trials >= 10
    histories = {}
    for negative in (False, True):
        rng = torch.Generator().manual_seed(6304)
        chosen = torch.empty(trials, 3, dtype=torch.long)
        length = torch.zeros(trials, dtype=torch.long)
        for _ in range(3):
            idx = (length < 3).nonzero().flatten()
            if not len(idx):
                break
            base = length[idx]
            state = torch.full_like(base, 3)
            seen = base > 0
            state[seen] = chosen[idx[seen], base[seen]-1]
            for j in range(2):
                p, q = target[state], draft[state]
                proposal = draw(q, rng)
                ok = accepts(p,q,proposal,torch.rand(len(idx), dtype=torch.float64,generator=rng))
                residual = p if negative else positive_residual(p,q)
                token = torch.where(ok, proposal, draw(residual,rng))
                chosen[idx, base+j] = token
                length[idx] += 1
                active = ok & (length[idx] < 3)
                idx, base, state = idx[active], base[active], token[active]
                if not len(idx):
                    break
            if len(idx):
                bonus = draw(target[state],rng)
                chosen[idx, length[idx]] = bonus
                length[idx] += 1
        assert (length == 3).all()
        counts = torch.bincount(chosen @ torch.tensor([9,3,1]),minlength=27)
        statistic = float(((counts-trials*expected).square()/(trials*expected)).sum())
        # chi-square with 26 d.f. has Gamma(13, 2) survival function.
        u = statistic / 2
        pvalue = math.exp(-u)*sum(u**k/math.factorial(k) for k in range(13)) if u < 700 else 0.
        name = "wrong_residual" if negative else "exact"
        output("markov_test", {"sampler": name, "trials": trials, "chi_square": statistic, "df": 26,
                               "p_value": pvalue, "reject_at_0_01": pvalue < .01})
        for i, (count, probability) in enumerate(zip(counts,expected)):
            output("markov_joint", {"sampler": name, "sequence": f"{i//9}{i//3%3}{i%3}",
                                    "observed": int(count), "expected_probability": float(probability),
                                    "observed_probability": float(count)/trials})
        histories[name] = pvalue
    if histories["exact"] < .01 or histories["wrong_residual"] >= .01:
        raise RuntimeError(f"Markov validation failed: {histories}")


@torch.inference_mode()
def model_checks(target, draft, prompt, pad, output):
    half = prompt.size(1)//2
    if half < 1:
        raise ValueError("Use a multi-token prompt for real-model validation")
    direct = forward(target, prompt).logits[0,-1].float()
    first = forward(target, prompt[:,:half])
    split = forward(target, prompt[:,half:],first.past_key_values).logits[0,-1].float()
    error = (direct-split).abs().max().item()
    padded = torch.nn.functional.pad(prompt,(3,0),value=pad)
    mask = torch.nn.functional.pad(torch.ones_like(prompt),(3,0))
    pos = mask.cumsum(-1).sub(1).clamp_min(0)
    observed = target(input_ids=padded,attention_mask=mask,position_ids=pos,use_cache=True,
                      logits_to_keep=1).logits[0,-1].float()
    pad_error = (direct-observed).abs().max().item()
    for gamma,cap in ((1,1),(1,5),(2,3),(4,9)):
        tokens, stats = exact(target,draft,prompt,cap,set(),6304+cap,gamma,timed=False,audit=True)
        assert len(tokens)==cap
        output("cache_validation", {"case":"real_rollback_truncation","gamma":gamma,"cap":cap,
                                    "tokens":len(tokens),"rounds":stats["target_passes"],
                                    "rejections":sum(r["reason"]=="rejected" for r in stats["rounds"]),
                                    "passed":True})
    _, next_logit = prefill(target,prompt)
    tokens, stats = exact(target,target,prompt,4,set(),6304,2,timed=False,audit=True)
    if not any(r["bonus"] for r in stats["rounds"]) or len(tokens)!=4:
        raise RuntimeError("Identical policies did not exercise the full-acceptance bonus path")
    all_symbols = set(range(next_logit.numel()))
    tokens, stats = exact(target,draft,prompt,8,all_symbols,6304,4,timed=False,audit=True)
    assert len(tokens)==1 and stats["eos"]
    output("cache_validation", {"case":"bonus_and_eos","passed":True,"bonus_path":True,"eos_stop":True})
    output("cache_validation", {"case":"split_and_left_padding","split_max_abs":error,
                                "padding_max_abs":pad_error,"passed":max(error,pad_error)<=.25})
    if not (torch.isfinite(direct).all() and torch.isfinite(split).all() and torch.isfinite(observed).all()
            and max(error,pad_error)<=.25):
        raise RuntimeError(f"Real-model cache validation failed: split={error}, padding={pad_error}")
