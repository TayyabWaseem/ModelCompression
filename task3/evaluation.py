
"""Held-out prefix alignment, paired latency, and answer evaluation."""
import re
import time
from collections import defaultdict

import torch

from .data import bank_rows
from .sampling import exact, forward, ordinary, prefill, sync
from .train import logits_at, rollout_groups, termination


@torch.inference_mode()
def add_banks(target, original, prompts, eos, pad, device, output, existing, smoke, done=()):
    supplied = {r["bank"] for r in existing}
    for item in existing:
        output("prefix_bank", item)
    for bank, model, salt in (("teacher", target, 0), ("original_draft", original, 123)):
        if bank in supplied:
            continue
        todo = [(row, 6304+10007*j+salt) for j, row in enumerate(prompts) if (bank,row["id"]) not in done]
        for row, seed, response, seconds in rollout_groups(
                model,[r for r,_ in todo],[s for _,s in todo],8 if smoke else 192,eos,pad,device):
            for prefix in bank_rows(row,bank,response,seed,bank):
                output("prefix_bank", prefix)
            output("bank_generation", {"bank":bank,"id":row["id"],"tokens":len(response),"seconds":seconds,
                                       "provenance":"local course seed/position recipe, explicit per-prompt RNG"})
    for j, row in enumerate(prompts):
        if ("original_speculative",row["id"]) in done:
            continue
        seed = 6304+10007*j+246
        ids = torch.tensor([row["tokens"]], device=device)
        response, stats = exact(target,original,ids,8 if smoke else 192,eos,seed,4,timed=False)
        for prefix in bank_rows(row,"original_speculative",response,seed,"original_draft"):
            output("prefix_bank",prefix)
        output("bank_generation", {"bank":"original_speculative","id":row["id"],"tokens":len(response),
                                  "seconds":stats["prefill_s"]+stats["decode_s"],"provenance":"exact sampler"})


def answer(text, domain):
    if domain == "short":
        return text.strip()
    match = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text.split("####")[-1])
    return match[-1].replace(",","") if match else None


def matches(predicted, gold, domain):
    if predicted is None or gold is None:
        return False
    if domain == "short":
        return predicted.casefold() == gold.casefold()
    from decimal import Decimal, InvalidOperation
    try:
        return Decimal(predicted)==Decimal(gold)
    except InvalidOperation:
        return False


@torch.inference_mode()
def answers_and_own_bank(model, label, prompts, eos, pad, tokenizer, device, output, smoke, done=()):
    by_domain = {kind: [p for p in prompts if p["domain"]==kind] for kind in ("math","short")}
    for domain, rows in by_domain.items():
        cap = (8 if smoke else 512 if domain=="math" else 32)
        todo = [(row,729000+17*i+(0 if domain=="math" else 12345))
                for i,row in enumerate(rows) if (label,row["id"]) not in done]
        # Own short-form banks can reach position 192. The standalone readout uses
        # only the first 32 tokens of that same rollout and retains its own stop rule.
        rollout_cap = 192 if not smoke and domain=="short" and label!="original" else cap
        for row, seed, response, seconds in rollout_groups(
                model,[r for r,_ in todo],[s for _,s in todo],rollout_cap,eos,pad,device):
            if label != "original":
                for prefix in bank_rows(row,f"own_{label}",response[:192],seed,label):
                    output("prefix_bank",prefix)
            generated = len(response)
            response = response[:cap]
            text = tokenizer.decode(response,skip_special_tokens=True)
            predicted = answer(text,domain)
            gold = answer(row["answer"],domain)
            exact_answer = matches(predicted,gold,domain)
            format_ok = bool(re.fullmatch(r"[^\s]+", text.strip())) if domain=="short" else None
            reason = termination(response,cap,eos)
            output("standalone_answers",{"checkpoint":label,"id":row["id"],"workload":row["workload"],
                  "seed":seed,"response":text,"generated_tokens":len(response),"cap":cap,"answer":predicted,
                  "gold":gold,"correct":int(exact_answer),"extractable":int(predicted is not None and predicted!=""),
                  "format_compliant":format_ok,"termination":reason,"rollout_seconds":seconds,
                  "rollout_tokens_for_both_evaluations":generated,"rollout_cap":rollout_cap})


@torch.inference_mode()
def compare_prefixes(target, drafts, prompts, banks, device, output, done=()):
    index = {r["id"]: r for r in prompts}
    groups = defaultdict(list)
    for entry in banks:
        groups[entry["bank"],entry["prompt_id"]].append(entry)
    for (bank, pid), entries in groups.items():
        if (bank,pid) in done:
            continue
        entries.sort(key=lambda e:e["position"])
        prompt = index[pid]["tokens"]
        longest = entries[-1]["response_prefix_token_ids"]
        if any(longest[:entry["position"]-1] != entry["response_prefix_token_ids"] for entry in entries):
            raise ValueError(f"Inconsistent prefix chains for {bank}/{pid}")
        ids = torch.tensor([prompt+longest],device=device)
        locations = torch.tensor([len(prompt)+e["position"]-2 for e in entries],device=device)
        ref = logits_at(target,ids,locations).log_softmax(-1)
        p = ref.exp()
        for label, draft in drafts.items():
            pred = logits_at(draft,ids,locations).log_softmax(-1)
            q = pred.exp()
            tv = (p-q).abs().sum(-1)*.5
            pt, qt = p.argmax(-1),q.argmax(-1)
            values = torch.stack(((p*(ref-pred)).sum(-1),(q*(pred-ref)).sum(-1),tv,1-tv,
                                  (pt==qt).float(),pt.float(),qt.float()),dim=-1).tolist()
            for entry,v in zip(entries,values):
                pos=entry["position"]
                output("prefix_metrics",{"bank":bank,"id":pid,"workload":entry["workload"],"position":pos,
                       "bin":"01–16" if pos<=16 else "17–32" if pos<=32 else "33–64" if pos<=64 else "65–192",
                       "checkpoint":label,"forward_kl":v[0],"reverse_kl":v[1],"tv":v[2],"expected_acceptance":v[3],
                       "greedy_agreement":int(v[4]),"target_top_id":int(v[5]),"draft_top_id":int(v[6]),
                       "producer":entry["checkpoint"]})
        output("prefix_completed", {"bank":bank,"id":pid})


@torch.inference_mode()
def isolated(target,draft,seed_token,device,label,output):
    token = torch.tensor([[seed_token]],device=device)
    for length in (32,128,512):
        ids = token.expand(1,length).contiguous()
        for name, model, lengths in (("target",target,(1,2,4,3,5)),("draft",draft,(1,2))):
            cache,_ = prefill(model,ids)
            for n in lengths:
                batch=token.expand(1,n).contiguous()
                seconds=[]
                for rep in range(10):
                    sync(device)
                    start = time.perf_counter()
                    forward(model,batch,cache)
                    sync(device)
                    elapsed=time.perf_counter()-start
                    cache.crop(length)
                    if rep>=2:
                        seconds.append(elapsed)
                output("isolated_cost",{"checkpoint":label,"model_role":name,"context_tokens":length,
                                        "forward_tokens":n,"seconds":sum(seconds)/len(seconds),"repeats":len(seconds)})


def benchmarks(target,draft,label,prompts,eos,tokenizer,device,output,smoke,done=(),limited=False):
    fixed = [r for r in prompts if r["domain"]=="math"][:24]
    modes = (("eos",prompts,eos),("fixed",fixed,set())) if not (smoke or limited) else (("eos",prompts,eos),)
    sample = torch.tensor([prompts[0]["tokens"]],device=device)
    resident_bytes = sum(p.numel()*p.element_size() for p in draft.parameters())
    for mode,rows,stops in modes:
        if not rows:
            continue
        for gamma in (2,4):
            sync(device)
            t=time.perf_counter()
            exact(target,draft,sample,8,stops,6304,gamma,timed=False)
            ordinary(target,sample,8,stops,6304,timed=False)
            sync(device)
            output("warmup",{"checkpoint":label,"mode":mode,"gamma":gamma,"seconds":time.perf_counter()-t})
        for i,row in enumerate(rows):
            ids=torch.tensor([row["tokens"]],device=device)
            for rep in range(1 if smoke else 2):
                gammas = (2,4) if (i+rep)%2==0 else (4,2)
                for gamma in gammas:
                    if (label,mode,row["id"],gamma,rep) in done:
                        continue
                    seed=6304+10007*i+rep*179
                    meta={"checkpoint":label,"mode":mode,"id":row["id"],"workload":row["workload"],
                          "gamma":gamma,"repeat":rep,"seed":seed,"prompt_tokens":len(row["tokens"])}
                    cap=8 if smoke else 64
                    def target_only():
                        torch.cuda.reset_peak_memory_stats(device)
                        idle = torch.cuda.memory_allocated(device)
                        text, log=ordinary(target,ids,cap,stops,seed)
                        peak = torch.cuda.max_memory_allocated(device)
                        log["decode_extra_allocated_bytes"] = peak-idle
                        return text,log,peak
                    def speculative():
                        torch.cuda.reset_peak_memory_stats(device)
                        text,log=exact(target,draft,ids,cap,stops,seed,gamma)
                        return text,log,torch.cuda.max_memory_allocated(device)
                    order = (i+rep+int(gamma==4))%2
                    if order:
                        out=speculative()
                        ref=target_only()
                    else:
                        ref=target_only()
                        out=speculative()
                    a,b,peak=out
                    c,d,ref_peak=ref
                    multi=b.pop("rounds")
                    for number, part in enumerate(multi):
                        output("speculative_rounds",dict(meta,round=number,**part))
                    total=b["prefill_s"]+b["decode_s"]
                    target_total=d["prefill_s"]+d["decode_s"]
                    output("benchmark_pairs",dict(meta,**b,order="spec_first" if order else "target_first",
                        output_tokens=len(a), cap=cap, truncated=len(a)==cap and not b["eos"],
                        target_output_tokens=len(c),target_eos=d["eos"],target_truncated=len(c)==cap and not d["eos"],
                        target_only_passes=d["target_passes"],
                        target_only_prefill_s=d["prefill_s"],target_only_decode_s=d["decode_s"],
                        total_s=total,target_only_total_s=target_total,tokens_per_second=len(a)/total,
                        target_tokens_per_second=len(c)/target_total,peak_allocated_bytes=peak,
                        target_peak_allocated_bytes=ref_peak,
                        target_extra_allocated_bytes=d["decode_extra_allocated_bytes"],
                        resident_draft_parameter_bytes=resident_bytes))
                    if mode=="eos" and i in (0,1,60,61,90,91) and rep==0:
                        output("matched_continuations",dict(meta,speculative=tokenizer.decode(a,skip_special_tokens=True),
                               target_only=tokenizer.decode(c,skip_special_tokens=True)))
            if (i+1)%20==0:
                print(f"{label} {mode}: {i+1}/{len(rows)} prompts complete",flush=True)
        print(f"{label}: completed {mode} benchmark",flush=True)
