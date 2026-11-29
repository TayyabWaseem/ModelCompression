
"""Full-vocabulary forward-KL LoRA distillation on fixed token quotas."""
import random
import time
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .sampling import batched_rollout, sync

CAP = {"math": 192, "short": 32}
QUOTA = {"math": 30000, "short": 10000}
SEEDS = (6304, 6305)
SUFFIXES = {"q_proj", "k_proj", "v_proj", "o_proj"}


class LoRA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty((8, base.in_features), device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros((base.out_features, 8), device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    def forward(self, x):
        update = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + 2*update


def adapt(model, seed):
    model.requires_grad_(False)
    torch.manual_seed(seed)
    modules = {}
    for name, layer in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in SUFFIXES and isinstance(layer, nn.Linear):
            parent, leaf = name.rsplit(".", 1)
            wrapper = LoRA(layer)
            setattr(model.get_submodule(parent), leaf, wrapper)
            modules[name] = wrapper
    if not modules:
        raise ValueError("No eligible student projections")
    return modules


def save_adapters(modules, path):
    tmp = path.with_suffix(".tmp")
    torch.save({name: {"a": module.a.detach().cpu(), "b": module.b.detach().cpu()}
                for name, module in modules.items()}, tmp)
    tmp.replace(path)


def install(model, path, merged):
    states = torch.load(path, map_location="cpu", weights_only=True)
    if merged:
        with torch.no_grad():
            for name, state in states.items():
                layer = model.get_submodule(name)
                delta = state["b"].to(layer.weight.device) @ state["a"].to(layer.weight.device)
                layer.weight.copy_((layer.weight.float() + 2*delta).to(layer.weight.dtype))
    else:
        modules = adapt(model, 6304)
        with torch.no_grad():
            for name, state in states.items():
                module = modules[name]
                for key in ("a", "b"):
                    getattr(module, key).copy_(state[key])
    return model


def logits_at(model, ids, positions):
    return model(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float()


def forward_kl(teacher_logits, student_logits):
    p = teacher_logits.log_softmax(-1)
    q = student_logits.log_softmax(-1)
    return (p.exp()*(p-q)).sum(-1)


def termination(response, cap, eos):
    return "eos" if response and response[-1] in eos else "cap" if len(response) == cap else "other"


def rollout_groups(model, rows, seeds, cap, eos, pad, device, size=16):
    for start in range(0, len(rows), size):
        subset = rows[start:start+size]
        sample_seeds = seeds[start:start+size]
        sync(device)
        timer = time.perf_counter()
        result = batched_rollout(model, [r["tokens"] for r in subset], sample_seeds, cap, eos, pad, device)
        sync(device)
        elapsed = time.perf_counter()-timer
        for row, seed, response in zip(subset, sample_seeds, result):
            yield row, seed, response, elapsed/len(subset)


def training_pool(target, prompts, eos, pad, device, output, smoke, existing):
    pool = dict(existing)
    for domain, rows in prompts.items():
        if smoke:
            rows = rows[:4]
        todo = [(row,63040000+7919*j+(17 if domain=="short" else 0))
                for j,row in enumerate(rows) if row["id"] not in pool]
        limit = 8 if smoke else CAP[domain]
        for row, seed, response, seconds in rollout_groups(
                target,[r for r,_ in todo],[s for _,s in todo],limit,eos,pad,device):
            record = {"id": row["id"], "workload": domain, "rollout_seed": seed, "response": response,
                      "termination": termination(response, limit, eos), "teacher_generation_s": seconds}
            output("teacher_pool", record)
            pool[row["id"]] = record
    return pool


def train(target, student, method, seed, prompts, pool, eos, pad, device, output, path, smoke):
    label = f"{method}_{seed}"
    wrapped = adapt(student, seed)
    adapters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(adapters, lr=3e-4, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    output("model_parameters", {"checkpoint": label,
                                "total": sum(p.numel() for p in student.parameters()),
                                "trainable": sum(p.numel() for p in adapters),
                                "frozen": sum(p.numel() for p in student.parameters() if not p.requires_grad)})
    student.eval()  # dropout is zero; preserves the same forward path during rollouts and KL.
    budget = {"math": 64, "short": 32} if smoke else QUOTA
    remaining = dict(budget)
    update_tokens = 0
    total = update = presentation = updates_skipped = 0
    loss_since_step = 0.
    teacher_s = optimizer_s = rollout_s = 0.
    optimizer.zero_grad(set_to_none=True)
    queues, cursors = {}, {"math": 0, "short": 0}
    for domain, examples in prompts.items():
        queues[domain] = list(examples[:4] if smoke else examples)
        random.Random(f"PA4:{seed}:{domain}").shuffle(queues[domain])

    def finish():
        nonlocal update_tokens, update, loss_since_step, updates_skipped, optimizer_s
        sync(device)
        start = time.perf_counter()
        scaler.unscale_(optimizer)
        for parameter in adapters:
            if parameter.grad is not None:
                parameter.grad.mul_(256/update_tokens)
        norm = nn.utils.clip_grad_norm_(adapters, 1.0)
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < previous
        updates_skipped += int(skipped)
        optimizer.zero_grad(set_to_none=True)
        sync(device)
        optimizer_s += time.perf_counter()-start
        update += 1
        grad_norm = float(norm)
        output("training_curve", {"checkpoint": label, "seed": seed, "method": method, "update": update,
                                  "scored_tokens": total, "update_tokens": update_tokens,
                                  "loss": loss_since_step/update_tokens, "lr": 3e-4,
                                  "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
                                  "skipped": int(skipped)})
        if update%20==0:
            seconds = time.perf_counter()-started
            print(f"{label}: {total}/{sum(budget.values())} tokens, "
                  f"estimated {(sum(budget.values())-total)*seconds/total/60:.1f} min remaining", flush=True)
        loss_since_step = 0.
        update_tokens = 0

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    while sum(remaining.values()):
        for domain in ("math", "short"):
            if not remaining[domain]:
                continue
            queue = queues[domain]
            j = cursors[domain]
            row = queue[j % len(queue)]
            cursors[domain] += 1
            presentation += 1
            rollout_seed = seed*1000003 + presentation*337
            if method == "off":
                response = pool[row["id"]]["response"]
                rollout_seed = pool[row["id"]]["rollout_seed"]
                reason = pool[row["id"]]["termination"]
                generation = 0.
            else:
                limit = 8 if smoke else CAP[domain]
                _, _, response, generation = next(rollout_groups(student, [row], [rollout_seed], limit,
                                                                eos, pad, device, size=1))
                reason = termination(response, limit, eos)
                rollout_s += generation
            n = min(len(response), remaining[domain])
            if not n:
                raise RuntimeError("Rollout produced no tokens")
            prompt = row["tokens"]
            ids = torch.tensor([prompt + response[:n-1]], device=device)
            positions = torch.arange(len(prompt)-1, len(prompt)-1+n, device=device)
            sync(device)
            timer = time.perf_counter()
            with torch.no_grad():
                reference = logits_at(target, ids, positions)
            sync(device)
            score_time = time.perf_counter()-timer
            teacher_s += score_time
            offset = 0
            while offset < n:
                take = min(n-offset, 256-update_tokens)
                end = offset+take
                timer = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    prediction = logits_at(student, ids[:, :len(prompt)+end-1], positions[offset:end])
                    kl_sum = forward_kl(reference[offset:end], prediction).sum()
                scaler.scale(kl_sum/256).backward()
                loss_since_step += float(kl_sum.detach())
                sync(device)
                optimizer_s += time.perf_counter()-timer
                update_tokens += take
                total += take
                offset = end
                if update_tokens == 256:
                    finish()
            remaining[domain] -= n
            output("presentations", {"checkpoint": label, "presentation": presentation, "id": row["id"],
                                      "workload": domain, "rollout_seed": rollout_seed, "response": response,
                                      "termination": reason, "quota_truncated": n < len(response),
                                      "teacher_scored_tokens": n, "teacher_scoring_s": score_time,
                                      "student_rollout_s": generation})
    if update_tokens:
        finish()
    output("training_costs", {"checkpoint": label, "seed": seed, "method": method, "math_tokens": budget["math"],
                              "short_tokens": budget["short"], "teacher_scoring_s": teacher_s,
                              "student_rollout_s": rollout_s, "backward_update_s": optimizer_s,
                              "training_wall_s": time.perf_counter()-started, "updates": update,
                              "skipped_updates": updates_skipped,
                              "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)})
    path.parent.mkdir(parents=True, exist_ok=True)
    save_adapters(wrapped, path)
