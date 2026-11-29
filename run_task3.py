
"""Resumable Kaggle entry point for Task 3."""
import argparse
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from task3.data import load_prompts, supplied_banks
from task3.evaluation import add_banks, answers_and_own_bank, benchmarks, compare_prefixes, isolated
from task3.reporting import export, rows
from task3.sampling import sync
from task3.train import SEEDS, install, logits_at, train, training_pool
from task3.validation import markov, model_checks

TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ("original", "off_6304", "off_6305", "on_6304", "on_6305")
STAGES = ("validate", "train", "banks", "prefix", "benchmark")


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def load(name, revision, device):
    return AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float16,
        low_cpu_mem_usage=True, attn_implementation="sdpa").to(device).eval().requires_grad_(False)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--course-root", default="data/atml-pa4-datasets")
    parser.add_argument("--out", default="outputs/task3")
    parser.add_argument("--stage", choices=(*STAGES,"all","export"), default="all")
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--draft", default=DRAFT)
    parser.add_argument("--only-checkpoint", choices=LABELS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "export":
        export(root)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU in Kaggle")
    device = torch.device("cuda")
    torch.set_num_threads(2)
    course = Path(args.course_root)
    data = course / "data"
    lock_path = data / "local_source_revisions.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Run the official data setup with --public first")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    tr = lock["revisions"]["model_target"] if args.target == TARGET else None
    dr = lock["revisions"]["model_draft"] if args.draft == DRAFT else None
    inputs = [lock_path, *(data/"public_locked").glob("gsm8k_*_locked.jsonl.gz"),
              *(data/"short_form").glob("short_*.jsonl"), *(data/"prefix_banks").glob("prefix_banks_locked.jsonl.gz"),
              *(data/"public_manifests").glob("gsm8k_*_ids.jsonl")]
    code = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    cfg = {"code_revision":code,"device":torch.cuda.get_device_name(device),"cuda":torch.version.cuda,
           "torch":str(torch.__version__),"transformers":transformers.__version__,
           "target":args.target,"draft":args.draft,"target_revision":tr,"draft_revision":dr,"smoke":args.smoke,
           "data_sha256":{file.name:hash_file(file) for file in inputs},"attention":"sdpa",
           "chat_format":"one user message and Qwen assistant generation suffix",
           "temperature":1.0,"top_p":1.0,"top_k":0,"repetition_penalty":1.0}
    cfg_path=root/"config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8")) != cfg:
        raise ValueError("The run settings changed; use another output directory")
    atomic_json(cfg_path,cfg)
    atomic_json(root/"local_source_revisions.json",lock)
    checkpoints = root/"checkpoints"
    checkpoints.mkdir(exist_ok=True)
    target_tokenizer = AutoTokenizer.from_pretrained(args.target,revision=tr)
    draft_tokenizer = AutoTokenizer.from_pretrained(args.draft,revision=dr)
    prompts, heldout, _ = load_prompts(course,target_tokenizer,draft_tokenizer)
    if args.smoke:
        heldout = [heldout[i] for i in (0,60,90)]
    pad = target_tokenizer.pad_token_id
    if pad is None:
        pad = target_tokenizer.eos_token_id
    if pad is None:
        raise ValueError("The target tokenizer must provide a pad or EOS token")
    if not (root / "selected_prompts.json").exists():
        atomic_json(root/"selected_prompts.json",
                    {key:[{k:r[k] for k in ("id","workload","source_row","family") if k in r} for r in group]
                     for key,group in dict(prompts,test=heldout).items()})
    def output(table, entry):
        path = root/f"{table}.jsonl"
        encoded = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        with path.open("a",encoding="utf-8") as stream:
            stream.write(encoded+"\n")

    def base():
        model = load(args.draft,dr,device)
        if model.config.vocab_size != target.config.vocab_size:
            raise ValueError("Target and draft full output vocabularies have different dimensions")
        tokens = model.generation_config.eos_token_id
        draft_eos = {tokens} if isinstance(tokens,int) else set(tokens or [])
        if draft_eos != eos:
            raise ValueError("Target/draft EOS sets differ")
        return model

    def adapted(label, merged=True):
        model = base()
        if label == "original":
            return model
        adapter = checkpoints/f"{label}.pt"
        if not adapter.is_file():
            raise FileNotFoundError(f"Missing {adapter.name}; run training first")
        override = checkpoints/f"{label}_merged.pt"
        if merged and override.is_file():
            tensors = torch.load(override,map_location="cpu",weights_only=True)
            with torch.no_grad():
                for key,w in tensors.items():
                    model.get_submodule(key).weight.copy_(w)
        else:
            install(model,adapter,merged)
        return model

    def merge_all():
        for label in LABELS[1:]:
            path = checkpoints/f"{label}_merged.pt"
            if path.is_file():
                continue
            student = adapted(label,False)
            ids = torch.tensor([heldout[0]["tokens"]],device=device)
            indexes = torch.arange(max(0,ids.size(1)-4),ids.size(1),device=device)
            with torch.no_grad():
                expected = logits_at(student,ids,indexes)
            del student
            release()
            fresh = base()
            sync(device)
            start = time.perf_counter()
            install(fresh,checkpoints/f"{label}.pt",True)
            sync(device)
            elapsed = time.perf_counter()-start
            with torch.no_grad():
                actual = logits_at(fresh,ids,indexes)
            diff = (expected-actual).abs()
            maximum = float(diff.max())
            agreement = float((expected.argmax(-1)==actual.argmax(-1)).float().mean())
            if not bool(diff.isfinite().all()) or maximum > .5:
                raise RuntimeError(f"Merge numerical check failed for {label}: {maximum}")
            output("merge_checks",{"checkpoint":label,"max_abs_logit_error":maximum,
                  "mean_abs_logit_error":float(diff.mean()),"greedy_agreement":agreement,"merge_s":elapsed})
            keys = torch.load(checkpoints/f"{label}.pt",map_location="cpu",weights_only=True).keys()
            tmp=path.with_suffix(".tmp")
            # Together with the locked common base this is one exact FP16 merged checkpoint.
            torch.save({key:fresh.get_submodule(key).weight.detach().cpu() for key in keys},tmp)
            tmp.replace(path)
            del fresh, expected, actual, diff
            release()

    stages = STAGES if args.stage=="all" else (args.stage,)
    target = load(args.target,tr,device)
    stops = target.generation_config.eos_token_id
    eos = {stops} if isinstance(stops,int) else set(stops or [])
    output("model_parameters",{"checkpoint":"target","total":sum(p.numel() for p in target.parameters()),"trainable":0})
    try:
        for stage in stages:
            marker = root/f"stage_{stage}_complete.json"
            if marker.exists():
                print(f"{stage}: already complete",flush=True)
                continue
            start = time.perf_counter()
            if stage != "validate" and not (root/"stage_validate_complete.json").exists():
                raise RuntimeError("Run the sampler validation stage first")
            if stage == "validate":
                markov(output)
                draft=base()
                output("model_parameters",{"checkpoint":"original","total":sum(p.numel() for p in draft.parameters()),"trainable":0})
                model_checks(target,draft,torch.tensor([heldout[0]["tokens"]],device=device),pad,output)
                del draft
            elif stage == "train":
                pool = {r["id"]:r for r in rows(root/"teacher_pool.jsonl")}
                expected = sum(4 if args.smoke else len(v) for v in prompts.values())
                if len(pool) != expected:
                    pool = training_pool(target,prompts,eos,pad,device,output,args.smoke,pool)
                for method in ("off","on"):
                    for seed in SEEDS:
                        label=f"{method}_{seed}"
                        path=checkpoints/f"{label}.pt"
                        if path.exists():
                            continue
                        print("Training",label,flush=True)
                        student=base()
                        train(target,student,method,seed,prompts,pool,eos,pad,device,output,path,args.smoke)
                        del student
                        release()
                merge_all()
            elif stage == "banks":
                if not (root/"base_banks_complete.json").exists():
                    draft=base()
                    published = supplied_banks(course,heldout) if not args.smoke else []
                    done = {(r["bank"],r["id"]) for r in rows(root/"bank_generation.jsonl")}
                    add_banks(target,draft,heldout,eos,pad,device,output,published,args.smoke,done)
                    atomic_json(root/"base_banks_complete.json",{"complete":True})
                    del draft
                    release()
                answer_done = {(r["checkpoint"],r["id"]) for r in rows(root/"standalone_answers.jsonl")}
                for label in LABELS:
                    done=root/f"answers_{label}_complete.json"
                    if done.exists():
                        continue
                    draft=adapted(label)
                    print("Standalone and own prefixes",label,flush=True)
                    answers_and_own_bank(draft,label,heldout,eos,pad,target_tokenizer,device,output,args.smoke,answer_done)
                    atomic_json(done,{"complete":True})
                    del draft
                    release()
            elif stage == "prefix":
                if not (root/"stage_banks_complete.json").exists():
                    raise RuntimeError("Build the fixed prefix banks first")
                bank = {(r["bank"],r["prompt_id"],r["position"]):r for r in rows(root/"prefix_bank.jsonl")}
                done = {(r["bank"],r["id"]) for r in rows(root/"prefix_completed.jsonl")}
                drafts = {label:adapted(label) for label in LABELS}
                compare_prefixes(target,drafts,heldout,bank.values(),device,output,done)
                del drafts
            else:
                done={(r["checkpoint"],r["mode"],r["id"],r["gamma"],r["repeat"])
                      for r in rows(root/"benchmark_pairs.jsonl")}
                isolated_done={}
                for entry in rows(root/"isolated_cost.jsonl"):
                    isolated_done.setdefault(entry["checkpoint"],set()).add((
                        entry["model_role"],entry["context_tokens"],entry["forward_tokens"]))
                labels = (*LABELS,"off_6304_unmerged")
                if args.only_checkpoint:
                    labels=(args.only_checkpoint,)
                for label in labels:
                    small=label.endswith("_unmerged")
                    draft=adapted(label.removesuffix("_unmerged"),not small)
                    sample = heldout if not small else [r for r in heldout if r["domain"]=="math"][:12]
                    if len(isolated_done.get(label,()))!=21:
                        isolated(target,draft,heldout[0]["tokens"][-1],device,label,output)
                    benchmarks(target,draft,label,sample,eos,target_tokenizer,device,output,args.smoke,done,limited=small)
                    del draft
                    release()
                if args.only_checkpoint:
                    break
            release()
            atomic_json(marker,{"stage":stage,"wall_s":time.perf_counter()-start})
            print(f"{stage} complete",flush=True)
    finally:
        export(root)


if __name__ == "__main__":
    main()
