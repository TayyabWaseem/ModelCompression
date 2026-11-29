
"""Course manifests, chat templates, and fixed prefix selection."""
import gzip
import json
import random
from collections import Counter
from pathlib import Path

from task1.data import read_rows


def chat(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=True, add_generation_prompt=True)


def load_prompts(course, tokenizer, draft_tokenizer):
    data = Path(course) / "data"
    lock = json.loads((data / "local_source_revisions.json").read_text(encoding="utf-8"))
    train, test = {}, []
    for split, size in (("train", 500), ("test", 60)):
        rows = sorted(read_rows(data / "public_locked" / f"gsm8k_{split}_locked.jsonl.gz"), key=lambda r: r["order"])
        if len(rows) != size or len({r["source_row_index"] for r in rows}) != size:
            raise ValueError(f"Wrong GSM8K {split} manifest size or duplicate source IDs")
        selected = sorted(read_rows(data / "public_manifests" / f"gsm8k_{split}_ids.jsonl"), key=lambda r: r["order"])
        if [(r["order"],r["source_row_index"]) for r in rows] != [(r["order"],r["row_index"]) for r in selected]:
            raise ValueError(f"GSM8K {split} rows do not match the official selection")
        math = [{"id": f"GSM8K-{r['order']:04d}" if split == "test" else f"GSM8K-train-{r['order']:04d}",
                 "source_row": r["source_row_index"], "prompt": r["example"]["question"],
                 "answer": r["example"]["answer"], "workload": "math", "domain": "math"} for r in rows]
        short_rows = read_rows(data / "short_form" / f"short_{split}.jsonl")
        if len(short_rows) != (300 if split == "train" else 60):
            raise ValueError(f"Wrong short-form {split} size")
        short = [{"id": r["id"], "prompt": r["input"], "answer": r["answer"],
                  "family": r["family"], "workload": r["split"], "domain": "short"} for r in short_rows]
        counts = Counter(r["workload"] for r in short)
        if split == "test" and sorted(counts.values()) != [30, 30]:
            raise ValueError(f"Expected two short-form test workloads of 30 prompts each, got {counts}")
        for row in math + short:
            row["tokens"] = chat(tokenizer, row["prompt"])
            if row["tokens"] != chat(draft_tokenizer, row["prompt"]):
                raise ValueError(f"Chat template or input token IDs disagree for {row['id']}")
        if split == "train":
            train = {"math": math, "short": short}
        else:
            test = math + short
    for text in ("Example 123", "Hello there", "A complicated example with π"):
        if tokenizer.encode(text) != draft_tokenizer.encode(text):
            raise ValueError("Target and draft tokenizers disagree")
    assert not {r["prompt"] for g in train.values() for r in g} & {r["prompt"] for r in test}
    return train, test, lock


def positions(length, prompt_id, bank):
    rng = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    result = []
    for lo, hi, n in ((1,16,8), (17,32,8), (33,64,16), (65,192,16)):
        candidates = range(lo,min(hi,length)+1)
        result.extend(sorted(rng.sample(candidates,min(n,len(candidates)))))
    return result


def bank_rows(row, bank, response, seed, producer):
    for pos in positions(len(response), row["id"], bank):
        yield {"prompt_id": row["id"], "bank": bank, "checkpoint": producer, "workload": row["workload"],
               "position": pos, "response_prefix_token_ids": response[:pos-1],
               "source_length": len(response), "source_generation_seed": seed}


def supplied_banks(course, prompts):
    path = Path(course) / "data/prefix_banks/prefix_banks_locked.jsonl.gz"
    if not path.is_file():
        return []
    by_id = {p["id"]: p for p in prompts}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = []
    for entry in rows:
        bank = entry["bank"]
        if bank not in ("teacher", "original_draft"):
            continue
        row = by_id.get(entry["prompt_id"])
        if row is None:
            continue
        if entry["prompt"] != row["prompt"]:
            raise ValueError(f"Supplied bank prompt changed for {row['id']}")
        pos = entry["position"]
        if not 1 <= pos <= min(192, entry["source_length"]) or len(entry["response_prefix_token_ids"]) != pos-1:
            raise ValueError(f"Invalid prefix length for {row['id']}, {bank}, {pos}")
        result.append({k:v for k,v in entry.items() if k not in ("prompt", "domain")} |
                      {"checkpoint": bank, "workload": row["workload"]})
    for bank in ("teacher", "original_draft"):
        bank_entries = [r for r in result if r["bank"] == bank]
        if bank_entries and {r["prompt_id"] for r in bank_entries} != by_id.keys():
            raise ValueError(f"Incomplete supplied {bank} prefix bank")
        if len({(r["prompt_id"], r["position"]) for r in bank_entries}) != len(bank_entries):
            raise ValueError(f"Duplicate {bank} prefix rows")
    return result
