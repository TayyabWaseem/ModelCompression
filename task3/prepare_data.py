
"""Materialize only the official GSM8K selections needed for Task 3."""
import argparse
import importlib.util
import json
from pathlib import Path

from datasets import load_dataset


def prepare(course):
    spec = importlib.util.spec_from_file_location("pa4_course_setup", course/"scripts/setup_data.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    revisions = setup.revisions()
    for split, count in (("train",500),("test",60)):
        destination = setup.PUBLIC/f"gsm8k_{split}_locked.jsonl.gz"
        if destination.is_file():
            continue
        selected = setup.read(setup.MAN/f"gsm8k_{split}_ids.jsonl")
        if len(selected)!=count:
            raise ValueError(f"Expected {count} official GSM8K {split} IDs")
        dataset=load_dataset(setup.REPOS["gsm8k"][1],"main",split=split,revision=revisions["gsm8k"])
        def locked():
            for row in selected:
                index=row["row_index"]
                example=dict(dataset[index])
                yield {"order":row["order"],"source_row_index":index,"example":example,
                       "source_sha256":setup.hash_text(json.dumps(example,sort_keys=True,default=str))}
        temp=destination.with_name(f".{destination.name}.tmp.gz")
        setup.save_lines(temp,locked())
        temp.replace(destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--course-root",required=True,type=Path)
    prepare(parser.parse_args().course_root.resolve())
