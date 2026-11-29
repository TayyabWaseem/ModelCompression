"""Load the fixed course manifests without downloading or copying raw data."""
from __future__ import annotations

import gzip
import json
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable


ALIASES = {
    "calibration": ("calibration.jsonl", "c4_calibration.jsonl", "calibration_manifest.jsonl", "calibration.json"),
    "development": ("development.jsonl", "c4_development.jsonl", "dev.jsonl", "development_manifest.jsonl"),
    "wikitext": ("wikitext_test.jsonl", "wiki_test.jsonl", "wikitext2_test.jsonl", "wikitext_test_manifest.jsonl"),
    "c4": ("c4_validation.jsonl", "c4_val.jsonl", "c4_validation_manifest.jsonl"),
    "hellaswag": ("hellaswag_validation.jsonl", "hellaswag.jsonl", "hellaswag_manifest.jsonl"),
}
LOCKED_MANIFESTS = {
    "calibration": "c4_calibration_locked.jsonl.gz",
    "development": "c4_development_locked.jsonl.gz",
    "wikitext": "wikitext2_test_windows_locked.jsonl.gz",
    "c4": "c4_validation_windows_locked.jsonl.gz",
    "hellaswag": "hellaswag_val_locked.jsonl.gz",
}


def find_revision_lock(root):
    root = Path(root)
    for folder in (root, root / "data", root.parent):
        lock = folder / "local_source_revisions.json"
        if lock.is_file():
            return lock
    return None


def find_manifest(root: str | Path, key: str) -> Path:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"DATA_ROOT does not exist: {root}")
    for folder in (root, root / "public_locked", root / "data" / "public_locked"):
        path = folder / LOCKED_MANIFESTS[key]
        if path.is_file():
            return path
    if (root / "scripts" / "setup_data.py").is_file():
        raise FileNotFoundError(f"Missing {LOCKED_MANIFESTS[key]}. Run the course scripts/setup_data.py --public.")
    aliases = ALIASES[key]
    for name in aliases:
        hit = root / name
        if hit.is_file():
            return hit
    hits = [p for p in root.rglob("*") if p.is_file() and p.name.lower() in aliases]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        patterns = {
            "calibration": lambda n: ("calibration" in n or "calib" in n) and "dev" not in n,
            "development": lambda n: "development" in n or "dev" in n,
            "wikitext": lambda n: "wiki" in n,
            "c4": lambda n: "c4" in n and ("validation" in n or "valid" in n or "val" in n) and "calib" not in n,
            "hellaswag": lambda n: "hellaswag" in n,
        }
        supported = {".json", ".jsonl", ".parquet", ".csv"}
        candidates = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in supported
                      and patterns[key](p.stem.lower())]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise RuntimeError(f"Multiple possible {key} manifests found; rename/select one explicitly: {candidates}")
    if not hits:
        raise FileNotFoundError(
            f"Could not locate the {key} manifest under {root}. Expected one of: {', '.join(aliases)}. "
            "Set the corresponding --*-file option to the file produced by the course setup_data.py script."
        )
    raise RuntimeError(f"Multiple {key} manifests found; specify the intended file explicitly: {hits}")


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return obj
        for key in ("data", "examples", "rows", "items"):
            if key in obj and isinstance(obj[key], list):
                return obj[key]
        raise ValueError(f"JSON manifest must contain a list or a data/examples/rows/items list: {path}")
    if path.suffix.lower() in (".parquet", ".csv"):
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Install pandas and a parquet engine to read this manifest format") from exc
        frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
        return frame.to_dict(orient="records")
    raise ValueError(f"Unsupported manifest format {path.suffix}; use JSON or JSONL")


def row_tokens(row: dict[str, Any]) -> list[int] | None:
    for key in ("input_ids", "token_ids", "tokens"):
        values = row.get(key)
        if isinstance(values, dict):
            values = values.get("input_ids", values.get("ids"))
        if hasattr(values, "tolist"):
            values = values.tolist()
        if isinstance(values, (list, tuple)) and len(values) == 1 and isinstance(values[0], (list, tuple)):
            values = values[0]
        if hasattr(values, "tolist"):
            values = values.tolist()
        if values is not None and isinstance(values, (list, tuple)) and values and isinstance(values[0], Integral):
            return [int(x) for x in values]
    return None


def row_text(row: dict[str, Any]) -> str | None:
    for key in ("text", "content", "document", "prompt"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def tokens_for_row(row: dict[str, Any], tokenizer) -> list[int]:
    ids = row_tokens(row)
    if ids is not None:
        return ids
    text = row_text(row)
    if text is None:
        raise ValueError(f"Manifest row needs input_ids/token_ids/tokens or text/content/document. Keys: {list(row)}")
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def token_sequences(rows: Iterable[dict[str, Any]], tokenizer, limit: int | None = None):
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break
        ids = tokens_for_row(row, tokenizer)
        if ids:
            yield str(row.get("id", row.get("example_id", i))), ids
