#!/usr/bin/env python3
"""Build normalized multi-config Parquet shards and sync Dataset Card to Hugging Face Hub.

Why this script exists:
1. Raw JSON files in `BioProBench/BioProBench` have heterogeneous schemas across tasks
   (`PQA`, `ORD`, `ERR`, `GEN`, `Protocol-io`, `Protocol-exchange`). Putting them together
   at the repo root breaks the Hugging Face Dataset Viewer (`viewer: false`).
2. In raw JSON, `GEN_train.json` stores `output` as a single string (`"1. ... 2. ..."`),
   whereas `GEN_test.json` stores `output` as `list[str]`, causing PyArrow schema mismatch
   errors when loading train+test together.
3. In raw `Protocol-io.json` / `Protocol-exchange.json`, `hierarchical_protocol` has
   dynamic dict keys (`"1"`, `"1.1"`, `"2"`, ...) which PyArrow cannot merge into a fixed
   struct column across 22k rows.

This script normalizes every subset into clean, typed Parquet shards under `parquet/<CONFIG>/`
while keeping the root `*.json` files untouched for 100% backward compatibility.

Usage:
    # Test locally on GitHub's Data/*_test.json splits:
    python huggingface/prepare_hf_parquet.py --source-dir ./Data --output-dir ./hf_export --local-only

    # Full conversion from a cloned BioProBench/BioProBench HF dataset repo + push:
    python huggingface/prepare_hf_parquet.py --source-dir /path/to/hf_BioProBench --output-dir /path/to/hf_BioProBench --copy-readme
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any


STEP_SPLIT_RE = re.compile(r"(?:^|\s+)(?=\d+\.\s)")


def normalize_gen_output(value: Any) -> list[str]:
    """Ensure GEN `output` is consistently `list[str]` across train and test splits."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) > 1:
            return lines
        parts = [part.strip() for part in STEP_SPLIT_RE.split(text) if part.strip()]
        return parts if parts else [text]
    return [str(value)]


def normalize_pqa(records: list[dict[str, Any]], with_context: bool = False) -> list[dict[str, Any]]:
    out = []
    for idx, row in enumerate(records):
        item = {
            "id": str(row.get("id", f"PQA-{idx:06d}")),
            "question": str(row.get("question", "")),
            "choices": [str(c) for c in row.get("choices", [])],
            "answer": str(row.get("answer", "")),
            "type": str(row.get("type", "")),
        }
        if with_context:
            ctx = row.get("context") or {}
            item["context"] = {
                "prior_step": str(ctx.get("prior_step", "")),
                "next_step": str(ctx.get("next_step", "")),
            }
        out.append(item)
    return out


def normalize_ord(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for idx, row in enumerate(records):
        out.append(
            {
                "id": str(row.get("id", f"ORD-{idx:06d}")),
                "question": str(row.get("question", "")),
                "wrong_steps": [str(s) for s in row.get("wrong_steps", [])],
                "correct_steps": [str(s) for s in row.get("correct_steps", [])],
                "type": str(row.get("type", "")),
            }
        )
    return out


def normalize_err(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for idx, row in enumerate(records):
        ctx = row.get("context") if isinstance(row.get("context"), dict) else {}
        out.append(
            {
                "id": str(row.get("id", f"ERR-{idx:06d}")),
                "context": {
                    "purpose": str(ctx.get("purpose", "")),
                    "prior_step": str(ctx.get("prior_step", "")),
                    "next_step": str(ctx.get("next_step", "")),
                },
                "corrupted_text": str(row.get("corrupted_text") or ""),
                "corrected_text": str(row.get("corrected_text") or ""),
                "is_correct": bool(row.get("is_correct", False)),
                "type": str(row.get("type", "")),
                "error_description": str(row.get("error_description") or ""),
            }
        )
    return out


def normalize_gen(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for idx, row in enumerate(records):
        out.append(
            {
                "id": str(row.get("id", f"GEN-{idx:06d}")),
                "system_prompt": str(row.get("system_prompt", "")),
                "instruction": str(row.get("instruction", "")),
                "input": str(row.get("input", "")),
                "output": normalize_gen_output(row.get("output", [])),
                "type": str(row.get("type", "")),
            }
        )
    return out


def normalize_corpus(records: list[dict[str, Any]], source_name: str) -> list[dict[str, Any]]:
    out = []
    for idx, row in enumerate(records):
        hier = row.get("hierarchical_protocol")
        out.append(
            {
                "id": str(row.get("id", f"{source_name}-{idx:06d}")),
                "source": source_name,
                "url": str(row.get("url") or "").strip(),
                "title": str(row.get("title") or ""),
                "keywords": "" if row.get("keywords") in (None, "null") else str(row.get("keywords")),
                "abstract": str(row.get("abstract") or ""),
                "materials_text": str(row.get("input") or ""),
                "protocol_text": str(row.get("protocol") or ""),
                "hierarchical_protocol_json": json.dumps(hier, ensure_ascii=False) if hier is not None else "{}",
            }
        )
    return out


def write_parquet_split(rows: list[dict[str, Any]], out_path: Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow (`pip install pyarrow datasets`) to build Parquet shards.") from exc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_path, compression="zstd")
    print(f"  [OK] Wrote {len(rows):>7,} rows -> {out_path}")


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert BioProBench JSON splits into multi-config HF Parquet shards")
    parser.add_argument("--source-dir", required=True, help="Directory containing BioProBench JSON files")
    parser.add_argument("--output-dir", required=True, help="Target directory (e.g., local clone of BioProBench/BioProBench)")
    parser.add_argument("--copy-readme", action="store_true", help="Copy huggingface/README.md to output-dir/README.md")
    parser.add_argument("--local-only", action="store_true", help="Skip missing train/corpus splits without warning")
    args = parser.parse_args()

    src = Path(args.source_dir).expanduser().resolve()
    dst = Path(args.output_dir).expanduser().resolve()
    parquet_root = dst / "parquet"

    jobs = [
        ("PQA", "train", "PQA_train.json", lambda r: normalize_pqa(r, with_context=False)),
        ("PQA", "test", "PQA_test.json", lambda r: normalize_pqa(r, with_context=False)),
        ("PQA_with_context", "train", "PQA_with_context_train.json", lambda r: normalize_pqa(r, with_context=True)),
        ("ORD", "train", "ORD_train.json", normalize_ord),
        ("ORD", "test", "ORD_test.json", normalize_ord),
        ("ERR", "train", "ERR_train.json", normalize_err),
        ("ERR", "test", "ERR_test.json", normalize_err),
        ("GEN", "train", "GEN_train.json", normalize_gen),
        ("GEN", "test", "GEN_test.json", normalize_gen),
        ("BioProCorpus", "protocol_io", "Protocol-io.json", lambda r: normalize_corpus(r, "protocols.io")),
        ("BioProCorpus", "protocol_exchange", "Protocol-exchange.json", lambda r: normalize_corpus(r, "protocol_exchange")),
    ]

    converted = 0
    for config_name, split_name, filename, transform in jobs:
        json_path = src / filename
        if not json_path.exists():
            if not args.local_only:
                print(f"  [SKIP] {json_path} not found")
            continue
        records = load_json(json_path)
        normalized = transform(records)
        out_file = parquet_root / config_name / f"{split_name}-00000-of-00001.parquet"
        write_parquet_split(normalized, out_file)
        converted += 1

    if args.copy_readme:
        card_src = Path(__file__).resolve().parent / "README.md"
        card_dst = dst / "README.md"
        shutil.copyfile(card_src, card_dst)
        print(f"  [OK] Copied Dataset Card -> {card_dst}")

    print(f"Completed: {converted} split(s) converted to Parquet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
