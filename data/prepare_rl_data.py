#!/usr/bin/env python3
"""Prepare the 4,000-example VideoDoubt-o3 trajectory-level RL dataset.

The input parquet is expected to contain one row per video-question pair. A row
may store fields directly or inside ``extra_info``. Teacher coverage is copied
from the row when available, or read from an optional local JSONL file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _as_options(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _teacher_coverage(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    coverage: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("sample_id", ""))
            chunks = int(record.get("teacher_chunks_viewed", 0) or 0)
            if sample_id and chunks > 0:
                coverage[sample_id] = max(coverage.get(sample_id, 0), chunks)
    return coverage


def _build_record(row: pd.Series, index: int, teacher_map: dict[str, int]) -> dict[str, Any] | None:
    extra = _as_dict(row.get("extra_info", {}))

    def value(key: str, default: Any = None) -> Any:
        if key in extra:
            return extra[key]
        return row.get(key, default)

    question = str(value("question", "")).strip()
    answer = str(value("answer", "")).strip()
    video_path = str(value("video_path", "")).strip()
    sample_id = str(value("sample_id", index))
    options = _as_options(value("options", []))
    boundaries = value("chunk_boundaries", [])
    if isinstance(boundaries, np.ndarray):
        boundaries = boundaries.tolist()
    boundaries = [dict(item) for item in boundaries if isinstance(item, dict)]

    if not question or not answer or not video_path or not boundaries:
        return None

    teacher_chunks = int(value("teacher_chunks_viewed", 0) or 0)
    teacher_chunks = teacher_map.get(sample_id, teacher_chunks)
    if teacher_chunks <= 0:
        return None

    num_chunks = len(boundaries)
    return {
        "data_source": "videodoubt_o3_rl",
        "prompt": [{"role": "user", "content": f"<video>{question}"}],
        "videos": [{"type": "video", "video": video_path}],
        "ability": "video_qa",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "index": index,
            "sample_id": sample_id,
            "question": question,
            "answer": answer,
            "options": options,
            "n_options": len(options) if options else 4,
            "video_path": video_path,
            "chunk_boundaries": boundaries,
            "num_chunks": num_chunks,
            "teacher_chunks_viewed": min(teacher_chunks, num_chunks),
        },
    }


def _sample_records(records: list[dict[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    """Draw a deterministic subset while preserving the source distribution."""
    if len(records) < size:
        raise ValueError(f"Only {len(records)} valid records are available; requested {size}.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))[:size]
    selected = [records[int(index)] for index in order]
    for index, record in enumerate(selected):
        record["extra_info"]["index"] = index
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Local trajectory metadata parquet.")
    parser.add_argument("--output", type=Path, required=True, help="Output RL parquet.")
    parser.add_argument("--teacher-coverage", type=Path, default=None, help="Optional local JSONL coverage file.")
    parser.add_argument("--size", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_parquet(args.input)
    teacher_map = _teacher_coverage(args.teacher_coverage)
    records = []
    for index, row in frame.iterrows():
        record = _build_record(row, int(index), teacher_map)
        if record is not None:
            records.append(record)
    selected = _sample_records(records, args.size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected).to_parquet(args.output, index=False)
    print(f"Saved {len(selected)} RL records.")


if __name__ == "__main__":
    main()
