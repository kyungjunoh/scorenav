#!/usr/bin/env python3
"""Merge all `merged.json.gz` files under a data root into one file.

Usage:
    python merge_all_merged.py /path/to/data_root --out /path/to/output.json.gz

This script validates unique `episode_id` across all files.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Set


def load_json_gz(p: Path) -> Any:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def dump_json_gz(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path, help="Root dir containing subdirs with merged.json.gz")
    parser.add_argument("--out", type=Path, default=None, help="Output merged file (default: <data_root>/merged_all.json.gz)")
    args = parser.parse_args()

    data_root: Path = args.data_root
    out: Path = args.out or (data_root / "merged_all.json.gz")

    merged_episodes: List[Dict] = []
    seen_ids: Set[int] = set()
    files_found = 0

    for sub in sorted([p for p in data_root.iterdir() if p.is_dir()]):
        candidate = sub / "merged.json.gz"
        if not candidate.exists():
            continue
        files_found += 1
        obj = load_json_gz(candidate)
        if not isinstance(obj, dict) or "episodes" not in obj:
            raise SystemExit(f"File {candidate} is not a dict with 'episodes' key")
        episodes = obj["episodes"]
        if not isinstance(episodes, list):
            raise SystemExit(f"File {candidate} has non-list 'episodes'")
        for ep in episodes:
            if not isinstance(ep, dict) or "episode_id" not in ep:
                raise SystemExit(f"Episode in {candidate} missing 'episode_id'")
            eid = ep["episode_id"]
            if not isinstance(eid, int):
                raise SystemExit(f"Non-int episode_id {eid!r} in {candidate}")
            if eid in seen_ids:
                raise SystemExit(f"Duplicate episode_id {eid} detected (file={candidate})")
            seen_ids.add(eid)
            merged_episodes.append(ep)

    if files_found == 0:
        raise SystemExit(f"No merged.json.gz files found under {data_root}")

    out_obj = {"episodes": merged_episodes}
    dump_json_gz(out, out_obj)
    print(f"Merged {files_found} files -> {out} (episodes={len(merged_episodes)})")


if __name__ == "__main__":
    main()
