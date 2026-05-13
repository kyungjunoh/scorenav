#!/usr/bin/env python3
"""Merge ETP-R1 my_tools/data files.

- Non-GT files: <num>.json.gz containing {"episodes": [...]}
  -> merged into merged.json.gz with a single {"episodes": [...]}.

- GT path files: gt_path_<num>.json.gz containing {"<episode_id>": {...}, ...}
  -> merged into gt_path_merged.json.gz as a single dict.

The script validates that episode ids do not collide across files.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


NON_GT_RE = re.compile(r"^(\d+)\.json\.gz$")
GT_RE = re.compile(r"^gt_path_(\d+)\.json\.gz$")


def _load_json_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _dump_json_gz(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def _sorted_files(data_dir: Path) -> Tuple[List[Path], List[Path]]:
    non_gt: List[Tuple[int, Path]] = []
    gt: List[Tuple[int, Path]] = []

    for p in data_dir.iterdir():
        if not p.is_file():
            continue
        m = NON_GT_RE.match(p.name)
        if m:
            non_gt.append((int(m.group(1)), p))
            continue
        m = GT_RE.match(p.name)
        if m:
            gt.append((int(m.group(1)), p))
            continue

    non_gt_sorted = [p for _, p in sorted(non_gt, key=lambda x: x[0])]
    gt_sorted = [p for _, p in sorted(gt, key=lambda x: x[0])]
    return non_gt_sorted, gt_sorted


def merge_non_gt(files: List[Path]) -> Dict[str, Any]:
    merged_episodes: List[dict] = []
    seen_episode_ids: set[int] = set()

    for path in files:
        obj = _load_json_gz(path)
        if not isinstance(obj, dict) or "episodes" not in obj:
            raise ValueError(f"Non-GT file {path} is not a dict with an 'episodes' key")
        episodes = obj["episodes"]
        if not isinstance(episodes, list):
            raise ValueError(f"Non-GT file {path} has non-list 'episodes'")

        for ep in episodes:
            if not isinstance(ep, dict) or "episode_id" not in ep:
                raise ValueError(f"Non-GT file {path} contains an episode without 'episode_id'")
            episode_id = ep["episode_id"]
            if not isinstance(episode_id, int):
                raise ValueError(f"Non-GT file {path} has non-int episode_id={episode_id!r}")
            if episode_id in seen_episode_ids:
                raise ValueError(f"Duplicate episode_id {episode_id} found while merging (file={path})")
            seen_episode_ids.add(episode_id)
            merged_episodes.append(ep)

    return {"episodes": merged_episodes}


def merge_gt(files: List[Path]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}

    for path in files:
        obj = _load_json_gz(path)
        if not isinstance(obj, dict):
            raise ValueError(f"GT file {path} is not a JSON object")

        for k, v in obj.items():
            if k in merged:
                raise ValueError(f"Duplicate GT key '{k}' found while merging (file={path})")
            merged[k] = v

    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Directory containing <num>.json.gz and gt_path_<num>.json.gz",
    )
    parser.add_argument(
        "--out-non-gt",
        type=Path,
        default=None,
        help="Output path for merged non-GT json.gz (default: <data_dir>/merged.json.gz)",
    )
    parser.add_argument(
        "--out-gt",
        type=Path,
        default=None,
        help="Output path for merged GT json.gz (default: <data_dir>/gt_path_merged.json.gz)",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    out_non_gt: Path = args.out_non_gt or (data_dir / "merged.json.gz")
    out_gt: Path = args.out_gt or (data_dir / "gt_path_merged.json.gz")

    non_gt_files, gt_files = _sorted_files(data_dir)

    if not non_gt_files:
        raise SystemExit(f"No non-GT files matching <num>.json.gz found in {data_dir}")
    if not gt_files:
        raise SystemExit(f"No GT files matching gt_path_<num>.json.gz found in {data_dir}")

    merged_non_gt = merge_non_gt(non_gt_files)
    merged_gt = merge_gt(gt_files)

    _dump_json_gz(out_non_gt, merged_non_gt)
    _dump_json_gz(out_gt, merged_gt)

    print(f"Merged non-GT: {len(non_gt_files)} files -> {out_non_gt} (episodes={len(merged_non_gt['episodes'])})")
    print(f"Merged GT:     {len(gt_files)} files -> {out_gt} (keys={len(merged_gt)})")


if __name__ == "__main__":
    main()
