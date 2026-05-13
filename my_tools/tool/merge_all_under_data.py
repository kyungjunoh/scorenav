#!/usr/bin/env python3
"""Recursively merge all `<num>.json.gz` and `gt_path_<num>.json.gz` under a data directory.

Uses functions from `merge_gt_and_data.py` to ensure consistent validation.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

from merge_gt_and_data import NON_GT_RE, GT_RE, merge_non_gt, merge_gt, _dump_json_gz


def collect_files_recursive(data_dir: Path) -> tuple[list[Path], list[Path]]:
    non_gt: List[tuple[int, Path]] = []
    gt: List[tuple[int, Path]] = []

    for p in data_dir.rglob("*.json.gz"):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path, help="Base directory to search recursively")
    parser.add_argument(
        "--out-non-gt",
        type=Path,
        default=None,
        help="Output path for merged non-GT json.gz (default: <data_dir>/merged_all.json.gz)",
    )
    parser.add_argument(
        "--out-gt",
        type=Path,
        default=None,
        help="Output path for merged GT json.gz (default: <data_dir>/gt_path_merged_all.json.gz)",
    )
    args = parser.parse_args()

    base: Path = args.data_dir
    out_non_gt = args.out_non_gt or (base / "merged_all.json.gz")
    out_gt = args.out_gt or (base / "gt_path_merged_all.json.gz")

    non_gt_files, gt_files = collect_files_recursive(base)

    if not non_gt_files:
        raise SystemExit(f"No non-GT files matching <num>.json.gz found under {base}")
    if not gt_files:
        raise SystemExit(f"No GT files matching gt_path_<num>.json.gz found under {base}")

    merged_non_gt = merge_non_gt(non_gt_files)
    merged_gt = merge_gt(gt_files)

    _dump_json_gz(out_non_gt, merged_non_gt)
    _dump_json_gz(out_gt, merged_gt)

    print(f"Merged non-GT: {len(non_gt_files)} files -> {out_non_gt} (episodes={len(merged_non_gt['episodes'])})")
    print(f"Merged GT:     {len(gt_files)} files -> {out_gt} (keys={len(merged_gt)})")


if __name__ == "__main__":
    main()
