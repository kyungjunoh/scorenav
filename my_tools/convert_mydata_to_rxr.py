#!/usr/bin/env python3
"""Convert custom R2R-like merged files into RxR-VLNCE-style guide/guide_gt.

Default I/O targets your workspace paths:
- /data/kyungjun/my_data/merged_easy.json.gz      -> converted_val_unseen_guide.json.gz
- /data/kyungjun/my_data/gt_path_merged_easy.json.gz -> converted_val_unseen_guide_gt.json.gz

The RxR loader in `habitat_extensions/task.py` requires:
- episode.episode_id as a string (important for EPISODES_ALLOWED filtering)
- instruction.instruction_text (not-none validator)
- instruction.language (used for language filtering; often '*' in configs but safe to fill)
- instruction.instruction_id (used by some trainers for prediction indexing)

This script preserves existing fields and only fills missing RxR-required keys.
"""

from __future__ import annotations

import argparse
import gzip
import json
from typing import Any, Dict, List, Tuple


def _read_json_gz(path: str) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _write_json_gz(path: str, obj: Any) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def _coerce_episode_to_rxr(
    ep: Dict[str, Any],
    *,
    default_language: str,
    default_annotator_id: str,
    default_edit_distance: float,
    default_role: str,
) -> Dict[str, Any]:
    if "episode_id" not in ep:
        raise KeyError("episode is missing 'episode_id'")

    ep_id_str = str(ep["episode_id"])
    ep["episode_id"] = ep_id_str

    if "trajectory_id" in ep and ep["trajectory_id"] is not None:
        ep["trajectory_id"] = str(ep["trajectory_id"])

    info = ep.get("info")
    if info is None or not isinstance(info, dict):
        info = {}
        ep["info"] = info
    info.setdefault("role", default_role)

    ins = ep.get("instruction")
    if ins is None or not isinstance(ins, dict):
        raise TypeError(
            "episode['instruction'] must be a dict containing at least 'instruction_text'"
        )

    if "instruction_text" not in ins or ins["instruction_text"] in (None, ""):
        raise KeyError(
            f"episode {ep_id_str} has missing/empty instruction.instruction_text"
        )

    if "instruction_id" not in ins or ins["instruction_id"] in (None, ""):
        ins["instruction_id"] = ep_id_str
    else:
        ins["instruction_id"] = str(ins["instruction_id"])

    if "language" not in ins or ins["language"] in (None, ""):
        ins["language"] = default_language

    if "annotator_id" not in ins or ins["annotator_id"] in (None, ""):
        ins["annotator_id"] = default_annotator_id
    else:
        ins["annotator_id"] = str(ins["annotator_id"])

    if "edit_distance" not in ins or ins["edit_distance"] is None:
        ins["edit_distance"] = float(default_edit_distance)

    # Keep existing instruction_tokens if provided; otherwise add an empty list.
    if "instruction_tokens" not in ins or ins["instruction_tokens"] is None:
        ins["instruction_tokens"] = []

    return ep


def _validate_episode_ids_match_gt(
    episodes: List[Dict[str, Any]], gt: Dict[str, Any]
) -> Tuple[int, int, int]:
    episode_ids = [str(ep.get("episode_id")) for ep in episodes]
    unique_episode_ids = set(episode_ids)
    gt_ids = set(gt.keys())

    missing_in_gt = unique_episode_ids - gt_ids
    extra_in_gt = gt_ids - unique_episode_ids
    dup_count = len(episode_ids) - len(unique_episode_ids)

    return len(missing_in_gt), len(extra_in_gt), dup_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes_in",
        default="/data/kyungjun/my_data/merged_easy.json.gz",
        help="Input guide episodes .json.gz",
    )
    parser.add_argument(
        "--gt_in",
        default="/data/kyungjun/my_data/gt_path_merged_easy.json.gz",
        help="Input guide_gt dict .json.gz",
    )
    parser.add_argument(
        "--episodes_out",
        default="/data/kyungjun/my_data/converted_val_unseen_guide.json.gz",
        help="Output RxR-style guide .json.gz",
    )
    parser.add_argument(
        "--gt_out",
        default="/data/kyungjun/my_data/converted_val_unseen_guide_gt.json.gz",
        help="Output RxR-style guide_gt .json.gz",
    )
    parser.add_argument("--default_language", default="en-US")
    parser.add_argument("--default_annotator_id", default="0")
    parser.add_argument("--default_edit_distance", type=float, default=0.0)
    parser.add_argument("--default_role", default="guide")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if episode IDs don't exactly match guide_gt keys.",
    )
    args = parser.parse_args()

    episodes_obj = _read_json_gz(args.episodes_in)
    if not isinstance(episodes_obj, dict) or "episodes" not in episodes_obj:
        raise TypeError("episodes input must be a JSON object with key 'episodes'")

    gt_obj = _read_json_gz(args.gt_in)
    if not isinstance(gt_obj, dict):
        raise TypeError("gt input must be a JSON object (dict episode_id -> path)")

    episodes = episodes_obj["episodes"]
    if not isinstance(episodes, list):
        raise TypeError("episodes_obj['episodes'] must be a list")

    converted_episodes: List[Dict[str, Any]] = []
    for ep in episodes:
        if not isinstance(ep, dict):
            raise TypeError("each episode must be a dict")
        converted_episodes.append(
            _coerce_episode_to_rxr(
                ep,
                default_language=args.default_language,
                default_annotator_id=args.default_annotator_id,
                default_edit_distance=args.default_edit_distance,
                default_role=args.default_role,
            )
        )

    missing_in_gt, extra_in_gt, dup_count = _validate_episode_ids_match_gt(
        converted_episodes, gt_obj
    )

    print(
        "Episode/GT consistency:",
        {
            "episodes": len(converted_episodes),
            "gt_keys": len(gt_obj),
            "missing_in_gt": missing_in_gt,
            "extra_in_gt": extra_in_gt,
            "duplicate_episode_id_count": dup_count,
        },
    )

    if args.strict and (missing_in_gt != 0 or extra_in_gt != 0 or dup_count != 0):
        raise RuntimeError(
            "Episode IDs and guide_gt keys mismatch (or duplicate episode_id). "
            "Re-run without --strict to still write outputs for debugging."
        )

    _write_json_gz(args.episodes_out, {"episodes": converted_episodes})
    _write_json_gz(args.gt_out, gt_obj)

    print("Wrote:")
    print(" -", args.episodes_out)
    print(" -", args.gt_out)


if __name__ == "__main__":
    main()
