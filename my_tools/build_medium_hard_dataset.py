#!/usr/bin/env python3
"""Create medium/hard VLN episodes from an easy-only dataset.

Input schema is preserved as-is:
{
  "episodes": [
    {
      "episode_id": 1,
      "trajectory_id": 15,
      "scene_id": "...",
      "start_position": [...],
      "start_rotation": [...],
      "info": {...},
      "goals": [...],
      "instruction": {
        "instruction_text": "...",
        "instruction_tokens": [...]
      },
      "reference_path": [...]
    }
  ]
}

The current dataset appears to contain easy episodes only, with episode ids
like 1, 4, 7, ... . This script creates:
  easy_id + 1 -> medium
  easy_id + 2 -> hard

The medium/hard prompts are tuned for VLNCE-style instruction rewriting.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, XLMRobertaTokenizer


Episode = Dict[str, Any]
Dataset = Dict[str, Any]

DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-32B-Instruct"

DEFAULT_MEDIUM_PROMPT = """Rewrite the instruction to be 'Medium' difficulty.
1. Remove all explicit micro-actions (e.g., 'turn left', 'turn right', 'stop', 'go straight').
2. Describe the path chronologically as a sequence of spatial transitions using rooms, zones, and relative positions of landmarks.
3. Keep the natural tone of a human giving a high-level route summary.
4. Keep it grounded in the same path and landmarks as the original instruction.
5. Make it sound like a VLNCE instruction: concise, natural, and navigable.
Example Transformation:
- Easy: "Exit the bedroom and turn left. Enter the kitchen and pass through it... Walk between the island and the couch..."
- Medium: "Leave the bedroom and walk all the way through the kitchen to the sitting room. Walk between the island and the couch..." """

DEFAULT_HARD_PROMPT = """Rewrite the instruction to be 'Hard' difficulty using 'Structural Inversion' (Goal-first, Route-as-constraint).
1. DO NOT simply use difficult vocabulary.
2. First, explicitly state the final destination.
3. Then, describe the intermediate path as a necessary detour/constraint to reach that destination. (e.g., "by first passing through...", "To get there, cut through...")
4. Remove all turn-by-turn micro-actions.
5. The language must sound natural but strictly enforce the full detour so the agent cannot take a shortcut.
6. Keep it grounded in the same path and landmarks as the original instruction.
7. Make it sound like a VLNCE instruction: concise, natural, and navigable.
Example Transformation:
- Easy: "Exit the bedroom and turn left. Enter the kitchen and pass through it... pass the black couch, and stop."
- Hard: "Make your way to the spot just past the black couch. To get there from the bedroom, cut through the kitchen and walk exactly between the island and the couch." """


def load_json_gz(path: Path) -> Dataset:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json_gz(data: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)


def build_gt_path_variant(
    gt_data: Dict[str, Any],
    difficulty_offset: int,
    source_episode_ids: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    allowed_ids = set(source_episode_ids) if source_episode_ids is not None else None
    new_gt_data: Dict[str, Any] = {}
    for episode_id_str, payload in gt_data.items():
        episode_id = int(episode_id_str)
        if allowed_ids is not None and episode_id not in allowed_ids:
            continue
        new_episode_id = episode_id + difficulty_offset
        new_gt_data[str(new_episode_id)] = copy.deepcopy(payload)
    return new_gt_data


def load_tokenizer() -> XLMRobertaTokenizer:
    return XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")


def encode_instruction(tokenizer: XLMRobertaTokenizer, text: str) -> List[int]:
    return tokenizer.encode(text, add_special_tokens=True)


def extract_instruction_text(episode: Episode) -> str:
    instruction = episode.get("instruction") or {}
    if isinstance(instruction, dict):
        return (instruction.get("instruction_text") or "").strip()
    return str(instruction).strip()


def replace_instruction(episode: Episode, new_text: str, tokenizer: XLMRobertaTokenizer) -> None:
    instruction = copy.deepcopy(episode.get("instruction") or {})
    instruction["instruction_text"] = new_text
    instruction["instruction_tokens"] = encode_instruction(tokenizer, new_text)
    episode["instruction"] = instruction


def infer_easy_episodes(episodes: Iterable[Episode]) -> List[Episode]:
    easy_eps = []
    for ep in episodes:
        try:
            episode_id = int(ep["episode_id"])
        except Exception:
            continue
        if episode_id % 3 == 1:
            easy_eps.append(ep)
    return easy_eps


def find_non_easy_episode_ids(episodes: Iterable[Episode]) -> List[int]:
    bad_ids = []
    for ep in episodes:
        try:
            episode_id = int(ep["episode_id"])
        except Exception:
            continue
        if episode_id % 3 != 1:
            bad_ids.append(episode_id)
    return bad_ids


@dataclass
class RewriteRequest:
    difficulty: str
    difficulty_offset: int
    original_instruction: str
    episode: Episode
    criteria_text: str


class BaseInstructionGenerator:
    """Interface for any instruction rewriter."""

    def rewrite_instruction(self, request: RewriteRequest) -> str:
        raise NotImplementedError


class TemplateInstructionGenerator(BaseInstructionGenerator):
    """Fallback generator for structure testing without a heavy LLM."""

    def rewrite_instruction(self, request: RewriteRequest) -> str:
        criteria = request.criteria_text.strip() or f"<ADD {request.difficulty.upper()} CRITERIA HERE>"
        return (
            f"[{request.difficulty.upper()} PLACEHOLDER] "
            f"Original: {request.original_instruction} "
            f"Criteria: {criteria}"
        )


class QwenInstructionGenerator(BaseInstructionGenerator):
    """Transformers-based instruction rewriter using Qwen2.5-32B-Instruct."""

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )

    def build_messages(self, request: RewriteRequest) -> List[Dict[str, str]]:
        episode_meta = {
            "episode_id": request.episode.get("episode_id"),
            "trajectory_id": request.episode.get("trajectory_id"),
            "scene_id": request.episode.get("scene_id"),
            "start_position": request.episode.get("start_position"),
            "goal_count": len(request.episode.get("goals") or []),
            "reference_path_len": len(request.episode.get("reference_path") or []),
        }
        system_prompt = (
            "You are an expert writer for VLNCE embodied navigation instructions.\n"
            "Rewrite the instruction only.\n"
            "Return a single natural instruction paragraph.\n"
            "Do not return JSON, notes, bullet points, labels, or explanations.\n"
            "Keep the route faithful to the original path and landmarks.\n"
            "Do not invent new objects or rooms."
        )
        user_prompt = (
            f"Target difficulty: {request.difficulty}\n\n"
            f"Rewrite rules:\n{request.criteria_text}\n\n"
            f"Original instruction:\n{request.original_instruction}\n\n"
            f"Episode metadata:\n{json.dumps(episode_meta, ensure_ascii=False)}\n\n"
            "Return only the rewritten instruction text."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def rewrite_instruction(self, request: RewriteRequest) -> str:
        prompt = self.tokenizer.apply_chat_template(
            self.build_messages(request),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                top_p=0.95,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if not text:
            raise ValueError("Qwen returned empty content.")
        return normalize_instruction_output(text)


def normalize_instruction_output(text: str) -> str:
    cleaned = " ".join((text or "").strip().split())
    for prefix in [
        "Medium:",
        "Hard:",
        "Rewritten instruction:",
        "Instruction:",
    ]:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    return cleaned


def build_output_episode(
    base_episode: Episode,
    difficulty: str,
    difficulty_offset: int,
    generator: BaseInstructionGenerator,
    tokenizer: XLMRobertaTokenizer,
    criteria_text: str,
) -> Episode:
    new_episode = copy.deepcopy(base_episode)
    original_instruction = extract_instruction_text(base_episode)
    request = RewriteRequest(
        difficulty=difficulty,
        difficulty_offset=difficulty_offset,
        original_instruction=original_instruction,
        episode=base_episode,
        criteria_text=criteria_text,
    )
    rewritten_instruction = generator.rewrite_instruction(request)
    replace_instruction(new_episode, rewritten_instruction, tokenizer)
    new_episode["episode_id"] = int(base_episode["episode_id"]) + difficulty_offset
    return new_episode


def build_dataset_variant(
    input_data: Dataset,
    difficulty: str,
    difficulty_offset: int,
    generator: BaseInstructionGenerator,
    tokenizer: XLMRobertaTokenizer,
    criteria_text: str,
    limit: Optional[int] = None,
) -> Dataset:
    easy_episodes = infer_easy_episodes(input_data.get("episodes", []))
    if limit is not None:
        easy_episodes = easy_episodes[:limit]

    new_data = copy.deepcopy(input_data)
    new_data["episodes"] = []

    for easy_episode in tqdm(
        easy_episodes,
        desc=f"Building {difficulty}",
        unit="episode",
    ):
        new_episode = build_output_episode(
            base_episode=easy_episode,
            difficulty=difficulty,
            difficulty_offset=difficulty_offset,
            generator=generator,
            tokenizer=tokenizer,
            criteria_text=criteria_text,
        )
        new_data["episodes"].append(new_episode)

    return new_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create medium/hard instruction datasets from easy-only merged_all.json.gz"
    )
    parser.add_argument(
        "--input",
        default="/data/kyungjun/VLN/ETP-R1/my_tools/data/merged_all.json.gz",
        help="Path to the easy dataset (.json.gz).",
    )
    parser.add_argument(
        "--output-dir",
        default="/data/kyungjun/VLN/ETP-R1/my_tools/data",
        help="Directory where medium/hard datasets will be saved.",
    )
    parser.add_argument(
        "--gt-path-input",
        default="/data/kyungjun/VLN/ETP-R1/my_tools/data/gt_path_merged_all.json.gz",
        help="Path to the gt_path easy dataset (.json.gz).",
    )
    parser.add_argument(
        "--generator",
        choices=["template", "qwen"],
        default="qwen",
        help="Instruction generation backend.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_QWEN_MODEL,
        help="Hugging Face model name used when --generator qwen.",
    )
    parser.add_argument(
        "--medium-criteria",
        default=DEFAULT_MEDIUM_PROMPT,
        help="Prompt text for medium difficulty rewriting.",
    )
    parser.add_argument(
        "--hard-criteria",
        default=DEFAULT_HARD_PROMPT,
        help="Prompt text for hard difficulty rewriting.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=160,
        help="Maximum number of generated tokens per rewritten instruction.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Qwen generation. Use 0.0 for deterministic rewriting.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N easy episodes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print a few examples without writing output files.",
    )
    return parser.parse_args()


def build_generator(
    name: str,
    model: str,
    max_new_tokens: int,
    temperature: float,
) -> BaseInstructionGenerator:
    if name == "template":
        return TemplateInstructionGenerator()
    if name == "qwen":
        return QwenInstructionGenerator(
            model_name=model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported generator: {name}")


def preview_examples(data: Dataset, tokenizer: XLMRobertaTokenizer, generator: BaseInstructionGenerator, args: argparse.Namespace) -> None:
    easy_episodes = infer_easy_episodes(data.get("episodes", []))[:3]
    for easy_episode in easy_episodes:
        original = extract_instruction_text(easy_episode)
        print("=" * 80)
        print(f"easy episode_id={easy_episode['episode_id']}")
        print(f"original: {original}")
        for difficulty, offset, criteria in [
            ("medium", 1, args.medium_criteria),
            ("hard", 2, args.hard_criteria),
        ]:
            rewritten = build_output_episode(
                base_episode=easy_episode,
                difficulty=difficulty,
                difficulty_offset=offset,
                generator=generator,
                tokenizer=tokenizer,
                criteria_text=criteria,
            )
            print(f"{difficulty} episode_id={rewritten['episode_id']}")
            print(f"{difficulty} text: {rewritten['instruction']['instruction_text']}")
            print(f"{difficulty} tokens[:12]: {rewritten['instruction']['instruction_tokens'][:12]}")


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    gt_path_input = Path(args.gt_path_input)

    data = load_json_gz(input_path)
    if "episodes" not in data:
        raise KeyError(f"'episodes' key not found in {input_path}")

    gt_path_data = load_json_gz(gt_path_input)
    if not isinstance(gt_path_data, dict):
        raise TypeError(f"gt_path data must be a dict keyed by episode_id: {gt_path_input}")

    tokenizer = load_tokenizer()
    generator = build_generator(
        args.generator,
        args.model,
        args.max_new_tokens,
        args.temperature,
    )

    selected_easy_episodes = infer_easy_episodes(data.get("episodes", []))
    if args.limit is not None:
        selected_easy_episodes = selected_easy_episodes[:args.limit]
    selected_easy_ids = [int(ep["episode_id"]) for ep in selected_easy_episodes]

    easy_count = len(infer_easy_episodes(data.get("episodes", [])))
    non_easy_ids = find_non_easy_episode_ids(data.get("episodes", []))
    print(f"Loaded: {input_path}")
    print(f"Detected easy episodes (episode_id % 3 == 1): {easy_count}")
    print(f"Selected easy episodes to process: {len(selected_easy_ids)}")
    if non_easy_ids:
        print(f"Warning: skipped non-easy episode ids: {non_easy_ids[:10]}")
    print(f"Generator: {args.generator}")

    if args.dry_run:
        preview_examples(data, tokenizer, generator, args)
        return

    medium_data = build_dataset_variant(
        input_data=data,
        difficulty="medium",
        difficulty_offset=1,
        generator=generator,
        tokenizer=tokenizer,
        criteria_text=args.medium_criteria,
        limit=args.limit,
    )
    hard_data = build_dataset_variant(
        input_data=data,
        difficulty="hard",
        difficulty_offset=2,
        generator=generator,
        tokenizer=tokenizer,
        criteria_text=args.hard_criteria,
        limit=args.limit,
    )

    medium_path = output_dir / "merged_medium.json.gz"
    hard_path = output_dir / "merged_hard.json.gz"
    gt_medium_path = output_dir / "gt_path_merged_medium.json.gz"
    gt_hard_path = output_dir / "gt_path_merged_hard.json.gz"

    gt_medium_data = build_gt_path_variant(
        gt_path_data,
        difficulty_offset=1,
        source_episode_ids=selected_easy_ids,
    )
    gt_hard_data = build_gt_path_variant(
        gt_path_data,
        difficulty_offset=2,
        source_episode_ids=selected_easy_ids,
    )

    write_json_gz(medium_data, medium_path)
    write_json_gz(hard_data, hard_path)
    write_json_gz(gt_medium_data, gt_medium_path)
    write_json_gz(gt_hard_data, gt_hard_path)

    print(f"Saved medium: {medium_path} ({len(medium_data['episodes'])} episodes)")
    print(f"Saved hard:   {hard_path} ({len(hard_data['episodes'])} episodes)")
    print(f"Saved gt medium: {gt_medium_path} ({len(gt_medium_data)} keys)")
    print(f"Saved gt hard:   {gt_hard_path} ({len(gt_hard_data)} keys)")


if __name__ == "__main__":
    main()
