"""
Score how closely an agent follows the GT path and reaches the goal
from a top-down-map-only navigation video using Qwen3-VL.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

# ─── Config ───────────────────────────────────────────────────────────────────
EVAL_MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct-FP8"
DEFAULT_NUM_FRAMES = 48

# Change only these globals for your usual runs.
RUN_MODE = "batch"  # "batch" or "single"
TARGET_VIDEO_DIR = "/data/kyungjun/VLN/ETP-R1/data/logs/video/new/release_r2r_grpo_val_unseen"
# TARGET_VIDEO_PATH = (
#     "/data/kyungjun/VLN/ETP-R1/data/logs/video/new/"
#     "release_r2r_grpo_val_unseen/2azQ1b91cZZ-10-topdown-SPL0.00.mp4"
# )
TARGET_OUTPUT_JSON = (
    "/data/kyungjun/VLN/ETP-R1/my_tools/tool/topdown_path_scores.json"
)
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert evaluator for top-down navigation videos.

You will see sampled frames from a video that only contains a top-down map.
Important visual semantics:
- A red line is the GT path.
- A red dot is the goal.
- Another moving path/marker corresponds to the agent trajectory and current position.

Your task is to judge how well the agent followed the GT path and reached the goal.

Scoring rubric:
1 = The agent clearly does not follow the GT path and finishes far from the goal.
2 = The agent briefly overlaps or starts near the GT path, but mostly diverges and finishes far from the goal.
3 = The agent follows some early or partial portion of the GT path, but deviates significantly or stops only moderately close to the goal.
4 = The agent follows the GT path well with limited deviation and stops very close to the goal, or reaches the goal with a slightly imperfect route.
5 = The agent closely tracks the GT path throughout and clearly reaches or nearly exactly reaches the goal.

Instructions:
1. Compare the agent trajectory against the red GT path over time.
2. Check whether the final agent position reaches or nearly reaches the red goal dot.
3. Consider both path fidelity and final goal proximity.
4. Be conservative. If the video is ambiguous, choose the lower plausible score.

Respond exactly in this format:
Score: <1-5 integer>
Reason: <short explanation focused on path overlap, deviation points, and final distance to the goal>"""

USER_PROMPT = """These are sampled frames from a top-down navigation video.

Please evaluate:
- How much the agent trajectory follows the red GT path.
- Whether the agent ends at or near the red goal dot.

Return only:
Score: <1-5 integer>
Reason: <short explanation>"""


_model = None
_processor = None


def load_model(model_name: str = EVAL_MODEL_NAME):
    global _model, _processor
    if _model is not None:
        return _model, _processor

    print(f"[INFO] Loading model: {model_name} ...")
    print(f"[INFO] Available GPUs: {torch.cuda.device_count()}")
    _model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        max_memory={i: "24GB" for i in range(torch.cuda.device_count())},
    ).eval()

    visual_converted = False
    for attr_path in ["visual", "model.visual"]:
        try:
            obj = _model
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            parent = _model
            parts = attr_path.split(".")
            for attr in parts[:-1]:
                parent = getattr(parent, attr)
            setattr(parent, parts[-1], obj.to(torch.bfloat16))
            print(f"[INFO] Vision encoder ({attr_path}) converted to BF16")
            visual_converted = True
            break
        except AttributeError:
            continue

    if not visual_converted:
        print("[WARN] Could not find visual encoder attribute.")

    _processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    print("[INFO] Model loaded.")
    return _model, _processor


def extract_frames(video_path: str, num_frames: int = DEFAULT_NUM_FRAMES) -> list[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise RuntimeError(f"Video has no frames: {video_path}")

    indices = sorted(
        set(int(i * (total_frames - 1) / max(num_frames - 1, 1)) for i in range(num_frames))
    )

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    cap.release()
    print(f"[INFO] Extracted {len(frames)} frames (out of {total_frames}) from: {video_path}")
    return frames


def build_messages(frames: list[Image.Image]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [{"type": "image", "image": frame} for frame in frames]
            + [{"type": "text", "text": USER_PROMPT}],
        },
    ]


def run_inference(messages: list[dict], model, processor) -> str:
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=192,
            do_sample=False,
        )

    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0].strip()


def parse_score(raw_answer: str) -> tuple[int | None, str]:
    score = None
    reason = ""

    score_match = re.search(r"score\s*:\s*([1-5])\b", raw_answer, flags=re.IGNORECASE)
    if score_match:
        score = int(score_match.group(1))

    reason_match = re.search(r"reason\s*:\s*(.+)", raw_answer, flags=re.IGNORECASE | re.DOTALL)
    if reason_match:
        reason = reason_match.group(1).strip()

    if score is None:
        loose_digit = re.search(r"\b([1-5])\b", raw_answer)
        if loose_digit:
            score = int(loose_digit.group(1))

    return score, reason


def evaluate_video(
    video_path: str,
    model_name: str = EVAL_MODEL_NAME,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> dict:
    model, processor = load_model(model_name)
    frames = extract_frames(video_path, num_frames=num_frames)
    messages = build_messages(frames)
    raw = run_inference(messages, model, processor)
    print(f"[INFO] Raw model output:\n{raw}")

    score, reason = parse_score(raw)
    if score is None:
        raise RuntimeError(f"Could not parse score from model output: {raw}")

    return {
        "video_path": video_path,
        "model": model_name,
        "num_frames": len(frames),
        "score": score,
        "reason": reason,
        "raw_output": raw,
    }


def parse_video_filename(video_name: str) -> dict:
    stem = Path(video_name).stem
    match = re.match(r"^(.+?)-(\d+)-topdown-SPL([0-9.]+)$", stem, flags=re.IGNORECASE)
    if not match:
        return {
            "scan_id": None,
            "episode_id": None,
            "spl": None,
        }
    return {
        "scan_id": match.group(1),
        "episode_id": int(match.group(2)),
        "spl": float(match.group(3)),
    }


def evaluate_directory(
    video_dir: str,
    output_json: str,
    model_name: str = EVAL_MODEL_NAME,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> dict:
    video_dir_path = Path(video_dir)
    if not video_dir_path.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    videos = sorted(video_dir_path.rglob("*.mp4"))
    if not videos:
        raise RuntimeError(f"No .mp4 files found under: {video_dir}")

    output_path = Path(output_json)
    results = {}
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        print(f"[INFO] Loaded {len(results)} existing results from: {output_path}")

    pending_videos = [video for video in videos if str(video) not in results]
    print(
        f"[INFO] Found {len(videos)} videos | "
        f"{len(videos) - len(pending_videos)} already done | "
        f"{len(pending_videos)} to evaluate"
    )

    pbar = tqdm(pending_videos, desc="Topdown scoring", unit="video", dynamic_ncols=True)
    elapsed_times = []

    for video_path in pbar:
        key = str(video_path)
        meta = parse_video_filename(video_path.name)
        start_time = time.time()

        try:
            result = evaluate_video(
                video_path=key,
                model_name=model_name,
                num_frames=num_frames,
            )
            elapsed = time.time() - start_time
            elapsed_times.append(elapsed)

            results[key] = {
                "video": video_path.name,
                "relative_path": str(video_path.relative_to(video_dir_path)),
                **meta,
                "score": result["score"],
                "reason": result["reason"],
                "raw_output": result["raw_output"],
                "elapsed_sec": round(elapsed, 1),
            }

            avg_elapsed = sum(elapsed_times) / len(elapsed_times)
            remaining = len(pending_videos) - len(elapsed_times)
            eta_sec = avg_elapsed * remaining
            pbar.set_postfix(
                score=result["score"],
                avg=f"{avg_elapsed:.1f}s",
                eta=time.strftime("%H:%M:%S", time.gmtime(eta_sec)),
            )
            tqdm.write(
                f"[{video_path.name}] score={result['score']} | "
                f"SPL={meta['spl']} | {elapsed:.1f}s"
            )
            if result["reason"]:
                tqdm.write(f"  Reason: {result['reason']}")
        except Exception as exc:
            results[key] = {
                "video": video_path.name,
                "relative_path": str(video_path.relative_to(video_dir_path)),
                **meta,
                "score": None,
                "reason": str(exc),
                "raw_output": "",
                "elapsed_sec": 0,
                "status": "error",
            }
            tqdm.write(f"[ERROR] {video_path.name}: {exc}", file=sys.stderr)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    pbar.close()
    print(f"[INFO] Saved batch results to: {output_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Score a top-down navigation video with Qwen3-VL on a 1-5 scale."
    )
    parser.add_argument(
        "video_path",
        nargs="?",
        default=None,
        help="Optional single-video override. If omitted, the global config at the top of this file is used.",
    )
    parser.add_argument(
        "--video-dir",
        default=None,
        help="Optional batch directory override. If omitted, the global config at the top of this file is used.",
    )
    parser.add_argument(
        "--model",
        default=EVAL_MODEL_NAME,
        help=f"HuggingFace model name (default: {EVAL_MODEL_NAME})",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=DEFAULT_NUM_FRAMES,
        help=f"Number of sampled frames (default: {DEFAULT_NUM_FRAMES})",
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional path to save a single-video result as JSON.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional batch output JSON override. If omitted, the global config at the top of this file is used.",
    )
    args = parser.parse_args()

    run_mode = "single" if args.video_path else RUN_MODE

    if run_mode == "single":
        resolved_video_path = args.video_path or TARGET_VIDEO_PATH
        video_path = Path(resolved_video_path)
        if not video_path.exists():
            print(f"[ERROR] Video file not found: {video_path}", file=sys.stderr)
            sys.exit(1)

        print(f"[INFO] Video     : {video_path}")
        print(f"[INFO] Model     : {args.model}")
        print(f"[INFO] Num frames: {args.num_frames}")
        print()

        result = evaluate_video(
            video_path=str(video_path),
            model_name=args.model,
            num_frames=args.num_frames,
        )

        print(f"\n{'=' * 40}")
        print(f"  SCORE  : {result['score']}")
        if result["reason"]:
            print(f"  REASON : {result['reason']}")
        print(f"{'=' * 40}")

        if args.save_json:
            output_path = Path(args.save_json)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"[INFO] Saved JSON to: {output_path}")
        return

    resolved_video_dir = args.video_dir or TARGET_VIDEO_DIR
    resolved_output_json = args.output_json or TARGET_OUTPUT_JSON
    print(f"[INFO] Batch mode")
    print(f"[INFO] Video dir : {resolved_video_dir}")
    print(f"[INFO] Output    : {resolved_output_json}")
    print(f"[INFO] Model     : {args.model}")
    print(f"[INFO] Num frames: {args.num_frames}")
    print()

    evaluate_directory(
        video_dir=resolved_video_dir,
        output_json=resolved_output_json,
        model_name=args.model,
        num_frames=args.num_frames,
    )


if __name__ == "__main__":
    main()
