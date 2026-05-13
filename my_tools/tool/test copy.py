"""
VLN Agent Evaluation using Qwen3-VL
- Left side of the video: agent's panorama view
- Right side of the video: top-down map showing agent trajectory
- Bottom area: instruction text
Evaluates whether the agent satisfies the given instruction.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

# ─── Config ───────────────────────────────────────────────────────────────────
EVAL_MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct-FP8"
DEFAULT_NUM_FRAMES = 64        # number of frames to sample from the video
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert evaluator for Vision-Language Navigation (VLN) agents.
You will be given a series of video frames. Each frame is structured as follows:
- LEFT HALF: The agent's panoramic view at each timestep — use this to obtain visual observations (what objects, landmarks, rooms, or scenes the agent is seeing)
- RIGHT HALF: A top-down map — use this to understand how the agent moved (its path and trajectory through the environment)
- BOTTOM AREA of the frame: The navigation instruction the agent should follow

Evaluation approach:
1. From the panoramic view (left), gather visual evidence: what did the agent see at each step? Which landmarks, rooms, or objects were visible?
   Pay special attention to whether the agent entered or remained inside a specific room — look for doorways, room transitions, and interior scenes in the panorama.
2. From the top-down map (right), understand the agent's movement: what path did it take? Did it turn, go straight, backtrack?
   Check whether the trajectory on the map shows the agent crossing into a room (entering through a doorway) or stopping outside of it.
   Also estimate the proximity of the agent's final position to the goal described in the instruction — did the agent stop close to the target location, or did it stop far away?
   Cross-reference the agent's stopping point on the map with what is visible in the final panoramic frame to confirm whether the agent is near the intended goal.
3. Compare both against the instruction (bottom): does the combination of what the agent saw, how it moved, whether it entered the right room, and where it stopped align with the instruction?

Respond in the following format:
Verdict: <satisfied or not satisfied>
Reason: <describe what you observed in the panorama and map (specific visual details, movement pattern, room entry, stopping position), then explicitly compare each point against what the instruction required — DO NOT copy or paraphrase the instruction text>"""

USER_PROMPT = """Below are sampled frames from a VLN agent evaluation video.
Each frame contains:
- LEFT: panoramic view — what the agent visually observes at that timestep (landmarks, objects, rooms, scene context)
- RIGHT: top-down map — how the agent moved through the environment (path and trajectory)
- BOTTOM: the navigation instruction the agent was given

Step 1: Look at the panoramic views (left) to understand what the agent visually encountered at each step.
         In particular, check whether the agent entered a room — look for doorways crossed, room interiors appearing in the panorama, or transitions between spaces.
Step 2: Look at the top-down map (right) to understand how the agent moved. Check whether the trajectory shows the agent crossing into a room or stopping just outside it.
         Also estimate how close the agent's final stopping position is to the goal. Cross-reference the final stopping point on the map with the last panoramic frame.
Step 3: Read the instruction (bottom) and judge whether the agent's visual observations, room entry behavior, movement, and final proximity to the goal together satisfy it.

IMPORTANT: Your Reason must compare what you actually observed in the video (specific visual details from the panorama and movement from the map) against what the instruction required. Do NOT copy or paraphrase the instruction. Instead, describe what the agent did visually, then explicitly state whether it matches or contradicts each key requirement in the instruction.

Did the agent satisfy the instruction?"""


# ─── Model loading ────────────────────────────────────────────────────────────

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

    # FP8 vision encoder → BF16 강제 변환 (AssertionError 방지)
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
        print("  Top-level:", [name for name, _ in _model.named_children()])
        try:
            print("  model.*  :", [name for name, _ in _model.model.named_children()])
        except AttributeError:
            pass

    _processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    print("[INFO] Model loaded.")
    return _model, _processor


# ─── Video utils ──────────────────────────────────────────────────────────────

def extract_frames(video_path: str, num_frames: int = DEFAULT_NUM_FRAMES) -> list[Image.Image]:
    """Extract evenly-spaced frames from the video, always including the last frame
    (which shows the complete trajectory on the top-down map)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise RuntimeError(f"Video has no frames: {video_path}")

    # Always include last frame; distribute the rest evenly
    indices = sorted(set(
        [int(i * (total_frames - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
    ))

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # OpenCV BGR → PIL RGB
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(pil)

    cap.release()
    print(f"[INFO] Extracted {len(frames)} frames (out of {total_frames}) from: {video_path}")
    return frames


# ─── Inference ────────────────────────────────────────────────────────────────

def build_messages(frames: list[Image.Image]) -> list[dict]:
    """Build the chat messages with PIL images as vision inputs."""
    image_content = [
        {"type": "image", "image": frame} for frame in frames
    ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": image_content + [{"type": "text", "text": USER_PROMPT}]},
    ]


def run_inference(messages: list[dict], model, processor) -> str:
    """Run Qwen3-VL inference and return the raw text output."""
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
            max_new_tokens=256,
            do_sample=False,
        )

    # Trim input tokens from output
    trimmed = [
        out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0].strip().lower()


def parse_result(raw_answer: str) -> tuple[str, str]:
    """Parse verdict and reason from the model output."""
    verdict = "unknown"
    reason = ""

    for line in raw_answer.splitlines():
        line_lower = line.lower().strip()
        if line_lower.startswith("verdict:"):
            val = line_lower.replace("verdict:", "").strip()
            if "not satisfied" in val or "not_satisfied" in val:
                verdict = "not satisfied"
            elif "satisfied" in val:
                verdict = "satisfied"
        elif line_lower.startswith("reason:"):
            reason = line[line.lower().find("reason:") + len("reason:"):].strip()

    # Fallback: scan full text if structured parsing failed
    if verdict == "unknown":
        if "not satisfied" in raw_answer or "not_satisfied" in raw_answer:
            verdict = "not satisfied"
        elif "satisfied" in raw_answer:
            verdict = "satisfied"

    return verdict, reason


def evaluate_video(
    video_path: str,
    model_name: str = EVAL_MODEL_NAME,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> tuple[str, str]:
    """Full pipeline: extract frames → run model → return (verdict, reason)."""
    model, processor = load_model(model_name)
    frames = extract_frames(video_path, num_frames=num_frames)
    messages = build_messages(frames)
    raw = run_inference(messages, model, processor)
    print(f"[INFO] Raw model output:\n{raw}")
    verdict, reason = parse_result(raw)
    return verdict, reason


# ─── Batch evaluation ─────────────────────────────────────────────────────────

import json
import re
import time
from tqdm import tqdm

DEFAULT_VIDEO_DIR = "/data/kyungjun/VLN/ETP-R1/data/logs/video/release_r2r_grpo_val_unseen"
DEFAULT_OUTPUT_JSON = "/data/kyungjun/VLN/ETP-R1/my_tools/eval_results.json"


def parse_filename(stem: str) -> dict:
    """Extract scan_id, episode_id, spl from filename stem like:
    EU6Fwq7SyZv-1204-nogt-SPL0.00"""
    m = re.match(r"^(.+?)-(\d+)-nogt-SPL([0-9.]+)$", stem)
    if m:
        return {
            "scan_id": m.group(1),
            "episode_id": m.group(2),
            "spl": float(m.group(3)),
        }
    return {"scan_id": stem, "episode_id": stem, "spl": None}


def evaluate_all(
    video_dir: str,
    output_json: str,
    model_name: str = EVAL_MODEL_NAME,
    num_frames: int = DEFAULT_NUM_FRAMES,
):
    video_dir = Path(video_dir)
    output_path = Path(output_json)
    videos = sorted(video_dir.glob("*-nogt-*.mp4"))

    if not videos:
        print(f"[ERROR] No videos found in: {video_dir}", file=sys.stderr)
        sys.exit(1)

    # Load existing results for resume
    results: dict = {}
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        print(f"[INFO] Loaded {len(results)} existing results from {output_path}")

    total = len(videos)
    remaining = [v for v in videos if v.stem not in results]
    done = 0
    skipped = total - len(remaining)

    print(f"[INFO] {total} total videos | {skipped} already done | {len(remaining)} to evaluate")

    pbar = tqdm(remaining, desc="Evaluating", unit="video", dynamic_ncols=True)
    elapsed_times = []

    for video_path in pbar:
        key = video_path.stem
        meta = parse_filename(key)

        try:
            t0 = time.time()
            verdict, reason = evaluate_video(
                video_path=str(video_path),
                model_name=model_name,
                num_frames=num_frames,
            )
            elapsed = time.time() - t0
            elapsed_times.append(elapsed)

            results[key] = {
                "video": video_path.name,
                **meta,
                "verdict": verdict,
                "reason": reason,
                "elapsed_sec": round(elapsed, 1),
            }
            done += 1

            # Running stats for tqdm postfix
            satisfied_so_far = sum(1 for v in results.values() if v["verdict"] == "satisfied")
            evaluated_so_far = sum(1 for v in results.values() if v["verdict"] in ("satisfied", "not satisfied"))
            avg_sec = sum(elapsed_times) / len(elapsed_times)
            remaining_count = len(remaining) - done
            eta_sec = avg_sec * remaining_count
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_sec))
            pbar.set_postfix({
                "verdict": verdict[:3].upper(),
                "sat%": f"{satisfied_so_far/evaluated_so_far*100:.1f}" if evaluated_so_far else "N/A",
                "avg": f"{avg_sec:.1f}s",
                "ETA": eta_str,
            })
            tqdm.write(f"[{key}] {verdict.upper()} | SPL={meta['spl']} | {elapsed:.1f}s")
            tqdm.write(f"  Reason: {reason}")

        except Exception as e:
            tqdm.write(f"  [ERROR] {key}: {e}", file=sys.stderr)
            results[key] = {
                "video": video_path.name,
                **meta,
                "verdict": "error",
                "reason": str(e),
                "elapsed_sec": 0,
            }
            done += 1

        # Save after every video
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    pbar.close()

    # Summary
    satisfied = sum(1 for v in results.values() if v["verdict"] == "satisfied")
    not_satisfied = sum(1 for v in results.values() if v["verdict"] == "not satisfied")
    errors = sum(1 for v in results.values() if v["verdict"] == "error")
    evaluated = satisfied + not_satisfied
    sat_rate = satisfied / evaluated * 100 if evaluated > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"  EVALUATION COMPLETE")
    print(f"  Total        : {total}  (this run: {done} new, {skipped} skipped)")
    print(f"  Satisfied    : {satisfied}")
    print(f"  Not Satisfied: {not_satisfied}")
    print(f"  Errors       : {errors}")
    print(f"  Satisfaction Rate: {satisfied}/{evaluated} = {sat_rate:.1f}%")
    print(f"  Saved to: {output_path}")
    print(f"{'='*50}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VLN agent video(s) using Qwen3-VL"
    )
    # Single video mode
    parser.add_argument(
        "video_path",
        nargs="?",
        default=None,
        help="Path to a single evaluation video (.mp4). Omit to evaluate all videos in --video-dir.",
    )
    # Batch mode
    parser.add_argument(
        "--video-dir",
        default=DEFAULT_VIDEO_DIR,
        help=f"Directory containing videos to evaluate in batch (default: {DEFAULT_VIDEO_DIR})",
    )
    parser.add_argument(
        "--output-json",
        default=DEFAULT_OUTPUT_JSON,
        help=f"Path to save evaluation results JSON (default: {DEFAULT_OUTPUT_JSON})",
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
        help=f"Number of frames to sample from each video (default: {DEFAULT_NUM_FRAMES})",
    )
    args = parser.parse_args()

    # ── Single video mode ──
    if args.video_path is not None:
        video_path = args.video_path
        if not Path(video_path).exists():
            print(f"[ERROR] Video file not found: {video_path}", file=sys.stderr)
            sys.exit(1)

        print(f"[INFO] Video     : {video_path}")
        print(f"[INFO] Model     : {args.model}")
        print(f"[INFO] Num frames: {args.num_frames}")
        print()

        verdict, reason = evaluate_video(
            video_path=video_path,
            model_name=args.model,
            num_frames=args.num_frames,
        )
        print(f"\n{'='*40}")
        print(f"  VERDICT: {verdict.upper()}")
        if reason:
            print(f"  REASON : {reason}")
        print(f"{'='*40}")
        return

    # ── Batch mode ──
    print(f"[INFO] Batch mode")
    print(f"[INFO] Video dir : {args.video_dir}")
    print(f"[INFO] Output    : {args.output_json}")
    print(f"[INFO] Model     : {args.model}")
    print(f"[INFO] Num frames: {args.num_frames}")
    print()

    evaluate_all(
        video_dir=args.video_dir,
        output_json=args.output_json,
        model_name=args.model,
        num_frames=args.num_frames,
    )


if __name__ == "__main__":
    main()
