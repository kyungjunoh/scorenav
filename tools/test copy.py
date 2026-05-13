import torch
import json
import gc
import gzip
import glob
import os
import numpy as np
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from decord import VideoReader, cpu
from PIL import Image

EVAL_MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct-FP8"
DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"


# ===============================
# 0. Depth estimation (CPU, independent of GPU model)
# ===============================
def load_depth_model():
    from transformers import pipeline as hf_pipeline
    print(f"   📐 Loading depth model ({DEPTH_MODEL_NAME}, CPU)...")
    pipe = hf_pipeline("depth-estimation", model=DEPTH_MODEL_NAME, device="cpu")
    print(f"   ✅ Depth model loaded")
    return pipe


def compute_window_depths(frames, n_windows, video_metadata, depth_pipe):
    """Compute per-window depth stats using a pre-loaded depth_pipe.
    Depth values normalized 0-1: 0 = very CLOSE, 1 = very FAR.
    Uses center frame of each time window.
    """
    total   = len(frames)
    indices = video_metadata["sampled_indices"]
    src_fps = video_metadata["source_fps"]

    window_frames = []
    window_meta   = []
    for i in range(n_windows):
        start_idx = int(i * total / n_windows)
        end_idx   = int((i + 1) * total / n_windows) - 1
        center    = (start_idx + end_idx) // 2
        window_frames.append(frames[center])
        window_meta.append({
            "frame_range": (start_idx, end_idx),
            "center_frame": center,
            "start_sec": round(indices[start_idx] / src_fps, 2),
            "end_sec":   round(indices[min(end_idx, len(indices)-1)] / src_fps, 2),
        })

    depth_stats = []
    for i, (frame, meta) in enumerate(zip(window_frames, window_meta)):
        result    = depth_pipe(frame)
        raw_depth = np.array(result["depth"]).astype(np.float32)
        d_min, d_max = raw_depth.min(), raw_depth.max()
        norm = (raw_depth - d_min) / (d_max - d_min) if d_max > d_min else raw_depth * 0.0

        h, w = norm.shape
        ch_s, ch_e = int(h * 0.3), int(h * 0.7)
        cw_s, cw_e = int(w * 0.3), int(w * 0.7)
        center_region = norm[ch_s:ch_e, cw_s:cw_e]

        stat = {
            **meta,
            "closest_obj":  round(float(norm.min()), 3),
            "center_avg":   round(float(center_region.mean()), 3),
            "scene_avg":    round(float(norm.mean()), 3),
            "p10":          round(float(np.percentile(norm, 10)), 3),
            "p50":          round(float(np.percentile(norm, 50)), 3),
            "p90":          round(float(np.percentile(norm, 90)), 3),
        }
        depth_stats.append(stat)
        prox = "CLOSE" if stat["center_avg"] < 0.35 else ("MODERATE" if stat["center_avg"] < 0.65 else "FAR")
        print(f"      Step {i+1}/{n_windows}: center_depth={stat['center_avg']:.2f}  closest={stat['closest_obj']:.2f}  → {prox}")

    return depth_stats


# ===============================
# 1. Video loading
# ===============================
def load_video(video_path, num_frames=32, fps=None):
    vr = VideoReader(video_path, ctx=cpu(0))
    total = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total / video_fps

    if fps:
        frame_interval = int(video_fps / fps)
        indices = list(range(0, total, frame_interval))[:num_frames]
    else:
        indices = torch.linspace(0, total - 1, num_frames).long().tolist()

    frames = vr.get_batch(indices).asnumpy()
    frames = [Image.fromarray(frame) for frame in frames]

    metadata = {
        "total_source_frames": total,
        "sampled_frames": len(frames),
        "source_fps": round(video_fps, 2),
        "duration_sec": round(duration_sec, 2),
        "sampled_indices": indices,
        "sec_per_sampled_frame": round(duration_sec / len(frames), 3),
    }
    return frames, metadata


# ===============================
# 2. Instruction segmentation - Qwen3-VL (텍스트만 사용)
# ===============================
def segment_instruction(instruction, model, processor):
    import time
    start_time = time.time()

    prompt = f"""You are an expert navigation instruction parser for embodied AI.

TASK: Decompose the following navigation instruction into atomic steps.

RULES:
1. Each step = ONE action (move/turn) OR ONE landmark reference
2. Preserve motion-landmark coupling (e.g., "walk past X" stays together)
3. Separate only on clear directional changes or action shifts
4. Keep spatial relations intact ("near", "past", "to the left of")
5. Output ONLY valid JSON array of strings

INSTRUCTION:
"{instruction}"

OUTPUT FORMAT:
["step1", "step2", "step3", ...]

EXAMPLES:
Input: "Head down the hallway and turn right at the kitchen entrance, then continue until you reach the staircase."
Output: ["Head down the hallway", "Turn right at the kitchen entrance", "Continue to the staircase"]

Input: "Face the window, walk forward through the doorway, take a left past the bookshelf, and wait near the fireplace."
Output: ["Face the window", "Walk forward through the doorway", "Take a left past the bookshelf", "Wait near the fireplace"]

Input: "Go straight across the lobby, turn right after the elevator, and stop in front of the reception desk."
Output: ["Go straight across the lobby", "Turn right after the elevator", "Stop in front of the reception desk"]

Now process the instruction above. Output valid JSON only, no explanations."""

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    ]

    print("   ⏱️  Preparing input...", end=" ", flush=True)
    prep_start = time.time()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    print(f"({time.time() - prep_start:.2f}s)")

    print(f"   ⏱️  Generating (max 128 tokens)...", end=" ", flush=True)
    gen_start = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )
    gen_time = time.time() - gen_start
    num_generated = output.shape[1] - inputs.input_ids.shape[1]
    print(f"({gen_time:.2f}s | {num_generated} tokens | {num_generated/gen_time:.1f} tok/s)")

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, output)
    ]
    decoded = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    del inputs, output
    torch.cuda.empty_cache()

    try:
        start = decoded.find("[")
        end = decoded.rfind("]") + 1
        if start == -1 or end == 0:
            result = [instruction]
        else:
            json_str = decoded[start:end]
            result = json.loads(json_str)
    except Exception as e:
        print(f"   ⚠️ JSON parse failed, using fallback. Raw output:\n{decoded}")
        result = [instruction]

    print(f"   ✅ Total segmentation: {time.time() - start_time:.2f}s\n")
    return result


# ===============================
# 3. All-segment evaluation in a single pass (temporal ordering enforced)
# ===============================
def evaluate_all_segments(segments, frames, model, processor, video_metadata=None, depth_stats=None):
    import time

    n = len(segments)
    segments_json = json.dumps(segments, ensure_ascii=False, indent=2)

    # Build per-step frame range + depth table
    frame_range_info = ""
    if video_metadata:
        total_sampled = video_metadata["sampled_frames"]
        duration = video_metadata["duration_sec"]
        spf = video_metadata["sec_per_sampled_frame"]
        indices = video_metadata["sampled_indices"]
        lines = []
        lines.append(f"VIDEO METADATA:")
        lines.append(f"  Source: {video_metadata['total_source_frames']} frames @ {video_metadata['source_fps']} fps = {duration}s total")
        lines.append(f"  Sampled: {total_sampled} frames (1 frame every {spf:.3f}s)")
        lines.append(f"")
        lines.append(f"TIME WINDOW + DEPTH BREAKDOWN:")
        lines.append(f"  (depth scale: 0.0=very CLOSE/right in front, 1.0=very FAR away)")
        for i in range(n):
            start_idx = int(i * total_sampled / n)
            end_idx   = int((i + 1) * total_sampled / n) - 1
            start_sec = round(indices[start_idx] / video_metadata["source_fps"], 2)
            end_sec   = round(indices[min(end_idx, len(indices)-1)] / video_metadata["source_fps"], 2)
            line = f"  Step {i+1}/{n}: frames [{start_idx}–{end_idx}], {start_sec}s–{end_sec}s"
            if depth_stats and i < len(depth_stats):
                ds = depth_stats[i]
                prox = "CLOSE" if ds["center_avg"] < 0.35 else ("MODERATE" if ds["center_avg"] < 0.65 else "FAR")
                line += (f"  | depth(center)={ds['center_avg']:.2f}, closest={ds['closest_obj']:.2f}, "
                         f"p10={ds['p10']:.2f}, p50={ds['p50']:.2f}, p90={ds['p90']:.2f}  → {prox}")
            lines.append(line)
        frame_range_info = "\n".join(lines)

    prompt = f"""You are a STRICT navigation evaluator. Analyze the video and evaluate {n} ordered steps.

VIDEO FORMAT:
- Each frame has a text label near the TOP-CENTER: FORWARD | TURN LEFT <N>deg | TURN RIGHT <N>deg | STOP
- These labels are ABSOLUTE GROUND TRUTH for direction. They cannot be wrong.
- The video shows the complete navigation from start to finish.

{frame_range_info}

ORDERED NAVIGATION STEPS:
{segments_json}

CRITICAL CONSTRAINT — TEMPORAL ORDERING:
  - Step 1 occurs FIRST (earliest frames), Step {n} occurs LAST (latest frames).
  - Divide the video mentally into {n} equal time windows.
  - Step i must be evaluated using ONLY window i. Do NOT borrow frames from another step's window.
  - The same turn/action CANNOT satisfy two different steps.

EVALUATION RULES:

[DIRECTIONAL STEPS] "turn left" or "turn right" in step text:
  1. Find the turn label IN THIS STEP'S TIME WINDOW ONLY.
  2. Compare direction EXACTLY:
       "turn right" required + "TURN LEFT" seen  → satisfied = FALSE  (no exceptions)
       "turn left"  required + "TURN RIGHT" seen → satisfied = FALSE  (no exceptions)
  3. NEVER use scene appearance to override a label direction mismatch.

[FORWARD/MOVEMENT STEPS] "walk", "go", "head", "continue", "pass", "towards":
  1. Confirm "FORWARD" labels appear in this window.
  2. If a specific landmark is named (e.g., "television", "couch", "table"), it MUST be
     DIRECTLY AND CLEARLY VISIBLE in the frames of this window.
     - If you cannot clearly see the named object → satisfied = FALSE (no exceptions)
     - Do NOT infer the object's presence from motion labels alone.
     - Do NOT assume the object is just off-screen or "implied" by context.

[EXIT/ENTER STEPS] "exit", "enter", "leave":
  1. Use scene understanding: a clear room transition must be visible in this window.
  2. If a specific room or object is named, it MUST be visually confirmed.

[STOP/WAIT STEPS] "stop", "wait":
  1. "STOP" label must appear in the final window.
  2. If a specific location/object is named (e.g., "near the chair", "sliding doors"),
     that object MUST be DIRECTLY VISIBLE in the final frames.
     - If you cannot see the named object → satisfied = FALSE (no exceptions)

LANDMARK VERIFICATION — CRITICAL RULE:
  Any step that names a specific object or location (e.g., "television", "chair",
  "sliding doors", "bookshelf", "fireplace") requires EXPLICIT visual confirmation:
  - You must be able to describe WHAT YOU SEE in that window that matches the named object.
  - If the named object is NOT clearly visible → satisfied = FALSE, confidence < 0.4
  - NEVER mark satisfied = TRUE based only on motion/direction labels when a landmark is named.

DEPTH-BASED PROXIMITY RULE — CRITICAL:
  Use the depth values above to judge whether the agent has REACHED a named landmark:
  - depth(center) < 0.35 (CLOSE)    → agent is physically near/at the objects in front
  - depth(center) 0.35–0.65 (MODERATE) → agent is approaching but not yet at the landmark
  - depth(center) > 0.65 (FAR)      → agent is far from whatever is visible
  For "pass X", "walk towards X", "stop near X" steps:
    If depth(center) > 0.60 AND landmark is only visible in the distance → satisfied = FALSE
    The landmark must be CLOSE (depth < 0.45) to count as "passed" or "reached".
  For STOP steps: final window depth(center) must be < 0.45. If FAR → satisfied = FALSE.

OUTPUT — Return a JSON ARRAY of exactly {n} objects. No markdown, no extra text:
[
  {{
    "step": "<copy step text exactly>",
    "time_window": "<which {n}-th window, e.g. 1/{n}>",
    "label_evidence": "<exact label(s) seen in this window>",
    "scene_description": "<describe EXACTLY what objects/room are visible in this window>",
    "landmarks_named": "<list all specific objects/locations named in this step>",
    "landmarks_visible": "<which of the named landmarks are CLEARLY visible in frames? If none, write 'none'>",
    "satisfied": true or false,
    "confidence": 0.0 to 1.0,
    "depth_judgment": "<cite the depth value from TIME WINDOW table and state: CLOSE/MODERATE/FAR, and whether landmark was reached>",
    "reason": "<cite label evidence, landmark visibility, AND depth judgment. State explicitly if landmark is far away>"
  }}
]"""

    messages = [{"role": "user", "content": [
        {"type": "video", "video": frames},
        {"type": "text", "text": prompt},
    ]}]

    print("   ⏱️  Processing video (all steps, single pass)...", end=" ", flush=True)
    t0 = time.time()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(model.device)
    print(f"({time.time()-t0:.2f}s)")

    print("   ⏱️  Generating...", end=" ", flush=True)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=2400, do_sample=False)
    gen_time = time.time() - t0
    num_tok = out.shape[1] - inputs.input_ids.shape[1]
    print(f"({gen_time:.2f}s | {num_tok} tok | {num_tok/gen_time:.1f} tok/s)\n")

    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)[0]
    del inputs, out
    torch.cuda.empty_cache()

    try:
        s, e = decoded.find("["), decoded.rfind("]") + 1
        if s == -1 or e == 0:
            raise ValueError("no JSON array found")
        results = json.loads(decoded[s:e])
        while len(results) < n:
            results.append({"step": segments[len(results)], "satisfied": False,
                            "confidence": 0.0, "reason": "missing from model output",
                            "label_evidence": ""})
        return results[:n]
    except Exception as ex:
        # Partial JSON recovery: extract completed objects one by one
        import re
        print(f"⚠️ JSON parse error: {ex} — attempting partial recovery...")
        recovered = []
        raw = decoded
        obj_pattern = re.compile(r'\{[^{}]*\}', re.DOTALL)
        for m in obj_pattern.finditer(raw):
            try:
                obj = json.loads(m.group())
                if "step" in obj:
                    recovered.append(obj)
            except Exception:
                pass
        if recovered:
            print(f"   Recovered {len(recovered)}/{n} objects from partial output.")
            while len(recovered) < n:
                recovered.append({"step": segments[len(recovered)], "satisfied": False,
                                   "confidence": 0.0, "reason": "truncated output",
                                   "label_evidence": ""})
            return recovered[:n]
        print(f"⚠️ Recovery failed.\nRaw:\n{raw}")
        return [{"step": seg, "satisfied": False, "confidence": 0.0,
                 "reason": f"Parse error: {ex}", "label_evidence": ""}
                for seg in segments]



# ===============================
# 4. Full evaluation pipeline
# ===============================
def load_model():
    print(f"🔧 Loading model: {EVAL_MODEL_NAME}...")
    print(f"📊 Available GPUs: {torch.cuda.device_count()}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        EVAL_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        max_memory={i: "22GB" for i in range(torch.cuda.device_count())},
    ).eval()

    # FP8 vision encoder BF16 강제 변환 (AssertionError 방지)
    visual_converted = False
    for attr_path in ["visual", "model.visual"]:
        try:
            obj = model
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            parent = model
            parts = attr_path.split(".")
            for attr in parts[:-1]:
                parent = getattr(parent, attr)
            setattr(parent, parts[-1], obj.to(torch.bfloat16))
            print(f"✅ Vision encoder ({attr_path}) converted to BF16")
            visual_converted = True
            break
        except AttributeError:
            continue

    if not visual_converted:
        print("⚠️  Could not find visual encoder attribute.")
        print("  Top-level:", [name for name, _ in model.named_children()])
        try:
            print("  model.*  :", [name for name, _ in model.model.named_children()])
        except AttributeError:
            pass

    processor = AutoProcessor.from_pretrained(EVAL_MODEL_NAME, trust_remote_code=True)
    print(f"✅ Loaded {EVAL_MODEL_NAME}\n")
    return model, processor


def evaluate_instruction_video(video_path, instruction, model, processor, depth_pipe, num_frames=32, fps=None):
    print(f"\n{'='*70}")
    print(f"📹 VIDEO: {video_path.split('/')[-1]}")
    print(f"📝 INSTRUCTION: {instruction}")
    print(f"{'='*70}\n")

    # Step 1. 비디오 프레임 로드
    print(f"⏳ Loading {num_frames} frames from video...")
    frames, video_metadata = load_video(video_path, num_frames=num_frames, fps=fps)
    print(f"✅ Loaded {len(frames)} frames  "
          f"(source: {video_metadata['total_source_frames']} frames @ {video_metadata['source_fps']}fps = {video_metadata['duration_sec']}s)\n")

    # Step 2. Segmentation (같은 모델, 텍스트만 사용)
    print(f"🔍 Segmenting instruction with {EVAL_MODEL_NAME}...")
    segments = segment_instruction(instruction, model, processor)
    print(f"✅ Identified {len(segments)} atomic steps:")
    for i, seg in enumerate(segments, 1):
        print(f"   {i}. {seg}")
    print()

    # Step 3. Depth estimation (CPU — GPU와 메모리 독립적이라 동시 가능)
    print(f"📐 Computing per-window depth stats ({len(segments)} windows, CPU)...")
    depth_stats = compute_window_depths(frames, n_windows=len(segments), video_metadata=video_metadata, depth_pipe=depth_pipe)
    print(f"✅ Depth stats computed\n")

    # Step 4. Single-pass evaluation for all segments (temporal ordering enforced)
    print(f"⚡ Evaluating all {len(segments)} steps in a single pass...")
    all_results = evaluate_all_segments(segments, frames, model, processor,
                                        video_metadata=video_metadata, depth_stats=depth_stats)

    results = []
    scores = []

    for i, (seg, res) in enumerate(zip(segments, all_results), 1):
        satisfied = res.get("satisfied", False)
        confidence = res.get("confidence", 0.0)
        reason = res.get("reason", "")
        label_ev = res.get("label_evidence", "")

        results.append({
            "segment": seg,
            "time_window": res.get("time_window", f"{i}/{len(segments)}"),
            "label_evidence": label_ev,
            "scene_description": res.get("scene_description", ""),
            "landmarks_named": res.get("landmarks_named", ""),
            "landmarks_visible": res.get("landmarks_visible", ""),
            "depth_judgment": res.get("depth_judgment", ""),
            "satisfied": satisfied,
            "confidence": confidence,
            "reason": reason,
        })

        score = confidence if satisfied else 0.0
        scores.append(score)

        status = "✅" if satisfied else "❌"
        print(f"   [{i}/{len(segments)}] {status} \"{seg}\"")
        print(f"        window={res.get('time_window','?')} | labels=[{label_ev}]")
        print(f"        scene: {res.get('scene_description', '')}")
        print(f"        landmarks named=[{res.get('landmarks_named', '')}] | visible=[{res.get('landmarks_visible', '')}]")
        print(f"        depth: {res.get('depth_judgment', '')}")
        print(f"        satisfied={satisfied} | conf={confidence:.2f} | {reason}\n")

    overall_score = sum(scores) / len(scores) if scores else 0.0

    return {
        "instruction": instruction,
        "video_path": video_path,
        "num_frames_analyzed": len(frames),
        "video_metadata": video_metadata,
        "segments": results,
        "num_segments": len(segments),
        "satisfied_count": sum(1 for r in results if r["satisfied"]),
        "overall_score": overall_score,
        "model": EVAL_MODEL_NAME,
    }


# ===============================
# 5. Dataset loader + batch runner
# ===============================
DATASET_PATH = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz"
VIDEO_DIR    = "/data/kyungjun/VLN/ETP-R1/data/logs/video/release_r2r_grpo_val_unseen"


def load_dataset(dataset_path):
    with gzip.open(dataset_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data["episodes"]


def find_video(scene_id, episode_id, video_dir):
    """Find the matching video file for a given episode.
    Video naming: {scene_name}-{episode_id}-pano-SPL{spl}.mp4
    Falls back to front video if pano not found.
    """
    scene_name = os.path.basename(scene_id).replace(".glb", "")
    prefix = f"{scene_name}-{episode_id}-"

    for suffix_pattern in [f"{prefix}front-SPL*.mp4", f"{prefix}pano-SPL*.mp4"]:
        matches = glob.glob(os.path.join(video_dir, suffix_pattern))
        if matches:
            return matches[0]
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate VLN navigation videos with Qwen3-VL")
    parser.add_argument("--max_episodes", type=int, default=None,
                        help="Maximum number of episodes to evaluate (default: all matched)")
    parser.add_argument("--output", type=str,
                        default="/data/kyungjun/VLN/ETP-R1/data/logs/eval_results.json",
                        help="Output JSON file path")
    parser.add_argument("--num_frames", type=int, default=1024,
                        help="Number of frames to sample per video")
    parser.add_argument("--skip_done", action="store_true",
                        help="Skip episodes already present in the output file")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # Load episodes
    print(f"📂 Loading dataset from {DATASET_PATH}...")
    episodes = load_dataset(DATASET_PATH)
    print(f"   Total episodes: {len(episodes)}")

    # Find which episodes have matching videos
    matched = []
    for ep in episodes:
        video_path = find_video(ep["scene_id"], ep["episode_id"], VIDEO_DIR)
        if video_path:
            matched.append((ep, video_path))
    print(f"   Episodes with video: {len(matched)}\n")

    # Load existing results if --skip_done
    done_ids = set()
    all_results = []
    if args.skip_done and os.path.exists(args.output):
        with open(args.output) as f:
            all_results = json.load(f)
        done_ids = {r["episode_id"] for r in all_results}
        print(f"   Skipping {len(done_ids)} already evaluated episodes.\n")

    # Apply limit
    to_run = [(ep, vp) for ep, vp in matched if ep["episode_id"] not in done_ids]
    if args.max_episodes:
        to_run = to_run[:args.max_episodes]
    print(f"🚀 Evaluating {len(to_run)} episodes...\n")

    # 모델을 루프 밖에서 한 번만 로드
    model, processor = load_model()
    depth_pipe = load_depth_model()
    print()

    for idx, (ep, video_path) in enumerate(to_run, 1):
        ep_id  = ep["episode_id"]
        scene  = os.path.basename(ep["scene_id"]).replace(".glb", "")
        instr  = ep["instruction"]["instruction_text"]

        print(f"[{idx}/{len(to_run)}] Episode {ep_id} | Scene: {scene}")
        print(f"  Video: {os.path.basename(video_path)}")
        print(f"  Instruction: {instr}")

        try:
            result = evaluate_instruction_video(
                video_path=video_path,
                instruction=instr,
                model=model,
                processor=processor,
                depth_pipe=depth_pipe,
                num_frames=args.num_frames,
                fps=None,
            )
            result["episode_id"] = ep_id
            result["scene_id"]   = scene
            all_results.append(result)

            # Save incrementally after each episode
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            print(f"  💾 Saved → {args.output}\n")
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as ex:
            print(f"  ⚠️  Error on episode {ep_id}: {ex}\n")
            all_results.append({
                "episode_id": ep_id,
                "scene_id": scene,
                "instruction": instr,
                "video_path": video_path,
                "error": str(ex),
            })

    # 모델 언로드
    print(f"\n🗑️  Unloading models...")
    del model
    del processor
    del depth_pipe
    gc.collect()
    torch.cuda.empty_cache()
    print(f"✅ Unloaded.\n")

    # Final summary
    finished = [r for r in all_results if "overall_score" in r]
    if finished:
        avg_score = sum(r["overall_score"] for r in finished) / len(finished)
        avg_sat   = sum(r["satisfied_count"] / r["num_segments"] for r in finished) / len(finished)
        print("\n" + "="*70)
        print(f"🏁 BATCH COMPLETE: {len(finished)} episodes evaluated")
        print(f"   Avg Overall Score : {avg_score:.1%}")
        print(f"   Avg Step Accuracy : {avg_sat:.1%}")
        print(f"   Results saved to  : {args.output}")
        print("="*70)
