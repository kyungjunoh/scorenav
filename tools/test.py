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
        prox = "CLOSE" if stat["center_avg"] < 0.25 else ("MODERATE" if stat["center_avg"] < 0.55 else "FAR")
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
# 2. Constraint extraction from instruction - Qwen3-VL (text only)
# ===============================
def extract_constraints(instruction, model, processor):
    """Convert a navigation instruction into a list of symbolic constraints.

    Each constraint has ONLY:
      - constraint_id  : sequential identifier (c1, c2, ...)
      - anchor_object  : landmark/object name that must be nearby, or null
      - required_action: one of 'forward' | 'turn left' | 'turn right' | 'stop'

    No satisfaction judgement, no window indices, no visual evidence.
    Satisfaction is determined deterministically by detect_constraints().
    """
    import time
    start_time = time.time()

    prompt = f"""You are an expert parser for embodied navigation instructions.

TASK: Convert the navigation instruction below into a list of independent
instruction-derived constraints.

Each constraint MUST pair:
  (a) anchor_object  — a specific landmark/object the agent must be near
                       (set to null if no landmark is mentioned)
  (b) required_action — EXACTLY one of: forward | turn left | turn right | stop

RULES:
- Do NOT include any satisfaction judgement, window index, or timing information.
- Do NOT add extra fields beyond the schema below.
- For sub-instructions with no specific landmark (e.g. "walk forward"),
  set anchor_object to null.

OUTPUT ONLY a valid JSON array. No markdown, no commentary.
Each element must follow this exact schema:
{{
  "constraint_id": "c1",
  "anchor_object": "<landmark or object name, or null>",
  "required_action": "<forward | turn left | turn right | stop>"
}}

EXAMPLES:
Instruction: "Walk past the sofa and turn left, then stop near the bookshelf."
Output:
[
  {{"constraint_id": "c1", "anchor_object": "sofa",      "required_action": "turn left"}},
  {{"constraint_id": "c2", "anchor_object": "bookshelf", "required_action": "stop"}}
]

Instruction: "{instruction}"

Output valid JSON only:"""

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

    print(f"   ⏱️  Generating (max 512 tokens)...", end=" ", flush=True)
    gen_start = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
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
            raise ValueError("No JSON array found")
        constraints = json.loads(decoded[start:end])
    except Exception as e:
        print(f"   ⚠️ JSON parse failed, using fallback. Raw output:\n{decoded}")
        constraints = [
            {
                "constraint_id": "c1",
                "anchor_object": None,
                "required_action": "stop",
            }
        ]

    print(f"   ✅ Constraint extraction: {time.time() - start_time:.2f}s\n")
    return constraints


# ===============================
# 3a. OCR action-label extraction (deterministic)
# ===============================
def extract_action_labels_from_frames(frames):
    """OCR-extract the action label from the top strip of each sampled frame.

    The videos have a GT action label (FORWARD | TURN LEFT Ndeg |
    TURN RIGHT Ndeg | STOP) composited near the top-centre.
    Returns a list[str] of upper-cased OCR text, one entry per frame.
    Falls back to empty strings if easyocr is not installed.
    """
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        use_ocr = True
    except ImportError:
        print("   ⚠️  easyocr not installed — action labels will be empty strings.")
        use_ocr = False

    labels = []
    for frame in frames:
        if not use_ocr:
            labels.append("")
            continue
        w, h = frame.size
        top_crop = frame.crop((0, 0, w, int(h * 0.18)))   # top 18 % = action label
        arr = np.array(top_crop)
        texts = reader.readtext(arr, detail=0)
        labels.append(" ".join(texts).upper().strip())
    return labels


def match_action(ocr_label: str, required_action: str) -> bool:
    """Return True if the OCR-extracted label contains the required action.

    required_action is one of: forward | turn left | turn right | stop
    (as produced by extract_constraints).
    """
    label = ocr_label.upper()
    req   = required_action.lower().strip()
    if req in ("stop",):
        return "STOP" in label
    if req in ("forward", "move forward", "walk forward"):
        return "FORWARD" in label
    if "left" in req:
        return "TURN LEFT" in label or ("LEFT" in label and "RIGHT" not in label)
    if "right" in req:
        return "TURN RIGHT" in label or ("RIGHT" in label and "LEFT" not in label)
    return req.upper() in label


# ===============================
# 3b. Per-window visual object detection (VLM as pure observer)
# ===============================
def detect_visible_objects_per_window(depth_stats, frames, object_names, model, processor):
    """Call VLM once per depth window to report which anchor objects are visible.

    VLM role: pure visual observer.
      - Reports only WHICH objects from the list are visually present.
      - Does NOT judge satisfaction, temporal order, or action relevance.
      - Prompt explicitly forbids any boolean evaluation of constraints.

    Args:
        depth_stats   : per-window depth metadata (contains 'center_frame').
        frames        : all sampled PIL frames.
        object_names  : list of anchor object names to look for (nulls excluded).
        model/processor: Qwen3-VL model already on GPU.

    Returns:
        dict[int, list[str]] — window_idx → lower-cased list of visible objects.
    """
    import time

    if not object_names:
        return {}

    object_list_str = ", ".join(f'"{o}"' for o in object_names)
    visibility_map  = {}

    print(f"   👁️  Detecting visible objects per window ({len(depth_stats)} windows)...")
    for win_idx, ds in enumerate(depth_stats):
        center_f = ds["center_frame"]
        frame    = frames[center_f]

        prompt = f"""You are a visual observer for embodied navigation evaluation.
Your ONLY task: report which objects from the list below are visually present
in this single image frame.

Object list to check: [{object_list_str}]

Rules:
- Include an object if it is at least partially visible and identifiable.
- Include if visible in the background as long as it can be identified.
- Do NOT include based on shadow, reflection, or inference alone.
- Do NOT judge instruction satisfaction, timing, or action relevance.
- Do NOT add objects not in the list above.
- Do NOT output True/False or any satisfaction judgement.

Output ONLY valid JSON, no markdown, no commentary:
{{
  "window_id": {win_idx},
  "visible_objects": ["object1", "object2", ...]
}}"""

        messages = [{"role": "user", "content": [
            {"type": "image", "image": frame},
            {"type": "text",  "text":  prompt},
        ]}]

        t0     = time.time()
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
        del inputs, out
        torch.cuda.empty_cache()

        try:
            s = decoded.find("{")
            e = decoded.rfind("}") + 1
            if s == -1 or e == 0:
                raise ValueError("no JSON found")
            parsed  = json.loads(decoded[s:e])
            visible = [obj.lower() for obj in parsed.get("visible_objects", [])]
        except Exception:
            visible = []

        visibility_map[win_idx] = visible
        elapsed = time.time() - t0
        print(f"      [{win_idx+1}/{len(depth_stats)}] visible={visible}  ({elapsed:.2f}s)")

    return visibility_map


# ===============================
# 3. Deterministic constraint detection (NO VLM)
# ===============================
def detect_constraints(constraints, video_metadata, depth_stats, visibility_map, action_labels):
    """Deterministically evaluate each symbolic constraint against the trajectory.

    Inputs (all pre-computed, no model calls here):
      visibility_map : {window_idx: [visible_object_names]}  — from VLM observer
      action_labels  : [str per frame]                       — from OCR
      depth_stats    : per-window depth numeric stats        — from depth model

    Algorithm per constraint
    ────────────────────────
    CONDITION 1 — ANCHOR PROXIMITY
      Find the first depth window t where BOTH:
        (a) anchor_object is in visibility_map[t]  (VLM confirmed visible)
        (b) depth_stats[t]['center_avg'] < PROXIMITY_THRESHOLD (object is close)
      That is anchor_window.
      If anchor_object is null → anchor_window = 0 (trivially met).
      If no such window → satisfied = False.

    CONDITION 2 — ACTION AFTER ANCHOR
      Find the first window t' >= anchor_window whose OCR action labels
      match required_action.  That is action_window.
      If no such window → satisfied = False.

    CONDITION 3 — TEMPORAL K-STEP
      satisfied = True  iff  0 < (action_window - anchor_window) <= K

    No VLM is called here.  Same inputs always produce the same outputs.
    """
    PROXIMITY_THRESHOLD = 0.40   # depth(center) < this → object is CLOSE
    TEMPORAL_K_WINDOWS  = 5      # action must follow within K windows

    n_windows = len(depth_stats)

    # ── Helper: does any frame in a depth-window carry the action label? ──────
    def window_has_action(win_idx: int, required_action: str) -> bool:
        start_f, end_f = depth_stats[win_idx]["frame_range"]
        return any(
            match_action(lbl, required_action)
            for lbl in action_labels[start_f : end_f + 1]
        )

    results = []
    for c in constraints:
        cid             = c.get("constraint_id", "?")
        anchor_obj      = c.get("anchor_object")
        required_action = c.get("required_action", "")

        # ── CONDITION 1: Anchor visible + close ────────────────────────────────
        if anchor_obj is None:
            anchor_window = 0
            anchor_desc   = "anchor_object=null → anchor_window=0"
        else:
            anchor_lower  = anchor_obj.lower()
            anchor_window = None
            for t, ds in enumerate(depth_stats):
                visible_here = visibility_map.get(t, [])
                if anchor_lower in visible_here and ds["center_avg"] < PROXIMITY_THRESHOLD:
                    anchor_window = t
                    break
            if anchor_window is None:
                results.append({
                    "constraint_id": cid,
                    "anchor_window": None,
                    "action_window": None,
                    "satisfied":     False,
                    "reason":        (
                        f"anchor '{anchor_obj}' never both visible AND "
                        f"depth < {PROXIMITY_THRESHOLD} across all {n_windows} windows"
                    ),
                })
                continue
            anchor_desc = (
                f"anchor '{anchor_obj}' visible+close at window {anchor_window} "
                f"(center_depth={depth_stats[anchor_window]['center_avg']:.2f})"
            )

        # ── CONDITION 2: Action at/after anchor ────────────────────────────────
        action_window = None
        for t in range(anchor_window, n_windows):
            if window_has_action(t, required_action):
                action_window = t
                break

        if action_window is None:
            results.append({
                "constraint_id": cid,
                "anchor_window": anchor_window,
                "action_window": None,
                "satisfied":     False,
                "reason":        (
                    f"{anchor_desc}; action '{required_action}' not found "
                    f"at or after window {anchor_window}"
                ),
            })
            continue

        # ── CONDITION 3: Temporal K-step ───────────────────────────────────────
        diff      = action_window - anchor_window
        satisfied = 0 < diff <= TEMPORAL_K_WINDOWS

        results.append({
            "constraint_id": cid,
            "anchor_window": anchor_window,
            "action_window": action_window,
            "satisfied":     satisfied,
            "reason":        (
                f"{anchor_desc}; "
                f"action '{required_action}' at window {action_window} "
                f"(diff={diff}, K={TEMPORAL_K_WINDOWS}) "
                f"→ {'PASS' if satisfied else 'FAIL: diff out of [1, K] range'}"
            ),
        })

    return results




# ===============================
# 4. Model loader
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


# ===============================
# 5. Full constraint-detection pipeline
# ===============================
def evaluate_instruction_video(video_path, instruction, model, processor, depth_pipe, num_frames=32, fps=None):
    print(f"\n{'='*70}")
    print(f"📹 VIDEO: {video_path.split('/')[-1]}")
    print(f"📝 INSTRUCTION: {instruction}")
    print(f"{'='*70}\n")

    # Step 1. Load video frames
    print(f"⏳ Loading {num_frames} frames from video...")
    frames, video_metadata = load_video(video_path, num_frames=num_frames, fps=fps)
    print(f"✅ Loaded {len(frames)} frames  "
          f"(source: {video_metadata['total_source_frames']} frames "
          f"@ {video_metadata['source_fps']}fps = {video_metadata['duration_sec']}s)\n")

    # Step 2. Extract instruction-derived constraints (text only)
    print(f"🔍 Extracting constraints from instruction with {EVAL_MODEL_NAME}...")
    constraints = extract_constraints(instruction, model, processor)
    print(f"✅ Identified {len(constraints)} constraints:")
    for c in constraints:
        anchor = c.get("anchor_object") or "(none)"
        action = c.get("required_action", "?")
        print(f"   [{c['constraint_id']}] anchor={anchor}  action={action}")
    print()

    # Step 3. Depth estimation over the full trajectory (finer than constraints)
    n_windows = max(len(constraints) * 2, 10)
    print(f"📐 Computing trajectory depth stats ({n_windows} windows, CPU)...")
    depth_stats = compute_window_depths(
        frames, n_windows=n_windows,
        video_metadata=video_metadata, depth_pipe=depth_pipe
    )
    print(f"✅ Depth stats computed\n")

    # Step 4a. OCR: extract GT action label from every sampled frame
    print(f"🔤 Extracting action labels from frames (OCR)...", end=" ", flush=True)
    action_labels = extract_action_labels_from_frames(frames)
    print(f"done ({len(action_labels)} frames)\n")

    # Step 4b. VLM: per-window visual object detection (pure observer, no judgement)
    anchor_objects = list({
        c["anchor_object"] for c in constraints
        if c.get("anchor_object") is not None
    })
    print(f"👁️  Running per-window visual observer for {len(anchor_objects)} anchor object(s): {anchor_objects}")
    visibility_map = detect_visible_objects_per_window(
        depth_stats, frames, anchor_objects, model, processor
    )
    print(f"✅ Visibility map computed\n")

    # Step 5. Deterministic constraint detection (Python-only)
    print(f"⚡ Detecting {len(constraints)} constraints deterministically...")
    detection_results = detect_constraints(
        constraints, video_metadata, depth_stats, visibility_map, action_labels
    )

    # Pretty-print results
    satisfied_count = 0
    for res in detection_results:
        cid       = res.get("constraint_id", "?")
        satisfied = res.get("satisfied", False)
        reason = res.get("reason", "")
        aw     = res.get("anchor_window")
        acw    = res.get("action_window")
        if satisfied:
            satisfied_count += 1
        status = "✅" if satisfied else "❌"
        print(f"   {status} [{cid}] satisfied={satisfied}")
        print(f"        anchor_window={aw}  action_window={acw}")
        print(f"        reason: {reason}\n")

    return {
        "instruction": instruction,
        "video_path": video_path,
        "num_frames_analyzed": len(frames),
        "video_metadata": video_metadata,
        "constraints": constraints,
        "num_constraints": len(constraints),
        "constraint_results": detection_results,
        "satisfied_count": satisfied_count,
        "model": EVAL_MODEL_NAME,
    }


# ===============================
# 6. Dataset loader + batch runner
# ===============================
DATASET_PATH = "/data/kyungjun/VLN/ETP-R1/my_tools/data/merged_all.json.gz"
VIDEO_DIR    = "/data/kyungjun/VLN/ETP-R1/data/logs/video/new/release_r2r_grpo_val_unseen"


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
    finished = [r for r in all_results if "constraint_results" in r]
    if finished:
        avg_sat = (
            sum(r["satisfied_count"] / r["num_constraints"]
                for r in finished if r["num_constraints"] > 0)
            / len(finished)
        )
        print("\n" + "="*70)
        print(f"🏁 BATCH COMPLETE: {len(finished)} episodes evaluated")
        print(f"   Avg Constraint Satisfaction Rate: {avg_sat:.1%}")
        print(f"   Results saved to               : {args.output}")
        print("="*70)
