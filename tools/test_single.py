import torch
import json
import gc
import numpy as np
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from decord import VideoReader, cpu
from PIL import Image

EVAL_MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct-FP8"
DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"


# ===============================
# 0. Depth estimation (CPU, before main model load)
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
    """
    total = len(frames)
    indices = video_metadata["sampled_indices"]
    src_fps = video_metadata["source_fps"]

    # Pick center frame of each window for depth estimation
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
        raw_depth = np.array(result["depth"]).astype(np.float32)  # H x W

        # Normalize to [0, 1]: larger value = farther away
        d_min, d_max = raw_depth.min(), raw_depth.max()
        if d_max > d_min:
            norm = (raw_depth - d_min) / (d_max - d_min)
        else:
            norm = raw_depth * 0.0

        h, w = norm.shape
        # Central region (middle 40% of frame) — what's directly ahead
        ch_s, ch_e = int(h * 0.3), int(h * 0.7)
        cw_s, cw_e = int(w * 0.3), int(w * 0.7)
        center_region = norm[ch_s:ch_e, cw_s:cw_e]

        stat = {
            **meta,
            "closest_obj":    round(float(norm.min()), 3),
            "center_avg":     round(float(center_region.mean()), 3),
            "scene_avg":      round(float(norm.mean()), 3),
            "p10":            round(float(np.percentile(norm, 10)), 3),
            "p50":            round(float(np.percentile(norm, 50)), 3),
            "p90":            round(float(np.percentile(norm, 90)), 3),
        }
        depth_stats.append(stat)
        prox = "CLOSE" if stat["center_avg"] < 0.25 else ("MODERATE" if stat["center_avg"] < 0.55 else "FAR")
        print(f"      Step {i+1}/{n_windows}: center_depth={stat['center_avg']:.2f}  closest={stat['closest_obj']:.2f}  → {prox}")

    return depth_stats


# ===============================
# 1. Video loading
# ===============================
def load_video(video_path):
    """Load all frames from the video as-is."""
    vr = VideoReader(video_path, ctx=cpu(0))
    total = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total / video_fps

    indices = list(range(total))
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
                prox = "CLOSE" if ds["center_avg"] < 0.25 else ("MODERATE" if ds["center_avg"] < 0.55 else "FAR")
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

[BEHIND/AROUND STEPS] "walk behind X", "go around X", "around the backside of X", "pass X on the side":
  1. FORWARD labels must be present in this window.
  2. The named object X must have been VISIBLE (front, side, or periphery) AND the agent
     must have been physically close to it: depth(center) < 0.50 at the point of passing.
     - Object visible but depth > 0.50 → agent passed it from a distance → satisfied = FALSE
     - Object never visible → satisfied = FALSE
  3. X does NOT need to be directly ahead — side/peripheral visibility is acceptable.
  4. This rule overrides the standard LANDMARK VERIFICATION direction requirement, but
     NOT the depth proximity requirement.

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
  FURNITURE TYPE MUST MATCH EXACTLY:
  - "chair" = standalone single-seat chair. A sofa, couch, or bench does NOT count as a chair.
  - "couch" / "sofa" = multi-seat upholstered seating. A chair does NOT count as a couch.
  - "table" requires specifying type: dining table ≠ coffee table ≠ side table.
  - If the visible furniture is a DIFFERENT type than what is named → satisfied = FALSE.
  - Do NOT say "a chair near the sofa" when only a sofa is visible.

DEPTH-BASED PROXIMITY RULE — CRITICAL (thresholds are STRICT, do NOT override based on visual appearance):
  Use the depth values above to judge whether the agent has REACHED a named landmark:
  - depth(center) < 0.25 (CLOSE)    → agent is physically right at / very near the objects in front
  - depth(center) 0.25–0.55 (MODERATE) → agent is approaching but has NOT yet reached the landmark
  - depth(center) > 0.55 (FAR)      → agent is clearly far from whatever is visible
  For "pass X", "walk towards X", "stop near X" steps:
    If depth(center) > 0.50 AND landmark is only visible in the distance → satisfied = FALSE
    The landmark must be CLOSE (depth < 0.35) to count as "passed" or "reached".
  For STOP steps: final window depth(center) must be < 0.35. If depth ≥ 0.35 → satisfied = FALSE.
  These depth limits are HARD LIMITS. Do NOT write "although depth is MODERATE, the landmark is visible".
  Visibility alone NEVER overrides a depth threshold violation.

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
        # Find each completed JSON object (has all required closing braces)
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
def evaluate_instruction_video(video_path, instruction):
    print(f"\n{'='*70}")
    print(f"📹 VIDEO: {video_path.split('/')[-1]}")
    print(f"📝 INSTRUCTION: {instruction}")
    print(f"{'='*70}\n")

    # Step 1. 비디오 프레임 로드
    print(f"⏳ Loading all frames from video...")
    frames, video_metadata = load_video(video_path)
    print(f"✅ Loaded {len(frames)} frames  "
          f"({video_metadata['source_fps']}fps, {video_metadata['duration_sec']}s)\n")

    # Step 2. 모델 한 번만 로드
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

    # Step 3. Segmentation (같은 모델, 텍스트만 사용)
    print(f"🔍 Segmenting instruction with {EVAL_MODEL_NAME}...")
    segments = segment_instruction(instruction, model, processor)
    print(f"✅ Identified {len(segments)} atomic steps:")
    for i, seg in enumerate(segments, 1):
        print(f"   {i}. {seg}")
    print()

    # Step 4. Depth estimation (CPU — GPU와 메모리 독립적이라 동시 가능)
    print(f"📐 Computing per-window depth stats ({len(segments)} windows, CPU)...")
    depth_pipe = load_depth_model()
    depth_stats = compute_window_depths(frames, n_windows=len(segments), video_metadata=video_metadata, depth_pipe=depth_pipe)
    del depth_pipe
    gc.collect()
    print(f"✅ Depth stats computed\n")

    # Step 5. Single-pass evaluation for all segments (temporal ordering enforced)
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
        scene_desc = res.get("scene_description", "")
        lm_named = res.get("landmarks_named", "")
        lm_visible = res.get("landmarks_visible", "")
        depth_j = res.get("depth_judgment", "")

        results.append({
            "segment": seg,
            "time_window": res.get("time_window", f"{i}/{len(segments)}"),
            "label_evidence": label_ev,
            "scene_description": scene_desc,
            "landmarks_named": lm_named,
            "landmarks_visible": lm_visible,
            "depth_judgment": depth_j,
            "satisfied": satisfied,
            "confidence": confidence,
            "reason": reason,
        })

        score = confidence if satisfied else 0.0
        scores.append(score)

        status = "✅" if satisfied else "❌"
        print(f"   [{i}/{len(segments)}] {status} \"{seg}\"")
        print(f"        window={res.get('time_window','?')} | labels=[{label_ev}]")
        print(f"        scene: {scene_desc}")
        print(f"        landmarks named=[{lm_named}] | visible=[{lm_visible}]")
        print(f"        depth: {depth_j}")
        print(f"        satisfied={satisfied} | conf={confidence:.2f} | {reason}\n")

    # Step 5. 모델 언로드
    print(f"🗑️  Unloading {EVAL_MODEL_NAME}...")
    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()
    print(f"✅ Unloaded.\n")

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
# 5. Example usage
# ===============================
if __name__ == "__main__":
    video_path = "/data/kyungjun/VLN/ETP-R1/data/logs/video/release_r2r_grpo_val_unseen/zsNo4HB9uLZ-2-pano-SPL0.00.mp4"
    instruction = "Walk out of the bedroom through the open door into the hallway. Turn the corner and walk into the dining area. Pass the dining table and walk  into the living room area towards the television. Stop near the chair and open sliding doors to outside. "

    output = evaluate_instruction_video(
        video_path=video_path,
        instruction=instruction,
    )

    print("\n" + "="*70)
    print("📊 FINAL EVALUATION RESULTS")
    print("="*70)
    print(json.dumps(output, indent=2, ensure_ascii=False))

    print(f"\n{'='*70}")
    print(f"🎯 Overall Score: {output['overall_score']:.1%}")
    print(f"✅ Steps Satisfied: {output['satisfied_count']}/{output['num_segments']}")
    print(f"🤖 Model: {output['model']}")
    print(f"{'='*70}\n")

    print("📋 SEGMENT-BY-SEGMENT BREAKDOWN:")
    print("-"*70)
    for i, seg_result in enumerate(output['segments'], 1):
        status = "✅ PASS" if seg_result['satisfied'] else "❌ FAIL"
        print(f"{i}. {status} | conf={seg_result['confidence']:.2f}")
        print(f"   Step    : \"{seg_result['segment']}\"")
        print(f"   Scene   : {seg_result.get('scene_description', '')}")
        print(f"   LM named: {seg_result.get('landmarks_named', '')}")
        print(f"   LM seen : {seg_result.get('landmarks_visible', '')}")
        print(f"   Reason  : {seg_result['reason']}\n")