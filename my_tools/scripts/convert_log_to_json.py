#!/usr/bin/env python3
import re
import json
import sys
from pathlib import Path

if len(sys.argv) < 3:
    print("Usage: convert_log_to_json.py <logfile> <out_json>")
    sys.exit(2)

log_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
text = log_path.read_text()

# Find all status lines like: [Z6MF...-1301-nogt-SPL0.00] NOT SATISFIED | SPL=0.0 | 74.3s
status_re = re.compile(r"\[([^\]]+)\]\s+(SATISFIED|NOT SATISFIED)\s+\|\s+SPL=([0-9.]+)\s+\|\s+([0-9.]+)s", re.IGNORECASE)

results = {}
for m in status_re.finditer(text):
    vid_key = m.group(1)
    verdict_raw = m.group(2)
    spl = float(m.group(3))
    elapsed = float(m.group(4))

    # Normalize verdict to lowercase 'satisfied'/'not satisfied'
    verdict = verdict_raw.lower()
    if verdict == 'satified':
        verdict = 'satisfied'

    # Attempt to extract the "Reason: ..." block that follows this match
    # We search from end of this match to next status or next [INFO] or end of file
    start_pos = m.end()
    next_split = len(text)
    # look for next '[' that starts a new bracketed block (video or INFO)
    next_bracket = text.find('\n[', start_pos)
    if next_bracket != -1:
        next_split = next_bracket
    block = text[start_pos:next_split]

    # Prefer the indented "Reason:" (with two spaces) if present
    reason_match = re.search(r"\n\s{2}Reason:\s*(.+)", block, re.DOTALL)
    if reason_match:
        reason = reason_match.group(1).strip()
        # remove repeated leading two-space prefixes in subsequent lines
        reason = re.sub(r"\n\s{2}", "\n", reason).strip()
    else:
        # fallback: try to find earlier Raw model output reason
        raw_reason_match = re.search(r"Raw model output:\s*\nverdict:\s*[\w ]+\s*\nreason:\s*(.+?)(?=\n\[|\n\[INFO|$)", text[:start_pos], re.DOTALL)
        reason = raw_reason_match.group(1).strip() if raw_reason_match else ""

    # Derive filename and ids if possible
    filename = vid_key + ".mp4"
    parts = vid_key.split('-')
    scan_id = parts[0] if len(parts) > 0 else ""
    episode_id = parts[1] if len(parts) > 1 else ""

    results[vid_key] = {
        "video": filename,
        "scan_id": scan_id,
        "episode_id": episode_id,
        "spl": spl,
        "verdict": verdict,
        "reason": reason,
        "elapsed_sec": elapsed
    }

# Ensure output directory exists
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
print(f"Wrote {len(results)} entries to {out_path}")
