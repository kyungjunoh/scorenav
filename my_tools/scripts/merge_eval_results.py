#!/usr/bin/env python3
import json
from pathlib import Path
import sys

if len(sys.argv) < 4:
    print("Usage: merge_eval_results.py <existing_json> <new_json> <out_json>")
    sys.exit(2)

existing = Path(sys.argv[1])
new = Path(sys.argv[2])
out = Path(sys.argv[3])

data = {}
if existing.exists():
    with existing.open('r', encoding='utf-8') as f:
        data = json.load(f)
else:
    print(f"Existing file {existing} not found; starting from empty.")

with new.open('r', encoding='utf-8') as f:
    newdata = json.load(f)

# Merge: prefer entries in existing, but ensure new entries are added/updated
# We'll update existing with new (so new overrides if keys collide)
merged = dict(data)
merged.update(newdata)

out.parent.mkdir(parents=True, exist_ok=True)
with out.open('w', encoding='utf-8') as f:
    json.dump(merged, f, indent=2, ensure_ascii=False)

print(f"Merged {len(data)} existing + {len(newdata)} new -> {len(merged)} total saved to {out}")
