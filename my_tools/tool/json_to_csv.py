#!/usr/bin/env python3
import json
import csv
import argparse
import os
import sys

def parse_args():
    p = argparse.ArgumentParser(description='Convert eval_results.json to CSV')
    p.add_argument('-i', '--input', default='/data/kyungjun/VLN/ETP-R1/my_tools/result/vln_eval_6694_full.json')
    p.add_argument('-o', '--output', default='/data/kyungjun/VLN/ETP-R1/my_tools/no_eval_results.csv')
    p.add_argument('-f', '--format', choices=['json', 'csv'], default='csv', help='output format')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.input):
        print(f'Input file not found: {args.input}', file=sys.stderr)
        sys.exit(1)

    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)

    rows = []
    for key, val in data.items():
        # prefer explicit fields from value; fall back to parsing the key
        scan_id = val.get('scan_id') if isinstance(val, dict) else None
        episode_id = val.get('episode_id') if isinstance(val, dict) else None
        spl = val.get('spl') if isinstance(val, dict) else None
        verdict = val.get('verdict') if isinstance(val, dict) else None

        if not scan_id or not episode_id:
            parts = key.split('-')
            if not scan_id and len(parts) >= 1:
                scan_id = parts[0]
            if not episode_id and len(parts) >= 2:
                episode_id = parts[1]

        rows.append([scan_id, episode_id, spl, verdict])

    def _try_int(x):
        try:
            return int(x)
        except Exception:
            return x

    # sort by scan_id (string) then episode_id (numeric when possible)
    rows.sort(key=lambda r: ((r[0] if r[0] is not None else ''), _try_int(r[1]) if r[1] is not None else -1))

    if args.format == 'csv':
        with open(args.output, 'w', newline='', encoding='utf-8') as csvf:
            writer = csv.writer(csvf)
            writer.writerow(['scene id', 'episode num', 'spl', 'vlm metric'])
            writer.writerows(rows)
    else:
        # Write the full original JSON mapping, but sorted by scan_id then episode_id.
        from collections import OrderedDict

        items = []
        for key, val in data.items():
            scan_id = None
            episode_id = None
            if isinstance(val, dict):
                scan_id = val.get('scan_id')
                episode_id = val.get('episode_id')
            if not scan_id or not episode_id:
                parts = key.split('-')
                if not scan_id and len(parts) >= 1:
                    scan_id = parts[0]
                if not episode_id and len(parts) >= 2:
                    episode_id = parts[1]
            items.append((key, val, scan_id, episode_id))

        items.sort(key=lambda it: ((it[2] if it[2] is not None else ''), _try_int(it[3]) if it[3] is not None else -1))

        sorted_dict = OrderedDict()
        for key, val, _, _ in items:
            sorted_dict[key] = val

        with open(args.output, 'w', encoding='utf-8') as jf:
            json.dump(sorted_dict, jf, ensure_ascii=False, indent=2)

    print(f'Wrote {len(rows)} rows to {args.output}')


if __name__ == '__main__':
    main()
