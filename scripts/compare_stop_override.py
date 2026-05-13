#!/usr/bin/env python3
"""
Paired Helpful / Harmful / Neutral analysis for STOP override experiments.

Compare A_base_only vs G_stop_override_only (or any two eval modes) on the
same episode subset.  Outputs per-episode classification and aggregate stats.

Usage:
    python scripts/compare_stop_override.py \
        --base_dir   data/eval_safety/val_unseen_A_base_only_n200 \
        --override_dir data/eval_safety/val_unseen_G_stop_override_only_n200 \
        --output     data/eval_safety/paired_A_vs_G_n200

Optional:
    --delta_spl_margin  0.05   (minimum SPL improvement to count as Helpful)
    --delta_ndtw_margin 0.03
"""

import argparse
import json
import os
import sys


def load_episodes(run_dir):
    ep_path = os.path.join(run_dir, 'episodes.json')
    if not os.path.exists(ep_path):
        print(f"[ERROR] episodes.json not found in {run_dir}", file=sys.stderr)
        sys.exit(1)
    with open(ep_path) as f:
        return json.load(f)


def classify(base_ep, over_ep, delta_spl=0.05, delta_ndtw=0.03):
    """Return (label, detail_dict) for one episode pair."""
    b_suc = base_ep['success']
    o_suc = over_ep['success']
    b_spl = base_ep.get('final_spl') or 0.0
    o_spl = over_ep.get('final_spl') or 0.0
    b_ndtw = base_ep.get('final_ndtw') or 0.0
    o_ndtw = over_ep.get('final_ndtw') or 0.0
    d_spl  = o_spl - b_spl
    d_ndtw = o_ndtw - b_ndtw

    success_gain = (not b_suc) and o_suc
    success_loss = b_suc and (not o_suc)
    spl_gain = d_spl > delta_spl
    spl_loss = d_spl < -delta_spl

    if success_gain:
        label = 'helpful'
        reason = 'base_failed_G_succeeded'
    elif success_loss:
        label = 'harmful'
        reason = 'base_succeeded_G_failed'
    elif b_suc and o_suc and spl_gain:
        label = 'helpful'
        reason = 'both_success_G_higher_spl'
    elif b_suc and o_suc and spl_loss:
        label = 'harmful'
        reason = 'both_success_G_lower_spl'
    else:
        label = 'neutral'
        reason = 'no_meaningful_change'

    return label, {
        'ep_id':         base_ep['ep_id'],
        'label':         label,
        'reason':        reason,
        'base_success':  b_suc,
        'over_success':  o_suc,
        'base_spl':      round(b_spl, 4),
        'over_spl':      round(o_spl, 4),
        'delta_spl':     round(d_spl, 4),
        'base_ndtw':     round(b_ndtw, 4),
        'over_ndtw':     round(o_ndtw, 4),
        'delta_ndtw':    round(d_ndtw, 4),
        'base_steps':    base_ep.get('steps'),
        'over_steps':    over_ep.get('steps'),
        'base_failure':  base_ep.get('failure_type'),
        'over_failure':  over_ep.get('failure_type'),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base_dir',    required=True,
                   help='episodes.json directory for A_base_only run')
    p.add_argument('--override_dir', required=True,
                   help='episodes.json directory for G_stop_override_only run')
    p.add_argument('--output',      required=True,
                   help='Output directory for paired analysis results')
    p.add_argument('--delta_spl_margin',  type=float, default=0.05)
    p.add_argument('--delta_ndtw_margin', type=float, default=0.03)
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)

    base_eps = load_episodes(args.base_dir)
    over_eps = load_episodes(args.override_dir)

    # Find common episodes
    common = set(base_eps.keys()) & set(over_eps.keys())
    only_base = set(base_eps.keys()) - common
    only_over = set(over_eps.keys()) - common

    if only_base:
        print(f"[WARN] {len(only_base)} episodes only in base: {sorted(only_base)[:5]}...",
              file=sys.stderr)
    if only_over:
        print(f"[WARN] {len(only_over)} episodes only in override: {sorted(only_over)[:5]}...",
              file=sys.stderr)

    print(f"Paired episodes: {len(common)}", flush=True)

    # Classify each episode
    results = []
    counts  = {'helpful': 0, 'harmful': 0, 'neutral': 0}

    for ep_id in sorted(common):
        label, detail = classify(
            base_eps[ep_id], over_eps[ep_id],
            delta_spl=args.delta_spl_margin,
            delta_ndtw=args.delta_ndtw_margin,
        )
        results.append(detail)
        counts[label] += 1

    N = len(results)

    # Aggregate
    helpful = [r for r in results if r['label'] == 'helpful']
    harmful = [r for r in results if r['label'] == 'harmful']

    def _mean(lst, key):
        vals = [r[key] for r in lst if r[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    agg = {
        'n_paired':        N,
        'delta_spl_margin': args.delta_spl_margin,
        'helpful_count':   counts['helpful'],
        'harmful_count':   counts['harmful'],
        'neutral_count':   counts['neutral'],
        'helpful_rate':    round(counts['helpful'] / N, 4),
        'harmful_rate':    round(counts['harmful'] / N, 4),
        'neutral_rate':    round(counts['neutral'] / N, 4),
        # net benefit
        'net_helpful_rate': round((counts['helpful'] - counts['harmful']) / N, 4),
        # macro averages over ALL episodes
        'base_sr':   round(sum(1 for r in results if r['base_success']) / N, 4),
        'over_sr':   round(sum(1 for r in results if r['over_success']) / N, 4),
        'base_spl':  _mean(results, 'base_spl'),
        'over_spl':  _mean(results, 'over_spl'),
        'base_ndtw': _mean(results, 'base_ndtw'),
        'over_ndtw': _mean(results, 'over_ndtw'),
        'mean_delta_spl':  _mean(results, 'delta_spl'),
        'mean_delta_ndtw': _mean(results, 'delta_ndtw'),
        # helpful sub-stats
        'helpful_avg_delta_spl':  _mean(helpful, 'delta_spl'),
        'harmful_avg_delta_spl':  _mean(harmful, 'delta_spl'),
        # step overhead
        'base_avg_steps': _mean(results, 'base_steps'),
        'over_avg_steps': _mean(results, 'over_steps'),
        # helpful/harmful breakdown by failure type
        'harmful_base_failure_counts': {
            ft: sum(1 for r in harmful if r['base_failure'] == ft)
            for ft in ('success', 'wrong_goal_region', 'loop_oscillation',
                       'timeout_wandering', 'trapped_deadend')
        },
    }

    # Save
    paired_path = os.path.join(args.output, 'paired_override_analysis.json')
    agg_path    = os.path.join(args.output, 'paired_summary.json')

    with open(paired_path, 'w') as f:
        json.dump(results, f, indent=2)
    with open(agg_path, 'w') as f:
        json.dump(agg, f, indent=2)

    # Print
    print('\n' + '=' * 64)
    print(f'PAIRED OVERRIDE ANALYSIS   N={N}')
    print(f'  base:     {args.base_dir}')
    print(f'  override: {args.override_dir}')
    print('=' * 64)
    print(f'  Helpful  : {counts["helpful"]:4d}  ({100*agg["helpful_rate"]:.1f}%)')
    print(f'  Harmful  : {counts["harmful"]:4d}  ({100*agg["harmful_rate"]:.1f}%)')
    print(f'  Neutral  : {counts["neutral"]:4d}  ({100*agg["neutral_rate"]:.1f}%)')
    print(f'  Net      : {agg["net_helpful_rate"]:+.4f}')
    print()
    print(f'  SR   : {agg["base_sr"]:.3f} → {agg["over_sr"]:.3f}  '
          f'(Δ={agg["over_sr"]-agg["base_sr"]:+.3f})')
    print(f'  SPL  : {agg["base_spl"]:.3f} → {agg["over_spl"]:.3f}  '
          f'(Δ={agg["mean_delta_spl"]:+.4f} mean per ep)')
    print(f'  nDTW : {agg["base_ndtw"]:.3f} → {agg["over_ndtw"]:.3f}')
    print(f'  Steps: {agg["base_avg_steps"]:.1f} → {agg["over_avg_steps"]:.1f}')
    print('=' * 64)
    print(f'\nPer-episode: {paired_path}')
    print(f'Summary    : {agg_path}')


if __name__ == '__main__':
    main()
