#!/usr/bin/env python3
"""
Print a summary table of all knockout ablation runs.

Usage:
    python scripts/summarize_knockout.py data/safety_module
    python scripts/summarize_knockout.py data/safety_module --sort fail_auc
"""

import argparse
import glob
import json
import os
import sys


COLS = [
    ('fail_acc',       'fail_acc',    '{:.3f}'),
    ('fail_auc',       'fail_auroc',  '{:.3f}'),
    ('pair_all',       'pair_acc_all',    '{:.3f}'),
    ('pair_strong',    'pair_acc_strong', '{:.3f}'),
    ('pair_weak',      'pair_acc_weak',   '{:.3f}'),
    ('gate%',          'gate_rate',   '{:.1%}'),
    ('flip%',          'flip_rate',   '{:.1%}'),
    ('prune%',         'prune_rate',  '{:.1%}'),
    ('val_loss',       'loss_total',  '{:.4f}'),
]

# canonical display order
MODE_ORDER = ['full', 'no_step2', 'no_visual', 'geo_base_only', 'visual_only', 'no_base']


def best_epoch_metrics(log_path):
    """Return val metrics from the epoch with highest val_pair_acc_strong."""
    best_val = -1.0
    best_row = None
    with open(log_path) as f:
        for line in f:
            row = json.loads(line)
            metric = row.get('val_pair_acc_strong', row.get('val_fail_auroc', 0.0))
            if metric > best_val:
                best_val = metric
                best_row = row
    return best_row


def load_run(run_dir):
    """Load config + best-epoch metrics from a single knockout run dir."""
    cfg_path = os.path.join(run_dir, 'config.json')
    log_path = os.path.join(run_dir, 'train_log.jsonl')

    if not os.path.exists(log_path):
        return None

    # infer feature_mode from config.json (new runs) or directory name (old runs)
    feature_mode = os.path.basename(run_dir)
    if feature_mode.startswith('knockout_'):
        feature_mode = feature_mode[len('knockout_'):]

    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        feature_mode = cfg.get('feature_mode', feature_mode)

    metrics = best_epoch_metrics(log_path)
    if metrics is None:
        return None

    return {'feature_mode': feature_mode, 'metrics': metrics}


def fmt(row, col_key, fmt_str):
    val = row['metrics'].get(f'val_{col_key}', row['metrics'].get(col_key))
    if val is None:
        return 'N/A'.rjust(len(fmt_str.format(0.0)))
    return fmt_str.format(val)


def print_table(runs, sort_key=None):
    if sort_key:
        runs = sorted(runs, key=lambda r: r['metrics'].get(f'val_{sort_key}',
                                                            r['metrics'].get(sort_key, 0.0)),
                      reverse=True)
    else:
        # canonical order
        order = {m: i for i, m in enumerate(MODE_ORDER)}
        runs = sorted(runs, key=lambda r: order.get(r['feature_mode'], 99))

    # header
    header_parts  = [f"{'feature_mode':<16}"]
    sep_parts     = ['-' * 16]
    for h, _, fstr in COLS:
        w = max(len(h), len(fstr.format(0.0)))
        header_parts.append(f"{h:>{w}}")
        sep_parts.append('-' * w)

    print('\n' + '=' * 80)
    print('KNOCKOUT ABLATION SUMMARY  (best-epoch val metrics)')
    print('=' * 80)
    print('  '.join(header_parts))
    print('  '.join(sep_parts))

    for r in runs:
        parts = [f"{r['feature_mode']:<16}"]
        for _, col_key, fstr in COLS:
            w = max(len(fstr.format(0.0)), len([h for h, k, _ in COLS if k == col_key][0]))
            v = fmt(r, col_key, fstr)
            parts.append(v.rjust(w))
        print('  '.join(parts))

    print('=' * 80)

    # interpretation hints
    full_row = next((r for r in runs if r['feature_mode'] == 'full'), None)
    geo_row  = next((r for r in runs if r['feature_mode'] in ('no_visual', 'geo_base_only')), None)
    if full_row and geo_row:
        full_auc  = full_row['metrics'].get('val_fail_auroc', 0.0)
        geo_auc   = geo_row['metrics'].get('val_fail_auroc', 0.0)
        full_pair = full_row['metrics'].get('val_pair_acc_strong', 0.0)
        geo_pair  = geo_row['metrics'].get('val_pair_acc_strong', 0.0)
        gap_auc   = full_auc  - geo_auc
        gap_pair  = full_pair - geo_pair
        print()
        print(f"  full vs geo_base_only:")
        print(f"    Δfail_auc     = {gap_auc:+.3f}  ({'visual adds signal' if gap_auc > 0.03 else 'visual marginal' if gap_auc > 0.01 else 'geometry/base shortcut'})")
        print(f"    Δpair_strong  = {gap_pair:+.3f}  ({'visual adds signal' if gap_pair > 0.03 else 'visual marginal' if gap_pair > 0.01 else 'geometry/base shortcut'})")

    no_base_row = next((r for r in runs if r['feature_mode'] == 'no_base'), None)
    if full_row and no_base_row:
        full_pair = full_row['metrics'].get('val_pair_acc_strong', 0.0)
        nb_pair   = no_base_row['metrics'].get('val_pair_acc_strong', 0.0)
        gap_pair  = full_pair - nb_pair
        print(f"\n  full vs no_base (logit_z + rank removed):")
        print(f"    Δpair_strong  = {gap_pair:+.3f}  ({'heavy base-logit dependence' if gap_pair > 0.05 else 'moderate dependence' if gap_pair > 0.02 else 'robust to base signal'})")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('base_dir',  help='Parent dir containing knockout_* subdirs')
    p.add_argument('--sort',    default=None,
                   help='Sort by this val metric key (e.g. fail_auroc, pair_acc_strong)')
    p.add_argument('--include_full_dir', default=None,
                   help='Also include a non-knockout run dir (e.g. data/safety_module/full_v1)')
    args = p.parse_args()

    run_dirs = sorted(glob.glob(os.path.join(args.base_dir, 'knockout_*')))
    if args.include_full_dir and os.path.isdir(args.include_full_dir):
        run_dirs.append(args.include_full_dir)

    if not run_dirs:
        print(f"No knockout_* directories found in {args.base_dir}", file=sys.stderr)
        sys.exit(1)

    runs = []
    for d in run_dirs:
        r = load_run(d)
        if r is None:
            print(f"  [skip] {d} — no train_log.jsonl or empty", file=sys.stderr)
            continue
        runs.append(r)
        print(f"  loaded: {r['feature_mode']}  (best pair_s="
              f"{r['metrics'].get('val_pair_acc_strong', 0.0):.3f}  "
              f"fail_auc={r['metrics'].get('val_fail_auroc', 0.0):.3f})",
              file=sys.stderr)

    if not runs:
        print("No completed runs found.", file=sys.stderr)
        sys.exit(1)

    print_table(runs, sort_key=args.sort)


if __name__ == '__main__':
    main()
