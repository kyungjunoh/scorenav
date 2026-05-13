"""
Utility to load and inspect extracted oracle dataset shards.

Usage:
    python scripts/load_oracle_dataset.py data/oracle_dataset/val_unseen_k6_n200
"""

import sys
import os
import pickle
import json
import glob
import numpy as np
from collections import Counter


def load_shards(dataset_dir):
    pattern = os.path.join(dataset_dir, "shard_*.pkl")
    paths   = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards found in {dataset_dir}")
    records = []
    for p in paths:
        with open(p, 'rb') as f:
            records.extend(pickle.load(f))
    return records


def summarize(records):
    n_steps    = len(records)
    ep_ids     = set(r['ep_id'] for r in records)
    all_cands  = [c for r in records for c in r['candidates']]
    total_cands = len(all_cands)

    label_counts = Counter(c['label'] for c in all_cands)

    step1_ndtws    = np.array([c['step1_ndtw']     for c in all_cands])
    delta_ndtws    = np.array([c['delta_ndtw']      for c in all_cands])
    prog_deltas    = np.array([c['progress_delta']  for c in all_cands])
    prog_scores    = np.array([c['progress_score']  for c in all_cands])

    prog_gains   = np.array([r['oracle_prog_gain'] for r in records])
    s1_gains     = np.array([r['oracle_s1_gain']   for r in records])
    base_deltas  = np.array([r['base_model_s1'] - r['current_ndtw'] for r in records])

    # step2 coverage
    has_s2_best  = [c['step2_best'] is not None for c in all_cands]
    has_s2_greed = [c['step2_greedy_ndtw'] is not None for c in all_cands]

    # pairwise
    all_pairs   = [p for r in records for p in r['pairwise']]
    n_strong    = sum(1 for p in all_pairs if p['strength'] == 'strong')
    n_weak      = sum(1 for p in all_pairs if p['strength'] == 'weak')

    print(f"\n{'='*64}")
    print("ORACLE DATASET SUMMARY")
    print(f"{'='*64}")
    print(f"Episodes        : {len(ep_ids)}")
    print(f"Timesteps       : {n_steps}")
    print(f"Candidates      : {total_cands}  (avg {total_cands/max(n_steps,1):.1f}/step)")
    print(f"\nLabel distribution  (progress_score = step1 + α·step2_best):")
    for lbl in ['GOOD', 'NEUTRAL', 'FAIL']:
        n = label_counts.get(lbl, 0)
        print(f"  {lbl:7s}: {n:6d}  ({100*n/max(total_cands,1):.1f}%)")
    print(f"\nstep1 nDTW      : mean={step1_ndtws.mean():.4f}  std={step1_ndtws.std():.4f}")
    print(f"step1 delta     : mean={delta_ndtws.mean():.4f}  >0: {(delta_ndtws>0).mean():.1%}")
    print(f"progress_delta  : mean={prog_deltas.mean():.4f}  >0: {(prog_deltas>0).mean():.1%}")
    print(f"\nOracle progress gain  (oracle_best_prog - base_model_prog):")
    print(f"  mean={prog_gains.mean():.4f}  median={np.median(prog_gains):.4f}"
          f"  >0: {(prog_gains>0).mean():.1%}  >0.05: {(prog_gains>0.05).mean():.1%}")
    print(f"\nOracle step1 gain     (oracle_best_s1 - base_model_s1):")
    print(f"  mean={s1_gains.mean():.4f}  median={np.median(s1_gains):.4f}"
          f"  >0: {(s1_gains>0).mean():.1%}")
    print(f"\nBase model step1 delta_ndtw:")
    print(f"  mean={base_deltas.mean():.4f}  >0: {(base_deltas>0).mean():.1%}")
    print(f"\nstep2_best coverage   : {np.mean(has_s2_best):.1%}  (of candidate slots)")
    print(f"step2_greedy coverage : {np.mean(has_s2_greed):.1%}")

    if any(has_s2_best):
        s2b = np.array([c['step2_best']['ndtw'] for c in all_cands if c['step2_best'] is not None])
        print(f"step2_best nDTW       : mean={s2b.mean():.4f}  std={s2b.std():.4f}")

    print(f"\nPairwise pairs  : strong={n_strong}  weak={n_weak}  total={n_strong+n_weak}")
    print(f"{'='*64}")


def print_sample(records, n=3):
    print(f"\nSample records (first {n}):")
    for r in records[:n]:
        print(f"\n  ep={r['ep_id']} step={r['step_idx']}"
              f"  cur_ndtw={r['current_ndtw']:.4f}"
              f"  oracle_prog_gain={r['oracle_prog_gain']:+.4f}")
        for c in r['candidates']:
            s2_str = (
                f"  s2b={c['step2_best']['ndtw']:.4f}"
                if c.get('step2_best') else ""
            )
            print(f"    rank={c['rank']}  logit={c['base_logit']:.3f}"
                  f"  s1={c['step1_ndtw']:.4f}  Δ={c['delta_ndtw']:+.4f}"
                  f"  prog={c['progress_score']:.4f}  [{c['label']}]{s2_str}")
        print(f"    pairwise: {len(r['pairwise'])} pairs"
              f"  ({sum(1 for p in r['pairwise'] if p['strength']=='strong')} strong)")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    dataset_dir = sys.argv[1]
    records     = load_shards(dataset_dir)
    summarize(records)
    print_sample(records)

    stats_path = os.path.join(dataset_dir, 'stats.json')
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
        print(f"\nextraction stats.json:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
