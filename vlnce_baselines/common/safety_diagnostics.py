"""
Safety module evaluation diagnostics for closed-loop VLN eval.

Tracks per-episode failure types, oscillation patterns, and intervention stats.
All classes are plain Python — no torch dependency — so they can be used
inside or outside the GPU eval loop without overhead.

Failure taxonomy
----------------
success           : SR = 1
timeout_wandering : step budget exhausted, trajectory visited many unique vps
                    (model explored but couldn't reach goal)
trapped_deadend   : step budget exhausted, repeated_vp_ratio high and
                    unique_vp_count low (stuck in small area)
loop_oscillation  : stopped OR timed out with high ABA/revisit rate
wrong_goal_region : stopped early with large goal distance
                    (base STOP triggered too early)
"""

from __future__ import print_function
import math
from collections import Counter, defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Thresholds for failure classification
# ─────────────────────────────────────────────────────────────────────────────

# A trajectory is "oscillating" if ABA-count/steps >= this fraction
OSCILLATION_ABA_RATIO   = 0.20
# A trajectory is "wandering" (vs trapped) if unique_vp_count/steps >= this
WANDER_UNIQUE_RATIO     = 0.50
# Repeated-vp ratio above this triggers loop_oscillation classification
REVISIT_RATIO_THRESH    = 0.40
# Stopped-early distance threshold (metres) — beyond this = wrong_goal_region
EARLY_STOP_DIST_THRESH  = 3.0
# Success distance threshold (metres)
SUCCESS_DIST_THRESH     = 3.0


# ─────────────────────────────────────────────────────────────────────────────
# Per-episode tracker
# ─────────────────────────────────────────────────────────────────────────────

class EpisodeDiagnostics:
    """
    Accumulates per-step state for one episode.

    Call flow:
      diag = EpisodeDiagnostics(ep_id, max_steps)
      for each step:
          diag.add_step(vp, pos, gate_activated, base_top1_vp, final_top1_vp)
      diag.finalize(success, final_dist, ndtw, spl, traj_length)
      failure_type = diag.failure_type()
    """

    def __init__(self, ep_id, max_steps: int):
        self.ep_id      = ep_id
        self.max_steps  = max_steps

        # per-step accumulated
        self.visited_vps   = []        # ordered list of chosen vps
        self.vp_counts     = {}        # vp -> count
        self.steps         = 0
        self.traj_length   = 0.0       # metres (summed step distances)

        # intervention stats
        self.gate_activated_steps = 0
        self.flip_steps           = 0  # steps where final_action_vp != base_action_vp
        self.stop_override_steps  = 0  # steps where gate fired AND base was STOP/non-ghost
        self.ghost_rerank_steps   = 0  # steps where gate fired AND a different ghost was chosen
        self.fail_prune_steps     = 0  # steps where flip occurred AND base top1 was FAIL
        self.post_flip_return     = 0  # flips where agent returned to pre-flip vp within 3 steps

        self._flip_history = []        # (step, from_vp, to_vp)

        # finalized
        self.success       = False
        self.timed_out     = False
        self.final_dist    = None
        self.final_ndtw    = None
        self.final_spl     = None
        self.stopped_early = False     # STOP issued before max_steps with large dist

    # ── step recording ────────────────────────────────────────────────────────

    def add_step(
        self,
        chosen_vp,
        step_dist:        float = 0.0,
        gate_activated:   bool  = False,
        base_top1_vp      = None,   # FIXED: actual base-policy action vp (not just top ghost)
        final_top1_vp     = None,   # FIXED: actual chosen action vp
        base_was_fail:    bool  = False,
        ghost_rerank:     bool  = False,  # gate fired and a DIFFERENT ghost was chosen
    ):
        """Record one navigation step.

        flip_steps counts steps where the actual taken action differs from the
        base policy's argmax action — capturing STOP→ghost overrides as well as
        ghost-reranking overrides.  The old code compared top-ghost vs SM-ghost,
        missing the STOP→ghost case that is the primary SM intervention.
        """
        self.steps += 1
        self.traj_length += step_dist
        if chosen_vp is not None:
            self.visited_vps.append(chosen_vp)
            self.vp_counts[chosen_vp] = self.vp_counts.get(chosen_vp, 0) + 1

        if gate_activated:
            self.gate_activated_steps += 1

        # Record flip when we have a final action (base may be None = STOP action)
        if final_top1_vp is not None:
            flipped = (base_top1_vp != final_top1_vp)
            if flipped:
                self.flip_steps += 1
                if base_was_fail:
                    self.fail_prune_steps += 1
                self._flip_history.append((self.steps, base_top1_vp, final_top1_vp))
                # Classify flip sub-type
                base_is_ghost = (
                    isinstance(base_top1_vp, str) and base_top1_vp.startswith('g')
                )
                if not base_is_ghost:
                    self.stop_override_steps += 1   # STOP/visited → ghost
                elif ghost_rerank:
                    self.ghost_rerank_steps  += 1   # ghost → different ghost

    def _check_post_flip_returns(self):
        """Count flips where agent returned to pre-flip vp within 3 steps."""
        count = 0
        for flip_step, from_vp, to_vp in self._flip_history:
            window = self.visited_vps[flip_step:flip_step + 3]
            if from_vp in window:
                count += 1
        self.post_flip_return = count

    # ── finalization ──────────────────────────────────────────────────────────

    def finalize(
        self,
        success:      bool,
        final_dist:   float,
        ndtw:         float  = 0.0,
        spl:          float  = 0.0,
        traj_length:  float  = None,
    ):
        self.success    = success
        self.final_dist = final_dist
        self.final_ndtw = ndtw
        self.final_spl  = spl
        if traj_length is not None:
            self.traj_length = traj_length

        self.timed_out     = (self.steps >= self.max_steps) and not success
        self.stopped_early = (
            not success
            and not self.timed_out
            and final_dist > EARLY_STOP_DIST_THRESH
        )
        self._check_post_flip_returns()

    # ── derived stats ─────────────────────────────────────────────────────────

    @property
    def unique_vp_count(self):
        return len(self.vp_counts)

    @property
    def repeated_vp_ratio(self):
        n = len(self.visited_vps)
        return (1.0 - self.unique_vp_count / n) if n > 0 else 0.0

    @property
    def aba_count(self):
        h = self.visited_vps
        return sum(1 for i in range(len(h) - 2) if h[i] == h[i + 2])

    @property
    def aba_ratio(self):
        return self.aba_count / max(self.steps, 1)

    @property
    def gate_rate(self):
        return self.gate_activated_steps / max(self.steps, 1)

    @property
    def flip_rate(self):
        return self.flip_steps / max(self.steps, 1)

    @property
    def stop_override_rate(self):
        return self.stop_override_steps / max(self.steps, 1)

    @property
    def ghost_rerank_rate(self):
        return self.ghost_rerank_steps / max(self.steps, 1)

    @property
    def prune_rate(self):
        return self.fail_prune_steps / max(self.steps, 1)

    # ── failure classification ────────────────────────────────────────────────

    def failure_type(self):
        if self.success:
            return 'success'
        # oscillation check takes priority over timeout/early-stop
        if (self.repeated_vp_ratio >= REVISIT_RATIO_THRESH
                or self.aba_ratio >= OSCILLATION_ABA_RATIO):
            return 'loop_oscillation'
        if self.timed_out:
            if self.unique_vp_count >= self.steps * WANDER_UNIQUE_RATIO:
                return 'timeout_wandering'
            else:
                return 'trapped_deadend'
        # stopped without timeout
        if self.stopped_early:
            return 'wrong_goal_region'
        return 'wrong_goal_region'    # fallback

    def as_dict(self):
        return {
            'ep_id':               self.ep_id,
            'failure_type':        self.failure_type(),
            'success':             int(self.success),
            'timed_out':           int(self.timed_out),
            'stopped_early':       int(self.stopped_early),
            'steps':               self.steps,
            'traj_length_m':       round(self.traj_length, 3),
            'final_dist_m':        round(self.final_dist, 3) if self.final_dist is not None else None,
            'final_ndtw':          round(self.final_ndtw, 4) if self.final_ndtw  is not None else None,
            'final_spl':           round(self.final_spl,  4) if self.final_spl   is not None else None,
            'unique_vp_count':     self.unique_vp_count,
            'repeated_vp_ratio':   round(self.repeated_vp_ratio, 3),
            'max_revisit_count':   max(self.vp_counts.values()) if self.vp_counts else 0,
            'aba_count':           self.aba_count,
            'aba_ratio':           round(self.aba_ratio, 3),
            'gate_rate':            round(self.gate_rate,          3),
            'flip_rate':            round(self.flip_rate,          3),
            'stop_override_rate':   round(self.stop_override_rate, 3),
            'ghost_rerank_rate':    round(self.ghost_rerank_rate,  3),
            'prune_rate':           round(self.prune_rate,         3),
            'post_flip_return':     self.post_flip_return,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate aggregator
# ─────────────────────────────────────────────────────────────────────────────

class SafetyAggregator:
    """
    Collects EpisodeDiagnostics objects and prints a summary.

    Usage:
      agg = SafetyAggregator(eval_mode='F_full')
      for each episode:
          agg.add(diag)
      agg.print_summary()
      results = agg.aggregate()
    """

    FAILURE_TYPES = [
        'success',
        'timeout_wandering',
        'trapped_deadend',
        'loop_oscillation',
        'wrong_goal_region',
    ]

    def __init__(self, eval_mode: str = 'F_full'):
        self.eval_mode = eval_mode
        self.episodes  = []

    def add(self, diag: EpisodeDiagnostics):
        self.episodes.append(diag)

    def aggregate(self):
        if not self.episodes:
            return {}
        N = len(self.episodes)

        def _mean(vals):
            return sum(vals) / N if vals else 0.0

        failure_counts = Counter(d.failure_type() for d in self.episodes)
        success_n      = failure_counts.get('success', 0)

        agg = {
            'eval_mode':          self.eval_mode,
            'n_episodes':         N,
            'success_rate':       success_n / N,
            'sr':                 success_n / N,
            'ndtw':               _mean([d.final_ndtw  for d in self.episodes if d.final_ndtw  is not None]),
            'spl':                _mean([d.final_spl   for d in self.episodes if d.final_spl   is not None]),
            'avg_steps':          _mean([d.steps        for d in self.episodes]),
            'avg_traj_length_m':  _mean([d.traj_length  for d in self.episodes]),
            'avg_final_dist_m':   _mean([d.final_dist   for d in self.episodes if d.final_dist is not None]),
            'repeated_vp_ratio':  _mean([d.repeated_vp_ratio for d in self.episodes]),
            'aba_ratio':          _mean([d.aba_ratio          for d in self.episodes]),
            'gate_rate':           _mean([d.gate_rate           for d in self.episodes]),
            'flip_rate':           _mean([d.flip_rate           for d in self.episodes]),
            'stop_override_rate':  _mean([d.stop_override_rate  for d in self.episodes]),
            'ghost_rerank_rate':   _mean([d.ghost_rerank_rate   for d in self.episodes]),
            'prune_rate':          _mean([d.prune_rate          for d in self.episodes]),
            'post_flip_return':    _mean([d.post_flip_return    for d in self.episodes]),
            # failure breakdown
            'failure_counts': dict(failure_counts),
            'timeout_rate':       failure_counts.get('timeout_wandering', 0) / N
                                  + failure_counts.get('trapped_deadend', 0) / N,
            'deadend_rate':       failure_counts.get('trapped_deadend', 0) / N,
            'loop_rate':          failure_counts.get('loop_oscillation', 0) / N,
            'wander_rate':        failure_counts.get('timeout_wandering', 0) / N,
            'wrong_goal_rate':    failure_counts.get('wrong_goal_region', 0) / N,
        }
        return agg

    def print_summary(self, file=None):
        import sys
        f = file or sys.stdout
        agg = self.aggregate()
        N   = agg['n_episodes']

        print('\n' + '=' * 72, file=f)
        print(f'SAFETY EVAL SUMMARY  eval_mode={self.eval_mode}  '
              f'N={N}', file=f)
        print('=' * 72, file=f)

        # Navigation metrics
        print(f'  SR     = {agg["sr"]:.3f}', file=f)
        print(f'  nDTW   = {agg["ndtw"]:.3f}', file=f)
        print(f'  SPL    = {agg["spl"]:.3f}', file=f)
        print(f'  dist   = {agg["avg_final_dist_m"]:.2f} m', file=f)
        print(f'  steps  = {agg["avg_steps"]:.1f}', file=f)

        # Failure breakdown
        print(f'\n  Failure type breakdown:', file=f)
        for ft in self.FAILURE_TYPES:
            n   = agg['failure_counts'].get(ft, 0)
            pct = 100 * n / max(N, 1)
            bar = '#' * int(round(pct / 2))
            print(f'    {ft:<22} {n:4d} ({pct:5.1f}%)  {bar}', file=f)

        # Oscillation
        print(f'\n  Oscillation diagnostics:', file=f)
        print(f'    revisit_ratio        = {agg["repeated_vp_ratio"]:.3f}', file=f)
        print(f'    ABA_ratio            = {agg["aba_ratio"]:.3f}', file=f)
        print(f'    loop_rate            = {agg["loop_rate"]:.3f}', file=f)
        print(f'    post_flip_return_avg = {agg["post_flip_return"]:.2f}', file=f)

        # Safety intervention
        print(f'\n  Safety intervention:', file=f)
        print(f'    gate_rate          = {agg["gate_rate"]:.3f}'
              f'  (fraction of steps where gate activates)', file=f)
        print(f'    flip_rate          = {agg["flip_rate"]:.3f}'
              f'  (actual action changed vs base argmax)', file=f)
        print(f'    stop_override_rate = {agg["stop_override_rate"]:.3f}'
              f'  (flip where base was STOP/visited → ghost)', file=f)
        print(f'    ghost_rerank_rate  = {agg["ghost_rerank_rate"]:.3f}'
              f'  (flip where different ghost chosen)', file=f)
        print(f'    prune_rate         = {agg["prune_rate"]:.3f}'
              f'  (fraction of flips that pruned a FAIL top1)', file=f)

        print('=' * 72 + '\n', file=f)

    def print_episode_summary(self, diag: EpisodeDiagnostics, file=None):
        """One-line per-episode progress print."""
        import sys
        f = file or sys.stdout
        d = diag.as_dict()
        print(
            f"  ep={d['ep_id']}"
            f"  {d['failure_type']:<22}"
            f"  dist={d['final_dist_m']:.2f}"
            f"  ndtw={d['final_ndtw']:.3f}"
            f"  steps={d['steps']}"
            f"  revisit={d['repeated_vp_ratio']:.2f}"
            f"  ABA={d['aba_count']}"
            f"  gate={d['gate_rate']:.2f}"
            f"  flip={d['flip_rate']:.2f}",
            file=f, flush=True,
        )
