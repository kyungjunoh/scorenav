"""
Stage A graph-only future-rollout function.

No new visual observations are generated. The imagined position is moved
to a ghost's location; gmap_pos_fts are recomputed; gmap_visited_masks are
updated; then the existing policy is called once to get the next logits and
cross-attention scores.

MC dropout mode: policy.net is called in train() mode so dropout layers
stay active, creating stochastic diversity across repeated rollouts.
"""

from contextlib import contextmanager
from typing import Set

import numpy as np
import torch


@contextmanager
def _maybe_train_mode(net, enable: bool):
    """Temporarily switch net to train mode (enables dropout) if enable=True."""
    if not enable:
        with torch.no_grad():
            yield
        return
    was_training = net.training
    net.train()
    try:
        yield
    finally:
        if not was_training:
            net.eval()


def future_rollout_fn(
    trainer,
    b_idx: int,
    nav_inputs: dict,
    policy,
    world_model,          # unused for Stage A (None)
    gmap,
    imag_cur_vp: str,
    imag_cur_pos,
    imag_cur_ori,
    visited_ghosts: Set[str],
    mc_dropout: bool = False,
) -> dict:
    """
    One imagined navigation step from a ghost position (graph-only).

    Args:
        mc_dropout: If True, runs policy.net in train() mode so dropout
                    layers stay active, creating stochastic diversity.
                    Use this to replicate the 'Argmax + dropout' setting.
    """
    imag_inp = trainer._nav_gmap_imag_variable_single(
        b_idx=b_idx,
        orig_nav_inputs=nav_inputs,
        imag_cur_vp=imag_cur_vp,
        imag_cur_pos=np.asarray(imag_cur_pos),
        imag_cur_ori=imag_cur_ori,
        visited_ghosts=visited_ghosts,
    )
    net = policy.net.module if hasattr(policy.net, 'module') else policy.net
    with _maybe_train_mode(net, mc_dropout):
        with torch.no_grad():
            imag_out = policy.net(**imag_inp)
    return imag_out
