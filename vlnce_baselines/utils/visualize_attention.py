import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch


def visualize_npz(npz_path, out_dir=None, show=False):
    data = np.load(npz_path, allow_pickle=True)

    # Find attention payload: support keys 'attention', 'attentions', or dict with 'lang_cross_att'/'visn_cross_att'
    attn_obj = None
    for k in ('attention', 'attentions', 'att'):
        if k in data:
            attn_obj = data[k]
            break
    if attn_obj is None and 'attention' not in data and 'attentions' not in data:
        # maybe stored as 'attention' without suffix (e.g., object array)
        if 'attention' in data.files:
            attn_obj = data['attention']
    if attn_obj is None:
        print(f"No attention-like array in {npz_path}")
        return

    txt_masks = data.get('txt_masks', None)
    # try to find token text labels in the npz
    token_keys = ['tokens', 'txt_tokens', 'token_strs', 'tokens_str', 'instr_tokens', 'txt']
    token_texts = None
    for tk in token_keys:
        if tk in data:
            token_texts = data[tk]
            break
    # unwrap zero-dim object array
    if isinstance(token_texts, np.ndarray) and token_texts.shape == ():
        try:
            token_texts = token_texts.item()
        except Exception:
            pass

    # unwrap zero-dim object arrays
    if isinstance(attn_obj, np.ndarray) and attn_obj.shape == ():
        attn_obj = attn_obj.item()

    # If attn_obj is a dict with lang/visn entries, pick lang_cross_att by default
    if isinstance(attn_obj, dict):
        if 'lang_cross_att' in attn_obj:
            raw = attn_obj['lang_cross_att']
        elif 'visn_cross_att' in attn_obj:
            raw = attn_obj['visn_cross_att']
        else:
            # pick first value
            raw = list(attn_obj.values())[0]
    else:
        raw = attn_obj

    # If raw is a torch tensor, move to cpu numpy
    if hasattr(raw, 'cpu'):
        attn_arr = raw.cpu().numpy()
    else:
        attn_arr = np.array(raw)

    # Reduce to 2D matrix (query x key) by averaging layers/heads if present
    if attn_arr.ndim > 2:
        reshaped = attn_arr.reshape(-1, attn_arr.shape[-2], attn_arr.shape[-1])
        attn_mat = reshaped.mean(axis=0)
    else:
        attn_mat = attn_arr

    # If attn_mat contains logits (possibly large negative values), convert to probabilities
    try:
        # stable row-wise softmax
        a = np.array(attn_mat, dtype=float)
        if a.size == 0:
            print('Empty attention matrix')
            return
        # replace -inf/inf/nan
        a = np.nan_to_num(a, nan=-1e9, posinf=1e9, neginf=-1e9)
        # compute softmax per row
        max_per_row = a.max(axis=1, keepdims=True)
        exp = np.exp(a - max_per_row)
        sum_exp = exp.sum(axis=1, keepdims=True)
        # avoid division by zero
        sum_exp[sum_exp == 0] = 1.0
        probs = exp / sum_exp
        attn_mat = probs
    except Exception:
        pass

    # per-token importance: average over queries (rows)
    per_token = attn_mat.mean(axis=0)

    # Ensure mask aligns with token dimension
    if txt_masks is not None:
        mask = np.array(txt_masks).astype(bool)
        if mask.ndim > 1:
            mask = mask.reshape(-1)[: per_token.shape[0]]
        if mask.shape[0] != per_token.shape[0]:
            # if mask corresponds to longer sequence, try matching last dim
            mask = np.ones_like(per_token, dtype=bool)
    else:
        mask = np.ones_like(per_token, dtype=bool)

    tokens = np.arange(len(per_token))
    token_idx = tokens[mask]
    token_vals = per_token[mask]

    # Normalize for visualization
    if token_vals.max() > 0:
        token_vals = token_vals / (token_vals.max() + 1e-12)

    # compute top-k tokens
    k = min(5, len(token_vals))
    topk_idx = np.argsort(-token_vals)[:k]
    topk_tokens = token_idx[topk_idx]
    topk_vals = token_vals[topk_idx]

    # Plot heatmap + bar, highlight top-k
    fig, (ax_hm, ax_bar) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'height_ratios': [3, 1]})
    im = ax_hm.imshow(attn_mat, aspect='auto', cmap='viridis')
    ax_hm.set_ylabel('Query')
    ax_hm.set_xlabel('Token Index')
    fig.colorbar(im, ax=ax_hm, orientation='vertical', fraction=0.02)

    ax_bar.bar(token_idx, token_vals, color='C1')
    # highlight top-k with red edges and annotate with attention values
    for idx, t in enumerate(topk_tokens):
        val = float(topk_vals[idx])
        ax_bar.bar(t, token_vals[t], color='C1', edgecolor='red', linewidth=1.5)
        ax_bar.text(t, token_vals[t] + 0.02, f'{val:.2f}', ha='center', color='red', fontsize=8)

    ax_bar.set_xlabel('Token Index (masked)')
    ax_bar.set_ylabel('Avg Attention')

    base = os.path.basename(npz_path).replace('.npz', '')
    out_dir = out_dir or os.path.dirname(npz_path)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{base}.png")
    # set x tick labels to token text if available
    if token_texts is not None:
        try:
            toks = np.array(token_texts)
            if toks.shape[0] >= token_vals.shape[0]:
                labels = toks[: token_vals.shape[0]]
            else:
                labels = toks
            # place ticks at token_idx positions and rotate labels
            ax_bar.set_xticks(token_idx)
            ax_bar.set_xticklabels([str(x) for x in labels], rotation=45, ha='right', fontsize=8)
            ax_hm.set_xticks(np.arange(len(labels)))
            ax_hm.set_xticklabels([str(x) for x in labels], rotation=45, ha='right', fontsize=6)
        except Exception:
            pass
    plt.tight_layout()
    plt.savefig(out_path)
    if show:
        plt.show()
    plt.close(fig)
    print(f"Saved visualization to {out_path}")


def visualize_dir(dir_path, out_dir=None, recursive=False, show=False):
    files = []
    for root, dirs, filenames in os.walk(dir_path):
        for fn in filenames:
            if fn.endswith('.npz'):
                files.append(os.path.join(root, fn))
        if not recursive:
            break
    files.sort()
    for f in files:
        visualize_npz(f, out_dir=out_dir, show=show)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path', help='Path to .npz file or directory containing .npz')
    p.add_argument('--out', help='Output directory for PNGs', default=None)
    p.add_argument('--recursive', action='store_true', help='Recursively search directory')
    p.add_argument('--show', action='store_true', help='Show matplotlib windows')
    args = p.parse_args()

    if os.path.isdir(args.path):
        visualize_dir(args.path, out_dir=args.out, recursive=args.recursive, show=args.show)
    elif os.path.isfile(args.path) and args.path.endswith('.npz'):
        visualize_npz(args.path, out_dir=args.out, show=args.show)
    else:
        print('Provide a .npz file or directory containing .npz files')


if __name__ == '__main__':
    main()
