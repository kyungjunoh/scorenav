#!/usr/bin/env python3
"""Convert preprocessed R2R JSON (gz) to BERT-indexed format used by the
Lookahead_3DFF preprocessing.

Usage examples:
  python3 convert_to_bertidx.py --vocab /path/to/vocab.txt --in-file 1.json.gz
  python3 convert_to_bertidx.py --vocab vocab.txt --in-dir data/ --out-dir out/ --max-len 80

The script will write files with suffix `_bertidx.json.gz` in the same folder
unless `--out-dir` is specified.
"""
import argparse
import gzip
import json
import os
import re
from pathlib import Path
from typing import List, Dict


def load_vocab(vocab_path: Path) -> List[str]:
    with vocab_path.open('r', encoding='utf-8') as f:
        return [line.rstrip('\n') for line in f]


_BASIC_TOKEN_RE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d|\w+|[^\t\w\s]")


def basic_tokenize(text: str) -> List[str]:
    text = (text or '').strip().lower()
    return [m.group(0) for m in _BASIC_TOKEN_RE.finditer(text)]


def wordpiece_tokenize(token: str, token_to_id: Dict[str, int]) -> List[str]:
    # Greedy longest-match-first. Return ['[UNK]'] if any unknown char.
    if token in token_to_id:
        return [token]
    start = 0
    sub_tokens = []
    while start < len(token):
        end = len(token)
        cur_substr = None
        while start < end:
            substr = token[start:end]
            if start > 0:
                substr = '##' + substr
            if substr in token_to_id:
                cur_substr = substr
                break
            end -= 1
        if cur_substr is None:
            return ['[UNK]']
        sub_tokens.append(cur_substr)
        start = end
    return sub_tokens


def convert_episode_instruction(instr_text: str, token_to_id: Dict[str, int], cls_id: int, sep_id: int, unk_id: int, pad_id: int, max_len: int) -> List[int]:
    basic = basic_tokenize(instr_text)
    wp_tokens = []
    for bt in basic:
        wp = wordpiece_tokenize(bt, token_to_id)
        wp_tokens.extend(wp)

    ids = [cls_id]
    for t in wp_tokens:
        ids.append(token_to_id.get(t, unk_id))
    ids.append(sep_id)

    if len(ids) > max_len:
        ids = ids[:max_len]
        if ids[-1] != sep_id:
            ids[-1] = sep_id
    if len(ids) < max_len:
        ids = ids + [pad_id] * (max_len - len(ids))
    return ids


def load_json_gz(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def write_json_gz(obj, path: Path):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        json.dump(obj, f)


def build_instruction_vocab_dicts(vocab_list: List[str]) -> Dict:
    word2idx = {w: i for i, w in enumerate(vocab_list)}
    return {
        'word_list': vocab_list,
        'word2idx_dict': word2idx,
        'stoi': word2idx,
        'itos': vocab_list,
        'num_vocab': len(vocab_list),
        'UNK_INDEX': word2idx.get('[UNK]'),
        'PAD_INDEX': word2idx.get('[PAD]', 0),
    }


def process_file(in_path: Path, out_path: Path, vocab_list: List[str], max_len: int):
    token_to_id = {t: i for i, t in enumerate(vocab_list)}
    cls_id = token_to_id.get('[CLS]')
    sep_id = token_to_id.get('[SEP]')
    unk_id = token_to_id.get('[UNK]')
    pad_id = token_to_id.get('[PAD]', 0)
    if cls_id is None or sep_id is None or unk_id is None:
        raise ValueError('vocab must contain [CLS], [SEP], [UNK]')

    data = load_json_gz(in_path)
    if 'episodes' not in data:
        raise KeyError(f"no 'episodes' key in {in_path}")

    for ep in data['episodes']:
        instr = ep.get('instruction')
        if not instr:
            continue
        text = instr.get('instruction_text') or ''
        ids = convert_episode_instruction(text, token_to_id, cls_id, sep_id, unk_id, pad_id, max_len)
        instr['instruction_tokens'] = ids

    # attach instruction_vocab if missing or replace
    data['instruction_vocab'] = build_instruction_vocab_dicts(vocab_list)
    write_json_gz(data, out_path)


def find_input_files(in_dir: Path) -> List[Path]:
    return sorted([p for p in in_dir.rglob('*.json.gz')])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--vocab', required=True, help='path to vocab.txt', default='/data/kyungjun/VLN/ETP-R1/bert_config/bert-base-uncased/vocab.txt')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--in-file', help='single input .json.gz file')
    group.add_argument('--in-dir', help='input directory to scan for .json.gz')
    p.add_argument('--out-dir', help='output directory (optional). if omitted writes alongside inputs')
    p.add_argument('--max-len', type=int, default=80, help='max token length (including CLS/SEP). default 80')
    p.add_argument('--overwrite', action='store_true', help='overwrite existing output files')
    args = p.parse_args()

    vocab_list = load_vocab(Path(args.vocab))

    inputs = []
    if args.in_file:
        inputs = [Path(args.in_file)]
    else:
        inputs = find_input_files(Path(args.in_dir))

    out_dir = Path(args.out_dir) if args.out_dir else None
    for in_path in inputs:
        if not in_path.exists():
            print('skip missing', in_path)
            continue
        out_path = in_path.with_name(in_path.stem + '_bertidx.json.gz')
        if out_dir:
            out_path = out_dir.joinpath(out_path.name)
            out_dir.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and not args.overwrite:
            print('skip existing', out_path)
            continue
        print('process', in_path, '->', out_path)
        process_file(in_path, out_path, vocab_list, args.max_len)
    print('done')


if __name__ == '__main__':
    main()

# python3 convert_to_bertidx.py \
#   --vocab /data/kyungjun/VLN/g3D-LF/Lookahead_3DFF/data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/vocab.txt \
#   --in-file /data/kyungjun/my_data/merged_hard2.json.gz \
#   --max-len 80 --overwrite
