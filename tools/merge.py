import json
import gzip
import os
import glob

# 경로 설정
MY_TOOLS_DIR   = '/data/kyungjun/VLN/ETP-R1/my_tools'
VAL_UNSEEN_PATH = '/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz'
VAL_GT_PATH     = '/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz'
OUT_UNSEEN_PATH = '/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_re.json.gz'
OUT_GT_PATH     = '/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt_re.json.gz'


def collect_maps():
    """app_habitat.py가 생성한 파일들에서 path_map, goal_map 수집"""

    # ── gt_path_*.json → path_map (ep_id: {locations, actions, forward_steps}) ──
    path_map = {}
    gt_files = sorted(f for f in glob.glob(os.path.join(MY_TOOLS_DIR, 'gt_path_*.json'))
                      if not f.endswith('_goal.json.gz'))
    print(f"gt_path JSON 파일 {len(gt_files)}개 발견")
    for path in gt_files:
        with open(path, 'r') as f:
            data = json.load(f)
        path_map.update(data)
        print(f"  {os.path.basename(path)}: {len(data)}개")
    print(f"  → path_map 총 {len(path_map)}개\n")

    # ── gt_path_*_goal.json.gz → goal_map (ep_id: [x, y, z]) ────────────────
    goal_map = {}
    goal_files = sorted(glob.glob(os.path.join(MY_TOOLS_DIR, 'gt_path_*_goal.json.gz')))
    print(f"goal json.gz 파일 {len(goal_files)}개 발견")
    for path in goal_files:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            data = json.load(f)
        for ep in data.get('episodes', []):
            ep_id = str(ep.get('episode_id', ep.get('id', '')))
            goals = ep.get('goals', [])
            if goals and goals[0].get('position'):
                goal_map[ep_id] = goals[0]['position']
        print(f"  {os.path.basename(path)}: {len(data.get('episodes', []))}개")
    print(f"  → goal_map 총 {len(goal_map)}개\n")

    return path_map, goal_map


def update_val_unseen(goal_map):
    """val_unseen.json.gz의 goals[0]['position'] 교체 → val_unseen_re.json.gz"""
    with gzip.open(VAL_UNSEEN_PATH, 'rt', encoding='utf-8') as f:
        val_data = json.load(f)

    count = 0
    for ep in val_data['episodes']:
        ep_id = str(ep.get('episode_id', ''))
        if ep_id in goal_map:
            if ep.get('goals'):
                ep['goals'][0]['position'] = goal_map[ep_id]
            count += 1

    with gzip.open(OUT_UNSEEN_PATH, 'wt', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2)
    print(f"✅ val_unseen_re.json.gz: {count}개 에피소드 goal position 교체 → {OUT_UNSEEN_PATH}")


def update_val_gt(path_map):
    """val_unseen_gt.json.gz의 locations/actions 교체 → val_unseen_gt_re.json.gz"""
    with gzip.open(VAL_GT_PATH, 'rt', encoding='utf-8') as f:
        gt_data = json.load(f)

    # gt 파일 구조: dict {ep_id: {locations, ...}} or {episodes: [...]}
    count = 0
    if isinstance(gt_data, dict) and 'episodes' not in gt_data:
        # {ep_id: {...}} 형태
        for ep_id, ep_info in gt_data.items():
            if str(ep_id) in path_map:
                new = path_map[str(ep_id)]
                ep_info['locations']     = new['locations']
                ep_info['actions']       = new['actions']
                ep_info['forward_steps'] = new['forward_steps']
                count += 1
    else:
        # {episodes: [...]} 형태
        episodes = gt_data.get('episodes', gt_data)
        for ep in episodes:
            ep_id = str(ep.get('episode_id', ep.get('id', '')))
            if ep_id in path_map:
                new = path_map[ep_id]
                ep['locations']     = new['locations']
                ep['actions']       = new['actions']
                ep['forward_steps'] = new['forward_steps']
                count += 1

    with gzip.open(OUT_GT_PATH, 'wt', encoding='utf-8') as f:
        json.dump(gt_data, f, indent=2)
    print(f"✅ val_unseen_gt_re.json.gz: {count}개 에피소드 path 교체 → {OUT_GT_PATH}")


if __name__ == "__main__":
    path_map, goal_map = collect_maps()
    update_val_unseen(goal_map)
    update_val_gt(path_map)


def merge_and_create():
    # ── 1) gt_path_*.json (gt path) 파일들 병합 ───────────────
    gt_files = sorted(glob.glob(os.path.join(MY_TOOLS_DIR, 'gt_path_*.json')))
    # _goal.json.gz 와 이름이 겹치지 않도록 순수 .json 만
    gt_files = [f for f in gt_files if not f.endswith('_goal.json.gz')]
    print(f"gt_path JSON 파일 {len(gt_files)}개 발견")

    merged_gt = {}
    for path in gt_files:
        with open(path, 'r') as f:
            data = json.load(f)
        merged_gt.update(data)
        print(f"  {os.path.basename(path)}: {len(data)}개 에피소드")

    with open(MERGED_GT_PATH, 'w') as f:
        json.dump(merged_gt, f, indent=2)
    print(f"✅ gt path 병합 완료 ({len(merged_gt)}개) → {MERGED_GT_PATH}\n")

    # ── 2) gt_path_*_goal.json.gz (goal position) 파일들 병합 ─
    goal_files = sorted(glob.glob(os.path.join(MY_TOOLS_DIR, 'gt_path_*_goal.json.gz')))
    print(f"goal json.gz 파일 {len(goal_files)}개 발견")

    merged_episodes = []
    seen_ids = set()
    for path in goal_files:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            data = json.load(f)
        eps = data.get('episodes', [])
        for ep in eps:
            ep_id = str(ep.get('episode_id', ep.get('id', '')))
            if ep_id not in seen_ids:
                merged_episodes.append(ep)
                seen_ids.add(ep_id)
        print(f"  {os.path.basename(path)}: {len(eps)}개 에피소드")

    with gzip.open(MERGED_GOAL_PATH, 'wt', encoding='utf-8') as f:
        json.dump({'episodes': merged_episodes}, f, indent=2)
    print(f"✅ goal 병합 완료 ({len(merged_episodes)}개) → {MERGED_GOAL_PATH}")


if __name__ == "__main__":
    merge_and_create()
