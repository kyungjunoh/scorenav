import gzip
import json
import os

def filter_by_episode_id(src_path, out_path, target_id, is_gt=False):
    """
    지정한 episode_id만 필터링하여 저장하는 함수
    """
    print(f"Processing: {src_path}")
    target_id_str = str(target_id) # 비교를 위해 문자열로 통일
    
    with gzip.open(src_path, 'rt', encoding='utf-8') as f:
        data = json.load(f)

    if is_gt:
        # GT 파일 구조 처리
        new_data = {k: v for k, v in data.items() if str(k) == target_id_str}
    else:
        # 일반 데이터셋 구조 처리
        new_data = data.copy()
        new_data['episodes'] = [
            ep for ep in data['episodes'] if str(ep['episode_id']) == target_id_str
        ]

    # 필터링 결과 확인
    if is_gt:
        found_count = len(new_data)
    else:
        found_count = len(new_data['episodes'])
        
    if found_count == 0:
        print(f"⚠️ Warning: ID {target_id_str}를 찾지 못했습니다.")
    else:
        with gzip.open(out_path, 'wt', encoding='utf-8') as f:
            json.dump(new_data, f)
        print(f"✅ Successfully saved {found_count} episode(s) to: {out_path}")

# --- 실행부 ---

# 1. 원하는 ID 입력받기
target_episode = "1"

# 2. 파일 경로 설정
gt_src = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz"
val_src = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz"

# 3. 결과 파일 저장 경로 (입력한 ID가 파일명에 들어가도록 설정)
gt_out = f"samples/val_unseen_gt_{target_episode}.json.gz"
val_out = f"samples/val_unseen_{target_episode}.json.gz"

# 4. 실행
filter_by_episode_id(gt_src, gt_out, target_episode, is_gt=True)
filter_by_episode_id(val_src, val_out, target_episode, is_gt=False)