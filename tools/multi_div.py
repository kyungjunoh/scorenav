import gzip
import json
import os

def filter_by_episode_ids(src_path, out_path, target_ids, is_gt=False):
    """
    지정한 episode_id 리스트에 포함된 데이터만 필터링하여 
    하나의 파일로 저장하는 함수
    """
    print(f"Processing: {src_path}")
    
    # 검색 속도를 위해 set으로 변환하고 모두 문자열로 통일
    target_ids_set = set(str(eid) for eid in target_ids)
    
    with gzip.open(src_path, 'rt', encoding='utf-8') as f:
        data = json.load(f)

    if is_gt:
        # GT 파일 구조 처리 (Dict 형태: { "id": {...}, ... })
        new_data = {k: v for k, v in data.items() if str(k) in target_ids_set}
        found_count = len(new_data)
    else:
        # 일반 데이터셋 구조 처리 (List 형태: "episodes": [ {...}, ... ])
        new_data = data.copy()
        new_data['episodes'] = [
            ep for ep in data['episodes'] if str(ep['episode_id']) in target_ids_set
        ]
        found_count = len(new_data['episodes'])

    # 결과 리포트
    if found_count == 0:
        print(f"⚠️ Warning: 입력한 ID 중 아무것도 찾지 못했습니다.")
    else:
        # 요청한 개수와 찾은 개수 비교
        print(f"ℹ️ Requested: {len(target_ids_set)}, Found: {found_count}")
        
        with gzip.open(out_path, 'wt', encoding='utf-8') as f:
            json.dump(new_data, f)
        print(f"✅ Successfully saved combined file to: {out_path}")

# --- 실행부 ---

# 1. 원하는 ID 리스트 (문자열 혹은 숫자 혼용 가능)
target_episode_list = [
    "13", "37", "55", "124", "250", "352", 
    "367", "385", "418", "505", "514", "545", "656", "712", "713", "717", "820", "898",
    "934", "1016", "1033", "1108", "1135", "1165", "1333", "1387", "1501", "1721", "1732", "1809",
]

# 2. 원본 파일 경로 설정
gt_src = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz"
val_src = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz"

# 3. 결과 파일 저장 경로 (통합 파일이므로 이름에 combined 등을 붙임)
# 원하는 경로/파일명으로 수정하세요.
gt_out = "samples/zsNo4HB9uLZ/val_unseen_gt_samples.json.gz"
val_out = "samples/zsNo4HB9uLZ/val_unseen_samples.json.gz"

# 4. 실행
# GT 파일 생성
filter_by_episode_ids(gt_src, gt_out, target_episode_list, is_gt=True)

# 일반 데이터셋 파일 생성
filter_by_episode_ids(val_src, val_out, target_episode_list, is_gt=False)