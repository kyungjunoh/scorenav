import gzip
import json
import os
from collections import defaultdict

def split_dataset_and_gt_by_scene(data_path, gt_path, out_dir):
    """
    일반 데이터셋을 먼저 읽어 Episode ID -> Scene ID 매핑을 만든 후,
    데이터셋과 GT 파일을 동시에 Scene 별로 나누어 저장합니다.
    """
    print(f"🚀 Start processing...")
    
    # 1. 출력 폴더 생성
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # ---------------------------------------------------------
    # 2. 일반 데이터셋 로드 및 분할 (Mapping 생성)
    # ---------------------------------------------------------
    print(f"📂 Loading Dataset: {data_path}")
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        data = json.load(f)

    # 메타데이터 보존
    meta_data = {k: v for k, v in data.items() if k != 'episodes'}
    
    # Scene별 그룹화 및 ID 매핑 생성
    data_by_scene = defaultdict(list)
    ep_to_scene = {}  # ID로 Scene을 찾기 위한 족보 (Dictionary)

    for ep in data['episodes']:
        ep_id = str(ep['episode_id'])
        
        # Scene 이름 추출
        scene_full_path = ep['scene_id']
        scene_name = os.path.basename(scene_full_path).split('.')[0]
        
        # 그룹화 및 매핑
        data_by_scene[scene_name].append(ep)
        ep_to_scene[ep_id] = scene_name

    print(f"   - Found {len(data['episodes'])} episodes across {len(data_by_scene)} scenes.")

    # ---------------------------------------------------------
    # 3. GT 데이터셋 로드 및 분할 (Mapping 활용)
    # ---------------------------------------------------------
    print(f"📂 Loading GT: {gt_path}")
    with gzip.open(gt_path, 'rt', encoding='utf-8') as f:
        gt_data = json.load(f)

    gt_by_scene = defaultdict(dict)
    missing_scene_count = 0

    for eid, content in gt_data.items():
        eid_str = str(eid)
        
        # 아까 만든 족보(ep_to_scene)에서 Scene 이름 찾기
        if eid_str in ep_to_scene:
            scene_name = ep_to_scene[eid_str]
            gt_by_scene[scene_name][eid] = content
        else:
            # 데이터셋에는 없는데 GT에만 있는 경우 (거의 없지만 예외처리)
            if 'scene_id' in content:
                scene_name = os.path.basename(content['scene_id']).split('.')[0]
            else:
                scene_name = "unknown_scene"
                missing_scene_count += 1
            gt_by_scene[scene_name][eid] = content

    print(f"   - Processed {len(gt_data)} GT entries.")
    if missing_scene_count > 0:
        print(f"   ⚠️ Warning: {missing_scene_count} GT entries had no matching episode in dataset.")

    # ---------------------------------------------------------
    # 4. 파일 저장
    # ---------------------------------------------------------
    print(f"💾 Saving split files to: {out_dir}")
    
    # 파일명 접미사 추출 (예: val_unseen)
    data_base_name = os.path.basename(data_path).replace('.json.gz', '')
    gt_base_name = os.path.basename(gt_path).replace('.json.gz', '')

    # Scene 별로 순회하며 저장
    all_scenes = set(data_by_scene.keys()) | set(gt_by_scene.keys())
    
    for scene_name in all_scenes:
        # (1) 일반 데이터셋 저장
        if scene_name in data_by_scene:
            save_name = f"{scene_name}_{data_base_name}.json.gz"
            save_path = os.path.join(out_dir, save_name)
            
            final_data = meta_data.copy()
            final_data['episodes'] = data_by_scene[scene_name]
            
            with gzip.open(save_path, 'wt', encoding='utf-8') as f:
                json.dump(final_data, f)

        # (2) GT 데이터셋 저장
        if scene_name in gt_by_scene:
            save_name = f"{scene_name}_{gt_base_name}.json.gz"
            save_path = os.path.join(out_dir, save_name)
            
            final_gt = gt_by_scene[scene_name]
            
            with gzip.open(save_path, 'wt', encoding='utf-8') as f:
                json.dump(final_gt, f)

        print(f"   ✅ Saved Scene: {scene_name}")

    print("🎉 All done processing.")

# --- 실행부 ---

# 1. 파일 경로 설정
val_src = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz"
gt_src = "/data/kyungjun/VLN/ETP-R1/data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz"

# 2. 저장 폴더
output_directory = "samples/split_all_scenes"

# 3. 함수 실행 (한 번에 두 파일 처리)
split_dataset_and_gt_by_scene(val_src, gt_src, output_directory)