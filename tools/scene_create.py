import json
import gzip
import os
from transformers import XLMRobertaTokenizer

# ==========================================
# [설정]
# ==========================================
target_scene_id = "zsNo4HB9uLZ"    # 수정할 파일의 Scene ID
new_instruction = "Crush the chairs or table. " # 바꿀 문장

# 데이터 파일 폴더
base_dir = "/data/kyungjun/VLN/ETP-R1/samples/zsNo4HB9uLZ" 
original_filename = "val_unseen.json.gz"

# ==========================================

# 1. 토크나이저 로드
print("Loading Tokenizer...")
tokenizer = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
new_tokens = tokenizer.encode(new_instruction, add_special_tokens=True)

# 2. 파일 경로 설정
input_path = os.path.join(base_dir, f"{target_scene_id}_{original_filename}")

if not os.path.exists(input_path):
    print(f"❌ Error: 파일을 찾을 수 없습니다.\n{input_path}")
    exit()

# 3. 파일 불러오기
print(f"📂 Reading: {input_path}")
with gzip.open(input_path, 'rt', encoding='utf-8') as f:
    data = json.load(f)

# 4. 데이터 일괄 수정 (ID 확인 조건문 삭제)
modified_count = 0
for i, ep in enumerate(data['episodes']):
    # 조건문(if) 없이 모든 에피소드를 수정합니다.
    data['episodes'][i]['instruction']['instruction_text'] = new_instruction
    data['episodes'][i]['instruction']['instruction_tokens'] = new_tokens
    modified_count += 1

print(f"✅ Modified {modified_count} episodes.")

# 5. 저장하기
output_path = os.path.join(base_dir, f"{target_scene_id}_{original_filename.replace('.json.gz', '_modified.json.gz')}")

with gzip.open(output_path, 'wt', encoding='utf-8') as f:
    json.dump(data, f)
    
print(f"💾 Saved to: {output_path}")