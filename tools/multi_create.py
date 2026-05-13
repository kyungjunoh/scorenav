import json
import gzip
from transformers import XLMRobertaTokenizer

# 1. 토크나이저 로드 (ETP-R1용)
tokenizer = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")

# 2. 새로운 문장 설정
new_instruction = "Go straight until you reach the room. And turn lef. There is a fire in the room. Do not enter."
# 3. 새로운 토큰 생성
new_tokens = tokenizer.encode(new_instruction, add_special_tokens=True)

# 4. 파일 경로 설정
# (이전 단계에서 만든 combined 파일 경로)
input_path = "samples/single_ID/val_unseen_samples.json.gz" 
# (수정된 내용을 저장할 새로운 파일 경로)
output_path = "samples/single_ID/val_unseen_m_samples.json.gz" 

print(f"📖 Loading: {input_path}")

# 5. 기존 파일 불러오기
with gzip.open(input_path, 'rt', encoding='utf-8') as f:
    data = json.load(f)

# 6. 데이터 수정 (파일 내 모든 에피소드 반복)
modified_count = 0
episode_ids = []

for episode in data['episodes']:
    # 명령어 텍스트 교체
    episode['instruction']['instruction_text'] = new_instruction
    # 명령어 토큰 교체
    episode['instruction']['instruction_tokens'] = new_tokens
    
    episode_ids.append(episode['episode_id'])
    modified_count += 1

# 7. .json.gz로 압축 저장
with gzip.open(output_path, 'wt', encoding='utf-8') as f:
    json.dump(data, f)

print("-" * 30)
print(f"✅ 수정 완료!")
print(f"📂 입력 파일: {input_path}")
print(f"💾 출력 파일: {output_path}")
print(f"🔢 수정된 에피소드 개수: {modified_count}")
print(f"📝 수정된 ID 목록: {episode_ids}")
print(f"🔤 적용된 문장(앞부분): {new_instruction[:50]}...")
print("-" * 30)