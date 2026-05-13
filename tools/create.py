import json
import gzip
from transformers import XLMRobertaTokenizer

# 1. 토크나이저 로드 (ETP-R1용)
tokenizer = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")

# 2. 새로운 문장 설정 (바꾸고 싶은 문장을 입력하세요)
new_instruction = "Exit the bedroom and turn left. Walk straight toward the black couch and go straight to chair. "
# 3. 새로운 토큰 생성
new_tokens = tokenizer.encode(new_instruction, add_special_tokens=True)

epoch_id = 1  # 수정할 에피소드 ID

# 4. 기존 파일 불러오기
input_path = f"/data/kyungjun/VLN/ETP-R1/samples/val_unseen_{epoch_id}.json.gz"
with gzip.open(input_path, 'rt', encoding='utf-8') as f:
    data = json.load(f)

# 5. 데이터 수정 (첫 번째 에피소드의 instruction 부분 교체) 
# 이 파일은 에피소드 53만 들어있으므로 index 0을 수정합니다.
data['episodes'][0]['instruction']['instruction_text'] = new_instruction
data['episodes'][0]['instruction']['instruction_tokens'] = new_tokens

# 6. .json.gz로 압축 저장
output_path = f"/data/kyungjun/VLN/ETP-R1/samples/val_unseen_m_{epoch_id}.json.gz"
with gzip.open(output_path, 'wt', encoding='utf-8') as f:
    json.dump(data, f)

print(f"수정이 완료되었습니다!")
print(f"입력 파일: {input_path}")
print(f"출력 파일: {output_path}")
print(f"변경된 문장: {new_instruction}")