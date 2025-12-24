import json
import re

# JSON 파일 로드
with open('/scratch/jpark284/Table-Attribution/results/INSEQ/Qwen__Qwen2.5-7B-Instruct/attention.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 최대 토큰 수 초기화
max_tokens = 0

# 각 객체를 순회하며 error 키가 있는 경우 토큰 수 추출
for item in data:
    if 'error' in item:
        # 정규표현식으로 숫자 추출 (예: "prompt_too_long: 840 tokens > 512")
        match = re.search(r'prompt_too_long: (\d+) tokens > 512', item['error'])
        if match:
            tokens = int(match.group(1))
            if tokens > max_tokens:
                max_tokens = tokens

# 최대 토큰 수 출력
print(max_tokens)