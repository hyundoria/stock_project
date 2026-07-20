from transformers import pipeline

# 1. 감성 분석(Sentiment Analysis) 파이프라인 로드
# snunlp/KR-FinBERT-SC 모델은 3가지 라벨(부정, 중립, 긍정)로 분류합니다.
classifier = pipeline(
    "text-classification", 
    model="snunlp/KR-FinBERT-SC"
)

# 2. 분석할 금융 관련 문장 리스트
sentences = [
    "전기 버스 공급 기업인 피라인모터스(대표 홍성범)는 배터리팩 전문 기업인 나노인텍(대표 박병호)과 '전기버스용 배터리팩 국산화 개발을 위한 업무협약( MOU)'을 체결했다고 5일 밝혔다.",
    "양사는 이날 강원도 원주에 위치한 나노인텍 본사에서 MOU 체결식을 갖고, 피라인모터스 전기버스에 탑재될 배터리팩의 국산화 개발 및 안정적 공급체계 구축을 위해 협력하기로 했다.",
    "이번 MOU에 따라 양사는 국내 메이저 배터리 셀 제조사가 공급하는 고효율 에너지밀도 니켈코발트망간(NCM) 셀을 기반으로 전기 버스용 배터리팩을 공동 개발한다. 대형, 준대형, 중형 전기 버스 전 차종에 대해 배터리팩 적용과 검증, 양산 준비를 공동으로 추진한다.",
    "현재 피라인모터스는 미국 마이크로베스트(MVST)가 중국 공장에서 생산한 배터리를 전기버스에 탑재하고 있다. 피라인모터스가 국산 배터리팩 채택을 추진하는 것은 정부의 전기버스 보조금 정책에 따른 것으로 보인다."

    ]

# 3. 예측 수행
results = classifier(sentences)

# 4. 결과 출력
for text, result in zip(sentences, results):
    print(f"문장: {text}")
    print(f"예측: {result['label']} (신뢰도: {result['score']:.4f})")
    print("-" * 50)