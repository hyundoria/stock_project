import finnhub
import pandas as pd
from datetime import datetime, timedelta
from transformers import pipeline
import warnings
import os
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

load_dotenv()

# ==========================================
# 1. Finnhub 설정 및 뉴스 수집
# ==========================================
# 발급받은 무료 API 키를 아래에 붙여넣으세요.
FINNHUB_API_KEY = os.environ["FINNHUB_API_KEY"]
finnhub_client = finnhub.Client(api_key=FINNHUB_API_KEY)

TARGET_TICKER = "NVDA"

# 주말/휴일을 고려하여 넉넉하게 최근 3일 치 뉴스를 검색
today = datetime.today().strftime('%Y-%m-%d')
yesterday = (datetime.today() - timedelta(days=3)).strftime('%Y-%m-%d')

print(f"1. 📰 Finnhub에서 [{TARGET_TICKER}] 최근 주요 뉴스를 긁어옵니다...")
news_data = finnhub_client.company_news(TARGET_TICKER, _from=yesterday, to=today)

# 수많은 뉴스 중 가장 중요하고 최신인 5개만 추출
recent_news = news_data[:5] 

if not recent_news:
    print("최근 뉴스가 없습니다.")
    exit()

# ==========================================
# 2. 금융 특화 AI 'FinBERT' 로드
# ==========================================
# 월스트리트의 금융/경제 텍스트만 딥러닝하여 긍정/부정/중립을 기가 막히게 판별하는 모델입니다.
print("2. 🧠 금융 특화 언어모델(FinBERT)을 메모리에 올리는 중... (최초 실행 시 다운로드 필요)")
nlp = pipeline("sentiment-analysis", model="ProsusAI/finbert")

# ==========================================
# 3. 뉴스 감성 분석 및 수치화
# ==========================================
total_score = 0
print("\n=======================================================")
print(f" 🤖 AI 뉴스 감성 분석 리포트 [{TARGET_TICKER}]")
print("=======================================================")

for i, news in enumerate(recent_news):
    headline = news['headline']
    
    # AI 모델에 헤드라인을 통째로 던져서 감성을 물어봅니다.
    result = nlp(headline)[0]
    label = result['label']  # positive, negative, neutral
    score = result['score']  # AI가 자신의 판단에 대해 확신하는 확률 (0 ~ 1)
    
    # 모델 학습용 피처로 쓸 수 있도록 텍스트를 숫자 점수로 치환 (-1 ~ +1)
    if label == "positive":
        emotion = "🟢 긍정 (호재)"
        weight = 1 * score
    elif label == "negative":
        emotion = "🔴 부정 (악재)"
        weight = -1 * score
    else:
        emotion = "⚪️ 중립"
        weight = 0
        
    total_score += weight
    
    print(f"{i+1}. 제목: {headline}")
    print(f"   👉 AI 분석: {emotion} (AI 확신도: {score*100:.1f}%)")
    print("-" * 55)

# ==========================================
# 4. 최종 시장 분위기(Sentiment) 점수 산출
# ==========================================
# 5개 뉴스의 평균을 내어 오늘의 시장 분위기를 하나의 숫자로 압축합니다.
avg_sentiment = total_score / len(recent_news)

print("=======================================================")
print(f" 📊 오늘의 [{TARGET_TICKER}] 종합 감성 점수: {avg_sentiment:+.3f}")
print("    (-1에 가까울수록 강력한 악재, +1에 가까울수록 강력한 호재)")
print("=======================================================")