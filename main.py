import os
import math
import numpy as np
import pandas as pd
import yfinance as yf
import finnhub
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from sklearn.preprocessing import StandardScaler
from transformers import pipeline
from dotenv import load_dotenv
import warnings

warnings.filterwarnings('ignore')
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

SEED = 42
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_models")
os.makedirs(MODEL_DIR, exist_ok=True)

# 같은 업종끼리 묶어서 학습 데이터를 공유한다.
# SNDK(2025년 2월 WDC에서 분사 상장)처럼 상장 기간이 짧아 단독으로는
# 학습 표본이 부족한 티커가, 같은 업종의 풍부한 이력으로 보완받는다.
TICKER_GROUPS = {
    "SEMI": ["MU", "SNDK", "NVDA", "AMD", "INTC"],
    "BIGTECH": ["GOOGL", "AAPL", "AMZN"],
    "EV_BATTERY": ["TSLA", "MVST"],
    "SPACE": ["PL"],
}

# ==========================================
# 1. 자연어 처리 & 실시간 데이터 모듈
# ==========================================

class SentimentAnalyzer:
    def __init__(self):
        load_dotenv()
        api_key = os.environ.get("FINNHUB_API_KEY")
        if not api_key:
            raise ValueError("FINNHUB_API_KEY가 .env 파일에 없습니다.")
        self.client = finnhub.Client(api_key=api_key)
        print("🧠 FinBERT 언어 모델을 로드합니다...")
        self.nlp = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    def get_daily_sentiment(self, ticker):
        now = datetime.today()
        today_str = now.strftime('%Y-%m-%d')

        if now.weekday() == 0:
            days_back = 3
        else:
            days_back = 1

        past_date_str = (now - timedelta(days=days_back)).strftime('%Y-%m-%d')

        news_data = self.client.company_news(ticker, _from=past_date_str, to=today_str)
        recent_news = news_data[:30]

        if not recent_news:
            return 0.0

        total_score = 0
        for news in recent_news:
            result = self.nlp(news['headline'])[0]
            score = result['score']
            if result['label'] == "positive":
                total_score += 1 * score
            elif result['label'] == "negative":
                total_score += -1 * score

        return total_score / len(recent_news)

    def get_realtime_price(self, ticker):
        quote_data = self.client.quote(ticker)
        current_price = quote_data['c']
        previous_close = quote_data['pc']
        change_percent = ((current_price - previous_close) / previous_close) * 100
        return current_price, change_percent

# ==========================================
# 2. 딥러닝 예측 모듈
# ==========================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        seq_len = x.size(1)
        x = x * math.sqrt(x.size(-1))
        return x + self.pe[:, :seq_len, :]

class MultiWindowTransformer(nn.Module):
    def __init__(self, feature_size=2, d_model=16, nhead=2, num_layers=1, dropout=0.2):
        super().__init__()
        self.input_projection = nn.Linear(feature_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True),
            num_layers=num_layers
        )
        self.fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, x_5, x_20):
        x_5_pe = self.pos_encoder(self.input_projection(x_5))
        x_20_pe = self.pos_encoder(self.input_projection(x_20))
        out_5 = self.encoder(x_5_pe)
        out_20 = self.encoder(x_20_pe)
        combined = torch.cat((out_5[:, -1, :], out_20[:, -1, :]), dim=1)
        # 가격 수준이 아닌 "다음 날 로그수익률" 자체를 직접 예측한다.
        return self.fc(combined)

def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i: i + window_size])
        y.append(data[i + window_size, 0])
    return np.array(X), np.array(y)

def build_dataset(feature_scaled, raw_close):
    """
    5일/20일 윈도우를 만들고, 두 윈도우가 같은 목표일(target day)을 가리키도록
    꼬리(뒤쪽) 부분을 정렬한다. ref_close는 목표일 "직전" 날(=입력 윈도우의 마지막 날)의
    실제 종가로, 예측된 로그수익률을 다시 달러 가격으로 되돌릴 때 기준값으로 쓴다.
    """
    X_5, y = create_sequences(feature_scaled, 5)
    X_20, _ = create_sequences(feature_scaled, 20)
    min_len = min(len(X_5), len(X_20))
    X_5, X_20, y = X_5[-min_len:], X_20[-min_len:], y[-min_len:]
    ref_close = raw_close[19: 19 + len(X_20)]
    return X_5, X_20, y, ref_close

class GroupStockPredictor:
    """
    같은 업종(TICKER_GROUPS) 티커들의 수익률 시퀀스를 한데 모아 앙상블 1세트를 학습한다.
    피처는 절대 가격이 아닌 로그수익률/로그 고점이격도라 서로 다른 종목·가격대를
    섞어도 스케일이 크게 어긋나지 않는다.
    """
    def __init__(self, group_name, tickers, device, num_ensemble=5, seed=SEED):
        self.group_name = group_name
        self.tickers = tickers
        self.device = device
        self.num_ensemble = num_ensemble
        self.seed = seed
        self.scaler = StandardScaler()
        self.models = []
        self.features = ['LogReturn', 'LogDistToHigh']
        self.ticker_data = {}

    def fetch_all(self):
        end_date = datetime.today()
        start_date = end_date - relativedelta(years=5)
        for ticker in self.tickers:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)
            df = df.dropna()

            log_close = np.log(df['Close'])
            rolling_high = df['Close'].rolling(window=20).max()
            df['LogReturn'] = log_close.diff()
            df['LogDistToHigh'] = log_close - np.log(rolling_high)
            df = df.dropna()

            self.ticker_data[ticker] = {
                "feature_data": df[self.features].to_numpy(),
                "raw_close": df['Close'].to_numpy().reshape(-1),
            }

    def _split(self, feature_data, val_ratio=0.2):
        return int(len(feature_data) * (1 - val_ratio))

    def train(self, epochs=200, val_ratio=0.2):
        # 스케일러는 각 티커의 "학습 구간"만 모아서 fit한다 (검증 구간 통계 누수 방지).
        train_slices = [
            info["feature_data"][:self._split(info["feature_data"], val_ratio)]
            for info in self.ticker_data.values()
        ]
        self.scaler.fit(np.concatenate(train_slices, axis=0))

        X5_all, X20_all, y_all = [], [], []
        for ticker in self.tickers:
            info = self.ticker_data[ticker]
            split = self._split(info["feature_data"], val_ratio)
            train_scaled = self.scaler.transform(info["feature_data"][:split])
            X5, X20, y, _ = build_dataset(train_scaled, info["raw_close"][:split])
            X5_all.append(X5)
            X20_all.append(X20)
            y_all.append(y)

        X_5 = torch.tensor(np.concatenate(X5_all), dtype=torch.float32)
        X_20 = torch.tensor(np.concatenate(X20_all), dtype=torch.float32)
        y = torch.tensor(np.concatenate(y_all), dtype=torch.float32).unsqueeze(1)

        dataset = torch.utils.data.TensorDataset(X_5, X_20, y)
        # 여러 종목의 시퀀스를 섞어 배치를 구성하므로(종목 순서로 쏠리지 않도록) shuffle=True.
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        self.models = []
        criterion = nn.HuberLoss()

        for i in range(self.num_ensemble):
            torch.manual_seed(self.seed + i)
            print(f" [{self.group_name}] {i+1}/{self.num_ensemble}번 학습 중... (참여 종목: {', '.join(self.tickers)}, 샘플 {len(y)}개)")

            model = MultiWindowTransformer(feature_size=len(self.features)).to(self.device)
            optimizer = optim.AdamW(model.parameters(), lr=0.0001)

            model.train()
            for epoch in range(epochs):
                for b_x5, b_x20, b_y in loader:
                    b_x5, b_x20, b_y = b_x5.to(self.device), b_x20.to(self.device), b_y.to(self.device)
                    optimizer.zero_grad()
                    pred = model(b_x5, b_x20)
                    loss = criterion(pred, b_y)
                    loss.backward()
                    optimizer.step()
            self.models.append(model)

    def inverse_return(self, scaled_return_values):
        scaled_return_values = np.asarray(scaled_return_values).reshape(-1)
        dummy = np.zeros((len(scaled_return_values), len(self.features)))
        dummy[:, 0] = scaled_return_values
        return self.scaler.inverse_transform(dummy)[:, 0]

    def _predict_returns_scaled(self, X_5, X_20):
        X_5, X_20 = X_5.to(self.device), X_20.to(self.device)
        preds = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                preds.append(model(X_5, X_20).cpu().numpy())
        return np.mean(preds, axis=0).reshape(-1)

    def evaluate(self, val_ratio=0.2):
        """티커별 홀드아웃 구간에서 RMSE/MAE(달러)와 방향 정확도를 계산한다."""
        results = {}
        for ticker in self.tickers:
            info = self.ticker_data[ticker]
            split = self._split(info["feature_data"], val_ratio)
            context_start = max(0, split - 20)
            val_scaled = self.scaler.transform(info["feature_data"][context_start:])
            val_raw_close = info["raw_close"][context_start:]
            X5, X20, y, ref_close = build_dataset(val_scaled, val_raw_close)

            pred_scaled = self._predict_returns_scaled(
                torch.tensor(X5, dtype=torch.float32), torch.tensor(X20, dtype=torch.float32)
            )
            pred_return = self.inverse_return(pred_scaled)
            true_return = self.inverse_return(y)

            pred_price = ref_close * np.exp(pred_return)
            true_price = ref_close * np.exp(true_return)

            rmse = float(np.sqrt(np.mean((pred_price - true_price) ** 2)))
            mae = float(np.mean(np.abs(pred_price - true_price)))
            directional_acc = float(np.mean(np.sign(pred_return) == np.sign(true_return)))

            results[ticker] = {"rmse": rmse, "mae": mae, "directional_accuracy": directional_acc, "n": len(true_price)}
        return results

    def predict_next(self, ticker):
        info = self.ticker_data[ticker]
        scaled = self.scaler.transform(info["feature_data"])
        recent_5 = torch.tensor(scaled[-5:], dtype=torch.float32).unsqueeze(0)
        recent_20 = torch.tensor(scaled[-20:], dtype=torch.float32).unsqueeze(0)

        pred_scaled = self._predict_returns_scaled(recent_5, recent_20)
        pred_return = self.inverse_return(pred_scaled)[0]

        last_close = float(info["raw_close"][-1])
        pred_price = last_close * math.exp(pred_return)
        return last_close, pred_price

# ==========================================
# 3. 메인 파이프라인
# ==========================================

def load_or_train_group(predictor):
    cache_path = os.path.join(MODEL_DIR, f"{predictor.group_name}_{datetime.today().strftime('%Y%m%d')}.pt")
    if os.path.exists(cache_path):
        print(f"   -> [{predictor.group_name}] 오늘자 캐시된 모델을 로드합니다 (재학습 생략): {cache_path}")
        checkpoint = torch.load(cache_path, map_location=predictor.device, weights_only=False)
        predictor.scaler = checkpoint["scaler"]
        predictor.models = []
        for state_dict in checkpoint["model_states"]:
            model = MultiWindowTransformer(feature_size=len(predictor.features)).to(predictor.device)
            model.load_state_dict(state_dict)
            predictor.models.append(model)
        return checkpoint["metrics"]

    predictor.train()
    metrics = predictor.evaluate()
    torch.save({
        "scaler": predictor.scaler,
        "model_states": [m.state_dict() for m in predictor.models],
        "metrics": metrics,
    }, cache_path)
    return metrics

def run_ticker_report(ticker, group_name, predictor, metrics, nlp_module):
    print(f"\n🚀 [{ticker}] 분석 시작 (그룹: {group_name})")

    today_sentiment = nlp_module.get_daily_sentiment(ticker)
    current_price, pm_change = nlp_module.get_realtime_price(ticker)
    print(f"   -> 오늘자 뉴스 점수: {today_sentiment:+.3f}")
    print(f"   -> 실시간 현재가: ${current_price:.2f} (어제 대비 {pm_change:+.2f}%)")

    last_close, pred_price = predictor.predict_next(ticker)
    change = pred_price - last_close
    change_pct = (change / last_close) * 100
    m = metrics[ticker]

    print("\n==========================================")
    print(f" 🤖 [{ticker}] AI 주가 예측 리포트 (그룹 공유 모델: {group_name})")
    print("==========================================")
    print(f"▶ 검증 구간(최근 {m['n']}거래일 홀드아웃) 성능")
    print(f"   RMSE: ${m['rmse']:.2f} / MAE: ${m['mae']:.2f} / 방향 정확도: {m['directional_accuracy']*100:.1f}%")
    print("------------------------------------------")
    print(f"▶ 직전 정규장 종가: ${last_close:.2f}")
    sign = "🔥 상승 예상 📈" if change > 0 else "❄️ 하락 예상 📉"
    print(f"▶ 익일 예상 종가: ${pred_price:.2f}  ({sign}, 직전 종가 대비 {change_pct:+.2f}%)")
    print("------------------------------------------")
    print(f"▶ [참고용, 모델 입력 아님] 실시간 현재가: ${current_price:.2f} (전일 종가 대비 {pm_change:+.2f}%)")
    print(f"▶ [참고용, 모델 입력 아님] 오늘자 뉴스 분위기: {today_sentiment:+.3f}")
    print("==========================================\n")

if __name__ == "__main__":
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    print("초기화 중... FinBERT 로드")
    global_nlp_module = SentimentAnalyzer()

    for group_name, tickers in TICKER_GROUPS.items():
        print(f"\n===== 그룹 [{group_name}] : {', '.join(tickers)} =====")
        predictor = GroupStockPredictor(group_name, tickers, device, num_ensemble=5)
        predictor.fetch_all()
        metrics = load_or_train_group(predictor)

        for ticker in tickers:
            run_ticker_report(ticker, group_name, predictor, metrics, global_nlp_module)
