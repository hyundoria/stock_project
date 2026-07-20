import os
import math
import numpy as np
import pandas as pd
import yfinance as yf
import finnhub
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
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
        price_change = self.fc(combined)
        close_today = x_20[:, -1, 0].unsqueeze(1)
        return close_today + price_change

class StockPredictor:
    """
    피처는 Close/20D_High만 사용한다. 과거 5년 내내 상수(0)였던 뉴스 감성과,
    과거엔 Close와 100% 동일했다가 추론 시점에만 실시간가로 바뀌던 Premarket은
    모델이 실제로 학습한 적 없는 값을 추론 때만 주입하는 학습/서빙 불일치를 낳으므로
    시퀀스 입력에서 제거하고, 감성/실시간가는 리포트의 참고 정보로만 노출한다.
    """
    def __init__(self, ticker, device, num_ensemble=5, seed=SEED):
        self.ticker = ticker
        self.device = device
        self.num_ensemble = num_ensemble
        self.seed = seed
        self.scaler = StandardScaler()
        self.models = []
        self.features = ['Close', '20D_High']

    def fetch_and_preprocess(self):
        end_date = datetime.today()
        start_date = end_date - relativedelta(years=5)
        df = yf.download(self.ticker, start=start_date, end=end_date, progress=False)
        df = df.dropna()

        df['20D_High'] = df['Close'].rolling(window=20).max()
        df = df.dropna()

        self.log_data = np.log1p(df[self.features]).to_numpy()
        return self.log_data

    def create_sequences(self, data, window_size):
        X, y = [], []
        for i in range(len(data) - window_size):
            X.append(data[i: i + window_size])
            y.append(data[i + window_size, 0])
        return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(1)

    def _split_index(self, log_data, val_ratio=0.2):
        return int(len(log_data) * (1 - val_ratio))

    def train(self, log_data, epochs=200, val_ratio=0.2):
        split = self._split_index(log_data, val_ratio)
        train_log = log_data[:split]

        # 스케일러는 학습 구간에만 fit한다 (검증/최근 구간 통계가 새어 들어가는 것을 방지).
        self.scaler.fit(train_log)
        train_scaled = self.scaler.transform(train_log)
        # 이후 추론/평가에 쓸 전체 구간도 "학습 구간 기준"으로만 transform해 둔다.
        self.scaled_data = self.scaler.transform(log_data)

        X_5, y = self.create_sequences(train_scaled, 5)
        X_20, _ = self.create_sequences(train_scaled, 20)

        min_len = min(len(X_5), len(X_20))
        X_5, X_20, y = X_5[-min_len:], X_20[-min_len:], y[-min_len:]

        dataset = torch.utils.data.TensorDataset(X_5, X_20, y)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)

        self.models = []
        criterion = nn.HuberLoss()

        for i in range(self.num_ensemble):
            torch.manual_seed(self.seed + i)
            print(f" {i+1}/{self.num_ensemble}번 학습 중...")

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

    def inverse_close(self, scaled_close_values):
        scaled_close_values = np.asarray(scaled_close_values).reshape(-1)
        dummy = np.zeros((len(scaled_close_values), len(self.features)))
        dummy[:, 0] = scaled_close_values
        return np.expm1(self.scaler.inverse_transform(dummy))[:, 0]

    def evaluate(self, log_data, val_ratio=0.2):
        """홀드아웃(검증) 구간에서 RMSE/MAE/방향 정확도를 계산해 예측 품질을 정량화한다."""
        split = self._split_index(log_data, val_ratio)
        context_start = max(0, split - 20)
        eval_scaled = self.scaler.transform(log_data[context_start:])

        X_5, y = self.create_sequences(eval_scaled, 5)
        X_20, _ = self.create_sequences(eval_scaled, 20)
        min_len = min(len(X_5), len(X_20))
        X_5, X_20, y = X_5[-min_len:], X_20[-min_len:], y[-min_len:]
        X_5, X_20 = X_5.to(self.device), X_20.to(self.device)

        preds = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                preds.append(model(X_5, X_20).cpu().numpy())
        pred_scaled = np.mean(preds, axis=0).reshape(-1)

        pred_price = self.inverse_close(pred_scaled)
        true_price = self.inverse_close(y.numpy())
        prev_close = self.inverse_close(X_20[:, -1, 0].cpu().numpy())

        rmse = float(np.sqrt(np.mean((pred_price - true_price) ** 2)))
        mae = float(np.mean(np.abs(pred_price - true_price)))
        directional_acc = float(np.mean(np.sign(pred_price - prev_close) == np.sign(true_price - prev_close)))

        return {"rmse": rmse, "mae": mae, "directional_accuracy": directional_acc, "n": len(true_price)}

# ==========================================
# 3. 메인 파이프라인
# ==========================================
class QuantPipeline:
    def __init__(self, ticker, external_nlp_module=None):
        self.ticker = ticker
        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

        if external_nlp_module is not None:
            self.nlp_module = external_nlp_module
        else:
            self.nlp_module = SentimentAnalyzer()

        self.ml_module = StockPredictor(ticker, self.device, num_ensemble=5)

    def _cache_path(self):
        today_str = datetime.today().strftime('%Y%m%d')
        return os.path.join(MODEL_DIR, f"{self.ticker}_{today_str}.pt")

    def _load_or_train(self, log_data):
        cache_path = self._cache_path()
        if os.path.exists(cache_path):
            print(f"   -> 오늘자 캐시된 모델을 로드합니다 (재학습 생략): {cache_path}")
            checkpoint = torch.load(cache_path, map_location=self.device, weights_only=False)
            self.ml_module.scaler = checkpoint["scaler"]
            self.ml_module.scaled_data = self.ml_module.scaler.transform(log_data)
            self.ml_module.models = []
            for state_dict in checkpoint["model_states"]:
                model = MultiWindowTransformer(feature_size=len(self.ml_module.features)).to(self.device)
                model.load_state_dict(state_dict)
                self.ml_module.models.append(model)
            return checkpoint["metrics"]

        self.ml_module.train(log_data)
        metrics = self.ml_module.evaluate(log_data)
        torch.save({
            "scaler": self.ml_module.scaler,
            "model_states": [m.state_dict() for m in self.ml_module.models],
            "metrics": metrics,
        }, cache_path)
        return metrics

    def run(self):
        print(f"\n🚀 [{self.ticker}] 분석 시작")

        today_sentiment = self.nlp_module.get_daily_sentiment(self.ticker)
        current_price, pm_change = self.nlp_module.get_realtime_price(self.ticker)

        print(f"   -> 오늘자 뉴스 점수: {today_sentiment:+.3f}")
        print(f"   -> 실시간 현재가: ${current_price:.2f} (어제 대비 {pm_change:+.2f}%)")

        log_data = self.ml_module.fetch_and_preprocess()
        metrics = self._load_or_train(log_data)

        recent_5 = self.ml_module.scaled_data[-5:].copy()
        recent_20 = self.ml_module.scaled_data[-20:].copy()

        input_5 = torch.tensor(recent_5, dtype=torch.float32).unsqueeze(0).to(self.device)
        input_20 = torch.tensor(recent_20, dtype=torch.float32).unsqueeze(0).to(self.device)

        ensemble_preds = []
        for model in self.ml_module.models:
            model.eval()
            with torch.no_grad():
                pred_scaled = model(input_5, input_20)
            ensemble_preds.append(self.ml_module.inverse_close(pred_scaled.cpu().numpy())[0])

        final_pred_price = float(np.mean(ensemble_preds))
        last_close = float(self.ml_module.inverse_close(recent_20[-1:, 0])[0])

        change_from_close = final_pred_price - last_close
        change_percent = (change_from_close / last_close) * 100

        print("\n==========================================")
        print(f" 🤖 [{self.ticker}] AI 주가 예측 리포트")
        print("==========================================")
        print(f"▶ 검증 구간(최근 {metrics['n']}거래일 홀드아웃) 성능")
        print(f"   RMSE: ${metrics['rmse']:.2f} / MAE: ${metrics['mae']:.2f} / 방향 정확도: {metrics['directional_accuracy']*100:.1f}%")
        print("------------------------------------------")
        print(f"▶ 직전 정규장 종가: ${last_close:.2f}")
        sign = "🔥 상승 예상 📈" if change_from_close > 0 else "❄️ 하락 예상 📉"
        print(f"▶ 익일 예상 종가: ${final_pred_price:.2f}  ({sign}, 직전 종가 대비 {change_percent:+.2f}%)")
        print("------------------------------------------")
        print(f"▶ [참고용, 모델 입력 아님] 실시간 현재가: ${current_price:.2f} (전일 종가 대비 {pm_change:+.2f}%)")
        print(f"▶ [참고용, 모델 입력 아님] 오늘자 뉴스 분위기: {today_sentiment:+.3f}")
        print("==========================================\n")

if __name__ == "__main__":
    Ticker = ["PL", "MU", "SNDK", "MVST", "GOOGL", "AAPL", "TSLA", "AMZN", "NVDA", "AMD", "INTC"]
    # Ticker = ["GOOGL"]

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("초기화 중... FinBERT 로드")
    global_nlp_module = SentimentAnalyzer()

    for symbol in Ticker:
        model = QuantPipeline(symbol, external_nlp_module=global_nlp_module)
        model.run()
