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
    같은 업종(TICKER_GROUPS) 티커들의 수익률 시퀀스를 한데 모아 앙상블을 학습한다.
    피처는 절대 가격이 아닌 로그수익률/로그 고점이격도라 서로 다른 종목·가격대를
    섞어도 스케일이 크게 어긋나지 않는다.

    검증은 확장형(expanding) 워크포워드로 진행한다: 데이터 뒤쪽 test_ratio*n_folds
    구간을 n_folds개로 나눠, 각 fold는 그 시점까지의 데이터로 학습하고 바로 다음
    구간에서 평가한다. 가장 최근 fold(가장 많은 데이터로 학습한 모델)를 실제
    추론(predict_next)에 쓰는 production 모델로 채택하고, 그 이전 fold들은
    "이 성능이 시점에 따라 얼마나 흔들리는지"를 보여주는 참고 지표로만 쓴다.
    각 fold 내부 학습에서는 학습 구간의 마지막 es_val_frac을 얼리스토핑 검증용으로
    떼어 두고, patience epoch 동안 개선이 없으면 학습을 멈추고 가장 좋았던 가중치를
    복원한다.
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
        self.fold_metrics = []  # [{"train_end":f, "test_end":f, "metrics":{ticker:{...}}}, ...]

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

    def _region(self, ticker, start_frac, end_frac, context=0):
        info = self.ticker_data[ticker]
        n = len(info["feature_data"])
        start_idx = max(0, int(n * start_frac) - context)
        end_idx = int(n * end_frac)
        return info["feature_data"][start_idx:end_idx], info["raw_close"][start_idx:end_idx]

    def _build_pool(self, scaler, slices):
        X5s, X20s, ys = [], [], []
        for feat, close in slices:
            scaled = scaler.transform(feat)
            X5, X20, y, _ = build_dataset(scaled, close)
            X5s.append(X5)
            X20s.append(X20)
            ys.append(y)
        return (
            torch.tensor(np.concatenate(X5s), dtype=torch.float32),
            torch.tensor(np.concatenate(X20s), dtype=torch.float32),
            torch.tensor(np.concatenate(ys), dtype=torch.float32).unsqueeze(1),
        )

    def _train_one_model(self, X5_tr, X20_tr, y_tr, X5_es, X20_es, y_es, epochs, patience, seed):
        torch.manual_seed(seed)
        model = MultiWindowTransformer(feature_size=len(self.features)).to(self.device)
        optimizer = optim.AdamW(model.parameters(), lr=0.0001)
        criterion = nn.HuberLoss()

        loader = DataLoader(torch.utils.data.TensorDataset(X5_tr, X20_tr, y_tr), batch_size=32, shuffle=True)
        X5_es_d, X20_es_d, y_es_d = X5_es.to(self.device), X20_es.to(self.device), y_es.to(self.device)

        best_loss = float('inf')
        best_state = None
        stale = 0
        ran_epochs = epochs

        for epoch in range(epochs):
            model.train()
            for b5, b20, by in loader:
                b5, b20, by = b5.to(self.device), b20.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(b5, b20), by)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X5_es_d, X20_es_d), y_es_d).item()

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    ran_epochs = epoch + 1
                    break

        model.load_state_dict(best_state)
        return model, ran_epochs

    def _fit_fold(self, train_end_frac, es_val_frac, epochs, patience, seed_base):
        train_slices, es_slices = [], []
        for ticker in self.tickers:
            feat, close = self._region(ticker, 0.0, train_end_frac)
            sub_train_end = int(len(feat) * (1 - es_val_frac))
            train_slices.append((feat[:sub_train_end], close[:sub_train_end]))
            ctx_start = max(0, sub_train_end - 20)
            es_slices.append((feat[ctx_start:], close[ctx_start:]))

        scaler = StandardScaler()
        scaler.fit(np.concatenate([f for f, _ in train_slices], axis=0))

        X5_tr, X20_tr, y_tr = self._build_pool(scaler, train_slices)
        X5_es, X20_es, y_es = self._build_pool(scaler, es_slices)

        models = []
        for i in range(self.num_ensemble):
            model, ran_epochs = self._train_one_model(
                X5_tr, X20_tr, y_tr, X5_es, X20_es, y_es, epochs, patience, seed_base + i
            )
            print(f" [{self.group_name}] fold(<={train_end_frac:.0%}) 앙상블 {i+1}/{self.num_ensemble} "
                  f"학습 완료 ({ran_epochs}/{epochs} epoch, 조기종료 patience={patience})")
            models.append(model)

        return scaler, models

    @staticmethod
    def _predict_scaled(models, device, X_5, X_20):
        X_5, X_20 = X_5.to(device), X_20.to(device)
        preds = []
        for model in models:
            model.eval()
            with torch.no_grad():
                preds.append(model(X_5, X_20).cpu().numpy())
        return np.mean(preds, axis=0).reshape(-1)

    def _inverse_return(self, scaler, scaled_return_values):
        scaled_return_values = np.asarray(scaled_return_values).reshape(-1)
        dummy = np.zeros((len(scaled_return_values), len(self.features)))
        dummy[:, 0] = scaled_return_values
        return scaler.inverse_transform(dummy)[:, 0]

    def _evaluate_fold(self, scaler, models, start_frac, end_frac):
        results = {}
        for ticker in self.tickers:
            feat, close = self._region(ticker, start_frac, end_frac, context=20)
            scaled = scaler.transform(feat)
            X5, X20, y, ref_close = build_dataset(scaled, close)

            pred_scaled = self._predict_scaled(
                models, self.device, torch.tensor(X5, dtype=torch.float32), torch.tensor(X20, dtype=torch.float32)
            )
            pred_return = self._inverse_return(scaler, pred_scaled)
            true_return = self._inverse_return(scaler, y)

            pred_price = ref_close * np.exp(pred_return)
            true_price = ref_close * np.exp(true_return)

            rmse = float(np.sqrt(np.mean((pred_price - true_price) ** 2)))
            mae = float(np.mean(np.abs(pred_price - true_price)))
            directional_acc = float(np.mean(np.sign(pred_return) == np.sign(true_return)))

            results[ticker] = {"rmse": rmse, "mae": mae, "directional_accuracy": directional_acc, "n": len(true_price)}
        return results

    def train(self, epochs=200, patience=15, n_folds=3, test_ratio=0.2, es_val_frac=0.2):
        anchors = [1 - test_ratio * (n_folds - k) for k in range(n_folds + 1)]

        self.fold_metrics = []
        for k in range(n_folds):
            train_end_frac, test_end_frac = anchors[k], anchors[k + 1]
            print(f" [{self.group_name}] === fold {k+1}/{n_folds}: 학습 [0, {train_end_frac:.0%}) "
                  f"-> 검증 [{train_end_frac:.0%}, {test_end_frac:.0%}) ===")

            scaler, models = self._fit_fold(train_end_frac, es_val_frac, epochs, patience, seed_base=self.seed + k * 100)
            metrics = self._evaluate_fold(scaler, models, train_end_frac, test_end_frac)
            self.fold_metrics.append({"train_end": train_end_frac, "test_end": test_end_frac, "metrics": metrics})

            if k == n_folds - 1:
                # 가장 최근(가장 많은 데이터로 학습한) fold를 실제 추론용 production 모델로 채택.
                self.scaler = scaler
                self.models = models

    def production_metrics(self):
        return self.fold_metrics[-1]["metrics"]

    def walk_forward_summary(self):
        """티커별로 전체 fold의 RMSE/MAE/방향 정확도를 평균 내 시점 편차를 줄인 성능 추정치."""
        summary = {t: {"rmse": [], "mae": [], "directional_accuracy": []} for t in self.tickers}
        for fold in self.fold_metrics:
            for t, m in fold["metrics"].items():
                summary[t]["rmse"].append(m["rmse"])
                summary[t]["mae"].append(m["mae"])
                summary[t]["directional_accuracy"].append(m["directional_accuracy"])
        return {
            t: {
                "rmse": float(np.mean(v["rmse"])),
                "mae": float(np.mean(v["mae"])),
                "directional_accuracy": float(np.mean(v["directional_accuracy"])),
                "n_folds": len(v["rmse"]),
            }
            for t, v in summary.items()
        }

    def predict_next(self, ticker):
        info = self.ticker_data[ticker]
        scaled = self.scaler.transform(info["feature_data"])
        recent_5 = torch.tensor(scaled[-5:], dtype=torch.float32).unsqueeze(0)
        recent_20 = torch.tensor(scaled[-20:], dtype=torch.float32).unsqueeze(0)

        pred_scaled = self._predict_scaled(self.models, self.device, recent_5, recent_20)
        pred_return = self._inverse_return(self.scaler, pred_scaled)[0]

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
        predictor.fold_metrics = checkpoint["fold_metrics"]
        predictor.models = []
        for state_dict in checkpoint["model_states"]:
            model = MultiWindowTransformer(feature_size=len(predictor.features)).to(predictor.device)
            model.load_state_dict(state_dict)
            predictor.models.append(model)
        return

    predictor.train()
    torch.save({
        "scaler": predictor.scaler,
        "model_states": [m.state_dict() for m in predictor.models],
        "fold_metrics": predictor.fold_metrics,
    }, cache_path)

def run_ticker_report(ticker, group_name, predictor, nlp_module):
    print(f"\n🚀 [{ticker}] 분석 시작 (그룹: {group_name})")

    today_sentiment = nlp_module.get_daily_sentiment(ticker)
    current_price, pm_change = nlp_module.get_realtime_price(ticker)
    print(f"   -> 오늘자 뉴스 점수: {today_sentiment:+.3f}")
    print(f"   -> 실시간 현재가: ${current_price:.2f} (어제 대비 {pm_change:+.2f}%)")

    last_close, pred_price = predictor.predict_next(ticker)
    change = pred_price - last_close
    change_pct = (change / last_close) * 100

    prod = predictor.production_metrics()[ticker]
    wf = predictor.walk_forward_summary()[ticker]

    print("\n==========================================")
    print(f" 🤖 [{ticker}] AI 주가 예측 리포트 (그룹 공유 모델: {group_name})")
    print("==========================================")
    print(f"▶ 최종 모델 성능(가장 최근 홀드아웃 {prod['n']}거래일, 실제 추론에 쓰는 모델)")
    print(f"   RMSE: ${prod['rmse']:.2f} / MAE: ${prod['mae']:.2f} / 방향 정확도: {prod['directional_accuracy']*100:.1f}%")
    print(f"▶ 워크포워드 평균({wf['n_folds']}개 구간, 시점에 따른 성능 변동까지 반영)")
    print(f"   RMSE: ${wf['rmse']:.2f} / MAE: ${wf['mae']:.2f} / 방향 정확도: {wf['directional_accuracy']*100:.1f}%")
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
        load_or_train_group(predictor)

        for ticker in tickers:
            run_ticker_report(ticker, group_name, predictor, global_nlp_module)
