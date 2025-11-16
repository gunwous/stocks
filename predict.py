# ============================================
#   STOCK + MACRO ECONOMIC INDICATOR MODEL
#   FINAL TUNING V18: Feature Status Added
# ============================================

import yfinance as yf
import pandas as pd
import numpy as np
from fredapi import Fred
import ta
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
import datetime
import warnings
import argparse

warnings.filterwarnings("ignore")

# ============================================
# 1. 사용자 설정 (이전과 동일)
# ============================================

FRED_API_KEY = "a1e7125415d116f2234d7fcd2568e487" 
N_YEARS = 10                                
N_DAYS = 60                                
TARGET_UP = 0.02                           
PROBA_THRESHOLD = 0.75                   

END_DATE = datetime.datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.datetime.today() - datetime.timedelta(days=365 * N_YEARS + 90)).strftime("%Y-%m-%d") 

FEATURES_LIST = [
    "rsi", "macd", "boll_upper", "boll_lower", "atr",
    "pct_change_1", "pct_change_5", "pct_change_20", "pct_change_60", "std_60",
    "mom_10", "adx", "vwap", 
    "rate", "unemployment", "cpi", "rate_diff", "cpi_mom",
    "vix_close", "vix_change_1", "vix_change_5"
]

# ============================================
# 2. 데이터 처리 함수 (이전과 동일)
# ============================================

def get_data(symbol):
    """주가, VIX, 경제 지표 데이터를 통합하여 기술적 지표를 계산합니다."""
    # ... (생략: 이전 스크립트의 get_data 함수 내용과 동일) ...
    try:
        # 1. 주가 데이터 로드 및 정리
        stock = yf.download(symbol, start=START_DATE, end=END_DATE)
        if stock.empty:
            raise ValueError("Empty stock data")

        if isinstance(stock.columns, pd.MultiIndex):
            stock.columns = stock.columns.droplevel(1)

        # 2. VIX 지표 추가
        vix = yf.download("^VIX", start=START_DATE, end=END_DATE)['Close']
        stock['vix_close'] = vix.reindex(stock.index).ffill() 
        
        # 3. 기술적 지표 계산
        stock["rsi"] = ta.momentum.RSIIndicator(stock["Close"]).rsi()
        stock["macd"] = ta.trend.MACD(stock["Close"]).macd()
        stock['boll_upper'] = ta.volatility.BollingerBands(stock['Close']).bollinger_hband()
        stock['boll_lower'] = ta.volatility.BollingerBands(stock['Close']).bollinger_lband()
        stock['atr'] = ta.volatility.AverageTrueRange(stock['High'], stock['Low'], stock['Close']).average_true_range()
        stock['pct_change_1'] = stock['Close'].pct_change(1)
        stock['pct_change_5'] = stock['Close'].pct_change(5)
        stock['pct_change_20'] = stock['Close'].pct_change(20) 
        stock['pct_change_60'] = stock['Close'].pct_change(60) 
        stock['std_60'] = stock['Close'].rolling(window=60).std() 
        stock['mom_10'] = ta.momentum.ROCIndicator(stock['Close'], window=10).roc()
        stock['adx'] = ta.trend.ADXIndicator(stock['High'], stock['Low'], stock['Close'], window=14).adx()
        vwap_indicator = ta.volume.VolumeWeightedAveragePrice(high=stock['High'], low=stock['Low'], close=stock['Close'], volume=stock['Volume'], window=14)
        stock['vwap'] = vwap_indicator.vwap 
        stock['vix_change_1'] = stock['vix_close'].pct_change(1)
        stock['vix_change_5'] = stock['vix_close'].pct_change(5)

        # 4. 경제지표 추가
        fred = Fred(api_key=FRED_API_KEY)
        macro_data = pd.concat([
            fred.get_series('DFF').rename("rate"),
            fred.get_series('UNRATE').rename("unemployment"),
            fred.get_series('CPIAUCSL').rename("cpi")
        ], axis=1).ffill()
        
        macro_data['rate_diff'] = macro_data['rate'].diff()
        macro_data['cpi_mom'] = macro_data['cpi'].pct_change()
        
        # 5. 데이터 병합 및 정리
        dataset = stock.join(macro_data, how="left").dropna(subset=['rate', 'unemployment', 'cpi'])

        return dataset.dropna()

    except Exception as e:
        print(f"\n❌ {symbol} 데이터 로드/가공 오류: {e}")
        return None

# ============================================
# 3. 모델 학습 및 평가 함수 (이전과 동일)
# ============================================

def get_signal_text(proba_buy):
    final_pred_class = 1 if proba_buy >= PROBA_THRESHOLD else 0
    signal = 'Buy' if final_pred_class == 1 else 'Hold'
    return f"{signal} ({proba_buy:.1%})", final_pred_class

def calculate_strategy_return(model, X_test, features, dataset):
    proba_buy = model.predict_proba(X_test)[:, 1]
    pred = np.where(proba_buy >= PROBA_THRESHOLD, 1, 0)
    
    X_test_copy = X_test.copy()
    X_test_copy["return"] = dataset.loc[X_test.index, "Close"].pct_change()
    
    X_test_copy['signal'] = pd.Series(pred, index=X_test.index).shift(1).fillna(0) 
    X_test_copy["strategy"] = np.where(X_test_copy['signal'] == 1, X_test_copy["return"], 0)
    
    return X_test_copy["strategy"].cumsum().iloc[-1]

def evaluate_model(model, X_test, y_test, features, dataset, model_name):
    # ... (생략: 이전 스크립트의 evaluate_model 함수 내용과 동일) ...
    proba_buy = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba_buy)

    strategy = calculate_strategy_return(model, X_test, features, dataset)

    # 오늘 예측
    X_today = features.iloc[[-1]] 
    proba_buy_today = model.predict_proba(X_today)[0][1]
    today_signal, final_pred_class = get_signal_text(proba_buy_today)

    return auc, strategy, today_signal, final_pred_class

# ============================================
# 4. 핵심 분석 함수 (Feature Status 로직 추가)
# ============================================

def run_analysis(symbol, dataset):
    
    # Target 정의
    dataset['future_return'] = dataset['Close'].shift(-N_DAYS) / dataset['Close'] - 1
    dataset['target'] = 0 
    dataset.loc[dataset['future_return'] >= TARGET_UP, 'target'] = 1 
    dataset = dataset.dropna()

    if dataset['target'].sum() == 0:
        print(f"\n❌ {symbol}: 목표 수익률을 달성한 데이터가 충분하지 않아 학습을 건너뜁니다.")
        return None

    # 데이터 준비
    available_features = [f for f in FEATURES_LIST if f in dataset.columns]
    features = dataset[available_features]
    labels = dataset["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, shuffle=False
    )
    
    # Buy & Hold 수익률 계산
    buyhold = dataset.loc[X_test.index, "Close"].pct_change().cumsum().iloc[-1]

    # 클래스 가중치 계산
    count_neg = y_train.value_counts().get(0, 1) 
    count_pos = y_train.value_counts().get(1, 1) 
    scale_pos_weight = count_neg / count_pos
    print(f"   [가중치] scale_pos_weight: {scale_pos_weight:.2f}")

    # ==============================
    # A. LightGBM 모델 학습 및 평가
    # ==============================
    lgbm_model = LGBMClassifier(
        n_estimators=500, learning_rate=0.01, max_depth=10, 
        min_data_in_leaf=10, objective='binary', scale_pos_weight=scale_pos_weight, 
        random_state=42, verbose=-1
    )
    lgbm_model.fit(X_train, y_train)
    lgbm_auc, lgbm_strategy, lgbm_today, lgbm_class = evaluate_model(
        lgbm_model, X_test, y_test, features, dataset, 'LGBM'
    )

    # 🚨 Feature Status 출력 로직 추가 🚨
    
    # 1. Feature Importance 추출 및 상위 5개 피처명 확보 (LGBM 기준)
    feature_imp = pd.Series(lgbm_model.feature_importances_, index=available_features)
    top_5_features = feature_imp.nlargest(5).index.tolist()

    # 2. 오늘 날짜의 피처 값 추출
    X_today = features.iloc[[-1]] 
    feature_status = X_today[top_5_features].T
    feature_status.columns = ['Current Value']
    
    print("\n   ========== 💡 Top 5 Feature Status ==========")
    print(feature_status.to_markdown(floatfmt=".4f"))
    print("   ==========================================\n")


    # ==============================
    # B. XGBoost 모델 학습 및 평가
    # ==============================
    xgb_model = XGBClassifier(
        n_estimators=500, learning_rate=0.01, max_depth=10, 
        objective='binary:logistic', scale_pos_weight=scale_pos_weight, 
        use_label_encoder=False, eval_metric='logloss', 
        random_state=42
    )
    xgb_model.fit(X_train, y_train)
    xgb_auc, xgb_strategy, xgb_today, xgb_class = evaluate_model(
        xgb_model, X_test, y_test, features, dataset, 'XGBoost'
    )
    
    # C. 신뢰도 및 이견 계산 (이전과 동일)
    best_auc = max(lgbm_auc, xgb_auc)
    dissent_status = 'Y' if lgbm_class != xgb_class else 'N'

    if best_auc >= 0.7:
        reliability_rating = 'High 🟢'
    elif best_auc >= 0.6:
        reliability_rating = 'Moderate 🟡'
    else:
        reliability_rating = 'Low 🔴'

    # 상세 로그 출력
    print(f"   [LGBM] AUC: {lgbm_auc:.4f}, Strategy: {lgbm_strategy:.2%}, Today: {lgbm_today}")
    print(f"   [XGB] AUC: {xgb_auc:.4f}, Strategy: {xgb_strategy:.2%}, Today: {xgb_today}")
    print(f"   [Summary] Best AUC: {best_auc:.4f}, Reliability: {reliability_rating}, Dissent: {dissent_status}")

    # 🚨 이견 로그 (Dissent Log) 출력 🚨
    if dissent_status == 'Y':
        print(f"\n   🚨 이견 로그: LGBM과 XGBoost의 오늘의 예측이 다릅니다.")
        print(f"      - LGBM 예측: {lgbm_today}")
        print(f"      - XGBoost 예측: {xgb_today}")
        print(f"      => 모델 신뢰도({lgbm_auc:.4f} vs {xgb_auc:.4f})가 더 높은 모델을 따르십시오.")


    # 결과 반환
    return {
        'Ticker': symbol,
        'B&H Ret': f"{buyhold:.2%}",
        'Reliability': reliability_rating,
        'Dissent': dissent_status,
        'LGBM AUC': f"{lgbm_auc:.4f}",
        'LGBM Ret': f"{lgbm_strategy:.2%}",
        'LGBM Pred': lgbm_today,
        'XGB AUC': f"{xgb_auc:.4f}",
        'XGB Ret': f"{xgb_strategy:.2%}",
        'XGB Pred': xgb_today,
    }

# ============================================
# 5. 메인 실행 로직 (이전과 동일)
# ============================================

def main():
    parser = argparse.ArgumentParser(description="여러 주식 종목의 3개월 동향을 LGBM/XGBoost로 예측 비교합니다.")
    parser.add_argument("tickers", type=str, nargs='+', help="분석할 주식 종목의 티커 리스트 (예: AAPL MSFT SPY)")
    args = parser.parse_args()
    
    tickers = args.tickers
    all_results = []

    print(f"\n==========================================")
    print(f"📊 멀티 모델 비교 분석 (LGBM vs XGBoost)")
    print(f"대상 종목: {', '.join(tickers)}")
    print(f"목표: 3개월 후 {TARGET_UP*100:.0f}% 상승 예측 (임계값 {PROBA_THRESHOLD*100:.0f}%)")
    print(f"==========================================\n")

    for ticker in tickers:
        print(f"--- 🚀 {ticker} 분석 시작 ---")
        dataset = get_data(ticker)
        
        if dataset is not None:
            result = run_analysis(ticker, dataset)
            if result:
                all_results.append(result)
                print(f"--- ✅ {ticker} 분석 완료 ---\n")
            else:
                print(f"--- ⚠️ {ticker} 분석 건너뜀 (데이터 불충분) ---\n")
        else:
            print(f"--- ❌ {ticker} 데이터 로드 실패 ---\n")

    # 결과 출력
    if all_results:
        results_df = pd.DataFrame(all_results)
        
        print("\n\n" + "="*90)
        print("                                📈 최종 멀티 모델 예측 결과 요약")
        print("                 (Reliability: AUC >= 0.7: High 🟢, 0.6~0.69: Moderate 🟡, <= 0.59: Low 🔴)")
        print("="*90)
        
        # DataFrame을 마크다운 테이블로 출력
        print(results_df.to_markdown(index=False, floatfmt=".4f"))
        print("\n")
        
    else:
        print("분석을 완료한 티커가 없습니다.")

if __name__ == "__main__":
    main()