# -*- coding: utf-8 -*-
import os
import ssl
import json
import torch
import numpy as np
import pandas as pd
import yfinance as yf
import requests
import time
from PIL import Image
from typing import Tuple
from datetime import datetime, timedelta
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torch.nn as nn

# ========= SSL 驗證修復 (與浩宇UI/app/main.py相同) =========
# 在某些環境下 yfinance 可能因 SSL 問題無法下載，此區塊可協助繞過
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# ========= 檔案路徑與模型參數設定 =========
# *** 請確認以下路徑是否正確 ***
MODEL_WEIGHTS_PATH = r".\生K線圖\前100檔樣本結果\best_0.01 前100檔樣本.pth"
NORMALIZATION_STATS_PATH = r".\生K線圖\前100檔樣本結果\norm_0.01 前100檔樣本.json"
IMG_SIZE = (48, 35)  # (高, 寬)，必須與 CNN_current_use.py 中訓練時的尺寸一致
NEG_SLOPE = 0.01     # LeakyReLU 斜率，同上

# ========= 模型定義 (從 CNN_current_use.py 複製而來) =========
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, negative_slope=0.01, dilation=(1,1), pool=(2,1)): 
        super().__init__()
        k = (5, 3)
        d = dilation
        eff_h = d[0] * (k[0] - 1) + 1
        eff_w = d[1] * (k[1] - 1) + 1
        pad_h, pad_w = eff_h // 2, eff_w // 2
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=(1,1),
                              padding=(pad_h, pad_w), dilation=d, bias=True)
        self.bn   = nn.BatchNorm2d(out_c)
        self.act  = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool, stride=pool)
    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))

class DaysCNN(nn.Module):
    def __init__(self, num_classes=2, negative_slope=NEG_SLOPE):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 64, negative_slope),
            ConvBlock(64, 128, negative_slope),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_SIZE[0], IMG_SIZE[1])
            feat  = self.features(dummy)
            n_flat = feat.numel()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(n_flat, num_classes)
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)

# ========= 圖像生成函式 (從 K線圖產出.py 移植並修改) =========
def _round_clip(v, lo, hi):
    """四捨五入並將值限制在指定範圍內"""
    return int(np.clip(round(float(v)), lo, hi))

def _same_parity(v, ref):
    """確保 v 的奇偶性與 ref 相同"""
    v = int(v)
    return v if (v % 2) == (int(ref) % 2) else max(1, v - 1)

def fetch_historical_data(ticker: str, end_date_str: str, window_days: int) -> pd.DataFrame:
    """穩健地獲取歷史股價資料，使用直接 API 呼叫以避免 yfinance 的問題"""
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    
    print(f"嘗試使用直接 API 下載 {ticker} 資料...")
    
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    })

    # 將結束日期轉為 Unix 時間戳，並往後加一天，以確保能包含當天資料
    end_ts = int((end_date + timedelta(days=1)).timestamp())
    # 估算開始時間戳，多抓一些天數以確保有足夠的交易日
    start_ts = int((end_date - timedelta(days=window_days * 2 + 60)).timestamp())

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {
        "period1": start_ts, "period2": end_ts, "interval": "1d",
        "events": "history", "includeAdjustedClose": "true"
    }

    try:
        resp = session.get(url, params=params, timeout=15)
        resp.raise_for_status() # 如果狀態碼不是 2xx，直接拋出異常
        
        data = resp.json()
        chart = data.get("chart", {})
        result = chart.get("result", [])
        if not result or not result[0]:
             raise ValueError(f"API 回應中找不到有效的結果 for {ticker}")

        quotes = result[0]
        timestamps = quotes.get("timestamp", [])
        if not timestamps:
            raise ValueError(f"API 回應中找不到時間戳 for {ticker}")

        indicators = quotes.get("indicators", {})
        quote_data = indicators.get("quote", [{}])[0]
        adjclose_data = indicators.get("adjclose", [{}])[0].get("adjclose", [])
        
        df = pd.DataFrame({
            "Open": quote_data.get("open", []), "High": quote_data.get("high", []),
            "Low": quote_data.get("low", []), "Close": quote_data.get("close", []),
            "Volume": quote_data.get("volume", []),
            "AdjClose": adjclose_data if adjclose_data else quote_data.get("close", [])
        }, index=pd.to_datetime(timestamps, unit='s'))
        
        df.index.name = "Date"
        # Yahoo API 可能會在周末返回空的資料行，需要清理
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df = df[df["Volume"] > 0]
        # AdjClose 可能有 null，用 Close 填補 (修正 Future Warning)
        df['AdjClose'] = df['AdjClose'].fillna(df['Close'])

        if len(df) < window_days:
            raise ValueError(f"資料不足 {window_days} 天，實際只有 {len(df)} 天")
        
        print(f"直接 API 成功獲取 {len(df)} 筆資料，取最新的 {window_days} 筆。")
        final_df = df.iloc[-window_days:].copy()
        print(f"=== 驗證日期範圍：從 {final_df.index.min().strftime('%Y-%m-%d')} 到 {final_df.index.max().strftime('%Y-%m-%d')} ===")
        return final_df

    except requests.exceptions.RequestException as e:
        raise ConnectionError(f"網路請求失敗: {e}")
    except Exception as e:
        print(f"處理 API 回應時發生錯誤: {e}")
        # 如果直接 API 失敗，可以選擇性地保留 yfinance 作為備用，但根據錯誤來看 yfinance 也不穩定
        raise

def generate_candlestick_image(df_window: pd.DataFrame, image_size: Tuple[int, int]) -> Image.Image:
    """將 DataFrame 轉為 K 線圖 PIL Image 物件 (使用 K線圖產出.py 的精確邏輯)"""
    # 1. 正規化價格 (與 K線圖產出.py 的 normalize_window_ohlc 一致)
    df_norm = df_window.copy()
    ret = df_norm["AdjClose"].pct_change().fillna(0.0)
    p = [1.0]; [p.append(p[-1] * (1.0 + r)) for r in ret.iloc[1:]]
    scale = pd.Series(p, index=df_norm.index) / df_norm["Close"]
    for col in ["Open", "High", "Low", "Close"]: df_norm[col] *= scale
    vol = df_norm["Volume"].astype(float)
    df_norm["Volume"] = vol / (vol.max() if vol.max() > 0 else 1.0)
    df_norm["MA5"] = df_norm["Close"].rolling(5, min_periods=1).mean()

    # 2. 縮放價格以填滿圖片高度 (與 K線圖產出.py 的 rescale_window_to_unit_height 一致)
    lo, hi = df_norm["Low"].min(), df_norm["High"].max()
    price_range = hi - lo if (hi - lo) > 1e-9 else 1.0
    for col in ["Open", "High", "Low", "Close", "MA5"]: df_norm[col] = (df_norm[col] - lo) / price_range

    # 3. 繪製圖像 (與 K線圖產出.py 的 rasterize_ohlc_px 一致)
    img_h, img_w_target = image_size
    n_days = len(df_window)
    px_per_day = 5 # 與 K線圖產出.py 的設定一致
    img_w = px_per_day * n_days
    
    img = np.zeros((img_h, img_w), dtype=np.uint8)
    Hp = int(round(img_h * 4 / 5))
    Hv = img_h - Hp

    ww = _same_parity(_round_clip(3.0, 1, px_per_day), px_per_day)
    tick_len = _round_clip(1, 1, px_per_day)
    tick_th = _round_clip(1.0, 1, 9)
    vw = _same_parity(_round_clip(3, 1, px_per_day), px_per_day)
    mt = _round_clip(1, 1, 9)
    t2 = tick_th // 2

    def y_price(v): return int(round((1.0 - np.clip(v, 0.0, 1.0)) * (Hp - 1)))
    
    for i, row in enumerate(df_norm.itertuples()):
        # 修正：'left' 不應在同一行中自我參考
        left = i * px_per_day
        x_mid = left + (px_per_day // 2)
        yo, yh, yl, yc = y_price(row.Open), y_price(row.High), y_price(row.Low), y_price(row.Close)
        
        half_w = (ww - 1) // 2
        img[min(yh, yl):max(yh, yl) + 1, max(0, x_mid - half_w):min(img_w, x_mid + half_w + 1)] = 255
        img[max(0, yo - t2):min(Hp, yo + t2 + 1), left:min(img_w, left + tick_len)] = 255
        right = left + px_per_day - 1
        img[max(0, yc - t2):min(Hp, yc + t2 + 1), max(0, right - tick_len + 1):min(img_w, right + 1)] = 255
        
        h_vol = max(1, int(round(row.Volume * (Hv - 1)))) if row.Volume > 0 else 0
        if h_vol > 0:
            half_v = (vw - 1) // 2
            x_start, x_end = max(0, x_mid - half_v), min(img_w - 1, x_mid + half_v)
            img[img_h - h_vol:img_h, x_start:x_end + 1] = 255
            
    pil_img = Image.fromarray(img)
    # 最後一步：將生成的圖像 resize 到模型需要的確切尺寸
    return pil_img.resize((img_w_target, img_h), Image.Resampling.NEAREST)

# ========= 主執行函式 =========
def predict_trend(ticker: str, end_date: str, window_days: int = 7):
    """
    對指定股票在特定日期的 K 線圖進行漲跌預測。

    :param ticker: 股票代碼, e.g., "2330.TW"
    :param end_date: K 線圖的結束日期, 格式 "YYYY-MM-DD"
    :param window_days: K 線圖包含的交易日天數, 預設為 7
    """
    print("="*50)
    print(f"開始預測: {ticker} @ {end_date}")
    
    # 1. 載入模型和正規化參數
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        with open(NORMALIZATION_STATS_PATH, 'r', encoding='utf-8') as f:
            stats = json.load(f)
        mean, std = stats['mean'], stats['std']
        
        model = DaysCNN(num_classes=2).to(device)
        # 修正：設定 weights_only=True 以避免安全警告
        ckpt = torch.load(MODEL_WEIGHTS_PATH, map_location=device, weights_only=True)
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state)
        model.eval()
        print(f"成功載入模型權重與正規化參數 (mean={mean:.4f}, std={std:.4f})")
    except Exception as e:
        print(f"[錯誤] 載入模型或參數失敗: {e}")
        return

    # 2. 取得資料並產生 K 線圖
    try:
        df_history = fetch_historical_data(ticker, end_date, window_days)
        kline_image = generate_candlestick_image(df_history, IMG_SIZE)
        
        # 保存生成的圖片以供檢查
        save_path = f"./{ticker}_{end_date}_generated.png"
        kline_image.save(save_path)
        print(f"成功生成 K 線圖，並儲存於: {save_path}")
        
    except Exception as e:
        print(f"[錯誤] 獲取資料或生成圖像失敗: {e}")
        return

    # 3. 圖像預處理與預測
    preprocess = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize([mean], [std]),
    ])
    
    img_tensor = preprocess(kline_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probabilities = torch.softmax(logits, dim=1)
        prob_up = probabilities[0, 1].item() # 取出 "上漲" 的機率

    # 4. 顯示結果
    print("\n" + "-"*20 + " 預測結果 " + "-"*20)
    if prob_up >= 0.5:
        direction = "📈 上漲 (UP)"
        confidence = prob_up * 100
    else:
        direction = "📉 下跌 (DOWN)"
        confidence = (1 - prob_up) * 100
        
    print(f"股票代碼: {ticker}")
    print(f"截止日期: {end_date}")
    print(f"預測方向: {direction}")
    print(f"信心指數: {confidence:.2f}%")
    print("="*50 + "\n")


if __name__ == '__main__':
    # --- 使用範例 ---
    # 請修改以下股票代碼和日期來進行預測
    stock_ticker = "2344.TW"  # 台積電
    prediction_date = "2025-10-28"
    
    predict_trend(ticker=stock_ticker, end_date=prediction_date)
    
    # --- 其他範例 ---
    # predict_trend(ticker="0050.TW", end_date="2024-04-15")
    # predict_trend(ticker="2603.TW", end_date="2024-05-10")