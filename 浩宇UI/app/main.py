# -*- coding: utf-8 -*-
import os
import sys
import ssl
import time
import io
import json
import base64
import pathlib
import requests
import httpx
import torch
import numpy as np
import pandas as pd
from PIL import Image
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Body, Query, APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 自定義模組
try:
    from .model_def import DaysCNN, IMG_SIZE
except ImportError:
    from model_def import DaysCNN, IMG_SIZE

# ============ SSL 驗證修復 (保留) ============
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['SSL_CERT_FILE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
ssl._create_default_https_context = ssl._create_unverified_context

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    import certifi
    certifi.where = lambda: ""
except:
    pass

# 全域 Session 設定
global_session = requests.Session()
global_session.verify = False
global_session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
})
retry_strategy = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retry_strategy)
global_session.mount("https://", adapter)
global_session.mount("http://", adapter)

# ============ FastAPI App 初始化 ============
app = FastAPI(title="DaysCNN Inference API")
api_router = APIRouter()
# 取得 main.py 所在的目錄 (app)，再往上一層到 浩宇UI
BASE_DIR = pathlib.Path(__file__).parent.parent

# CORS 設定 (關鍵: 解決 Failed to fetch)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ 模型載入 ============
CKPT_PATH = os.getenv("CKPT_PATH", str(BASE_DIR / "models/model.pth"))
STATS_PATH = os.getenv("STATS_PATH", str(BASE_DIR / "models/norm.json"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
        mean = stats.get("mean")
        std = stats.get("std")
except Exception as e:
    raise RuntimeError(f"讀取正規化參數失敗: {e}")

tf = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
    transforms.ToTensor(),
    transforms.Normalize([mean], [std]),
])

model = DaysCNN(num_classes=2).to(device)
try:
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    # 暖機
    with torch.no_grad():
        h, w = IMG_SIZE
        _ = model(torch.randn(1, 1, h, w, device=device))
except Exception as e:
    print(f"[WARN] 模型載入失敗或未找到權重: {e}")

# ============ 輔助函式 ============
def _round_clip(v, lo, hi):
    return int(np.clip(round(float(v)), lo, hi))

def _same_parity(v, ref):
    v = int(v)
    return v if (v % 2) == (int(ref) % 2) else max(1, v - 1)

def run_inference(pil_img: Image.Image):
    x = tf(pil_img.convert("L")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob_up = torch.softmax(logits, dim=1)[0, 1].item()
    if prob_up >= 0.5:
        return {"direction": "up", "emoji": "📈", "confidence": round(prob_up * 100, 2)}
    else:
        return {"direction": "down", "emoji": "📉", "confidence": round((1 - prob_up) * 100, 2)}

# ============ 資料獲取與處理 (Yahoo API) ============
def fetch_yahoo_direct(ticker: str, period: str = "3mo") -> Optional[pd.DataFrame]:
    """直接呼叫 Yahoo Finance API v8"""
    period_map = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365}
    days = period_map.get(period, 90)
    end_ts = int(time.time())
    start_ts = end_ts - (days * 86400)
    
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {
        "period1": start_ts,
        "period2": end_ts,
        "interval": "1d",
        "events": "history",
        "includeAdjustedClose": "true"
    }
    
    try:
        resp = global_session.get(url, params=params, timeout=15)
        if resp.status_code != 200:
            return None
        
        data = resp.json()
        result = data.get("chart", {}).get("result", [])
        if not result:
            return None
        
        quotes = result[0]
        timestamps = quotes.get("timestamp", [])
        if not timestamps:
            return None
            
        quote = quotes.get("indicators", {}).get("quote", [{}])[0]
        adjclose = quotes.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose", [])
        
        df = pd.DataFrame({
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Volume": quote.get("volume", []),
            "AdjClose": adjclose if adjclose else quote.get("close", [])
        }, index=pd.to_datetime(timestamps, unit='s'))
        
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
        df["Volume"] = df["Volume"].fillna(0)
        df["AdjClose"] = df["AdjClose"].fillna(df["Close"])
        
        return df if not df.empty else None
    except Exception as e:
        print(f"[ERROR] fetch_yahoo_direct 失敗: {e}")
        return None

def fetch_robust_data(symbol: str, window: int) -> pd.DataFrame:
    """穩健取數：使用直接 API 呼叫"""
    print(f"\n[INFO] === 開始為 {symbol} 取得 {window} 天資料（直接 API）===")

    for period in ["3mo", "6mo", "1y"]:
        df = fetch_yahoo_direct(symbol, period=period)
        if df is not None and len(df) >= window:
            print(f"[SUCCESS] 使用 {period} 取得 {len(df)} 列")

            # 這裡先算「全局」MA5_raw，再切最後 window 天
            df = df.sort_index()
            df["MA5_raw"] = df["Close"].rolling(window=5).mean()
            df = df.dropna(subset=["MA5_raw"])

            if len(df) < window:
                # 如果切掉 NaN 之後不足 window，就回圈去嘗試更長 period
                print(f"[WARN] 扣掉 MA5 開頭 NaN 後不足 {window} 列，嘗試更長 period")
                continue

            print(f"[SUCCESS] 返回最後 {window} 列（含 MA5_raw）\n")
            return df.iloc[-window:].copy()


        time.sleep(1)

    raise HTTPException(
        status_code=400,
        detail=f"{symbol} 無足夠資料供 {window} 天 K 棒（所有管道皆失敗）"
    )

def normalize_or_resolve_tw_symbol(s: str, window: int) -> str:
    s = (s or "").strip()
    if not s:
        return s
    up = s.upper()
    if up.endswith((".TW", ".TWO")):
        return up
    if up.isdigit():
        return resolve_tw_market(up, window=window)
    return up

def resolve_tw_market(symbol: str, window: int) -> str:
    code = (symbol or "").strip().upper()
    if not code or not code.isdigit():
        return symbol

    tw = f"{code}.TW"
    df_tw = fetch_yahoo_direct(tw, period="3mo")
    if df_tw is not None and len(df_tw) >= window:
        return tw

    two = f"{code}.TWO"
    df_two = fetch_yahoo_direct(two, period="3mo")
    if df_two is not None and len(df_two) >= window:
        return two

    return tw

def normalize_window_ohlc(df_window: pd.DataFrame) -> pd.DataFrame:
    df = df_window.copy()
    ret = df["AdjClose"].pct_change().fillna(0.0)

    p = [1.0]
    for r in ret.iloc[1:]:
        p.append(p[-1] * (1.0 + r))

    p_series = pd.Series(p, index=df.index)
    scale = p_series / df["Close"]

    out = pd.DataFrame(index=df.index)
    for col in ["Open", "High", "Low", "Close"]:
        out[col] = df[col] * scale

    # 如果有全局算好的 MA5_raw，就一起用相同 scale 縮放
    if "MA5_raw" in df.columns:
        out["MA5"] = df["MA5_raw"] * scale
    else:
        # Fallback：沒有 MA5_raw 時，才用視窗內 Close 來算 MA5
        out["MA5"] = out["Close"].rolling(5, min_periods=1).mean()

    vol = df["Volume"].astype(float)
    vol_max = vol.max()
    out["Volume"] = vol / vol_max if vol_max > 0 else vol

    return out

def rescale_window_to_unit_height(df_window: pd.DataFrame) -> pd.DataFrame:
    df = df_window.copy()
    lo = float(df["Low"].min())
    hi = float(df["High"].max())
    scale = max(hi - lo, 1e-12)

    price_cols = ["Open", "High", "Low", "Close", "MA5"]
    for c in price_cols:
        if c in df.columns:
            df[c] = (df[c] - lo) / scale
    return df

def rasterize_ohlc_px(
    df_norm: pd.DataFrame,
    image_h: int = 48,
    px_per_day: int = 5,
    vol_width_px: int = None,
    draw_ma: bool = True,
    wick_width: float = 3.0,
    oc_tick_len: int = 1,
    oc_thickness: float = 1.0,
    ma_thickness: int = 1
) -> Optional[Image.Image]:
    n = len(df_norm)
    if n == 0:
        return None

    W = px_per_day * n
    Hp = int(round(image_h * 4 / 5))
    Hv = image_h - Hp
    img = np.zeros((image_h, W), dtype=np.uint8)

    vw = _same_parity(
      _round_clip(vol_width_px if vol_width_px is not None else px_per_day, 1, px_per_day),
      px_per_day
    )

    ww = _same_parity(_round_clip(wick_width, 1, px_per_day), px_per_day)
    tick_len = _round_clip(oc_tick_len, 1, px_per_day)
    tick_th = _round_clip(oc_thickness, 1, 9)
    vw = _same_parity(_round_clip(vol_width_px, 1, px_per_day), px_per_day)
    mt = _round_clip(ma_thickness, 1, 9)
    t2 = tick_th // 2

    def y_price(v):
        return int(round((1.0 - float(np.clip(v, 0.0, 1.0))) * (Hp - 1)))

    def draw_line(x0, y0, x1, y1, color=255):
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            if 0 <= y < Hp and 0 <= x < W:
                img[y, x] = color
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy; x += sx
            if e2 <= dx:
                err += dx; y += sy

    for i, row in enumerate(df_norm.itertuples()):
        left = i * px_per_day
        x_mid = left + (px_per_day // 2)

        yo, yh, yl, yc = y_price(row.Open), y_price(row.High), y_price(row.Low), y_price(row.Close)

        half_w = (ww - 1) // 2
        img[min(yh, yl): max(yh, yl) + 1, max(0, x_mid - half_w): min(W, x_mid + half_w + 1)] = 255

        img[max(0, yo - t2): min(Hp, yo + t2 + 1), left: min(W, left + tick_len)] = 255

        right = left + px_per_day - 1
        img[max(0, yc - t2): min(Hp, yc + t2 + 1), max(0, right - tick_len + 1): min(W, right + 1)] = 255

    if "MA5" in df_norm.columns and len(df_norm) >= 2:
        MA = df_norm["MA5"].values
        off = mt // 2
        for i in range(n - 1):
            xA = i * px_per_day + (px_per_day // 2)
            xB = (i + 1) * px_per_day + (px_per_day // 2)
            yA, yB = y_price(MA[i]), y_price(MA[i+1])
            for dy in range(-off, off + 1):
                draw_line(
                    xA, int(np.clip(yA + dy, 0, Hp - 1)),
                    xB, int(np.clip(yB + dy, 0, Hp - 1)),
                    color=128  # 灰色 MA 線
                )

    V = df_norm["Volume"].values
    for i in range(n):
        x_mid = i * px_per_day + (px_per_day // 2)
        half_v = (vw - 1) // 2
        x_start, x_end = max(0, x_mid - half_v), min(W - 1, x_mid + half_v)

        h = int(round(V[i] * (Hv - 1)))
        if h > 0:
            img[image_h - h: image_h, x_start: x_end + 1] = 255

    return Image.fromarray(img)

# ============ API Endpoints ============

class GenerateRequest(BaseModel):
    ticker: str
    window: int = 7
    return_chart: bool = True

@api_router.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "img_size": {"h": IMG_SIZE[0], "w": IMG_SIZE[1]}
    }

class URLInput(BaseModel):
    image_url: str

class SymbolInput(BaseModel):
    symbol: str = Field(..., example="2330.TW")
    return_chart: bool = False

@api_router.post("/predict/file")
async def predict_file(file: UploadFile = File(...)):
    try:
        content = await file.read()
        img = Image.open(io.BytesIO(content))
        return run_inference(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")

@api_router.post("/predict/url")
async def predict_url(payload: URLInput):
    try:
        resp = requests.get(payload.image_url, timeout=10)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content))
        return run_inference(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"fetch/parse failed: {e}")

@api_router.post("/predict/symbol")
async def predict_symbol(payload: SymbolInput = Body(...)):
    try:
        window = 7
        symbol_input = payload.symbol
        symbol = normalize_or_resolve_tw_symbol(symbol_input, window=window)
        df_raw = fetch_robust_data(symbol, window=window)

        df_norm = normalize_window_ohlc(df_raw)
        df_norm = rescale_window_to_unit_height(df_norm)

        img = rasterize_ohlc_px(
            df_norm,
            image_h=48,
            px_per_day=5,
            vol_width_px=3,
            draw_ma=True,
            wick_width=3.0,
            oc_tick_len=1,
            oc_thickness=1.0,
            ma_thickness=1,
        )

        if img is None:
            raise HTTPException(status_code=500, detail="影像生成失敗")

        h, w = IMG_SIZE
        pil_img_for_model = img.convert("L").resize((w, h), resample=Image.NEAREST)
        result = run_inference(pil_img_for_model)

        if payload.return_chart:
            out = io.BytesIO()
            img.save(out, format="PNG")
            b64 = base64.b64encode(out.getvalue()).decode("ascii")
            return JSONResponse({**result, "symbol": symbol, "chart_base64": b64})
        else:
            return JSONResponse({**result, "symbol": symbol})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"predict_symbol failed: {e}")

@api_router.post("/generate")
async def generate_chart_api_post(request: GenerateRequest):
    """(POST, for compatibility) 產生 K 線圖並預測"""
    return await generate_chart_api(
        ticker=request.ticker,
        window=request.window,
        return_chart=request.return_chart,
    )

@api_router.get("/generate")
async def generate_chart_api(
    ticker: str = Query(..., description="股票代號 (e.g., '2330' 或 '2330.TW')"),
    window: int = Query(7, description="使用的交易日天數"),
    return_chart: bool = Query(True, description="是否回傳K線圖的base64")
):
    """(GET) 產生 K 線圖並預測"""
    try:
        ticker = normalize_or_resolve_tw_symbol(ticker, window=window)
        df_raw = fetch_robust_data(ticker, window=window)
        df_norm = normalize_window_ohlc(df_raw)
        df_norm = rescale_window_to_unit_height(df_norm)
        img = rasterize_ohlc_px(
            df_norm,
            image_h=48,
            px_per_day=5,
            vol_width_px=3,
            draw_ma=True,
            wick_width=3.0,
            oc_tick_len=1,
            oc_thickness=1.0,
            ma_thickness=1,
        )
        
        if img is None: raise HTTPException(status_code=500, detail="影像生成失敗")
        
        pil_img_for_model = img.convert("L").resize((IMG_SIZE[1], IMG_SIZE[0]), resample=Image.NEAREST)
        result = run_inference(pil_img_for_model)
        
        payload = {**result, "symbol": ticker}
        if return_chart:
            out = io.BytesIO()
            img.save(out, format="PNG")
            payload["chart_base64"] = base64.b64encode(out.getvalue()).decode("ascii")
            
        return JSONResponse(payload)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/generate/image")
async def generate_chart_image_api(
    ticker: str = Query(..., description="股票代號 (e.g., '2330' 或 '2330.TW')"),
    window: int = Query(7, description="使用的交易日天數")
):
    try:
        ticker = normalize_or_resolve_tw_symbol(ticker, window=window)
        df_raw = fetch_robust_data(ticker, window=window)
        df_norm = normalize_window_ohlc(df_raw)
        df_norm = rescale_window_to_unit_height(df_norm)
        img = rasterize_ohlc_px(
            df_norm,
            image_h=48,
            px_per_day=5,
            vol_width_px=3,
            draw_ma=True,
            wick_width=3.0,
            oc_tick_len=1,
            oc_thickness=1.0,
            ma_thickness=1,
        )
        if img is None:
            raise HTTPException(status_code=500, detail="影像生成失敗")

        img_io = io.BytesIO()
        img.save(img_io, 'PNG')
        img_io.seek(0)
        return StreamingResponse(img_io, media_type="image/png")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"處理失敗: {e}")

# ============ n8n Proxy (核心修改) ============
# 使用生產環境 URL，並將 127.0.0.1 改為 localhost 以保持一致性
N8N_WEBHOOK_URL = "http://localhost:5678/webhook/37115701-5221-46f4-bb01-97efa0de4b58"

class N8NProxyInput(BaseModel):
    userInput: str

@api_router.post("/n8n-proxy")
async def n8n_proxy(payload: N8NProxyInput = Body(...)):
    """
    仿照 simple_n8n_trigger.py 的邏輯，但使用非同步 client 以符合 FastAPI 規範。
    """
    # 使用 flush=True 強制輸出緩衝區，確保日誌可見
    print("\n--- [n8n Proxy Log] ---", flush=True)
    print(f"[Proxy] 收到來自前端的請求。", flush=True)
    print(f"[Proxy] 前端 Payload: {payload.model_dump()}", flush=True)
    print(f"[Proxy] 準備轉發請求至 n8n: {N8N_WEBHOOK_URL}", flush=True)
    
    try:
        # 將超時時間延長至 180 秒，以應對耗時較長的 n8n 工作流
        async with httpx.AsyncClient(timeout=180.0) as client:
            # 這裡的寫法與 simple_n8n_trigger.py 的 requests.post 邏輯一致
            n8n_payload = {"userInput": payload.userInput}
            print(f"[Proxy] 發送到 n8n 的 Payload: {json.dumps(n8n_payload)}", flush=True)
            
            response = await client.post(N8N_WEBHOOK_URL, json=n8n_payload)
            
            print("\n--- [n8n Response Details] ---", flush=True)
            print(f"[Proxy] n8n 回應狀態碼: {response.status_code}", flush=True)
            print(f"[Proxy] n8n 回應標頭: {response.headers}", flush=True)
            try:
                # 嘗試以 JSON 格式打印，如果失敗則以純文字打印
                response_body = response.json()
                print(f"[Proxy] n8n 回應內容 (JSON): {json.dumps(response_body, indent=2, ensure_ascii=False)}", flush=True)
            except json.JSONDecodeError:
                response_body = response.text
                print(f"[Proxy] n8n 回應內容 (Text): {response_body}", flush=True)
            print("----------------------------\n", flush=True)

            if response.status_code >= 400:
                # 即使 n8n 報錯，也盡量回傳 JSON 給前端，不要直接 500
                return JSONResponse(
                    status_code=response.status_code,
                    content={"error": "n8n webhook error", "details": response.text}
                )

            # 嘗試回傳 JSON，如果不是 JSON 則包裝成 JSON
            try:
                # 確保回傳的是 JSON 物件
                return response.json()
            except json.JSONDecodeError:
                # 統一使用 output 作為純文字回應的欄位
                return {"output": response.text}

    except httpx.RequestError as e:
        print(f"[Proxy] [ERROR] 連線至 n8n 失敗: {e.__class__.__name__} - {e}")
        raise HTTPException(status_code=504, detail=f"無法連線至 n8n，請檢查 n8n 服務是否正常運行。錯誤: {e}")
    except Exception as e:
        print(f"[Proxy] [ERROR] 處理請求時發生未預期錯誤: {e.__class__.__name__} - {e}")
        raise HTTPException(status_code=500, detail=f"處理 n8n 請求時發生內部錯誤: {e}")

# ============ Mount & Run ============
app.include_router(api_router, prefix="/api")

# 靜態檔案 (前端)
# 這裡使用 NoCache 方便開發，正式上線可移除 Cache-Control
class NoCacheStaticFiles(StaticFiles):
    def is_not_modified(self, headers, stat_result) -> bool: return False
    def get_headers(self, path: str, stat_result) -> dict:
        headers = super().get_headers(path, stat_result)
        headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return headers

app.mount("/", NoCacheStaticFiles(directory=str(BASE_DIR / "frontend/my-react-stock-app/dist"), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    # 方便直接 python main.py 執行
    uvicorn.run(app, host="127.0.0.1", port=8000)
