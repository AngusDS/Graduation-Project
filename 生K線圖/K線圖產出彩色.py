"""
build_i5_dataset.py
依據 (Re-)Imag(in)ing Price Trends 的影像化精神，批次產生 I5 / R5 訓練資料：
1) 下載台股日 OHLCV
2) 以滑動視窗長度 5 天產生影像
3) 將視窗第一天收盤價設為 1 並用報酬率遞推之相對價格，縮放 O/H/L/C 到相對尺度
4) 在圖上疊加 MA5 與下方成交量條
5) 以視窗最後一天後續 5 天的報酬是否 > 0 做 0/1 標籤
6) 先時間切分 train/test 再輸出 PNG
"""
import os
import numpy as np
import pandas as pd
import yfinance as yf
from PIL import Image
from tqdm import tqdm
from typing import Tuple
import argparse

# --- Helper Functions ---
def _round_clip(v, lo, hi):
    """四捨五入並將值限制在指定範圍內"""
    return int(np.clip(round(float(v)), lo, hi))

def _same_parity(v, ref):
    """確保 v 的奇偶性與 ref 相同"""
    v = int(v)
    return v if (v % 2) == (int(ref) % 2) else max(1, v - 1)

# --- Data Fetching and Processing ---
def fetch_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """從 yfinance 下載並清理 OHLCV 資料"""
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    
    if df.empty:
        print(f"[WARN] {ticker} 無資料")
        return df

    # 處理 MultiIndex 欄位
    if isinstance(df.columns, pd.MultiIndex):
        try:
            if ticker in df.columns.get_level_values(-1):
                df = df.xs(ticker, level=-1, axis=1).copy()
            else:
                tickers_in_col = list(set(df.columns.get_level_values(-1)))
                print(f"[WARN] 欄位層級不含 {ticker}，將嘗試使用 {tickers_in_col[0]}")
                df = df.xs(tickers_in_col[0], level=-1, axis=1).copy()
        except Exception as e:
            print(f"[ERROR] {ticker} 扁平化 MultiIndex 失敗: {e}")
            return pd.DataFrame()
        df.columns.name = None

    # 欄名統一
    df = df.rename(columns={"Adj Close": "AdjClose", "adjclose": "AdjClose"})

    required = ["Open", "High", "Low", "Close", "AdjClose", "Volume"]
    if not all(c in df.columns for c in required):
        print(f"[ERROR] {ticker} 缺少必要欄位")
        return pd.DataFrame()

    df = df.dropna(subset=required).sort_index()
    print(f"[OK] {ticker} 下載列數: {len(df)} 範圍: {df.index.min().date()} → {df.index.max().date()}")
    return df

def normalize_window_ohlc(df_window: pd.DataFrame) -> pd.DataFrame:
    """將視窗內的價格正規化為相對價格"""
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

    vol = df["Volume"].astype(float)
    out["Volume"] = vol / max(vol.max(), 1.0)
    
    out["CloseRel"] = out["Close"]
    out["MA5"] = out["CloseRel"].rolling(5, min_periods=1).mean()
    return out

def rescale_window_to_unit_height(df_window: pd.DataFrame) -> pd.DataFrame:
    """將視窗內的價格重新縮放到 [0, 1] 範圍以填滿影像高度"""
    df = df_window.copy()
    lo = float(df["Low"].min())
    hi = float(df["High"].max())
    scale = max(hi - lo, 1e-12)
    
    price_cols = ["Open", "High", "Low", "Close", "MA5"]
    for c in price_cols:
        if c in df.columns:
            df[c] = (df[c] - lo) / scale
    return df

# --- Image Rasterization ---
def rasterize_ohlc_px(
    df_norm: pd.DataFrame,
    df_raw: pd.DataFrame,
    image_h: int = 48,
    px_per_day: int = 3,
    vol_width_px: int = None,
    draw_ma: bool = True,
    wick_width: float = 0.8,
    oc_tick_len: int = 1,
    oc_thickness: float = 0.5,
    ma_thickness: int = 1
) -> Image.Image:
    """將正規化後的 OHLCV 資料繪製成彩色影像"""
    n = len(df_norm)
    if n == 0:
        return Image.fromarray(np.zeros((image_h, 0, 3), dtype=np.uint8))

    assert px_per_day >= 3, "px_per_day 必須 >= 3"
    
    # --- 設定繪圖參數 ---
    W = px_per_day * n
    Hp = int(round(image_h * 4 / 5))  # 價格區高度
    Hv = image_h - Hp                 # 成交量區高度
    img = np.zeros((image_h, W, 3), dtype=np.uint8) # 改為 3 通道 (RGB)

    # 定義顏色
    C_RED = np.array([255, 0, 0], dtype=np.uint8)
    C_GREEN = np.array([0, 255, 0], dtype=np.uint8)
    C_WHITE = np.array([255, 255, 255], dtype=np.uint8)

    # 將繪圖參數轉換為整數像素
    ww = _same_parity(_round_clip(wick_width, 1, px_per_day), px_per_day)
    tick_len = _round_clip(oc_tick_len, 1, px_per_day)
    tick_th = _round_clip(oc_thickness, 1, 9)
    vw = _same_parity(_round_clip(vol_width_px if vol_width_px is not None else px_per_day, 1, px_per_day), px_per_day)
    mt = _round_clip(ma_thickness, 1, 9)
    t2 = tick_th // 2

    def y_price(v):
        """將 [0,1] 的價格轉換為 Y 座標"""
        return int(round((1.0 - float(np.clip(v, 0.0, 1.0))) * (Hp - 1)))

    def draw_line(x0, y0, x1, y1, color):
        """Bresenham's line algorithm for drawing lines on numpy array"""
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            if 0 <= y < Hp and 0 <= x < W:
                img[y, x] = color
            if x == x1 and y == y1: break
            e2 = 2 * err
            if e2 >= dy: err += dy; x += sx
            if e2 <= dx: err += dx; y += sy

    # --- 繪製 K 線與成交量 ---
    # df_raw 現在包含前一天資料，長度為 n+1
    # df_norm 仍為 n 天的資料
    df_raw_shifted = df_raw['Close'].shift(1)

    for i, row_norm in enumerate(df_norm.itertuples()):
        # 從 df_raw 的第二天開始取，對應 df_norm 的第一天
        row_raw = df_raw.iloc[i + 1]
        left = i * px_per_day
        x_mid = left + (px_per_day // 2)
        
        # 決定 K 棒顏色 (當日開盤 vs 收盤)
        is_red = row_raw.Close > row_raw.Open
        is_green = row_raw.Close < row_raw.Open
        k_color = C_RED if is_red else (C_GREEN if is_green else C_WHITE)

        yo, yh, yl, yc = y_price(row_norm.Open), y_price(row_norm.High), y_price(row_norm.Low), y_price(row_norm.Close)
        
        # 影線
        half_w = (ww - 1) // 2
        img[min(yh, yl) : max(yh, yl) + 1, max(0, x_mid - half_w) : min(W, x_mid + half_w + 1)] = k_color
        
        # 開盤價
        img[max(0, yo - t2) : min(Hp, yo + t2 + 1), left : min(W, left + tick_len)] = k_color
        
        # 收盤價
        right = left + px_per_day - 1
        img[max(0, yc - t2) : min(Hp, yc + t2 + 1), max(0, right - tick_len + 1) : min(W, right + 1)] = k_color

    # --- 繪製 MA ---
    if draw_ma and "MA5" in df_norm.columns and len(df_norm) >= 2:
        MA = df_norm["MA5"].values
        off = mt // 2
        for i in range(n - 1):
            xA = i * px_per_day + (px_per_day // 2)
            xB = (i + 1) * px_per_day + (px_per_day // 2)
            yA, yB = y_price(MA[i]), y_price(MA[i+1])
            for dy in range(-off, off + 1):
                draw_line(xA, np.clip(yA + dy, 0, Hp - 1), xB, np.clip(yB + dy, 0, Hp - 1), C_WHITE)

    # --- 繪製成交量 ---
    V = df_norm["Volume"].values
    for i in range(n):
        # 決定成交量顏色 (當日收盤 vs 昨日收盤)
        # df_raw_shifted 是基於 n+1 的資料，所以索引要對應
        prev_close = df_raw_shifted.iloc[i + 1]
        current_close = df_raw.iloc[i + 1].Close
        
        vol_color = C_WHITE
        if not pd.isna(prev_close):
            is_vol_red = current_close > prev_close
            is_vol_green = current_close < prev_close
            vol_color = C_RED if is_vol_red else (C_GREEN if is_vol_green else C_WHITE)

        x_mid = i * px_per_day + (px_per_day // 2)
        half_v = (vw - 1) // 2
        x_start, x_end = max(0, x_mid - half_v), min(W - 1, x_mid + half_v)
        
        h = int(round(V[i] * (Hv - 1)))
        if h > 0:
            img[image_h - h : image_h, x_start : x_end + 1] = vol_color
            
    return Image.fromarray(img)

# --- Dataset Generation ---
def make_dataset_for_ticker(
    ticker: str,
    df: pd.DataFrame,
    out_dir: str,
    test_start: str,
    val_start: str,
    image_size: Tuple[int, int] = (64, 30),
    window: int = 7,
    horizon: int = 5,
    label_mode: str = "last_price",
    tau: float = 0.0
):
    """為單一股票產生完整的影像資料集"""
    split_date_val = pd.Timestamp(val_start)
    split_date_test = pd.Timestamp(test_start)
    use = df[["Open", "High", "Low", "Close", "AdjClose", "Volume"]].copy().sort_index()
    n = len(use)

    if n < window + horizon:
        print(f"[INFO] {ticker} 資料長度不足，跳過")
        return

    # 建立輸出資料夾
    for split in ["train", "val", "test"]:
        for label in ["0", "1"]:
            os.makedirs(os.path.join(out_dir, split, label), exist_ok=True)

    pos_count, neg_count, dropped_count = 0, 0, 0
    
    # 從第 1 天開始迭代，確保 win_start-1 總是有效
    for i in range(1, n - window + 1):
        # 擴大切割範圍，多取前一天用於計算成交量顏色
        win_start, win_end = i, i + window
        win_start_ext = i - 1
        
        fut_start, fut_end = win_end, win_end + horizon

        # df_win_ext 用於計算顏色，df_win 用於正規化和標籤
        df_win_ext = use.iloc[win_start_ext:win_end]
        df_win = df_win_ext.iloc[1:]

        end_date = df_win.index[-1]
        p_end = float(df_win["AdjClose"].iloc[-1])
        future = use["AdjClose"].iloc[fut_start:fut_end]

        # 計算回報與標籤
        if label_mode == "avg_price":
            p_ref = float(future.mean())
            ret = p_ref / p_end - 1.0
        elif label_mode == "last_price":
            p_ref = float(future.iloc[-1])
            ret = p_ref / p_end - 1.0
        else: # "avg_logret"
            log_ret = np.log(future).diff().dropna()
            if len(log_ret) == 0: continue
            ret = float(log_ret.mean())

        # 臨界樣本篩選
        if label_mode != "avg_logret" and tau > 0.0 and abs(ret) < tau:
            dropped_count += 1
            continue

        label = 1 if ret > 0.0 else 0

        # --- 驗證 ---
        # 隨機抽樣印出一些案例來檢查
        if np.random.rand() < 0.001: # 大約每 1000 次印一次
            print("\n--- 標籤驗證 ---")
            print(f"股票: {ticker}, 視窗結束日期: {end_date.date()}")
            print(f"視窗最後一天收盤價 (p_end): {p_end:.2f}")
            print(f"未來 {horizon} 天收盤價: {[round(p, 2) for p in future]}")
            print(f"未來 {horizon} 天平均價 (p_ref): {p_ref:.2f}")
            print(f"報酬率 (ret): {ret:.4f}")
            print(f"最終標籤 (label): {label}")
            print("------------------")
        
        if label == 1: pos_count += 1
        else: neg_count += 1

        # 決定 train/val/test 分組
        if end_date >= split_date_test: split = "test"
        elif end_date >= split_date_val: split = "val"
        else: split = "train"

        # 正規化與影像生成
        # 注意：正規化和縮放仍只針對 window 內 n 天的資料
        df_norm = normalize_window_ohlc(df_win)
        df_norm = rescale_window_to_unit_height(df_norm)
        
        px_per_day = 5
        img_h = int(image_size[1])
        img_w = px_per_day * window
        
        img = rasterize_ohlc_px(
            df_norm=df_norm,
            df_raw=df_win_ext, # 傳遞包含前一天資料的 DataFrame
            image_h=img_h,
            px_per_day=px_per_day,
            vol_width_px=3,
            draw_ma=True,
            wick_width=3.0,
            oc_tick_len=1,
            oc_thickness=1.0,
            ma_thickness=1
        )
        assert img.size == (img_w, img_h), f"影像尺寸錯誤: 應為 {img_w}x{img_h}, 得到 {img.size}"

        # 儲存影像
        fdir = os.path.join(out_dir, split, str(label))
        fname = f"{ticker}_{end_date.strftime('%Y%m%d')}_{label}.png"
        fpath = os.path.join(fdir, fname)
        img.save(fpath)

    print(f"[STATS] {ticker} 產生 {pos_count + neg_count} 張 | 正: {pos_count} 負: {neg_count} | 丟棄(臨界): {dropped_count}")

# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(description="從股價資料產生 K 線圖影像")
    parser.add_argument("--tickers", nargs="+", required=True, help="股票代碼列表, e.g., 2330.TW 2317.TW")
    parser.add_argument("--start", type=str, required=True, help="資料下載起始日期, e.g., 2017-01-01")
    parser.add_argument("--end", type=str, required=True, help="資料下載結束日期, e.g., 2025-07-31")
    parser.add_argument("--val_start", type=str, required=True, help="驗證集起始日期, e.g., 2023-01-06")
    parser.add_argument("--test_start", type=str, required=True, help="測試集起始日期, e.g., 2023-11-16")
    parser.add_argument("--image_size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=[35, 48], help="影像尺寸 (寬 高)")
    parser.add_argument("--window", type=int, default=7, help="滑動視窗天數")
    parser.add_argument("--horizon", type=int, default=5, help="預測未來天數")

    # 使用預設參數方便在 VS Code 中直接執行
    args = parser.parse_args(args=[
        "--tickers", "2330.TW", "2303.TW", "2379.TW", "2454.TW", "2317.TW",
                     "2308.TW", "2357.TW", "2382.TW", "2412.TW", "2881.TW",
                     "2882.TW", "2884.TW", "2885.TW", "2886.TW", "2887.TW",
                     "2891.TW", "1301.TW", "1303.TW", "1326.TW", "2002.TW",
                     "1101.TW", "1102.TW", "1216.TW", "2912.TW", "5903.TW",
        "--start", "2017-01-01",
        "--val_start", "2023-01-06",
        "--test_start", "2023-11-16",
        "--end", "2025-07-31"
    ])

    # 定義要產生的資料集版本 (名稱, 輸出目錄, tau 門檻)
    versions = [
        ("v2_tau_0.01", "./生K線圖/test 0.01 colorgugugaga", 0.01)
    ]

    for ver, out_dir, tau in versions:
        print(f"\n===== 產生版本 {ver} 到 {out_dir} (tau={tau}) =====")
        os.makedirs(out_dir, exist_ok=True)
        
        for tic in tqdm(args.tickers, desc=f"Tickers[{ver}]"):
            df = fetch_ohlcv(tic, args.start, args.end)
            if df.empty:
                continue
            
            make_dataset_for_ticker(
                ticker=tic, df=df, out_dir=out_dir,
                test_start=args.test_start,
                val_start=args.val_start,
                image_size=args.image_size,
                window=args.window,
                horizon=args.horizon,
                label_mode="avg_price",
                tau=tau
            )
    print("\n===== 所有版本資料集產生完畢 =====")

if __name__ == "__main__":
    main()
