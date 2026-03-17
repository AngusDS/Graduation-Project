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
    
    # 增加過濾條件：移除成交量為 0 的行，這通常對應非交易日或數據錯誤
    original_len = len(df)
    df = df[df["Volume"] > 0]
    if len(df) < original_len:
        print(f"[INFO] {ticker} 移除了 {original_len - len(df)} 行成交量為 0 的數據")

    if df.empty:
        print(f"[WARN] {ticker} 過濾後無剩餘數據")
        return df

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

    # 如果資料中有預先算好的全局 MA (MA5_raw)，則使用相同的 scale 進行縮放
    if "MA5_raw" in df.columns:
        out["MA5"] = df["MA5_raw"] * scale
    else:
        # Fallback: 萬一沒傳入，才用舊方法 (雖然這在正確流程中不該發生)
        out["MA5"] = out["CloseRel"].rolling(5, min_periods=1).mean()

    vol = df["Volume"].astype(float)
    # 增加除零保護，雖然 vol.max() 絕不為負，但維持 max(..., 1.0) 是個好習慣
    vol_max = vol.max()
    out["Volume"] = vol / vol_max if vol_max > 0 else vol
    return out

def rescale_window_to_unit_height(df_window: pd.DataFrame) -> pd.DataFrame:
    """將視窗內的價格重新縮放到 [0, 1] 範圍以填滿影像高度"""
    df = df_window.copy()
    lo = float(df["Low"].min())
    hi = float(df["High"].max())
    # 如果價格範圍極小或為零，避免除以極小數導致浮點數溢位
    if hi - lo < 1e-9:
        scale = 1.0
    else:
        scale = hi - lo
    
    price_cols = ["Open", "High", "Low", "Close", "MA5"]
    for c in price_cols:
        if c in df.columns:
            df[c] = (df[c] - lo) / scale
    return df

# --- Image Rasterization ---
def rasterize_ohlc_px(
    df_norm: pd.DataFrame, 
    image_h: int = 48, 
    px_per_day: int = 3, 
    vol_width_px: int = None, 
    draw_ma: bool = True,
    wick_width: float = 0.8,
    oc_tick_len: int = 1,
    oc_thickness: float = 0.5,
    ma_thickness: int = 1
) -> Image.Image:
    """將正規化後的 OHLCV 資料繪製成影像"""
    n = len(df_norm)
    if n == 0:
        return Image.fromarray(np.zeros((image_h, 0), dtype=np.uint8))

    assert px_per_day >= 3, "px_per_day 必須 >= 3"
    
    # 設定繪圖參數
    W = px_per_day * n
    Hp = int(round(image_h * 4 / 5))  # 價格區高度
    Hv = image_h - Hp                 # 成交量區高度
    img = np.zeros((image_h, W), dtype=np.uint8)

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

    def draw_line(x0, y0, x1, y1, color=255):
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

    # 繪製 K 線
    for i, row in enumerate(df_norm.itertuples()):
        left = i * px_per_day
        x_mid = left + (px_per_day // 2)
        
        yo, yh, yl, yc = y_price(row.Open), y_price(row.High), y_price(row.Low), y_price(row.Close)
        
        # 影線
        half_w = (ww - 1) // 2
        img[min(yh, yl) : max(yh, yl) + 1, max(0, x_mid - half_w) : min(W, x_mid + half_w + 1)] = 255
        
        # 開盤價
        img[max(0, yo - t2) : min(Hp, yo + t2 + 1), left : min(W, left + tick_len)] = 255
        
        # 收盤價
        right = left + px_per_day - 1
        img[max(0, yc - t2) : min(Hp, yc + t2 + 1), max(0, right - tick_len + 1) : min(W, right + 1)] = 255

    # 繪製 MA
    if draw_ma and "MA5" in df_norm.columns and len(df_norm) >= 2:
        MA = df_norm["MA5"].values
        off = mt // 2
        for i in range(n - 1):
            xA = i * px_per_day + (px_per_day // 2)
            xB = (i + 1) * px_per_day + (px_per_day // 2)
            yA, yB = y_price(MA[i]), y_price(MA[i+1])
            for dy in range(-off, off + 1):
                draw_line(xA, np.clip(yA + dy, 0, Hp - 1), xB, np.clip(yB + dy, 0, Hp - 1), color=128)

    # 繪製成交量
    V = df_norm["Volume"].values
    for i in range(n):
        x_mid = i * px_per_day + (px_per_day // 2)
        half_v = (vw - 1) // 2
        x_start, x_end = max(0, x_mid - half_v), min(W - 1, x_mid + half_v)
        
        # 確保成交量高度至少為 1 (如果正規化後 > 0)，避免完全不顯示
        h_float = V[i] * (Hv - 1)
        if h_float > 0:
            h = max(1, int(round(h_float)))
            img[image_h - h : image_h, x_start : x_end + 1] = 255
            
    return Image.fromarray(img)

# --- Dataset Generation ---
def make_dataset_for_ticker(
    ticker: str,
    df: pd.DataFrame,
    out_dir: str,
    target_start_date: pd.Timestamp, # <--- 1. 記得在定義這裡加上接收參數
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
    df = df.sort_index()

    # --- 修改開始：先算 MA，再切除緩衝區 ---
    
    # 2. 全局計算 MA (這時候 df 包含 1 月份的緩衝資料，所以算出來會是準的)
    df["MA5_raw"] = df["Close"].rolling(window=5).mean() # 強制指定 5
    
    # 3. 移除真的算不出來的 NaN (比如緩衝區的最前面幾天)
    # 這一步會把 2008-12-01 ~ 2008-12-05 刪掉
    df = df.dropna(subset=["MA5_raw"])

    # 4. 關鍵一步：切除緩衝區 (Trim Buffer)
    # 我們只保留「大於等於使用者設定開始日期 (2009-02-01)」的資料
    # 這樣產出來的圖片就會精準地從 2009-02-01 開始，而且第一天就有 MA！
    use = df[df.index >= target_start_date].copy()
    
    # 使用 dropna 把最前面因為算 MA 產生的 NaN 丟掉
    # 這樣就保證留下來的每一筆資料，MA 都是真實計算出來的
    original_len = len(use)
    use = use.dropna(subset=["MA5_raw"])
    
    if len(use) < original_len:
        print(f"[INFO] 為了確保 MA 精確度，已移除開頭 {original_len - len(use)} 筆資料")

    n = len(use)
    if n < window + horizon:
        print(f"[INFO] {ticker} 資料長度不足，跳過")
        return

    # 建立輸出資料夾
    for split in ["train", "val", "test"]:
        for label in ["0", "1"]:
            os.makedirs(os.path.join(out_dir, split, label), exist_ok=True)

    pos_count, neg_count, dropped_count = 0, 0, 0
    
    # 修改迴圈範圍，確保每個窗口都有足夠的未來數據(horizon)來計算標籤
    for i in range(n - window - horizon + 1):
        win_start, win_end = i, i + window
        fut_start, fut_end = win_end, win_end + horizon

        df_win = use.iloc[win_start:win_end]
        future = use.iloc[fut_start:fut_end] # 同時截取未來數據以供檢查

        # 確保窗口和未來數據都足夠長
        if len(df_win) < window or len(future) < horizon:
            continue

        end_date = df_win.index[-1]
        p_end = float(df_win["AdjClose"].iloc[-1])
        future_closes = future["AdjClose"]

        # 計算回報與標籤
        if label_mode == "avg_price":
            p_ref = float(future_closes.mean())
            ret = p_ref / p_end - 1.0
        elif label_mode == "last_price":
            p_ref = float(future_closes.iloc[-1])
            ret = p_ref / p_end - 1.0
        else: # "avg_logret"
            log_ret = np.log(future_closes).diff().dropna()
            if len(log_ret) == 0: continue
            ret = float(log_ret.mean())

        # 臨界樣本篩選
        if label_mode != "avg_logret" and tau > 0.0 and abs(ret) < tau:
            dropped_count += 1
            continue

        label = 1 if ret > 0.0 else 0
        if label == 1: pos_count += 1
        else: neg_count += 1

        # 決定 train/val/test 分組
        if end_date >= split_date_test: split = "test"
        elif end_date >= split_date_val: split = "val"
        else: split = "train"

        # 正規化與影像生成
        df_norm = normalize_window_ohlc(df_win)
        df_norm = rescale_window_to_unit_height(df_norm)
        
        px_per_day = 5
        img_h = int(image_size[1])
        img_w = px_per_day * window
        
        img = rasterize_ohlc_px(
            df_norm,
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
        "--tickers", "2330.TW", "2317.TW", "2308.TW", "2454.TW", "2881.TW",
                     "2382.TW", "3711.TW", "2412.TW", "2882.TW", "2891.TW",
                     "6669.TW", "2345.TW", "2886.TW", "2303.TW", "3017.TW",
                     "2357.TW", "2327.TW", "2884.TW", "3231.TW", "2383.TW",
                     "2887.TW", "2885.TW", "1216.TW", "6505.TW", "2603.TW",
                     "2301.TW", "2408.TW", "2892.TW", "3045.TW", "2880.TW",
                     "2059.TW", "5880.TW", "2890.TW", "2360.TW", "1303.TW",
                     "4904.TW", "2207.TW", "3653.TW", "3008.TW", "2002.TW",
                     "1504.TW", "3661.TW", "2395.TW", "3665.TW", "2883.TW",
                     "2449.TW", "2379.TW", "3037.TW", "2912.TW", "2344.TW",
                     "1301.TW", "3034.TW", "6919.TW", "2801.TW", "2615.TW",
                     "2368.TW", "1519.TW", "3443.TW", "2609.TW", "4938.TW",
                     "2618.TW", "5876.TW", "6446.TW", "2376.TW", "8046.TW",
                     "1590.TW", "3044.TW", "5871.TW", "1326.TW", "1101.TW",
                     "2356.TW", "2404.TW", "3036.TW", "4958.TW", "3533.TW",
                     "2834.TW", "2324.TW", "1402.TW", "3706.TW", "1605.TW",
                     "6770.TW", "6239.TW", "2812.TW", "1102.TW", "2474.TW",
                     "2610.TW", "9910.TW", "8210.TW", "1476.TW", "6139.TW",
                     "8464.TW", "5269.TW", "3481.TW", "6409.TW", "2313.TW",
                     "1503.TW", "2105.TW", "3702.TW", "2354.TW", "6781.TW",
        "--start", "2009-02-01",
        "--val_start", "2020-10-29",
        "--test_start", "2022-06-04",
        "--end", "2025-10-31"
    ])

    # 定義要產生的資料集版本 (名稱, 輸出目錄, tau 門檻)
    versions = [
        ("最新資歷", "./生K線圖/0.01最新前100檔樣本包含灰色MA5", 0.01)
    ]

    for ver, out_dir, tau in versions:
        print(f"\n===== 產生版本 {ver} 到 {out_dir} (tau={tau}) =====")
        os.makedirs(out_dir, exist_ok=True)
        
        for tic in tqdm(args.tickers, desc=f"Tickers[{ver}]"):
            # --- 修改開始：設定緩衝區 ---
            # 1. 將字串轉為時間物件
            target_start = pd.Timestamp(args.start)
            # 2. 往前推 60 天 (確保有足夠資料算 MA)
            buffer_start = target_start - pd.Timedelta(days=10)
            
            # 3. 用「提早的日期」去下載資料
            df = fetch_ohlcv(tic, buffer_start, args.end)
            
            if df.empty:
                continue
            
            # 4. 把「原本希望的開始日期」傳進去，讓函數知道哪裡該切
            make_dataset_for_ticker(
                ticker=tic, df=df, out_dir=out_dir,
                target_start_date=target_start,  # <--- 新增這個參數
                # 下面維持不變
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
