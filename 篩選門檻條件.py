import os
import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm
#drop_ratio：被門檻丟掉的比例

#pos_rate：剩下樣本中標籤=1的比例（希望接近平衡 40–60%）

#absret_mean/median：信號強度的集中度（越高代表被保留下來的樣本「更有方向性」）

#signal_density：我幫你算的綜合指標（越高越好，用來衡量「信號/噪音」密度）
# --------------------
# 基本參數（自行調整）
# --------------------
TICKERS = ["2330.TW", "2317.TW","2379.TW","2382.TW","2881.TW","2882.TW","1101.TW","2603.TW","2609.TW","2886.TW"]   # 你的股票清單
START = "2005-01-01"
END = "2025-07-31"
VAL_START  = "2019-01-01"
TEST_START = "2022-01-01"
WINDOW = 5   # I5
HORIZON = 5  # R5
TAU_GRID = [0.003, 0.005, 0.010]  # 0.3%, 0.5%, 1.0%
USE_ADJ = True  # 一律用 AdjClose

def fetch_single(ticker, start, end):
    # 注意：auto_adjust=False 時，Yahoo 會提供 'Adj Close'
    # 若你設 auto_adjust=True，Yahoo 會把收盤調整到 'Close'，且不再提供 'Adj Close'
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)

    if df is None or df.empty:
        print(f"[WARN] {ticker} 無資料（下載結果為空）")
        return pd.DataFrame()

    # --- 若是 MultiIndex（常見於某些情況），抽出該 ticker 的子表 ---
    if isinstance(df.columns, pd.MultiIndex):
        try:
            # 常見層級是 ('欄位名','Ticker')，我們用 xs 抽出該 ticker
            if ticker in df.columns.get_level_values(-1):
                df = df.xs(ticker, axis=1, level=-1)
            else:
                # 有些版本層級順序不同，試著用 level=0
                if ticker in df.columns.get_level_values(0):
                    df = df.xs(ticker, axis=1, level=0)
                else:
                    print(f"[ERROR] {ticker} 不在 MultiIndex 欄位層級中，實際欄位: {list(df.columns)[:6]} ...")
                    return pd.DataFrame()
        except Exception as e:
            print(f"[ERROR] 解析 MultiIndex 失敗：{ticker}，err={e}")
            return pd.DataFrame()

    # 若沒有 AdjClose，但有 Close（可能你把 auto_adjust=True 用在別處）
    if "AdjClose" not in df.columns:
        if "Adj Close" in df.columns:
            df = df.rename(columns={"Adj Close": "AdjClose"})
        elif "adjclose" in df.columns:
            df = df.rename(columns={"adjclose": "AdjClose"})
        elif "Close" in df.columns:
            # 退而求其次：用 Close 當 AdjClose（可能 auto_adjust=True）
            df["AdjClose"] = df["Close"]
        else:
            print(f"[ERROR] {ticker} 找不到 AdjClose，也沒有 Close 可替代。實際欄位: {list(df.columns)}")
            return pd.DataFrame()

    # 檢查必要欄位
    need = ["Open", "High", "Low", "Close", "AdjClose", "Volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        print(f"[ERROR] {ticker} 缺少欄位: {missing}；實際欄位: {list(df.columns)}")
        return pd.DataFrame()

    # 清理缺值
    df = df.dropna(subset=need).sort_index()

    # 可選：除去完全重複的列（少見，保險）
    df = df[~df.index.duplicated(keep="first")]

    # Debug：印出頭尾與欄位
    # print(f"[DEBUG] {ticker} columns: {list(df.columns)} 期間: {df.index.min().date()}~{df.index.max().date()}  列數: {len(df)}")

    return df

def sliding_indices(n, window):
    return [(i, i+window) for i in range(0, n - window + 1)]

def compute_returns_table(ticker, df, window=5, horizon=5, val_start="2019-01-01", test_start="2022-01-01"):
    out = []
    use = df.copy()
    prices = use["AdjClose"].values
    idx = use.index
    n = len(use)
    if n < window + horizon + 1:
        return pd.DataFrame(columns=["ticker","window_end","split","ret"])

    split_val  = pd.Timestamp(val_start)
    split_test = pd.Timestamp(test_start)

    for s, e in sliding_indices(n, window):
        if e + horizon > n:
            continue
        p_end  = float(prices[e-1])
        future = prices[e:e+horizon]
        p_ref  = float(np.mean(future))      # avg_price（文獻 R5）
        #p_ref  = float(future[-1])           # last_price
        ret    = p_ref / p_end - 1.0

        end_date = idx[e-1]
        if end_date >= split_test:
            split = "test"
        elif end_date >= split_val:
            split = "val"
        else:
            split = "train"

        out.append({"ticker": ticker, "window_end": end_date, "split": split, "ret": ret})
    return pd.DataFrame(out)

def summarize_for_tau(df_all, tau, split_name="val"):
    d = df_all[df_all["split"] == split_name].copy()  # ← 改這行
    total = len(d)
    kept = d[d["ret"].abs() >= tau]
    dropped = total - len(kept)
    drop_ratio = dropped / total if total > 0 else np.nan
    if len(kept) == 0:
        return {"tau": tau, "total_"+split_name: total, "kept": 0, "drop_ratio": drop_ratio,
                split_name+"_pos_rate": np.nan, "absret_mean": np.nan, "absret_median": np.nan,
                "signal_density": np.nan}
    pos_rate = (kept["ret"] > 0).mean()
    absret = kept["ret"].abs()
    signal_density = absret.mean() / (absret.std(ddof=1) if absret.std(ddof=1) > 0 else np.nan)
    return {"tau": tau,
            "total_"+split_name: total,
            "kept": len(kept),
            "drop_ratio": round(drop_ratio, 4),
            split_name+"_pos_rate": round(pos_rate, 4),
            "absret_mean": round(absret.mean(), 5),
            "absret_median": round(absret.median(), 5),
            "signal_density": round(signal_density, 4) if pd.notna(signal_density) else np.nan}

def choose_tau(summary_df, pos_col="val_pos_rate", drop_col="drop_ratio", density_col="signal_density"):
    df = summary_df.copy()
    c1 = df[drop_col].between(0.10, 0.30, inclusive="both")
    c2 = df[pos_col].between(0.40, 0.60, inclusive="both")
    cand = df[c1 & c2].sort_values([density_col], ascending=False)
    if len(cand) > 0:
        row = cand.iloc[0]
        return float(row["tau"]), "符合 drop_ratio 10–30% 且 pos_rate 40–60%，signal_density 最高"
    cand = df[c1].sort_values([density_col], ascending=False)
    if len(cand) > 0:
        row = cand.iloc[0]
        return float(row["tau"]), "符合 drop_ratio 10–30%，signal_density 最高"
    row = df.sort_values([density_col], ascending=False).iloc[0]
    return float(row["tau"]), "未符合前述門檻，取 signal_density 最高者"


def main():
    # 1) 抓資料 & 組成全表（不畫圖）
    all_rows = []
    for tic in tqdm(TICKERS, desc="Tickers"):
        df = fetch_single(tic, START, END)
        if df.empty:
            continue
        rows = compute_returns_table(tic, df, WINDOW, HORIZON, VAL_START, TEST_START)
        all_rows.append(rows)
    if not all_rows:
        print("[INFO] 無資料")
        return
    df_all = pd.concat(all_rows, ignore_index=True)
    print(f"[INFO] 全部樣本數：{len(df_all)}（"
        f"train={sum(df_all.split=='train')}, "
        f"val={sum(df_all.split=='val')}, "
        f"test={sum(df_all.split=='test')}）")


    # 2) 針對每個 τ 算品質指標（只看 val）
    records = []
    for tau in TAU_GRID:
        rec = summarize_for_tau(df_all, tau, split_name="val")
        records.append(rec)
    summary = pd.DataFrame(records).sort_values("tau")
    print("\n=== τ 統計（只看 val split）===")
    print(summary.to_string(index=False))

    # 3) 給建議 τ
    best_tau, reason = choose_tau(summary, pos_col="val_pos_rate")
    print(f"\n[RECOMMEND] 建議 τ = {best_tau:.3%} ；理由：{reason}")

    # 4) 輸出到 csv（方便你存檔對照）
    summary.to_csv("tau_summary_lastprice.csv", index=False, encoding="utf-8")
    print("已輸出 tau_summary.csv")

if __name__ == "__main__":
    main()
