# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm

# [CONFIG] 設定區
MODEL_PATH = r".\生K線圖\gemini優化參數結果(專題使用)\best_model.pth"
IMG_ROOT_DIR = r".\生K線圖\模型回測\前100檔回測樣本"  # 這裡請指向包含所有股票資料夾的根目錄
START_DATE = "2022-06-06"
END_DATE = "2025-10-31" 
THRESHOLD = 0.55
HOLD_DAYS = 5

# [MODEL ARCHITECTURE] 
# 已驗證：此架構與 'CNN_current_use gemini優化版印出top10.py' 完全一致
class FinancialCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        NEG_SLOPE = 0.01  # LeakyReLU 斜率
        
        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(NEG_SLOPE, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        
        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(NEG_SLOPE, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        
        # Flatten Dimension: 128 * 12 * 35 = 53760
        self.flatten_dim = 128 * 12 * 35 
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.flatten_dim, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.classifier(x)
        return x

# [DATASET] 修正版：支援遞迴搜尋 (rglob)
class InferenceDataset(Dataset):
    def __init__(self, img_dir_path, transform=None):
        self.img_dir = Path(img_dir_path)
        # [FIX] 使用 rglob 遞迴搜尋所有子資料夾中的 .png，解決 0/1 資料夾問題
        self.img_files = sorted(list(self.img_dir.rglob("*.png")))
        self.transform = transform

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        path = self.img_files[idx]
        # 使用 try-except 避免壞圖導致崩潰
        try:
            img = Image.open(path).convert('L')
            if self.transform:
                img = self.transform(img)
            
            # 解析日期：假設檔名格式為 Ticker_YYYYMMDD_Label.png
            # 例如: 2330.TW_20220606_1.png
            filename = path.stem
            parts = filename.split('_')
            # 尋找長度為 8 且全是數字的部分當作日期
            date_str = next((p for p in parts if len(p)==8 and p.isdigit()), None)
            
            if date_str:
                date = pd.to_datetime(date_str).strftime('%Y-%m-%d')
            else:
                date = "Unknown"
        except Exception as e:
            print(f"[Warn] 讀取圖片失敗 {path}: {e}")
            img = torch.zeros(1, 48, 35) # 回傳全黑圖避免程式掛掉
            date = "Error"
            
        return img, date

def get_predictions(model, all_image_files, device):
    """修改版：直接接收檔案路徑列表，而不是資料夾"""
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((48, 35)),
        transforms.ToTensor(),
        transforms.Normalize([0.2546], [0.4264])
    ])

    # 建立一個 Dataset class 的實例
    class TempDataset(Dataset):
        def __init__(self, files, transform):
            self.files = files
            self.transform = transform
        def __len__(self):
            return len(self.files)
        def __getitem__(self, idx):
            path = self.files[idx]
            try:
                img = Image.open(path).convert('L')
                if self.transform:
                    img = self.transform(img)
                
                filename = path.stem
                parts = filename.split('_')
                date_str = next((p for p in parts if len(p)==8 and p.isdigit()), None)
                
                if date_str:
                    date = pd.to_datetime(date_str).strftime('%Y-%m-%d')
                else:
                    date = "Unknown"
            except Exception as e:
                print(f"[Warn] 讀取圖片失敗 {path}: {e}")
                img = torch.zeros(1, 48, 35)
                date = "Error"
            return img, date

    dataset = TempDataset(all_image_files, transform)
    if len(dataset) == 0:
        return pd.DataFrame()

    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    results = []

    with torch.no_grad():
        for imgs, dates in loader:
            imgs = imgs.to(device)
            probs = torch.softmax(model(imgs), dim=1)[:, 1]
            for d, p in zip(dates, probs):
                if d not in ["Unknown", "Error"]:
                    results.append({'Date': d, 'Prob': p.item()})
                    
    return pd.DataFrame(results)

def run_backtest_metrics(df, threshold=0.55, hold_days=5):
    """
    執行嚴格版 (Open-to-Open) 回測，回傳統計數據
    """
    df = df.sort_values('Date').reset_index(drop=True)
    initial_capital = 100000
    cash = initial_capital
    position = 0
    days_held = 0
    
    trade_count = 0
    win_count = 0
    
    # Benchmark Return
    start_price = df.iloc[0]['Open']
    end_price = df.iloc[-1]['Close']
    bench_ret = (end_price - start_price) / start_price

    # 模擬交易迴圈
    for i in range(len(df) - 1):
        today = df.iloc[i]
        tomorrow = df.iloc[i+1]

        # [賣出邏輯]
        # [FIX] 修正判斷條件：從 position > 0 改為 position != 0，以正確處理 position 是字典的情況
        if position != 0:
            days_held += 1
            if days_held >= hold_days:
                sell_price = tomorrow['Open'] # 隔日開盤賣
                
                # 統計勝率
                buy_price_record = position['buy_price'] # 取出買入價
                if sell_price > buy_price_record:
                    win_count += 1
                trade_count += 1
                
                cash = position['shares'] * sell_price
                position = 0
                days_held = 0
                continue

        # [買進邏輯]
        if position == 0 and today['Prob'] > threshold:
            buy_price = tomorrow['Open'] # 隔日開盤買
            shares = cash / buy_price
            if shares > 0:
                position = {'shares': shares, 'buy_price': buy_price}
                cash = 0
                days_held = 0
            
    # 最後結算 (以最後一天收盤價計算市值)
    final_value = cash
    if position != 0:
        final_value = position['shares'] * df.iloc[-1]['Close']
        
    strat_ret = (final_value - initial_capital) / initial_capital
    win_rate = (win_count / trade_count) if trade_count > 0 else 0
    
    return strat_ret, bench_ret, trade_count, win_rate

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] 載入模型: {MODEL_PATH}")
    
    model = FinancialCNN().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except Exception as e:
        print(f"[Error] 模型載入失敗，請確認路徑或架構是否正確。\n{e}")
        return
        
    model.eval()

    # 1. [修正] 直接掃描所有圖片並從檔名分組
    root_path = Path(IMG_ROOT_DIR)
    print(f"[Scan] 正在掃描 {IMG_ROOT_DIR} 下的所有圖片檔案...")
    
    all_files = list(root_path.rglob("*.png"))
    
    # 從檔名解析 Ticker 並分組
    grouped_files = {}
    for f in all_files:
        try:
            # 檔名格式: 1101.TW_20220608_0.png
            ticker = f.stem.split('_')[0]
            if ticker not in grouped_files:
                grouped_files[ticker] = []
            grouped_files[ticker].append(f)
        except:
            continue # 檔名格式不符則跳過

    print(f"找到 {len(all_files)} 張圖片，共 {len(grouped_files)} 檔股票，開始批次驗證...")
    
    stats = []
    
    # 2. [修正] 批次執行 (遍歷分組後的股票)
    for ticker, files in tqdm(grouped_files.items()):
        try:
            # A. 下載股價
            df_price = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False).reset_index()
            if df_price.empty: continue
            
            if isinstance(df_price.columns, pd.MultiIndex):
                df_price.columns = [c[0] if isinstance(c, tuple) else c for c in df_price.columns]
            
            if 'Close' not in df_price.columns and 'Adj Close' in df_price.columns:
                df_price['Close'] = df_price['Adj Close']
                
            df_price = df_price[['Date', 'Open', 'Close']]
            df_price['Date'] = df_price['Date'].dt.strftime('%Y-%m-%d')
            
            # B. CNN 預測 (傳入檔案列表)
            df_probs = get_predictions(model, files, device)
            if df_probs.empty: continue
            
            # C. 合併資料
            df_merged = pd.merge(df_price, df_probs, on='Date', how='inner')
            # 至少要有半年左右的交易日才回測
            if len(df_merged) < 100: continue
            
            # D. 回測
            strat_ret, bench_ret, trades, win_rate = run_backtest_metrics(df_merged, THRESHOLD, HOLD_DAYS)
            
            stats.append({
                "Ticker": ticker,
                "Strategy_Ret": strat_ret,
                "Benchmark_Ret": bench_ret,
                "Excess_Ret": strat_ret - bench_ret, 
                "Trades": trades,
                "Win_Rate": win_rate
            })
            
        except Exception as e:
            # [Debug] 修改：印出詳細錯誤訊息，以便追蹤問題
            print(f"\n[Debug] 在處理 {ticker} 時發生錯誤: {e}")
            # 也可以加上 traceback 來獲得更詳細的錯誤堆疊
            # import traceback
            # traceback.print_exc()

    if not stats:
        print("[End] 沒有成功回測任何股票，請檢查圖片路徑或網路連線。")
        return

    # 3. 輸出結果
    df_stats = pd.DataFrame(stats)
    print("\n" + "="*30)
    print("全樣本回測統計摘要")
    print("="*30)
    print(df_stats[['Strategy_Ret', 'Benchmark_Ret', 'Excess_Ret', 'Win_Rate']].describe())
    
    # [FIX] 將輸出路徑設定在 script 所在的資料夾
    script_dir = Path(__file__).resolve().parent
    csv_path = script_dir / "all_stocks_backtest_stats.csv"
    fig1_path = script_dir / "excess_return_dist.png"
    fig2_path = script_dir / "win_rate_dist.png"

    df_stats.to_csv(csv_path, index=False)
    print(f"\n詳細數據已儲存至 {csv_path}")
    
    # 4. 畫圖：超額報酬分佈
    plt.figure(figsize=(10, 6))
    sns.histplot(df_stats['Excess_Ret'], kde=True, color='blue', bins=20)
    plt.axvline(0, color='red', linestyle='--')
    plt.title("Excess Return Distribution (Strategy - Benchmark)")
    plt.xlabel("Excess Return")
    plt.savefig(fig1_path)
    
    # 5. 畫圖：勝率分佈 (只看有交易的)
    df_active = df_stats[df_stats['Trades'] > 0]
    if not df_active.empty:
        plt.figure(figsize=(10, 6))
        sns.histplot(df_active['Win_Rate'], kde=True, color='green', bins=15)
        plt.axvline(0.5, color='red', linestyle='--')
        plt.title("Win Rate Distribution (Trades > 0)")
        plt.xlabel("Win Rate")
        mean_win = df_active['Win_Rate'].mean()
        plt.text(0.05, plt.ylim()[1]*0.9, f"Avg Win Rate: {mean_win:.2%}", bbox=dict(facecolor='white'))
        plt.savefig(fig2_path)
    
    print(f"圖表已儲存至：{fig1_path.name}, {fig2_path.name}")

if __name__ == '__main__':
    # Windows 下 multiprocessing 支援
    torch.multiprocessing.freeze_support()
    main()