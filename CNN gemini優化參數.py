# -*- coding: utf-8 -*-
import os, math, time, copy, json, random
from pathlib import Path
from typing import Tuple, List
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

# ========= 路徑設定 (請依需求修改) =========
DATASET_ROOT = r".\生K線圖"
DATASET_NAME = "0.01最新前100檔樣本包含灰色MA5"  # 你的資料集資料夾名稱
OUT_DIR = r".\生K線圖\gemini優化參數結果 Patience 10"
os.makedirs(OUT_DIR, exist_ok=True)

# ========= 優化後的超參數 (維持之前的優化設定) =========
IMG_SIZE = (48, 35)          # (Height, Width) 48x35
BATCH_SIZE = 64              # 稍微調小 Batch Size 有助於泛化
EPOCHS = 50
LEARNING_RATE = 1e-3         # 初始學習率
WEIGHT_DECAY = 1e-4          # L2 Regularization
PATIENCE = 10                 # 早停容忍度
NEG_SLOPE = 0.01             # LeakyReLU 斜率
NUM_WORKERS = 0              # Windows 設為 0 較穩定
SEED = 42

# ========= 環境設定 =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True 

def set_seed(seed: int):
    random.seed(seed)
    np_seed = seed % (2**32 - 1)
    np.random.seed(np_seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ========= 模型架構 (基於 Jiang et al. 優化) =========
class FinancialCNN(nn.Module):
    """
    架構規格：
    Input: [Batch, 1, 48, 35]
    1. Conv1: 64 Filters, 5x3, Stride 1, Padding Same
       Activation: LeakyReLU
       Pool1: MaxPool 2x1
    
    2. Conv2: 128 Filters, 5x3, Stride 1, Padding Same
       Activation: LeakyReLU
       Pool2: MaxPool 2x1
       
    3. Flatten & Dense:
       Flatten -> Dropout(0.5) -> Linear -> Output
    """
    def __init__(self, num_classes=2):
        super().__init__()
        
        # --- Block 1 ---
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(NEG_SLOPE, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        
        # --- Block 2 ---
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(NEG_SLOPE, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        
        # --- Classifier ---
        # Flatten Dimension: 128 * 12 * 35 = 53760
        self.flatten_dim = 128 * 12 * 35 
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.flatten_dim, num_classes)
        )

        # 權重初始化 (Kaiming Normal for LeakyReLU)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, a=NEG_SLOPE, mode='fan_out', nonlinearity='leaky_relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.classifier(x)
        return x

# ========= 工具函數 =========
def compute_mean_std(folder: Path) -> Tuple[float, float]:
    print("正在計算資料集 Mean/Std...")
    tf = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])
    ds = datasets.ImageFolder(folder, transform=tf)
    dl = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=NUM_WORKERS)
    
    # [FIX] 加入 tqdm 进度条，以便在处理大量数据时观察进度
    from tqdm import tqdm
    
    mean, std, nb_samples = 0., 0., 0.
    for data, _ in tqdm(dl, desc="计算 Mean/Std"):
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        nb_samples += batch_samples

    mean /= nb_samples
    std /= nb_samples
    return mean.item(), std.item()

# ========= 訓練與驗證迴圈 =========
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / total, correct / total

@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return running_loss / total, correct / total

# ========= 主程式 =========
def main():
    set_seed(SEED)
    
    # 1. 資料準備
    root = Path(DATASET_ROOT) / DATASET_NAME
    train_dir, val_dir, test_dir = root / "train", root / "val", root / "test"
    
    # 計算或讀取 Mean/Std
    stats_file = Path(OUT_DIR) / f"norm_stats.json"
    if stats_file.exists():
        with open(stats_file, 'r') as f:
            stats = json.load(f)
            mean, std = stats['mean'], stats['std']
        print(f"[Info] 載入統計數據: Mean={mean:.4f}, Std={std:.4f}")
    else:
        mean, std = compute_mean_std(train_dir)
        with open(stats_file, 'w') as f:
            json.dump({'mean': mean, 'std': std}, f)
        print(f"[Info] 計算並儲存: Mean={mean:.4f}, Std={std:.4f}")

    # Transform
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize([mean], [std])
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=transform)
    val_ds = datasets.ImageFolder(val_dir, transform=transform)
    test_ds = datasets.ImageFolder(test_dir, transform=transform)
    
    print(f"[Data] Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # 2. 模型初始化
    model = FinancialCNN(num_classes=2).to(device)
    print(f"[Model] 初始化完成")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # [Optimization] 學習率排程器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    # 3. 訓練迴圈
    best_val_loss = float('inf')
    best_acc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(OUT_DIR, "best_model.pth")

    print(f"\n{'='*10} 開始訓練 {'='*10}")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = val_epoch(model, val_loader, criterion, device)
        
        # 更新學習率
        scheduler.step(val_loss)
        
        # 紀錄最佳模型 (以 Loss 為主)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            save_msg = "[Saved]"
        else:
            patience_counter += 1
            save_msg = ""
            
        print(f"Epoch {epoch:02d} | Loss: {train_loss:.4f} / {val_loss:.4f} | "
              f"Acc: {train_acc:.2%} / {val_acc:.2%} {save_msg}")
        
        if patience_counter >= PATIENCE:
            print(f"\n[Stop] 早停觸發。Best Val Loss: {best_val_loss:.4f} (Acc: {best_acc:.2%})")
            break
            
    # 4. 測試集評估
    print(f"\n{'='*10} 測試集評估 {'='*10}")
    model.load_state_dict(torch.load(best_model_path))
    test_loss, test_acc = val_epoch(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Acc : {test_acc:.2%}")

if __name__ == '__main__':
    main()


### 主要變更點：
#1.  **移除 `calc_top_decile_acc`**：不再計算 Top 10% 準確率。
#2.  **清理 `val_epoch`**：不再收集所有 Logits 與 Labels，只回傳 Loss 與 Acc，這會稍微加快驗證速度並減少記憶體佔用。
#3.  **輸出格式簡化**：終端機只會印出標準的 Loss 與 Acc。

#這份程式碼依然保留了所有的**訓練優化技巧**，是訓練出高質量模型的好選擇。請用這份代碼重新訓練，拿到 `best_model.pth` 後，就可以無縫接軌去跑全樣本回測 (`backtest_all_stats.py`) 了！