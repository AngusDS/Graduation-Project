# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader
import json
import os
from pathlib import Path

# ================= 設定區 (請確認路徑正確) =================
# 必須與你訓練時的設定完全一致
DATASET_ROOT = r".\生K線圖"
DATASET_NAME = "0.01最新前100檔樣本包含灰色MA5"
MODEL_PATH = r".\生K線圖\gemini優化參數結果(專題使用)\best_model.pth"
STATS_PATH = r".\生K線圖\gemini優化參數結果(專題使用)\norm_stats.json"
IMG_SIZE = (48, 35)
BATCH_SIZE = 64
NEG_SLOPE = 0.01

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 模型定義 (必須與訓練時完全一樣) =================
class FinancialCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(NEG_SLOPE, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(NEG_SLOPE, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )
        self.flatten_dim = 128 * 12 * 35 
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

# ================= 評估函數 =================
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    print("正在計算中...")
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    avg_loss = running_loss / total
    avg_acc = correct / total
    return avg_loss, avg_acc

# ================= 主程式 =================
if __name__ == '__main__':
    # 1. 載入統計參數
    if not os.path.exists(STATS_PATH):
        print(f"錯誤: 找不到 {STATS_PATH}")
        exit()
        
    with open(STATS_PATH, 'r') as f:
        stats = json.load(f)
        mean, std = stats['mean'], stats['std']
    print(f"已載入標準化參數: Mean={mean:.4f}, Std={std:.4f}")

    # 2. 準備資料集 (這裡讀取 'test' 資料夾，你也可以改成 'val')
    val_dir = Path(DATASET_ROOT) / DATASET_NAME / "test" # <--- 這裡可以改成 "val" 或 "test"
    
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize([mean], [std])
    ])

    val_ds = datasets.ImageFolder(val_dir, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"資料集讀取完成，共 {len(val_ds)} 張圖片")

    # 3. 載入模型
    model = FinancialCNN().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"模型權重已載入: {MODEL_PATH}")
    else:
        print(f"錯誤: 找不到模型檔 {MODEL_PATH}")
        exit()

    # 4. 開始計算
    criterion = nn.CrossEntropyLoss()
    loss, acc = evaluate(model, val_loader, criterion, device)

    print("\n" + "="*30)
    print(f"【模型回測結果】")
    print(f"Loss : {loss:.4f}")
    print(f"Acc  : {acc:.2%}  (這就是你要的準確率)")
    print("="*30)