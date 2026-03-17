# -*- coding: utf-8 -*-
import os
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report

# ========= 設定區 (請修改這裡) =========
# 1. 資料集路徑 (指向那個混在一起的資料夾)
DATASET_ROOT = r".\生K線圖\模型回測"  # 上層目錄
DATASET_NAME = "前100檔回測樣本" # 資料夾名稱

# 2. 模型權重與參數路徑
MODEL_DIR = r".\生K線圖\gemini優化參數結果(專題使用)"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
STATS_PATH = os.path.join(MODEL_DIR, "norm_stats.json")

# 3. 圖片輸出路徑
SAVE_DIR = r".\回測結果圖表_前100檔"
os.makedirs(SAVE_DIR, exist_ok=True)

# 4. 參數設定
IMG_SIZE = (48, 35)
BATCH_SIZE = 64
NEG_SLOPE = 0.01
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========= 自定義 Dataset (針對標籤在後的格式) =========
class FinancialTestDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        # 抓取所有 png 和 jpg
        self.image_paths = list(self.root_dir.glob("*.png")) + list(self.root_dir.glob("*.jpg"))
        
        if len(self.image_paths) == 0:
            print(f"[Warning] 在 {self.root_dir} 找不到任何圖片！請確認路徑。")
        else:
            print(f"[Info] 找到 {len(self.image_paths)} 張圖片。")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # 嘗試讀取圖片，如果讀取失敗則跳過（或報錯）
        try:
            image = Image.open(img_path).convert("L")
        except Exception as e:
            print(f"[Error] 無法讀取圖片: {img_path}, 錯誤: {e}")
            # 回傳一個全黑圖避免程式崩潰 (極端情況)
            image = Image.new('L', IMG_SIZE)

        if self.transform:
            image = self.transform(image)

        # ==================================================
        # 解析標籤 (Ground Truth) - 針對標籤在後的格式
        # 範例: "1101.TW_20220608_0.png" -> 取最後的 0
        # ==================================================
        filename_stem = img_path.stem  # 取得不含副檔名的檔名 (例如 1101.TW_20220608_0)
        label = 0 # 預設值
        
        try:
            # 以底線分割，取最後一個部分
            # split('_') 會變成 ['1101.TW', '20220608', '0']
            label_str = filename_stem.split('_')[-1]
            label = int(label_str)
            
            # 再次確認 label 是否為 0 或 1
            if label not in [0, 1]:
                # 如果解析出來不是 0 或 1 (例如解析到日期)，印出警告
                # print(f"[Warn] 解析出的標籤異常: {label} (來自檔案: {filename_stem})，預設為 0")
                label = 0 
        except Exception:
            print(f"[Error] 檔名解析失敗: {filename_stem}。請確認檔名格式是否為 'xxx_0' 或 'xxx_1'。")
            label = 0

        return image, label

# ========= 模型架構 =========
class FinancialCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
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
        # Classifier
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

# ========= 主程式 =========
def main():
    print(f"正在載入設定檔: {STATS_PATH}")
    
    if not os.path.exists(STATS_PATH):
        raise FileNotFoundError(f"找不到 {STATS_PATH}")
    
    with open(STATS_PATH, 'r') as f:
        stats = json.load(f)
        mean, std = stats['mean'], stats['std']
    print(f"[Info] Loaded Stats - Mean: {mean:.4f}, Std: {std:.4f}")

    # Transform
    test_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE, interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize([mean], [std])
    ])

    # 讀取 Dataset
    full_path = Path(DATASET_ROOT) / DATASET_NAME
    if not full_path.exists():
        raise FileNotFoundError(f"資料夾不存在: {full_path}")
        
    print(f"[Data] 讀取資料夾: {full_path}")
    # 使用自定義 Dataset
    test_ds = FinancialTestDataset(full_path, transform=test_transform)
    
    if len(test_ds) == 0:
        print("錯誤：資料夾內沒有圖片，程式終止。")
        return

    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"[Data] 測試集樣本數: {len(test_ds)}")

    # 載入模型
    model = FinancialCNN().to(device)
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型: {MODEL_PATH}")
        
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("[Model] 模型權重載入成功")

    # 推論
    y_true = []
    y_pred = []
    y_scores = []

    print("開始推論...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device) 
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            scores = probs[:, 1]
            _, predicted = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_scores.extend(scores.cpu().numpy())

    # 繪圖
    print("正在繪製圖表...")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    # 防止只有一個類別時 ravel 出錯
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"Details: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    else:
        print(f"[Warn] 混淆矩陣形狀為 {cm.shape}，可能測試集只有單一類別。")
        # 簡單處理單一類別的情況
        if len(np.unique(y_true)) == 1:
            print(f"測試集僅包含類別: {np.unique(y_true)[0]}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix.png'), dpi=300)
    plt.close()

    # ROC Curve
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(SAVE_DIR, 'roc_curve.png'), dpi=300)
        plt.close()
        print(f"[Output] ROC 曲線已儲存 (AUC={roc_auc:.4f})")
    else:
        print("[Warn] 測試集只有單一類別 (全部是0或全部是1)，無法繪製 ROC 曲線。")

    # Classification Report
    print("\n" + "="*20 + " Classification Report " + "="*20)
    # target_names 只有在確實有兩個類別時才傳入，避免報錯
    if len(np.unique(y_true)) > 1:
        print(classification_report(y_true, y_pred, target_names=['Down', 'Up'], digits=4))
    else:
        print(classification_report(y_true, y_pred, digits=4))

if __name__ == '__main__':
    main()