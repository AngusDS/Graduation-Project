# -*- coding: utf-8 -*-
import os, math, time, copy, json, random
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

# ========= 路徑設定 =========
DATASET_ROOT = r".\生K線圖"
DATASET_NAME = "test 0.01 color"
OUT_DIR = r".\生K線圖\CNN color結果"  #"./gptCNN輸出結果"
os.makedirs(OUT_DIR, exist_ok=True)

# ========= 超參數 =========
IMG_SIZE = (48, 35)         # 更改照片大小(高, 寬)
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 5e-4 #0.0005 
weight_decay=1e-4
PATIENCE = 6                 # 早停
NEG_SLOPE = 0.01             # LeakyReLU 斜率    
NUM_WORKERS = 2              # 若遇到 Windows 多進程問題，改成 0
SEED = 2025

# ========= 環境 =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True  # 固定尺寸加速

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ========= 資料載入：ImageFolder（train/val/test 各有 0/1 子資料夾） =========
def compute_mean_std(folder: Path) -> Tuple[list, list]:
    """計算數據集 RGB 三通道的均值和標準差"""
    tf = transforms.Compose([
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])
    ds = datasets.ImageFolder(folder, transform=tf)
    dl = DataLoader(ds, batch_size=512, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=(device.type=="cuda"))
    
    # 初始化 R, G, B 各通道的總和與平方總和
    s1 = torch.zeros(3, device=device)
    s2 = torch.zeros(3, device=device)
    n_pixels = 0

    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        # x shape: [B, C, H, W]
        # 沿著 B, H, W 維度加總，保留 C 維度
        s1 += torch.sum(x, dim=[0, 2, 3])
        s2 += torch.sum(x**2, dim=[0, 2, 3])
        n_pixels += x.shape[0] * x.shape[2] * x.shape[3]

    mean = s1 / n_pixels
    std = torch.sqrt(torch.clamp(s2 / n_pixels - mean**2, min=1e-12))
    
    return mean.cpu().tolist(), std.cpu().tolist()

# ========= 模型（文獻五日模型） =========
class ConvBlock(nn.Module):
    """
    Conv2d -> BatchNorm2d -> LeakyReLU -> MaxPool2d
    kernel 5x3, same padding; dilation 預設 (1,1)
    MaxPool 2x1 只縮高度
    """
    def __init__(self, in_c, out_c, negative_slope=0.01,dilation=(1,1), pool=(2,1)): 
        super().__init__()
        k = (48, 5)
        d = dilation
        eff_h = d[0] * (k[0] - 1) + 1
        eff_w = d[1] * (k[1] - 1) + 1
        pad_h, pad_w = eff_h // 2, eff_w // 2

        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=(1,1),
                              padding=(pad_h, pad_w), dilation=d, bias=True) #保留卷積層 bias
        self.bn   = nn.BatchNorm2d(out_c)
        self.act  = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool, stride=pool)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pool(x)
        return x

class DaysCNN(nn.Module):
    """
    兩個卷積區塊：64 -> 128；輸入 [B,1,32,15] → [B,128,8,15]
    Flatten 動態推斷 → Dropout(0.5) → Linear(2)
    Xavier 初始化（LeakyReLU gain）
    """
    def __init__(self, num_classes=2, negative_slope=NEG_SLOPE):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3,   64, negative_slope, dilation=(1,1), pool=(2,1)),
            ConvBlock(64, 128, negative_slope, dilation=(1,1), pool=(2,1)),
        )
        # 用 dummy 自動推斷 Flatten 維度（避免 31/32 高度或其它改動造成 mismatch）
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMG_SIZE[0], IMG_SIZE[1])
            feat  = self.features(dummy)
            n_flat = feat.numel()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(n_flat, num_classes)

        self.apply(self._xavier_init)
        total_params = sum(p.numel() for p in self.parameters())
        print(f"[Model] n_flat={n_flat}, total_params={total_params}")

    @staticmethod
    def _xavier_init(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            gain = nn.init.calculate_gain('leaky_relu', param=NEG_SLOPE)
            nn.init.xavier_uniform_(m.weight, gain=gain)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)     # 只在 FC 前 dropout（文獻做法）
        logits = self.fc(x)
        return logits

# ========= 訓練與評估 =========
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss/total, total_correct/total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss/total, total_correct/total

def fit_and_test(train_loader, val_loader, test_loader, num_classes: int, run_name: str):
    model = DaysCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)

    best_val_loss, best_acc, best_state, best_epoch, wait = float("inf"), -1.0, None, -1, 0
    ckpt_path = Path(OUT_DIR) / f"best_{run_name}.pth"
    EPS = 1e-4  # 可調的小門檻

    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        dt = time.time() - t0
        print(f"Epoch {epoch:03d} | train_loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val_loss {va_loss:.4f} acc {va_acc:.4f} | {dt:.1f}s")

        if va_loss < best_val_loss - EPS:
            # ▲ 改動 A：印出改善（舊 → 新），並記錄最佳 epoch
            print(f"▲ val_loss improved: {best_val_loss:.6f} → {va_loss:.6f} (epoch {epoch:03d}, save)")
            best_val_loss = va_loss
            best_acc, wait = va_acc, 0
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            checkpoint = {
                "epoch": best_epoch,
                "val_loss": best_val_loss,
                "val_acc": best_acc,
                "state_dict": best_state, 
            }
            torch.save(checkpoint, ckpt_path)
        else:
            wait += 1
            # ▲ 改動 B：印出未改善訊息與目前等待次數
            print(f"… no improve ({wait}/{PATIENCE}) at epoch {epoch:03d}")
            if wait >= PATIENCE:
                # ▲ 改動 C：早停時回報最佳 epoch 與指標
                print(f"⛳ Early stopping at epoch {epoch:03d}. "
                      f"Best @ epoch {best_epoch:03d} "
                      f"(val_loss={best_val_loss:.6f}, val_acc={best_acc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    te_loss, te_acc = evaluate(model, test_loader, criterion)
    print(f"[Test] loss {te_loss:.4f} acc {te_acc:.4f}  (best val acc {best_acc:.4f})")
    
    # ★ 回傳「已載入最佳權重的 model」以及（需要的話）一些資訊
    return model, ckpt_path, best_epoch, best_val_loss, best_acc

@torch.no_grad()
def predict_proba(model, loader):
    model.eval()
    probs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        p = model(x).softmax(dim=1)[:, 1].detach().cpu()
        probs.append(p)
    return torch.cat(probs, dim=0)
# ========= 主流程 =========
def main():
    set_seed(SEED)
    print(f"[Device] {device} | cudnn.benchmark={torch.backends.cudnn.benchmark}")
    root = Path(DATASET_ROOT) / DATASET_NAME
    train_dir = root / "train"
    val_dir   = root / "val"
    test_dir  = root / "test"
    assert train_dir.exists() and val_dir.exists() and test_dir.exists(), "train/val/test 路徑不存在或打錯！"

    # mean/std：若已計算過就讀檔，否則現算並存檔
    stats_file = Path(OUT_DIR) / f"norm_{DATASET_NAME}.json"
    if stats_file.exists():
        mean_std = json.loads(stats_file.read_text(encoding="utf-8"))
        mean, std = mean_std["mean"], mean_std["std"]
    else:
        mean, std = compute_mean_std(train_dir)
        stats_file.write_text(json.dumps({"mean": mean, "std": std}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Data] mean={ [round(m, 4) for m in mean] }, std={ [round(s, 4) for s in std] }")

    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        # 可酌量加入輕量增強：
        # transforms.RandomAffine(3, translate=(0.02,0.02), scale=(0.98,1.02)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds   = datasets.ImageFolder(val_dir,   transform=eval_tf)
    test_ds  = datasets.ImageFolder(test_dir,  transform=eval_tf)
    classes  = train_ds.classes
    print("[Data] classes:", classes)
    print(f"[Data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(device.type=="cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(device.type=="cuda"))
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(device.type=="cuda"))
    # 改成單次
    tag = f"{DATASET_NAME}"
    model, ckpt_path, best_epoch, best_vl, best_va = fit_and_test(
        train_loader, val_loader, test_loader,
        num_classes=len(classes),
        run_name=tag
    )

    te_loss, te_acc = evaluate(model, test_loader, nn.CrossEntropyLoss())
    print(f"\n[Single Run] Test ACC = {te_acc:.4f}")
#取5次平均
'''
    all_probs = []
    ckpt_paths = []  # 若你想記錄每輪最佳權重路徑
    for run in range(5):
        set_seed(SEED + run)  # 每 run 不同初始化
        tag = f"{DATASET_NAME}_r{run+1}"
        # ★ 直接拿回「已載入最佳權重的 model」
        model, ckpt_path, best_epoch, best_vl, best_va = fit_and_test(
        train_loader, val_loader, test_loader,
        num_classes=len(classes),
        run_name=tag
    ) 
        ckpt_paths.append(ckpt_path)

        # ★ 直接用回傳的 model 預測，不要再 new / load 一次
        probs = predict_proba(model, test_loader)   # 回傳 CPU tensor
        all_probs.append(probs.unsqueeze(0))        # [1, N]

        # 用完就釋放顯存，避免 5 輪堆積
        del model
        torch.cuda.empty_cache()

    # 取平均機率 → 最終測試
    avg_probs = torch.stack(all_probs, dim=0).mean(0)
    y_true = torch.tensor(test_ds.targets)
    ens_acc = ((avg_probs >= 0.5).long() == y_true).float().mean().item()
    print(f"\n[Ensemble×5] Test ACC = {ens_acc:.4f}")
'''    
if __name__ == "__main__":
    torch.multiprocessing.freeze_support()  # Windows 安全起見
    main()
