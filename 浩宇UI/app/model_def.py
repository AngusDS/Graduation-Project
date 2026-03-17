# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

# ========= 超參數 (從訓練腳本同步) =========
IMG_SIZE = (48, 35)
NEG_SLOPE = 0.01

# ========= 環境 =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========= 模型架構 (基於 CNN gemini優化參數.py) =========
class DaysCNN(nn.Module):
    """
    架構規格 (與 FinancialCNN 相同, 為了兼容舊的 main.py 引用而保留類名):
    Input: [Batch, 1, 48, 35]
    1. Conv1: 64 Filters, 5x3, Stride 1, Padding Same -> BN -> LeakyReLU -> MaxPool 2x1
    2. Conv2: 128 Filters, 5x3, Stride 1, Padding Same -> BN -> LeakyReLU -> MaxPool 2x1
    3. Flatten -> Dropout(0.5) -> Linear -> Output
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
        # 動態計算 Flatten 維度以增加靈活性
        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_SIZE[0], IMG_SIZE[1])
            dummy = self.block1(dummy)
            dummy = self.block2(dummy)
            self.flatten_dim = dummy.numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.flatten_dim, num_classes)
        )

        # 權重初始化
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
