import os
import sys
import torch
import numpy as np
import h5py
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from openpyxl import Workbook

# ========================
# 1. 环境与路径设置
# ========================
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

try:
    from utils.PreAccCal import process_prediction
except ImportError:
    sys.path.append('../fingerprint')
    try:
        from PreAccCal import process_prediction
    except ImportError:
        print("⚠️ Warning: Could not import process_prediction.")
        process_prediction = None

# ========================
# 2. 模型定义 (必须与训练完全一致：SimpleSpectralCNN)
# ========================
class SimpleSpectralCNN(nn.Module):
    def __init__(self, fingerprint_dim=2048):
        super(SimpleSpectralCNN, self).__init__()

        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self._to_linear = None
        self._get_conv_output((1, 1, 104000))

        self.fc1 = nn.Linear(self._to_linear, 512)
        self.fc2 = nn.Linear(512, fingerprint_dim)
        self.dropout = nn.Dropout(0.3)

    def _get_conv_output(self, shape):
        x = torch.rand(shape)
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        self._to_linear = int(torch.numel(x) / x.size(0))

    def forward(self, x):
        # 训练时写了这一句，但实际你 collate 后传进来是 dense Tensor
        # 这里保留，确保兼容
        if isinstance(x, torch.Tensor) and x.is_sparse:
            x = x.to_dense()

        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        x = F.relu(self.conv3(x))
        x = self.pool3(x)

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        # Test 时通常不需要 dropout；但为了与训练 forward 结构一致，这里保留也没问题
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ========================
# 3. 数据集定义（测试集：无label）
# ========================
class InferenceDataset(Dataset):
    def __init__(self, h5_file):
        self.h5_file = h5py.File(h5_file, 'r')
        self.cas_nos = list(self.h5_file.keys())

    def __len__(self):
        return len(self.cas_nos)

    def __getitem__(self, idx):
        cas_no = self.cas_nos[idx]
        sample = self.h5_file[cas_no][:]

        # 1) 确保二维 [1, 104000]
        if sample.ndim == 1:
            sample = sample.reshape(1, -1)

        # 2) 归一化（与你训练一致）
        min_val = np.min(sample)
        max_val = np.max(sample)
        if max_val > min_val:
            sample = (sample - min_val) / (max_val - min_val)

        # 3) 生成稀疏（你训练 Dataset 里是 sparse_coo_tensor；collate 再转 dense）
        row_idx, col_idx = np.nonzero(sample)
        if len(row_idx) == 0:
            sparse_sample = torch.zeros(sample.shape, dtype=torch.float32).to_sparse()
        else:
            indices = np.vstack((row_idx, col_idx))
            values = sample[row_idx, col_idx].astype(np.float32)
            sparse_sample = torch.sparse_coo_tensor(
                indices, values, sample.shape, dtype=torch.float32
            )

        return sparse_sample, cas_no

def inference_collate_fn(batch):
    samples, cas_nos = zip(*batch)
    dense_samples = torch.stack([x.to_dense() if x.is_sparse else x for x in samples])
    return dense_samples, list(cas_nos)

# ========================
# 4. 主程序
# ========================
if __name__ == '__main__':
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # 测试文件路径
    TEST_FILE = "../data/GBMnegtestspectra_revise.h5"

    # 训练保存的pth（确认文件名是否真是 epoch200；你的训练脚本最后保存的是 epoch+1）
    MODEL_PATH = "./OfflineModel/CI_CNN_negative_trained_model.pth"

    OUTPUT_XLSX = "../Result/GBMnegtestspectra_revise.xlsx"

    test_ds = InferenceDataset(TEST_FILE)
    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        collate_fn=inference_collate_fn
    )
    print("数据加载完毕！")

    # ✅ 用训练同款模型类
    model = SimpleSpectralCNN(fingerprint_dim=2048).to(DEVICE)

    print(f"Loading weights from {MODEL_PATH}")
    # PyTorch 2.1+ 建议 weights_only=True（如果你的ckpt是dict且只含tensor，通常没问题）
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    print("✅ 模型加载成功！")

    model.eval()
    results = []

    with torch.no_grad():
        for i, (samples, cas_nos) in enumerate(test_loader):
            samples = samples.to(DEVICE)  # [B, 1, 104000]
            outputs = model(samples)      # logits [B, 2048]

            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).int().cpu().numpy()

            for cas, pred in zip(cas_nos, preds):
                bits = np.where(pred == 1)[0] + 1
                results.append([cas, str(bits.tolist())])

            if (i + 1) % 10 == 0:
                print(f"Processing batch {i+1}/{len(test_loader)}")

    print(f"Saving to {OUTPUT_XLSX}")
    os.makedirs(os.path.dirname(OUTPUT_XLSX), exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.append(["CAS No.", "Predicted Morgan Fingerprint"])
    for row in results:
        ws.append(row)
    wb.save(OUTPUT_XLSX)

    # 可选：后处理评估（如果你的 process_prediction 支持无label也能跑）
    if process_prediction:
        try:
            _ = process_prediction(OUTPUT_XLSX)
        except Exception as e:
            print(f"PreAccCal error: {e}")
