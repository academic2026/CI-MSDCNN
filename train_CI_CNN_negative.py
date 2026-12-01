import os
import random
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from openpyxl import Workbook
import torch.nn.functional as F

# ========================
# 固定随机种子
# ========================
SEED = 90
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ========================
# 模型保存路径
# ========================
save_dir = './OfflineModel'
os.makedirs(save_dir, exist_ok=True)


# ========================
# 数据集定义
# 在原程序4基础上加入 RT / CCS / pKb 联合约束支持
# ========================
class SparseSpectralDataset(Dataset):
    def __init__(self, h5_file, label_file):
        self.h5_file = h5py.File(h5_file, 'r')
        labels = pd.read_excel(label_file)

        # ========================
        # 联合约束使用的理化属性
        # Excel 中列名必须完全一致
        # ========================
        self.physchem_cols = ['RT', 'CCS', 'pKb']

        missing_cols = [
            col for col in self.physchem_cols
            if col not in labels.columns
        ]

        if missing_cols:
            raise ValueError(
                f"标签文件中缺少以下列: {missing_cols}. "
                f"当前表格列名为: {list(labels.columns)}"
            )

        def parse_morgan_bits(bits_str):
            bit_indices = eval(bits_str)
            indices = torch.tensor(bit_indices, dtype=torch.long) - 1
            values = torch.ones(len(bit_indices), dtype=torch.float32)
            return torch.sparse_coo_tensor(
                indices.unsqueeze(0),
                values,
                (2048,),
                dtype=torch.float32
            )

        self.labels = {
            str(row['CAS No.']): parse_morgan_bits(row['Morgan_Bits'])
            for _, row in labels.iterrows()
        }

        # ========================
        # 提取 RT / CCS / pKb，并分别标准化
        # 完全沿用程序1的处理方式
        # ========================
        valid_labels = labels.dropna(subset=self.physchem_cols).copy()

        self.physchem_mean = {}
        self.physchem_std = {}

        for col in self.physchem_cols:
            values = valid_labels[col].astype(float).values

            mean = np.mean(values) if len(values) > 0 else 0.0
            std = np.std(values) if len(values) > 0 else 1.0

            # 防止 std = 0
            if std < 1e-8:
                std = 1.0

            self.physchem_mean[col] = mean
            self.physchem_std[col] = std

        # 每个 CAS 对应标准化后的 [RT, CCS, pKb]
        self.physchem_values = {}

        for _, row in valid_labels.iterrows():
            cas_no = str(row['CAS No.'])
            values = []

            for col in self.physchem_cols:
                normalized_value = (
                    float(row[col]) - self.physchem_mean[col]
                ) / self.physchem_std[col]
                values.append(normalized_value)

            self.physchem_values[cas_no] = values

        # 只保留：
        # 1. h5 中存在
        # 2. Morgan 指纹标签存在
        # 3. RT / CCS / pKb 三个属性均存在
        self.cas_nos = [
            key for key in self.h5_file.keys()
            if key in self.labels and key in self.physchem_values
        ]

        self.samples = {
            key: self.h5_file[key][:]
            for key in self.cas_nos
        }

    def __len__(self):
        return len(self.cas_nos)

    def __getitem__(self, idx):
        cas_no = self.cas_nos[idx]
        sample = self.samples[cas_no]  # 形状应为 [1, 104000] 或 [104000,]

        # 确保样本是二维的 [1, 104000]
        if sample.ndim == 1:
            sample = sample.reshape(1, -1)

        # 原程序4的数据标准化方式保持不变
        min_val = np.min(sample)
        max_val = np.max(sample)
        if max_val > min_val:
            sample = (sample - min_val) / (max_val - min_val)

        row_idx, col_idx = np.nonzero(sample)

        if len(row_idx) == 0:
            sparse_sample = torch.zeros(
                sample.shape,
                dtype=torch.float32
            )
        else:
            indices = np.vstack((row_idx, col_idx))
            values = sample[row_idx, col_idx]
            sparse_sample = torch.sparse_coo_tensor(
                indices,
                values,
                sample.shape,
                dtype=torch.float32
            )

        label = self.labels[cas_no]

        # shape: [3]
        # 顺序为 [RT, CCS, pKb]
        physchem = torch.tensor(
            self.physchem_values[cas_no],
            dtype=torch.float32
        )

        return sparse_sample, label.to_dense(), physchem, cas_no


# ========================
# 批处理函数
# 加入 RT / CCS / pKb
# ========================
def sparse_collate_fn(batch):
    samples, labels, physchems, cas_nos = zip(*batch)

    dense_samples = torch.stack([
        x.to_dense() if x.is_sparse else x
        for x in samples
    ])

    dense_labels = torch.stack(labels)

    # shape: [batch_size, 3]
    # 三列依次为 [RT, CCS, pKb]
    dense_physchems = torch.stack(physchems)

    return dense_samples, dense_labels, dense_physchems, list(cas_nos)


# ========================
# RT / CCS / pKb 联合约束加权损失函数
# 完全迁移自程序1
# ========================
class RTCCSpKbWeightedLoss(nn.Module):
    def __init__(
        self,
        base_loss_fn,
        physchem_tolerance=0.5,
        similarity_scale=1.0,
        property_weights=None
    ):
        super().__init__()

        self.base_loss = base_loss_fn
        self.physchem_tolerance = physchem_tolerance
        self.similarity_scale = similarity_scale

        # property_weights 顺序对应 [RT, CCS, pKb]
        if property_weights is None:
            property_weights = [1.0, 1.0, 1.0]

        property_weights = torch.tensor(
            property_weights,
            dtype=torch.float32
        )
        property_weights = property_weights / property_weights.sum()

        # 随 criterion.to(device) 一起移动
        self.register_buffer(
            "property_weights",
            property_weights
        )

    def forward(self, preds, targets, physchems):
        # 基础 BCE loss
        # 保持程序1原有实现
        base_loss = self.base_loss(preds, targets)

        # RT / CCS / pKb 联合相似性
        physchem_similarity = self.calculate_physchem_similarity(
            physchems
        )

        # 保持程序1原有权重形式
        weights = torch.exp(
            -physchem_similarity / self.physchem_tolerance
        )

        weighted_loss = base_loss * weights

        return weighted_loss.mean()

    def calculate_physchem_similarity(self, physchems):
        # physchems: [batch_size, 3]
        # 顺序为 [RT, CCS, pKb]

        # [batch_size, batch_size, 3]
        physchem_diff = torch.abs(
            physchems.unsqueeze(1) - physchems.unsqueeze(0)
        )

        # 将属性差异转换为相似性
        physchem_similarity_each = torch.exp(
            -physchem_diff / self.similarity_scale
        )

        property_weights = self.property_weights.to(
            physchems.device
        )

        # 三种理化属性加权融合
        physchem_similarity = torch.sum(
            physchem_similarity_each
            * property_weights.view(1, 1, -1),
            dim=-1
        )

        return physchem_similarity


# ========================
# 计算类别权重
# 保留原程序4函数
# ========================
def calculate_class_weights(label_file):
    labels_df = pd.read_excel(label_file)
    all_bits = []

    for _, row in labels_df.iterrows():
        bits = eval(row['Morgan_Bits'])
        all_bits.extend(bits)

    bit_counts = np.bincount(
        all_bits,
        minlength=2049
    )[1:]

    class_weights = 1.0 / (
        bit_counts + 1e-6
    )
    class_weights = (
        class_weights / np.sum(class_weights)
    )

    return torch.tensor(
        class_weights,
        dtype=torch.float32
    )


# ========================
# 评估指标计算
# 保留原程序4
# ========================
def calculate_metrics(preds, targets, threshold=0.5):
    preds_binary = (preds > threshold).float()

    tp = (preds_binary * targets).sum(dim=1)
    tn = ((1 - preds_binary) * (1 - targets)).sum(dim=1)
    fp = (preds_binary * (1 - targets)).sum(dim=1)
    fn = ((1 - preds_binary) * targets).sum(dim=1)

    accuracy = (
        (tp + tn)
        / (tp + tn + fp + fn + 1e-6)
    )
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = (
        2 * (precision * recall)
        / (precision + recall + 1e-6)
    )

    return {
        'accuracy': accuracy.mean(),
        'precision': precision.mean(),
        'recall': recall.mean(),
        'f1': f1.mean()
    }


# ========================
# SimpleSpectralCNN
# 网络结构完全保持原程序4不变
# ========================
class SimpleSpectralCNN(nn.Module):
    def __init__(self, fingerprint_dim=2048):
        super(SimpleSpectralCNN, self).__init__()

        self.conv1 = nn.Conv1d(
            1,
            32,
            kernel_size=7,
            stride=2,
            padding=3
        )
        self.pool1 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        self.conv2 = nn.Conv1d(
            32,
            64,
            kernel_size=5,
            stride=2,
            padding=2
        )
        self.pool2 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        self.conv3 = nn.Conv1d(
            64,
            128,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.pool3 = nn.MaxPool1d(
            kernel_size=2,
            stride=2
        )

        # 计算卷积后的尺寸
        self._to_linear = None
        self._get_conv_output(
            (1, 1, 104000)
        )

        self.fc1 = nn.Linear(
            self._to_linear,
            512
        )
        self.fc2 = nn.Linear(
            512,
            fingerprint_dim
        )
        self.dropout = nn.Dropout(0.3)

    def _get_conv_output(self, shape):
        input = torch.rand(shape)

        output = self.pool3(
            self.conv3(
                self.pool2(
                    self.conv2(
                        self.pool1(
                            self.conv1(input)
                        )
                    )
                )
            )
        )

        self._to_linear = int(
            torch.numel(output)
            / output.size(0)
        )

    def forward(self, x):
        x = (
            x.to_dense()
            if x.is_sparse
            else x
        )

        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        x = F.relu(self.conv3(x))
        x = self.pool3(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)

        return x


# ========================
# 路径设置
# ========================
h5_file = "../data/targetC18neg204060revise.h5"

# 与程序1一致：
# 该 Excel 必须包含
# CAS No., Morgan_Bits, RT, CCS, pKb
label_file = "../fingerprint/MorganC18negPP.xlsx"


# ========================
# 构建数据加载器
# ========================
dataset = SparseSpectralDataset(
    h5_file,
    label_file
)

indices = torch.randperm(
    len(dataset)
).tolist()

# Internal validation results were not used for model selection or performance evaluation.

train_indices, val_indices = (
    indices[:],
    indices[:300]
)

train_set = torch.utils.data.Subset(
    dataset,
    train_indices
)

val_set = torch.utils.data.Subset(
    dataset,
    val_indices
)

train_loader = DataLoader(
    train_set,
    batch_size=32,
    shuffle=True,
    collate_fn=sparse_collate_fn,
    generator=torch.Generator().manual_seed(SEED)
)

val_loader = DataLoader(
    val_set,
    batch_size=32,
    shuffle=False,
    collate_fn=sparse_collate_fn
)


# ========================
# 初始化模型
# ========================
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"✅ Using device: {device}")

model = SimpleSpectralCNN(
    fingerprint_dim=2048
).to(device)


# ========================
# RT + CCS + pKb 联合约束损失
# 参数与程序1保持一致
# ========================
base_criterion = nn.BCEWithLogitsLoss()

criterion = RTCCSpKbWeightedLoss(
    base_criterion,
    physchem_tolerance=0.65,
    similarity_scale=1.0,
    property_weights=[0, 1.0, 3.0]
).to(device)

# property_weights 顺序：
# [RT, CCS, pKb]
#
# 当前与程序1一致：
# RT : CCS : pKb = 3 : 1 : 1
#
# 如需三者等权：
# property_weights=[1.0, 1.0, 1.0]


# ========================
# 优化器和学习率调度器
# 完全保持原程序4设置
# ========================
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5,
    verbose=True
)


# ========================
# 训练主循环
# ========================
epochs = 200
best_val_loss = float('inf')

print(
    f"Training samples: "
    f"{len(train_set)}"
)

print(
    f"Validation samples: "
    f"{len(val_set)}"
)

print(
    f"PhysChem columns: "
    f"{dataset.physchem_cols}"
)

for col in dataset.physchem_cols:
    print(
        f"{col} mean: "
        f"{dataset.physchem_mean[col]}, "
        f"{col} std: "
        f"{dataset.physchem_std[col]}"
    )


for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for i, (
        x,
        y,
        physchem,
        _
    ) in enumerate(train_loader):

        x = x.to(device)
        y = y.to(device)
        physchem = physchem.to(device)

        # 首个 batch 输出检查信息
        if i == 0 and epoch == 0:
            print(
                f"Input shape: "
                f"{x.shape}"
            )
            print(
                f"Input non-zero elements: "
                f"{torch.sum(x != 0)}"
            )
            print(
                f"Label shape: "
                f"{y.shape}"
            )
            print(
                f"Label non-zero elements: "
                f"{torch.sum(y != 0)}"
            )
            print(
                f"PhysChem shape: "
                f"{physchem.shape}"
            )
            print(
                f"PhysChem values: "
                f"{physchem[:5]}"
            )

        optimizer.zero_grad()

        output = model(x)

        # RT + CCS + pKb 联合约束
        loss = criterion(
            output,
            y,
            physchem
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = (
        total_loss / len(train_loader)
    )

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Loss: {avg_loss:.4f}"
    )


    # ========================
    # 验证
    # ========================
    model.eval()

    val_loss_total = 0.0
    all_preds = []
    all_targets = []
    results = []

    with torch.no_grad():

        for (
            x,
            y,
            physchem,
            cas_nos
        ) in val_loader:

            x = x.to(device)
            y = y.to(device)
            physchem = physchem.to(device)

            out = model(x)

            # 验证 loss 也按同样的理化属性约束计算
            val_loss = criterion(
                out,
                y,
                physchem
            )

            val_loss_total += (
                val_loss.item()
            )

            # sigmoid 得到概率
            pred_probs = torch.sigmoid(out)

            all_preds.append(pred_probs)
            all_targets.append(y)

            # 转为二进制指纹
            preds = (
                (pred_probs > 0.5)
                .int()
                .cpu()
                .numpy()
            )

            for cas, pred in zip(
                cas_nos,
                preds
            ):
                bits = (
                    np.where(pred == 1)[0]
                    + 1
                )

                results.append([
                    cas,
                    str(bits.tolist())
                ])

    # ========================
    # 计算评估指标
    # ========================
    all_preds = torch.cat(
        all_preds,
        dim=0
    )

    all_targets = torch.cat(
        all_targets,
        dim=0
    )

    metrics = calculate_metrics(
        all_preds,
        all_targets
    )

    val_loss_avg = (
        val_loss_total
        / len(val_loader)
    )

    print(
        f"Validation Loss: "
        f"{val_loss_avg:.4f}"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.4f}, "
        f"Precision: "
        f"{metrics['precision']:.4f}, "
        f"Recall: "
        f"{metrics['recall']:.4f}, "
        f"F1: "
        f"{metrics['f1']:.4f}"
    )

    if epoch == 0:
        print(
            f"Sample predictions: "
            f"{all_preds[0][:10]}"
        )

        print(
            f"Sample binary predictions: "
            f"{(all_preds[0] > 0.5)[:10]}"
        )


# ========================
# 保存模型
# ========================
torch.save(
    {
        'epoch': epoch,
        'model_state_dict':
            model.state_dict(),
        'optimizer_state_dict':
            optimizer.state_dict(),

        # 保存理化属性信息
        'physchem_cols':
            dataset.physchem_cols,
        'physchem_mean':
            dataset.physchem_mean,
        'physchem_std':
            dataset.physchem_std,

        # 保存理化约束参数，便于复现
        'physchem_tolerance': 0.65,
        'similarity_scale': 1.0,
        'property_weights':
            [0.0, 1.0, 3.0]
    },
    os.path.join(
        save_dir,
        (
            "SimpleSpectralCNN_"
            "C18neg204060_"
            "RT_CCS_pKb_"
            f"epoch{epoch + 1}.pth"
        )
    )
)


# ========================
# 保存预测结果
# ========================
try:
    df = pd.DataFrame(
        results,
        columns=[
            "CAS No.",
            "Predicted Morgan Fingerprint"
        ]
    )

    df.to_excel(
        (
            "validation_results_"
            "C18neg204060byCNN_"
            "RT_CCS_pKb.xlsx"
        ),
        index=False
    )

    print(
        "✅ Successfully saved "
        "predictions to Excel file"
    )

except Exception as e:
    print(
        f"❌ Error saving Excel file: "
        f"{e}"
    )

print("Training completed.")
