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
SEED = 100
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
# ========================
class SparseSpectralDataset(Dataset):
    def __init__(self, h5_file, label_file):
        self.h5_file = h5py.File(h5_file, 'r')
        labels = pd.read_excel(label_file)

        def parse_morgan_bits(bits_str):
            bit_indices = eval(bits_str)
            indices = torch.tensor(bit_indices, dtype=torch.long) - 1  # shape [N]
            values = torch.ones(len(bit_indices), dtype=torch.float32)
            return torch.sparse_coo_tensor(indices.unsqueeze(0), values, (2048,), dtype=torch.float32)

        self.labels = {
            str(row['CAS No.']): parse_morgan_bits(row['Morgan_Bits'])
            for _, row in labels.iterrows()
        }

        # RT / CCS / pKb 联合理化属性约束（从程序A迁移）
        self.physchem_cols = ['RT', 'CCS', 'pKb']
        missing_cols = [col for col in self.physchem_cols if col not in labels.columns]
        if missing_cols:
            raise ValueError(f"标签文件中缺少以下列: {missing_cols}. 当前表格列名为: {list(labels.columns)}")

        valid_labels = labels.dropna(subset=self.physchem_cols).copy()
        self.physchem_mean = {}
        self.physchem_std = {}
        for col in self.physchem_cols:
            values = valid_labels[col].astype(float).values
            mean = np.mean(values) if len(values) > 0 else 0.0
            std = np.std(values) if len(values) > 0 else 1.0
            if std < 1e-8:
                std = 1.0
            self.physchem_mean[col] = mean
            self.physchem_std[col] = std

        self.physchem_values = {}
        for _, row in valid_labels.iterrows():
            cas_no = str(row['CAS No.'])
            values = []
            for col in self.physchem_cols:
                normalized_value = (float(row[col]) - self.physchem_mean[col]) / self.physchem_std[col]
                values.append(normalized_value)
            self.physchem_values[cas_no] = values

        self.cas_nos = [key for key in self.h5_file.keys() if key in self.physchem_values]
        self.samples = {key: self.h5_file[key][:] for key in self.cas_nos}

    def __len__(self):
        return len(self.cas_nos)

    def __getitem__(self, idx):
        cas_no = self.cas_nos[idx]
        sample = self.samples[cas_no]  # 单能量数据，形状应为 [1, 104000] 或 [104000,]
        
        # 确保样本是二维的 [1, 104000]
        if sample.ndim == 1:
            sample = sample.reshape(1, -1)
        
        # 添加数据标准化
        min_val = np.min(sample)
        max_val = np.max(sample)
        if max_val > min_val:
            sample = (sample - min_val) / (max_val - min_val)
        
        row_idx, col_idx = np.nonzero(sample)
        if len(row_idx) == 0:
            sparse_sample = torch.zeros(sample.shape, dtype=torch.float32)
        else:
            indices = np.vstack((row_idx, col_idx))
            values = sample[row_idx, col_idx]
            sparse_sample = torch.sparse_coo_tensor(indices, values, sample.shape, dtype=torch.float32)
        label = self.labels[cas_no]
        physchem = torch.tensor(self.physchem_values[cas_no], dtype=torch.float32)
        return sparse_sample, label.to_dense(), physchem, cas_no

# ========================
# 批处理函数
# ========================
def sparse_collate_fn(batch):
    samples, labels, physchems, cas_nos = zip(*batch)
    dense_samples = torch.stack([x.to_dense() if x.is_sparse else x for x in samples])
    dense_labels = torch.stack(labels)
    dense_physchems = torch.stack(physchems)
    return dense_samples, dense_labels, dense_physchems, list(cas_nos)

# ========================
# RT / CCS / pKb 联合约束加权损失函数（从程序A迁移）
# ========================
class RTCCSpKbWeightedLoss(nn.Module):
    def __init__(self, base_loss_fn, physchem_tolerance=0.6, similarity_scale=1.0, property_weights=None):
        super().__init__()
        self.base_loss = base_loss_fn
        self.physchem_tolerance = physchem_tolerance
        self.similarity_scale = similarity_scale

        if property_weights is None:
            property_weights = [1.0, 1.0, 1.0]

        property_weights = torch.tensor(property_weights, dtype=torch.float32)
        property_weights = property_weights / property_weights.sum()
        self.register_buffer("property_weights", property_weights)

    def forward(self, preds, targets, physchems):
        base_loss = self.base_loss(preds, targets)
        physchem_diff = self.calculate_physchem_diff(physchems)
        physchem_similarity = torch.exp(-physchem_diff / self.similarity_scale)
        property_weights = self.property_weights.to(physchems.device)
        joint_similarity = torch.sum(
            physchem_similarity * property_weights.view(1, 1, -1),
            dim=-1
        )
        weights = torch.exp(
            -(1.0 - joint_similarity) / self.physchem_tolerance
        )
        batch_factor = weights.mean()
        weighted_loss = base_loss * batch_factor
        return weighted_loss

    def calculate_physchem_diff(self, physchems):
        physchem_diff = torch.abs(
            physchems.unsqueeze(1) - physchems.unsqueeze(0)
        )
        return physchem_diff

# ========================
# 计算类别权重
# ========================
def calculate_class_weights(label_file):
    labels_df = pd.read_excel(label_file)
    all_bits = []
    
    for _, row in labels_df.iterrows():
        bits = eval(row['Morgan_Bits'])
        all_bits.extend(bits)
    
    # 计算每个位的频率
    bit_counts = np.bincount(all_bits, minlength=2049)[1:]  # 忽略0索引
    class_weights = 1.0 / (bit_counts + 1e-6)  # 添加小值避免除零
    class_weights = class_weights / np.sum(class_weights)  # 归一化
    
    return torch.tensor(class_weights, dtype=torch.float32)

# ========================
# 评估指标计算
# ========================
def calculate_metrics(preds, targets, threshold=0.5):
    preds_binary = (preds > threshold).float()
    
    # 计算准确率、精确率、召回率、F1
    tp = (preds_binary * targets).sum(dim=1)
    tn = ((1 - preds_binary) * (1 - targets)).sum(dim=1)
    fp = (preds_binary * (1 - targets)).sum(dim=1)
    fn = ((1 - preds_binary) * targets).sum(dim=1)
    
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    return {
        'accuracy': accuracy.mean(),
        'precision': precision.mean(),
        'recall': recall.mean(),
        'f1': f1.mean()
    }

# ========================
# 简化模型结构
# ========================
class SimpleSpectralCNN(nn.Module):
    def __init__(self, fingerprint_dim=2048):
        super(SimpleSpectralCNN, self).__init__()
        
        # 简化模型结构
        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # 计算卷积后的尺寸
        self._to_linear = None
        self._get_conv_output((1, 1, 104000))
        
        self.fc1 = nn.Linear(self._to_linear, 512)
        self.fc2 = nn.Linear(512, fingerprint_dim)
        self.dropout = nn.Dropout(0.3)
        
    def _get_conv_output(self, shape):
        input = torch.rand(shape)
        output = self.pool3(self.conv3(self.pool2(self.conv2(self.pool1(self.conv1(input))))))
        self._to_linear = int(torch.numel(output) / output.size(0))
        
    def forward(self, x):
        x = x.to_dense() if x.is_sparse else x
        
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
h5_file = "../data/targetC18pos204060.h5"
label_file = "../fingerprint/MorganC18posPP.xlsx"  # 需要包含 CAS No., Morgan_Bits, RT, CCS, pKb

# ========================
# 构建数据加载器
# ========================
# Internal validation results were not used for model selection or performance evaluation.
dataset = SparseSpectralDataset(h5_file, label_file)
indices = torch.randperm(len(dataset)).tolist()
train_indices, val_indices = indices[:], indices[:300]

train_set = torch.utils.data.Subset(dataset, train_indices)
val_set = torch.utils.data.Subset(dataset, val_indices)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True,
                          collate_fn=sparse_collate_fn,
                          generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(val_set, batch_size=32, shuffle=False,
                        collate_fn=sparse_collate_fn)

# ========================
# 初始化模型
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")
model = SimpleSpectralCNN(fingerprint_dim=2048).to(device)

# 使用 RT + CCS + pKb 联合约束的 BCE 损失（理化属性比例对应 [RT, CCS, pKb]）
base_criterion = nn.BCEWithLogitsLoss()
criterion = RTCCSpKbWeightedLoss(
    base_criterion,
    physchem_tolerance=0.6,
    similarity_scale=1.0,
    property_weights=[1.0, 2.0, 0.0]
).to(device)

# 优化器和学习率调度器
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, verbose=True
)

# ========================
# 训练主循环
# ========================
epochs = 200
best_val_loss = float('inf')

# 添加调试信息
print(f"Training samples: {len(train_set)}")
print(f"Validation samples: {len(val_set)}")

for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for i, (x, y, physchem, _) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        physchem = physchem.to(device)
        
        # 检查输入数据
        if i == 0 and epoch == 0:
            print(f"Input shape: {x.shape}")
            print(f"Input non-zero elements: {torch.sum(x != 0)}")
            print(f"Label shape: {y.shape}")
            print(f"Label non-zero elements: {torch.sum(y != 0)}")
        
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y, physchem)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    # 验证
    model.eval()
    val_loss_total = 0.0
    all_preds = []
    all_targets = []
    results = []
    
    with torch.no_grad():
        for x, y, physchem, cas_nos in val_loader:
            x, y = x.to(device), y.to(device)
            physchem = physchem.to(device)
            out = model(x)
            val_loss = criterion(out, y, physchem)
            val_loss_total += val_loss.item()
            
            # 应用sigmoid得到概率
            pred_probs = torch.sigmoid(out)
            all_preds.append(pred_probs)
            all_targets.append(y)
            
            # 转换为二进制预测
            preds = (pred_probs > 0.5).int().cpu().numpy()
            for cas, pred in zip(cas_nos, preds):
                bits = np.where(pred == 1)[0] + 1
                results.append([cas, str(bits.tolist())])
    
    # 计算评估指标
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_preds, all_targets)
    
    val_loss_avg = val_loss_total / len(val_loader)
    print(f"Validation Loss: {val_loss_avg:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}, "
          f"Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}")
    
    # 检查预测结果
    if epoch == 0:
        print(f"Sample predictions: {all_preds[0][:10]}")  # 打印前10个预测值
        print(f"Sample binary predictions: {(all_preds[0] > 0.5)[:10]}")  # 打印前10个二进制预测
    

# 保存模型
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
}, os.path.join(save_dir, f"msfnet_C18pos204060byCNN_epoch{epoch + 1}.pth"))

# 保存预测结果 - 确保正确写入Excel
try:
    df = pd.DataFrame(results, columns=["CAS No.", "Predicted Morgan Fingerprint"])
    df.to_excel("validation_results_C18pos204060byCNN.xlsx", index=False)
    print("✅ Successfully saved predictions to Excel file")
except Exception as e:
    print(f"❌ Error saving Excel file: {e}")
    
print("Training completed.")