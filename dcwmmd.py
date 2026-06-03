# 使用源域训练集样本进行模型构建，并直接预测目标域测试集
import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from torch import optim
from torch.utils.data import Dataset, DataLoader
import os
import sys


def set_seed(seed=42):
    """设置所有随机种子以确保结果可重现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


# 设置随机种子
set_seed(42)


class Logger(object):
    def __init__(self, file_name="Default.log", stream=sys.stdout):
        self.terminal = stream
        self.log = open(file_name, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


log_path = './Logs/'
if not os.path.exists(log_path):
    os.makedirs(log_path)
log_file_name = "ArabtoOryza.log"
sys.stdout = Logger(log_file_name)
sys.stderr = Logger(log_file_name)

# 超参数
lr = [0.001, 0.01]
momentum = 0.9
l2_decay = 5e-4
beta = 1.0  # DCWMMD权衡参数
omega1 = 0.5  # DCWMMD损失权重
omega2 = 0.5  # 熵最小化损失权重
smoothing_alpha = 0.1  # 标签平滑参数

# 读取数据
source_data = pd.read_csv("D:\\python project\\pythonProject3\\zuizhong\\alll_data.csv")
source_pssm = source_data.iloc[:, 1:-1].values
source_label = source_data.iloc[:, -1].values

# target_data = pd.read_csv("/mnt/Zea_Pack.csv")
target_data = pd.read_csv("D:\学姐project1\pythonProject1\data\Zea_Pack.csv")
# target_data = pd.read_csv("/mnt/Vitis_Pack.csv")
# target_data = pd.read_csv("/mnt/Glycine_Pack.csv")
# target_data = pd.read_csv("/mnt/Sorghum_Pack.csv")
# target_data = pd.read_csv("D:\学姐project1\pythonProject1\data\Vitis_Pack.csv")
target_pssm = target_data.iloc[:, 1:-1].values
target_label = target_data.iloc[:, -1].values

source_train, source_val, source_train_label, source_val_label = train_test_split(
    source_pssm, source_label, test_size=0.3, random_state=42)
target_train, target_val, target_train_label, target_val_label = train_test_split(
    target_pssm, target_label, test_size=0.7, random_state=42)


class ProteinDataset(Dataset):
    def __init__(self, pssm, label):
        self.pssm = torch.tensor(pssm, dtype=torch.float32)
        self.label = torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.pssm)

    def __getitem__(self, idx):
        return self.pssm[idx], self.label[idx]


train_dataset = ProteinDataset(source_train, source_train_label)
test_dataset = ProteinDataset(target_val, target_val_label)
target_train_dataset = ProteinDataset(target_train, target_train_label)  # 用于生成伪标签

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
target_train_loader = DataLoader(target_train_dataset, batch_size=32, shuffle=False)


# 高斯核函数
def gaussian_kernel(x, y, sigma=1.0):
    x_size = x.size(0)
    y_size = y.size(0)
    dim = x.size(1)

    x = x.unsqueeze(1)  # (x_size, 1, dim)
    y = y.unsqueeze(0)  # (1, y_size, dim)

    tiled_x = x.expand(x_size, y_size, dim)
    tiled_y = y.expand(x_size, y_size, dim)

    kernel_input = torch.exp(-torch.sum((tiled_x - tiled_y) ** 2, dim=2) / (2 * sigma ** 2))
    return kernel_input


# 基于类别的深度核MMD损失函数
def dcwmmd_loss(source_features, target_features, source_labels, target_pseudo_labels,
                num_classes, beta=1.0, sigma=1.0):
    """
    计算基于类别的深度核MMD损失

    参数:
    source_features: 源域特征
    target_features: 目标域特征
    source_labels: 源域真实标签
    target_pseudo_labels: 目标域伪标签
    num_classes: 类别数量
    beta: 权衡参数
    sigma: 高斯核带宽

    返回:
    dcwmmd_loss: 基于类别的深度核MMD损失
    """
    device = source_features.device
    total_loss = 0.0
    valid_classes = 0

    for c in range(num_classes):
        # 获取源域中类别为c的特征
        src_c_mask = (source_labels == c)
        if not torch.any(src_c_mask):
            continue

        src_c_features = source_features[src_c_mask]

        # 获取目标域中伪标签为c的特征
        tgt_c_mask = (target_pseudo_labels == c)
        if not torch.any(tgt_c_mask):
            continue

        tgt_c_features = target_features[tgt_c_mask]

        n_s = src_c_features.size(0)
        n_t = tgt_c_features.size(0)

        # 计算类间距离项
        k_ss = gaussian_kernel(src_c_features, src_c_features, sigma)
        k_tt = gaussian_kernel(tgt_c_features, tgt_c_features, sigma)
        k_st = gaussian_kernel(src_c_features, tgt_c_features, sigma)

        inter_class = torch.mean(k_ss) + torch.mean(k_tt) - 2 * torch.mean(k_st)

        # 计算类内距离项
        if n_s > 1:
            intra_src = (torch.sum(k_ss) - torch.trace(k_ss)) / (n_s * (n_s - 1))
        else:
            intra_src = 0

        if n_t > 1:
            intra_tgt = (torch.sum(k_tt) - torch.trace(k_tt)) / (n_t * (n_t - 1))
        else:
            intra_tgt = 0

        intra_class = intra_src + intra_tgt

        # 该类别的DCWMMD损失
        # class_loss = inter_class - beta * intra_class
        # 该类别的DCWMMD损失 - 确保非负
        class_loss = torch.clamp(inter_class - beta * intra_class, min=0)
        total_loss += class_loss
        valid_classes += 1


    if valid_classes > 0:
        total_loss /= valid_classes

    return total_loss


# 自监督伪标签生成策略
def generate_pseudo_labels(model, target_loader, num_classes, device):
    """
    生成目标域的伪标签

    参数:
    model: 模型
    target_loader: 目标域数据加载器
    num_classes: 类别数量
    device: 设备

    返回:
    pseudo_labels: 伪标签
    """
    model.eval()
    all_features = []
    all_probs = []

    with torch.no_grad():
        for inputs, _ in target_loader:
            inputs = inputs.to(device).unsqueeze(1)
            features = model(inputs, return_features=True)
            # 先通过 cls_fc 层降维
            features = model.cls_fc(features)
            features = features.squeeze(1)  # 移除序列维度

            logits = model.cls_fc1(features)
            probs = F.softmax(logits, dim=1)

            all_features.append(features)
            all_probs.append(probs)

    all_features = torch.cat(all_features, dim=0)
    all_probs = torch.cat(all_probs, dim=0)

    # 计算每个类别的质心（加权K-means）
    centroids = torch.zeros(num_classes, all_features.size(1)).to(device)
    for c in range(num_classes):
        weights = all_probs[:, c]
        if torch.sum(weights) > 0:
            centroids[c] = torch.sum(weights.unsqueeze(1) * all_features, dim=0) / torch.sum(weights)

    # 计算余弦距离并分配伪标签
    cosine_sim = nn.CosineSimilarity(dim=1)
    pseudo_labels = []

    for features in all_features:
        similarities = cosine_sim(features.unsqueeze(0), centroids)
        _, label = torch.max(similarities, 0)
        pseudo_labels.append(label.item())

    pseudo_labels = torch.tensor(pseudo_labels).to(device)

    # 重新计算质心（迭代一次）
    new_centroids = torch.zeros_like(centroids)
    for c in range(num_classes):
        mask = (pseudo_labels == c)
        if torch.any(mask):
            new_centroids[c] = torch.mean(all_features[mask], dim=0)

    # 再次更新伪标签
    new_pseudo_labels = []
    for features in all_features:
        similarities = cosine_sim(features.unsqueeze(0), new_centroids)
        _, label = torch.max(similarities, 0)
        new_pseudo_labels.append(label.item())

    new_pseudo_labels = torch.tensor(new_pseudo_labels).to(device)

    return new_pseudo_labels


# 标签平滑交叉熵损失
def smooth_cross_entropy(logits, labels, alpha=0.1, num_classes=2):
    """
    标签平滑交叉熵损失

    参数:
    logits: 模型输出
    labels: 真实标签
    alpha: 平滑参数
    num_classes: 类别数量

    返回:
    平滑后的交叉熵损失
    """
    # 将标签转换为one-hot编码
    labels_onehot = F.one_hot(labels, num_classes).float()

    # 应用标签平滑
    smooth_labels = labels_onehot * (1 - alpha) + alpha / num_classes

    # 计算交叉熵损失
    log_probs = F.log_softmax(logits, dim=1)
    loss = -torch.sum(smooth_labels * log_probs, dim=1)
    return torch.mean(loss)


# 熵最小化损失
def entropy_loss(logits):
    """
    计算预测结果的熵

    参数:
    logits: 模型输出

    返回:
    熵损失
    """
    probs = F.softmax(logits, dim=1)
    log_probs = F.log_softmax(logits, dim=1)
    entropy = -torch.sum(probs * log_probs, dim=1)
    return torch.mean(entropy)


# 定义模型
class MambaModel(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand, num_classes):
        super(MambaModel, self).__init__()
        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.cls_fc = nn.Linear(d_model, 256)
        self.cls_fc1 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x, return_features=False):
        features = self.sharedNet(x)

        # 应用 cls_fc
        processed_features = self.cls_fc(features)
        processed_features = self.dropout(processed_features)

        if return_features:
            return features

        source_proxcy = processed_features
        source_proxcy = self.dropout(source_proxcy)
        features = self.dropout(features)
        CE = self.cls_fc1(source_proxcy)

        source_proxcy = torch.squeeze(source_proxcy, dim=1)
        CE = torch.squeeze(CE, dim=1)
        features = torch.squeeze(features, dim=1)

        return source_proxcy, CE, features


# 看输出的类别
num_classes = len(np.unique(target_label))
print(f"Number of classes: {num_classes}")

dim = source_pssm.shape[-1]
model = MambaModel(d_model=dim, d_state=16, d_conv=4, expand=2, num_classes=num_classes).to('cpu')

# 定义优化器
optimizer = torch.optim.SGD([
    {'params': model.sharedNet.parameters()},
    {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    {'params': model.cls_fc1.parameters(), 'lr': lr[1]},
], lr=lr[0], momentum=momentum, weight_decay=l2_decay)

best_accuracy = 0
n_epoch = 100
stop = 0
early_stop = 20
train_loss = []
val_loss = []

# 训练循环
for epoch in range(1, n_epoch + 1):
    # 生成伪标签
    pseudo_labels = generate_pseudo_labels(model, target_train_loader, num_classes, 'cpu')

    # 创建带有伪标签的数据加载器
    target_train_dataset_pseudo = torch.utils.data.TensorDataset(
        target_train_dataset.pssm, pseudo_labels.cpu())
    target_train_loader_pseudo = DataLoader(
        target_train_dataset_pseudo, batch_size=32, shuffle=True, drop_last=True)

    model.train()
    running_loss = 0.0
    total_samples = 0

    # 创建迭代器
    source_iter = iter(train_loader)
    target_iter = iter(target_train_loader_pseudo)

    for batch_idx in range(min(len(train_loader), len(target_train_loader_pseudo))):
        try:
            s_inputs, s_labels = next(source_iter)
            t_inputs, t_pseudo_labels = next(target_iter)
        except StopIteration:
            break

        s_inputs, s_labels = s_inputs.to("cpu"), s_labels.to("cpu")
        t_inputs, t_pseudo_labels = t_inputs.to("cpu"), t_pseudo_labels.to("cpu")

        batch_size = s_inputs.shape[0]
        total_samples += batch_size

        # 前向传播
        optimizer.zero_grad()

        # 获取源域和目标域的特征
        s_features = model(s_inputs.unsqueeze(1), return_features=True)
        s_features = model.cls_fc(s_features).squeeze(1)  # 降维并移除序列维度

        t_features = model(t_inputs.unsqueeze(1), return_features=True)
        t_features = model.cls_fc(t_features).squeeze(1)  # 降维并移除序列维度

        # 获取分类结果
        _, s_outputs, _ = model(s_inputs.unsqueeze(1))
        _, t_outputs, _ = model(t_inputs.unsqueeze(1))

        # 计算分类损失（使用标签平滑）
        cls_loss = smooth_cross_entropy(s_outputs, s_labels,
                                        smoothing_alpha, num_classes)

        # 计算DCWMMD损失
        dcwmmd_val = dcwmmd_loss(s_features, t_features, s_labels, t_pseudo_labels,
                                 num_classes, beta, sigma=1.0)

        # 计算熵最小化损失
        entropy_val = entropy_loss(t_outputs)

        # 总损失
        total_loss = cls_loss + omega1 * dcwmmd_val + omega2 * entropy_val

        # 反向传播
        total_loss.backward()
        optimizer.step()

        running_loss += total_loss.item() * batch_size

    epoch_train_loss = running_loss / total_samples
    train_loss.append(epoch_train_loss)
    print(f"Epoch {epoch}/{n_epoch}, Train Loss: {epoch_train_loss:.6f}")

    # 验证模型
    if epoch % 1 == 0 or epoch == n_epoch:
        model.eval()
        total, correct = 0, 0
        val_running_loss = 0.0
        total_val = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to("cpu"), labels.to("cpu")
                _, outputs, _ = model(inputs.unsqueeze(1))

                batch_size = inputs.shape[0]
                total_val += batch_size

                loss = smooth_cross_entropy(outputs, labels,
                                            smoothing_alpha, num_classes)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                val_running_loss += loss.item() * batch_size

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_running_loss / total_val
        acc = 100 * correct / total
        val_loss.append(epoch_val_loss)

        f1 = f1_score(all_labels, all_preds, average='binary') * 100
        precision = precision_score(all_labels, all_preds, average='binary') * 100
        recall = recall_score(all_labels, all_preds, average='binary') * 100
        mcc = matthews_corrcoef(all_labels, all_preds)

        print(f"Validation after Epoch {epoch}: Accuracy: {acc:.2f}%, "
              f"F1: {f1:.2f}%, Precision: {precision:.2f}%, Val Loss: {epoch_val_loss:.6f}")

        # 保存最佳模型
        if acc > best_accuracy:
            best_accuracy = acc
            stop = 0
            torch.save(model.state_dict(), "best_model.pth")
            print(f"New best model saved with accuracy: {acc:.2f}%")
            print(f"Validation after Epoch {epoch}: Accuracy: {acc:.2f}%, "
                  f"F1: {f1:.2f}%, Precision: {precision:.2f}%, Val Loss: {epoch_val_loss:.6f}, "
                  f"re:{recall:.2f}%, mcc:{mcc:.2f}")
        else:
            stop += 1

        if stop > early_stop:
            print("Early stopping triggered")
            break

# 最终测试
model.load_state_dict(torch.load("best_model.pth"))
model.eval()
total, correct = 0, 0
final_preds = []
final_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to("cpu"), labels.to("cpu")
        _, outputs, _ = model(inputs.unsqueeze(1))
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (labels == predicted).sum().item()
        final_preds.extend(predicted.cpu().numpy())
        final_labels.extend(labels.cpu().numpy())

acc = 100 * correct / total
final_f1 = f1_score(final_labels, final_preds, average='binary') * 100
final_precision = precision_score(final_labels, final_preds, average='binary') * 100
final_recall = recall_score(final_labels, final_preds, average='binary') * 100
final_mcc = matthews_corrcoef(final_labels, final_preds)

print(f"Final Test -> Accuracy: {acc:.2f}%, F1: {final_f1:.2f}%, "
      f"Precision: {final_precision:.2f}%, Recall: {final_recall:.2f}%, mcc: {final_mcc:.2f}")