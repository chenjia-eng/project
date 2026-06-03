# 使用源域训练集样本进行模型构建，并直接预测目标域测试集
import random

import math
import torch
import torch.nn as nn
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
# from zuizhong import Mamba


def set_seed(seed=42):
    """设置所有随机种子以确保结果可重现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 设置随机种子（推荐42，这是深度学习中的"宇宙答案"）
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
# 日志文件名按照程序运行时间设置model11.py
log_file_name = "ArabtoOryza.log"
# 记录正常的 print 信息
sys.stdout = Logger(log_file_name)
# 记录 traceback 异常信息
sys.stderr = Logger(log_file_name)

lr = [0.001, 0.01]
momentum = 0.9
l2_decay = 5e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 读取数据
# 经过 iFeature 中的 CKSSAP 编码后，输出数据是二维的，形式为 (行数, 列数)，即 (序列数量, 特征数量)。
# 对于深度学习模型，尤其是常见的全连接（Dense）层和卷积层，输入数据的形状通常为 (样本数量, 特征数量)，
# 而对于循环神经网络（RNN）等，输入形状通常为 (样本数量, 时间步长, 特征数量)。

source_data = pd.read_csv("/mnt/alll_data.csv")
source_pssm = source_data.iloc[:, 1:-1].values
source_label = source_data.iloc[:, -1].values

# target_data = pd.read_csv("/mnt/Oryza_Pack.csv")
# target_data = pd.read_csv("/mnt/Arab_Pack.csv")
# target_data = pd.read_csv("/mnt/Solanum_Pack.csv")
# target_data = pd.read_csv("/mnt/Oryza_Pack.csv")
# target_data = pd.read_csv("/mnt/Zea_Pack.csv")
target_data = pd.read_csv("/mnt/Vitis_Pack.csv")
# target_data = pd.read_csv("/mnt/Glycine_Pack.csv")
# target_data = pd.read_csv("/mnt/Triticum2.csv")
# target_data = pd.read_csv("/mnt/Sorghum_Pack.csv")
target_pssm = target_data.iloc[:, 1:-1].values
target_label = target_data.iloc[:, -1].values

source_train, source_val, source_train_label, source_val_label = train_test_split(source_pssm, source_label,
                                                                                  test_size=0.3, random_state=42)
target_train, target_val, target_train_label, target_val_label = train_test_split(target_pssm, target_label,
                                                                                  test_size=0.7, random_state=42)

class ProteinDataset(Dataset):
    def __init__(self, pssm, label):
        self.pssm = torch.tensor(pssm, dtype=torch.float32)
        self.label = torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.pssm)

    def __getitem__(self, idx):
        return self.pssm[idx], self.label[idx]

# 再转换成dataset
train_dataset = ProteinDataset(source_train, source_train_label) # 源域训练集0.7
test_dataset = ProteinDataset(target_val, target_val_label) # 目标域测试集0.7


train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# MMD损失函数
def mmd_loss(source_features, target_features, kernel_mul=2.0, kernel_num=5):
    # source_features = source_features.to("cuda")
    # target_features = target_features.to("cuda")
    # 确保批次大小一致
    min_batch_size = min(source_features.size(0), target_features.size(0))
    source_features = source_features[:min_batch_size]
    target_features = target_features[:min_batch_size]
    # 将4维特征转换为2维
    source_features = source_features.view(source_features.size(0), -1)
    target_features = target_features.view(target_features.size(0), -1)
    batch_size = source_features.size(0)
    total = torch.cat([source_features, target_features], dim=0)

    # 计算L2距离矩阵
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2_distance = ((total0 - total1) ** 2).sum(2)

    # 计算多核MMD
    bandwidth = torch.sum(L2_distance.data) / (total.size(0) ** 2 - total.size(0))
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    kernel_val = 0
    for bandwidth in bandwidth_list:
        kernel_val += torch.exp(-L2_distance / bandwidth)

    # 计算MMD
    XX = kernel_val[:batch_size, :batch_size]
    YY = kernel_val[batch_size:, batch_size:]
    XY = kernel_val[:batch_size, batch_size:]
    YX = kernel_val[batch_size:, :batch_size]

    loss = torch.mean(XX + YY - XY - YX)
    return loss


# 定义模型
class MambaModel(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand, num_classes):
        super(MambaModel, self).__init__()
        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.cls_fc = nn.Linear(d_model, 256)  # 添加线性层
        self.cls_fc1 = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(p=0.3)  # 例如，30% 的 dropout

    def forward(self, x, return_features=False):
        features = self.sharedNet(x)

        if return_features:
            return features

        source_proxcy = self.cls_fc(features)
        source_proxcy = self.dropout(source_proxcy)
        features = self.dropout(features)
        CE = self.cls_fc1(features)

        source_proxcy = torch.squeeze(source_proxcy, dim=1)
        CE = torch.squeeze(CE, dim=1)
        features = torch.squeeze(features, dim=1)

        return source_proxcy, CE, features


# 看输出的类别
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = len(np.unique(target_label))
print(f"Number of classes: {num_classes}")

dim = source_pssm.shape[-1]
# model = Mamba.TransferNet(d_model=dim, d_state=16,
#                    d_conv=4, expand=2,
#                    num_classes=num_classes).to("cuda")
model = MambaModel(d_model=dim, d_state=16, d_conv=4, expand=2, num_classes=num_classes).to(device)
# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss().to(device)
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.001)
# 确保所有模型参数都在GPU上
for param in model.parameters():
    if not param.is_cuda:
        param.data = param.data.to("cuda")


# optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=momentum, weight_decay=l2_decay)
optimizer = torch.optim.SGD([
    {'params': model.sharedNet.parameters()},
    {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    {'params': model.cls_fc1.parameters(), 'lr': lr[1]},

], lr=lr[0], momentum=momentum, weight_decay=l2_decay)


best_accuracy = 0  # 记录最佳准确率
n_epoch = 100

train_iter = iter(train_loader)
target_iter = iter(test_loader)
stop=0
early_stop=20
train_loss = []
val_loss = []
iterations_per_epoch = len(train_loader)
total_iterations = n_epoch * iterations_per_epoch
eval_interval = 1
# 创建数据加载器迭代器

for epoch in range(1, n_epoch + 1):
    running_loss = 0.0
    total_samples = 0
    model.train()


    for batch_idx, (s_inputs, s_labels) in enumerate(train_loader):
        iteration = (epoch-1) * iterations_per_epoch + batch_idx

        # 更新学习率（基于原始公式）
        # optimizer.param_groups[0]['lr'] = lr[0] / math.pow((1 + 10 * (iteration - 1) / total_iterations), 0.75)
        # optimizer.param_groups[1]['lr'] = lr[1] / math.pow((1 + 10 * (iteration - 1) / total_iterations), 0.75)

        try:
            # 获取下一个批次
            inputs, labels = next(target_iter)
        except StopIteration:
            # 如果数据加载器耗尽，重新创建迭代器
            target_iter = iter(test_loader)
            inputs, labels = next(target_iter)

        s_inputs, s_labels = s_inputs.to(device), s_labels.to(device)
        t_inputs, t_labels = inputs.to(device), labels.to(device)
        batch_size = inputs.shape[0]
        total_samples += batch_size

        # 前向传播
        optimizer.zero_grad()

        # 获取源域和目标域的特征
        source_features = model(s_inputs.unsqueeze(1), return_features=True)
        target_features = model(t_inputs.unsqueeze(1), return_features=True)

        _, outputs, _ = model(s_inputs.unsqueeze(1))

        # outputs = model(inputs)
        loss = criterion(outputs, s_labels)
        mmd_loss_value = mmd_loss(source_features, target_features)
        loss = loss + mmd_loss_value

    # 反向传播和优化
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * batch_size

    # epoch_train_loss = running_loss / len(train_loader)
    epoch_train_loss = running_loss / total_samples
    train_loss.append(epoch_train_loss)
    print(f"Epoch {epoch}/{n_epoch}, Train Loss: {epoch_train_loss:.6f}")

    # 验证模型
    if epoch % eval_interval == 0 or epoch == n_epoch-1:
        model.eval()
        total, correct = 0, 0
        val_running_loss = 0.0
        total_val = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                _, outputs, _ = model(inputs.unsqueeze(1))
                # outputs = model(inputs)
                batch_size = inputs.shape[0]
                total_val += batch_size

                # outputs = model(inputs)
                loss = criterion(outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                val_running_loss += loss.item() * batch_size
                all_preds.extend(predicted.cpu().numpy())
                # print("真实标签的唯一值:", np.unique(all_labels))
                all_labels.extend(labels.cpu().numpy())
                # print("预测标签的唯一值:", np.unique(all_preds))

        # 计算验证指标
        # epoch_val_loss = val_running_loss / len(test_loader)
        epoch_val_loss = val_running_loss / total_val
        acc = 100 * correct / total
        val_loss.append(epoch_val_loss)

        f1 = f1_score(all_labels, all_preds, average='binary') * 100  # 转为百分比形式
        precision = precision_score(all_labels, all_preds, average='binary') * 100
        recall = recall_score(all_labels, all_preds, average='binary') * 100
        mcc = matthews_corrcoef(all_labels, all_preds)

        # print(f"Validation after Epoch {epoch}: Accuracy: {acc:.2f}%, Val Loss: {epoch_val_loss:.6f}")
        print(f"Validation after Epoch {epoch}: Accuracy: {acc:.2f}%, "
              f"F1: {f1:.2f}%, Precision: {precision:.2f}%, Val Loss: {epoch_val_loss:.6f}")

        # 保存最佳模型
        if acc > best_accuracy:
            best_accuracy = acc
            stop=0
            # torch.save(model.state_dict(), "best_model.pth")
            print(f"New best model saved with accuracy: {acc:.2f}%")
            print(f"Validation after Epoch {epoch}: Accuracy: {acc:.2f}%, "
                  f"F1: {f1:.2f}%, Precision: {precision:.2f}%, Val Loss: {epoch_val_loss:.6f}, re:{recall:.2f}%, mcc:{mcc:.2f}")

        else:
            stop+=1
        if stop > early_stop:
            break


model.eval()
total, correct = 0, 0
final_preds = []
final_labels = []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        _, outputs, _ = model(inputs.unsqueeze(1))
        # outputs = model(inputs)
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
print(f"Final Test -> Accuracy: {acc:.2f}%, F1: {final_f1:.2f}%, Precision: {final_precision:.2f}%, Recall: {final_recall:.2f}%, mcc: {final_mcc:.2f}")

# plt.plot(train_loss, label='Training Loss')
# plt.title('Loss Curves')
# plt.xlabel('Epochs')
# plt.ylabel('Loss')
# plt.legend()
# # plt.grid(True)
# plt.show()
#
#
# plt.plot(val_loss, label='Validation Loss')
# plt.title('Loss Curves')
# plt.xlabel('Epochs')
# plt.ylabel('Loss')
# plt.legend()
# # plt.grid(True)
# plt.show()