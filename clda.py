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

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef
from mamba_ssm import Mamba

# 设置参数
lr = 0.001
momentum = 0.9
l2_decay = 5e-4

# 读取数据
source_data = pd.read_csv("/mnt/alll_data.csv")
source_pssm = source_data.iloc[:, 1:-1].values
source_label = source_data.iloc[:, -1].values

target_data = pd.read_csv("/mnt/Sorghum_Pack.csv")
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


alpha = 1.0
beta = 1.0
gamma = 1.0

train_dataset = ProteinDataset(source_train, source_train_label)
test_dataset = ProteinDataset(target_val, target_val_label)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, drop_last=True)


# 定义生成器G
class Generator(nn.Module):
    def __init__(self, input_dim, output_dim, seq_len):
        super(Generator, self).__init__()
        self.output_dim = output_dim
        self.seq_len = seq_len

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim * seq_len),
            nn.Tanh()
        )

    def forward(self, x):
        # 确保不修改输入
        x = x.clone() if x.requires_grad else x
        x = self.fc(x)
        return x.view(-1, self.seq_len, self.output_dim)


# 定义判别器D
class Discriminator(nn.Module):
    def __init__(self, input_dim, seq_len, num_classes):
        super(Discriminator, self).__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim

        self.feature_extractor = nn.Sequential(
            nn.Linear(seq_len * input_dim, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2)
        )

        self.domain_classifier = nn.Sequential(
            nn.Linear(256, 1)
        )

        self.label_classifier = nn.Sequential(
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # 确保输入是2D的 [batch_size, seq_len * input_dim]
        batch_size = x.shape[0]
        x = x.view(batch_size, -1)
        features = self.feature_extractor(x)
        domain_output = self.domain_classifier(features)
        label_output = self.label_classifier(features)
        return domain_output, label_output


# 定义特征提取器F
class MambaModel(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand):
        super(MambaModel, self).__init__()
        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        # 输入应该是 [batch_size, seq_len, d_model]
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # 添加seq_len维度
        features = self.sharedNet(x)
        return features


# 定义分类器
class Classifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(Classifier, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.fc(x)


# 定义MLP差异函数
class DiscrepancyMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(DiscrepancyMLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        return self.mlp(x)


# 定义CLDA模型
class CLDAModel(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand, num_classes, seq_len, noise_dim=256):
        super(CLDAModel, self).__init__()
        self.F = MambaModel(d_model, d_state, d_conv, expand)
        self.G = Generator(d_model + num_classes + noise_dim, d_model, seq_len)
        self.D = Discriminator(d_model, seq_len, num_classes)
        self.C_S = Classifier(d_model, num_classes)
        self.C_T = Classifier(d_model, num_classes)
        self.MLP = DiscrepancyMLP(num_classes, 128)

        self.d_model = d_model
        self.num_classes = num_classes
        self.noise_dim = noise_dim
        self.seq_len = seq_len

    def forward(self, x, domain='source', return_features=False):
        # 确保输入有正确的形状 [batch_size, seq_len, d_model]
        if len(x.shape) == 2:
            x = x.unsqueeze(1)

        features = self.F(x)

        if return_features:
            return features

        # 全局平均池化
        features = features.mean(dim=1)

        if domain == 'source':
            return self.C_S(features), self.C_T(features)
        else:
            return self.C_T(features)


# 看输出的类别
num_classes = len(np.unique(target_label))
print(f"Number of classes: {num_classes}")

dim = source_pssm.shape[-1]
print(f'dim:{dim}')
seq_len = 1

model = CLDAModel(d_model=dim, d_state=16, d_conv=4, expand=2,
                  num_classes=num_classes, seq_len=seq_len).to('cuda')

# 定义损失函数和优化器
criterion_ce = nn.CrossEntropyLoss()
criterion_bce = nn.BCEWithLogitsLoss()

# 为不同模块创建独立的参数组
optimizer_F = optim.SGD([
    {'params': model.F.parameters()},
    {'params': model.C_S.parameters()},
    {'params': model.C_T.parameters()},
    {'params': model.MLP.parameters()}
], lr=lr, momentum=momentum, weight_decay=l2_decay)

optimizer_G = optim.Adam(model.G.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = optim.Adam(model.D.parameters(), lr=0.0002, betas=(0.5, 0.999))

best_accuracy = 0
n_epoch = 100
noise_dim = 256
early_stop = 20
stop = 0

# 禁用异常检测以提高性能（如果需要调试可以启用）
torch.autograd.set_detect_anomaly(False)

for epoch in range(1, n_epoch + 1):
    model.train()

    # 创建数据加载器迭代器
    source_iter = iter(train_loader)
    target_iter = iter(test_loader)

    total_loss_D = 0
    total_loss_G = 0
    total_loss_F = 0

    for batch_idx in range(len(train_loader)):
        try:
            s_inputs, s_labels = next(source_iter)
            t_inputs, _ = next(target_iter)
        except StopIteration:
            source_iter = iter(train_loader)
            target_iter = iter(test_loader)
            s_inputs, s_labels = next(source_iter)
            t_inputs, _ = next(target_iter)

        batch_size = s_inputs.size(0)
        s_inputs, s_labels = s_inputs.to("cuda"), s_labels.to("cuda")
        t_inputs = t_inputs.to("cuda")

        # 准备噪声和标签
        z = torch.randn(batch_size, noise_dim).to("cuda")
        s_onehot = torch.zeros(batch_size, num_classes).to("cuda")
        s_onehot.scatter_(1, s_labels.unsqueeze(1), 1)

        # --------------------------
        # 1. 训练判别器D
        # --------------------------
        optimizer_D.zero_grad()
        optimizer_G.zero_grad()
        optimizer_F.zero_grad()

        # 提取特征
        with torch.no_grad():
            s_features = model.F(s_inputs.unsqueeze(1))
            s_features = s_features.mean(dim=1)
            t_features = model.F(t_inputs.unsqueeze(1))
            t_features = t_features.mean(dim=1)

        # 生成样本（使用detach避免影响生成器）
        s_g_input = torch.cat([s_features, s_onehot, z], dim=1)
        t_g_input = torch.cat([t_features, s_onehot, z], dim=1)

        with torch.no_grad():
            s_recon = model.G(s_g_input)
            t_recon = model.G(t_g_input)

        # 真实样本
        real_domain_out, real_label_out = model.D(s_inputs.unsqueeze(1))
        real_domain_loss = criterion_bce(real_domain_out, torch.ones_like(real_domain_out))
        real_label_loss = criterion_ce(real_label_out, s_labels)

        # 生成样本（使用detach）
        fake_s_domain_out, fake_s_label_out = model.D(s_recon.detach())
        fake_s_domain_loss = criterion_bce(fake_s_domain_out, torch.zeros_like(fake_s_domain_out))

        fake_t_domain_out, _ = model.D(t_recon.detach())
        fake_t_domain_loss = criterion_bce(fake_t_domain_out, torch.zeros_like(fake_t_domain_out))

        L_D = real_label_loss + real_domain_loss + fake_s_domain_loss + fake_t_domain_loss
        L_D.backward()
        optimizer_D.step()

        total_loss_D += L_D.item()

        # --------------------------
        # 2. 训练生成器G
        # --------------------------
        optimizer_G.zero_grad()
        optimizer_F.zero_grad()

        # 重新生成样本（这次需要梯度）
        s_recon = model.G(s_g_input)
        t_recon = model.G(t_g_input)

        fake_s_domain_out, fake_s_label_out = model.D(s_recon)
        fake_t_domain_out, _ = model.D(t_recon)

        L_G = criterion_ce(fake_s_label_out, s_labels) + \
              criterion_bce(fake_s_domain_out, torch.ones_like(fake_s_domain_out)) + \
              criterion_bce(fake_t_domain_out, torch.ones_like(fake_t_domain_out))

        L_G.backward()
        optimizer_G.step()

        total_loss_G += L_G.item()

        # --------------------------
        # 3. 训练特征提取器F和分类器
        # --------------------------
        optimizer_F.zero_grad()
        optimizer_G.zero_grad()

        # 重新提取特征（这次需要梯度）
        s_features = model.F(s_inputs.unsqueeze(1))
        s_features = s_features.mean(dim=1)
        t_features = model.F(t_inputs.unsqueeze(1))
        t_features = t_features.mean(dim=1)

        # 源域分类损失
        s_pred_s, s_pred_t = model(s_inputs.unsqueeze(1), 'source')
        L_C_S = criterion_ce(s_pred_s, s_labels)

        # 目标域熵最小化损失
        t_pred = model(t_inputs.unsqueeze(1), 'target')
        t_probs = torch.softmax(t_pred, dim=1)
        H = -torch.sum(t_probs * torch.log(t_probs + 1e-8), dim=1)
        L_H_T = torch.mean(H)

        # 重新生成样本用于对抗损失
        s_g_input = torch.cat([s_features, s_onehot, z], dim=1)
        t_g_input = torch.cat([t_features, s_onehot, z], dim=1)
        s_recon = model.G(s_g_input)
        t_recon = model.G(t_g_input)

        # 对抗损失
        _, fake_s_label_out = model.D(s_recon)
        L_class_source = criterion_ce(fake_s_label_out, s_labels)

        fake_t_domain_out, _ = model.D(t_recon)
        L_F_adv = criterion_bce(fake_t_domain_out, torch.ones_like(fake_t_domain_out))

        # 分类器差异损失
        discrepancy = model.MLP(s_pred_t)
        L_discrepancy = torch.mean((s_pred_s - s_pred_t - discrepancy) ** 2)

        # 总损失
        L_F = L_C_S + alpha * L_class_source + beta * L_F_adv + gamma * L_H_T + L_discrepancy
        L_F.backward()
        optimizer_F.step()

        total_loss_F += L_F.item()

        # 清理缓存
        if batch_idx % 10 == 0:
            torch.cuda.empty_cache()

    # 验证模型
    if epoch % 1 == 0:
        model.eval()
        total, correct = 0, 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to("cuda"), labels.to("cuda")
                outputs = model(inputs.unsqueeze(1), 'target')
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = 100 * correct / total
        f1 = f1_score(all_labels, all_preds, average='binary') * 100
        precision = precision_score(all_labels, all_preds, average='binary') * 100
        recall = recall_score(all_labels, all_preds, average='binary') * 100
        mcc = matthews_corrcoef(all_labels, all_preds)

        print(f"Epoch {epoch}: D_loss: {total_loss_D / len(train_loader):.4f}, "
              f"G_loss: {total_loss_G / len(train_loader):.4f}, "
              f"F_loss: {total_loss_F / len(train_loader):.4f}")
        print(f"  Accuracy: {acc:.2f}%, F1: {f1:.2f}%, Precision: {precision:.2f}%, "
              f"Recall: {recall:.2f}%, MCC: {mcc:.2f}")

        # 保存最佳模型
        if acc > best_accuracy:
            best_accuracy = acc
            stop = 0
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  New best model saved with accuracy: {acc:.2f}%")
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
        inputs, labels = inputs.to("cuda"), labels.to("cuda")
        outputs = model(inputs.unsqueeze(1), 'target')
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        final_preds.extend(predicted.cpu().numpy())
        final_labels.extend(labels.cpu().numpy())

acc = 100 * correct / total
final_f1 = f1_score(final_labels, final_preds, average='binary') * 100
final_precision = precision_score(final_labels, final_preds, average='binary') * 100
final_recall = recall_score(final_labels, final_preds, average='binary') * 100
final_mcc = matthews_corrcoef(final_labels, final_preds)

print("\n" + "=" * 60)
print(f"Final Test Results:")
print(f"  Accuracy: {acc:.2f}%")
print(f"  F1 Score: {final_f1:.2f}%")
print(f"  Precision: {final_precision:.2f}%")
print(f"  Recall: {final_recall:.2f}%")
print(f"  MCC: {final_mcc:.2f}")
print("=" * 60)
# def set_seed(seed=42):
#     """设置所有随机种子以确保结果可重现"""
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#
#
# # 设置随机种子（推荐42，这是深度学习中的"宇宙答案"）
# set_seed(42)
#
#
# class Logger(object):
#     def __init__(self, file_name="Default.log", stream=sys.stdout):
#         self.terminal = stream
#         self.log = open(file_name, "a")
#
#     def write(self, message):
#         self.terminal.write(message)
#         self.log.write(message)
#
#     def flush(self):
#         pass
#
#
# log_path = './Logs/'
# if not os.path.exists(log_path):
#     os.makedirs(log_path)
# # 日志文件名按照程序运行时间设置model11.py
# log_file_name = "ArabtoOryza.log"
# # 记录正常的 print 信息
# sys.stdout = Logger(log_file_name)
# # 记录 traceback 异常信息
# sys.stderr = Logger(log_file_name)

# lr = 0.001
# momentum = 0.9
# l2_decay = 5e-4
#
# # 读取数据
# # 经过 iFeature 中的 CKSSAP 编码后，输出数据是二维的，形式为 (行数, 列数)，即 (序列数量, 特征数量)。
# # 对于深度学习模型，尤其是常见的全连接（Dense）层和卷积层，输入数据的形状通常为 (样本数量, 特征数量)，
# # 而对于循环神经网络（RNN）等，输入形状通常为 (样本数量, 时间步长, 特征数量)。
#
#
# source_data = pd.read_csv("/mnt/alll_data.csv")
# source_pssm = source_data.iloc[:, 1:-1].values
# source_label = source_data.iloc[:, -1].values
#
#
# # target_data = pd.read_csv("/mnt/Zea_Pack.csv")
# # target_data = pd.read_csv("/mnt/Vitis_Pack.csv")
# # target_data = pd.read_csv("/mnt/Glycine_Pack.csv")
# target_data = pd.read_csv("/mnt/Sorghum_Pack.csv")
# # target_data = pd.read_csv("/mnt/Triticum2.csv")
# target_pssm = target_data.iloc[:, 1:-1].values
# target_label = target_data.iloc[:, -1].values
#
# source_train, source_val, source_train_label, source_val_label = train_test_split(source_pssm, source_label,
#                                                                                   test_size=0.3, random_state=42)
# target_train, target_val, target_train_label, target_val_label = train_test_split(target_pssm, target_label,
#                                                                                   test_size=0.7, random_state=42)
#
#
# class ProteinDataset(Dataset):
#     def __init__(self, pssm, label):
#         self.pssm = torch.tensor(pssm, dtype=torch.float32)
#         self.label = torch.tensor(label, dtype=torch.long)
#
#     def __len__(self):
#         return len(self.pssm)
#
#     def __getitem__(self, idx):
#         return self.pssm[idx], self.label[idx]
#
# alpha = 1.0  # L_class,source的权重
# beta = 1.0   # L_F_adv的权重
# gamma = 1.0  # L_H^T的权重
#
# # 再转换成dataset
# train_dataset = ProteinDataset(source_train, source_train_label)  # 源域训练集0.7
# test_dataset = ProteinDataset(target_val, target_val_label)  # 目标域测试集0.7
#
# train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
# test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, drop_last=True)
#
#
# # 定义生成器G (TCNN结构)
# class Generator(nn.Module):
#     def __init__(self, input_dim, output_dim, seq_len):
#         super(Generator, self).__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(input_dim, 512),
#             nn.ReLU(),
#             nn.Linear(512, 256),
#             nn.ReLU(),
#             nn.Linear(256, output_dim * seq_len),
#             nn.Tanh()
#         )
#         self.output_dim = output_dim
#         self.seq_len = seq_len
#
#     def forward(self, x):
#         x = self.fc(x)
#         return x.view(-1, self.seq_len, self.output_dim)
#
#
# # 定义判别器D
# class Discriminator(nn.Module):
#     def __init__(self, input_dim, seq_len, num_classes):
#         super(Discriminator, self).__init__()
#         self.seq_len = seq_len
#         self.input_dim = input_dim
#
#         self.feature_extractor = nn.Sequential(
#             nn.Linear(input_dim, 1024),
#             nn.LeakyReLU(0.2),
#             nn.Linear(1024, 512),
#             nn.LeakyReLU(0.2),
#             nn.Linear(512, 256),
#             nn.LeakyReLU(0.2)
#         )
#
#         # 数据来源判别（二分类）
#         self.domain_classifier = nn.Sequential(
#             nn.Linear(256, 1)
#             # nn.Sigmoid()
#         )
#
#         # 类别分类器（多分类）
#         self.label_classifier = nn.Sequential(
#             nn.Linear(256, num_classes)
#             # nn.Softmax(dim=1)
#         )
#
#     def forward(self, x):
#         x = x.view(-1, self.seq_len * self.input_dim)
#         features = self.feature_extractor(x)
#         domain_output = self.domain_classifier(features)
#         label_output = self.label_classifier(features)
#         return domain_output, label_output
#
#
# # 定义特征提取器F (Mamba模型)
# class MambaModel(nn.Module):
#     def __init__(self, d_model, d_state, d_conv, expand):
#         super(MambaModel, self).__init__()
#         self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
#
#     def forward(self, x):
#         # print(f"Input shape before Mamba: {x.shape}")  # 应该是 [batch_size, seq_len, feature_dim]
#         features = self.sharedNet(x)
#         # print(f"Output shape from Mamba: {features.shape}")  # 添加这行
#         return features
#
#
# # 定义分类器
# class Classifier(nn.Module):
#     def __init__(self, input_dim, num_classes):
#         super(Classifier, self).__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(input_dim, 256),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(256, num_classes)
#         )
#
#     def forward(self, x):
#         a = self.fc(x)
#         a = a.squeeze(1)
#         # print(a.shape)
#         return self.fc(x)
#
#
# # 定义MLP差异函数
# class DiscrepancyMLP(nn.Module):
#     def __init__(self, input_dim, hidden_dim):
#         super(DiscrepancyMLP, self).__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, input_dim)
#         )
#
#     def forward(self, x):
#         return self.mlp(x)
#
#
# # 定义CLDA模型
# class CLDAModel(nn.Module):
#     def __init__(self, d_model, d_state, d_conv, expand, num_classes, seq_len, noise_dim=256):
#         super(CLDAModel, self).__init__()
#         self.F = MambaModel(d_model, d_state, d_conv, expand)  # 特征提取器
#         self.G = Generator(d_model + num_classes + noise_dim, d_model, seq_len)  # 生成器
#         self.D = Discriminator(d_model, seq_len, num_classes)  # 判别器
#         self.C_S = Classifier(d_model, num_classes)  # 源域分类器
#         self.C_T = Classifier(d_model, num_classes)  # 目标域分类器
#         self.MLP = DiscrepancyMLP(num_classes, 128)  # 差异函数
#
#         self.d_model = d_model
#         self.num_classes = num_classes
#         self.noise_dim = noise_dim
#         self.seq_len = seq_len
#
#     def forward(self, x, domain='source', return_features=False):
#         # x= x.unsqueeze(1)
#         # print(f" shape before Mamba: {x.shape}")
#         features = self.F(x)
#
#         if return_features:
#             return features
#
#             # 全局平均池化，将 [batch_size, seq_len, d_model] 变为 [batch_size, d_model]
#         features = features.mean(dim=1)
#
#
#         if domain == 'source':
#             return self.C_S(features), self.C_T(features)
#         else:
#             return self.C_T(features)
#
#
# # 看输出的类别
# num_classes = len(np.unique(target_label))
# print(f"Number of classes: {num_classes}")
#
# dim = source_pssm.shape[-1]
# print(f'dim:{dim}')
# # seq_len = source_pssm.shape[1]
# seq_len=1
# # print(f'seq_len: {seq_len}')
#
# model = CLDAModel(d_model=dim, d_state=16, d_conv=4, expand=2, num_classes=num_classes, seq_len=seq_len).to('cuda')
# # 定义损失函数和优化器
# criterion_ce = nn.CrossEntropyLoss()
# criterion_bce = nn.BCEWithLogitsLoss()
#
#
# optimizer_F = optim.SGD([
#     {'params': model.F.parameters()},
#     {'params': model.C_S.parameters()},
#     {'params': model.C_T.parameters()},
#     {'params': model.MLP.parameters()}
# ], lr=lr, momentum=momentum, weight_decay=l2_decay)
#
# # optimizer = model.get_optimizer(.)
# optimizer_G = optim.Adam(model.G.parameters(), lr=0.0002, betas=(0.5, 0.999))
# optimizer_D = optim.Adam(model.D.parameters(), lr=0.0002, betas=(0.5, 0.999))
#
# best_accuracy = 0  # 记录最佳准确率
# n_epoch = 100
# noise_dim = 256  # 噪声维度
#
# train_iter = iter(train_loader)
# target_iter = iter(test_loader)
# stop = 0
# early_stop = 20
# train_loss = []
# val_loss = []
# iterations_per_epoch = len(train_loader)
# total_iterations = n_epoch * iterations_per_epoch
# eval_interval = 1
#
# # 启用异常检测以帮助定位问题
# torch.autograd.set_detect_anomaly(True)
#
# # 创建数据加载器迭代器
# import torch.nn.functional as F
# for epoch in range(1, n_epoch + 1):
#     running_loss = 0.0
#     total_samples = 0
#     model.train()
#
#     # 创建数据加载器迭代器
#     source_iter = iter(train_loader)
#     target_iter = iter(test_loader)
#
#     for batch_idx in range(len(train_loader)):
#         try:
#             # 获取源域和目标域批次数据
#             s_inputs, s_labels = next(source_iter)
#             t_inputs, _ = next(target_iter)
#         except StopIteration:
#             # 如果数据加载器耗尽，重新创建迭代器
#             source_iter = iter(train_loader)
#             target_iter = iter(test_loader)
#             s_inputs, s_labels = next(source_iter)
#             t_inputs, _ = next(target_iter)
#
#         # 移动到GPU
#         s_inputs, s_labels = s_inputs.to("cuda"), s_labels.to("cuda")
#         t_inputs = t_inputs.to("cuda")
#         # print("s_inputs", s_inputs.shape)
#         # print(f"s_labels: {s_labels}")
#         # print(f"s_labels shape: {s_labels.shape}")
#         # print(f"s_labels dtype: {s_labels.dtype}")
#
#         # 准备噪声和标签
#         batch_size = s_inputs.size(0)
#         z = torch.randn(batch_size, noise_dim).to("cuda")
#         s_onehot = torch.zeros(batch_size, num_classes).to("cuda")
#         s_onehot.scatter_(1, s_labels.unsqueeze(1), 1)
#
#         # 提取特征后添加全局平均池化
#         s_features = model.F(s_inputs.unsqueeze(1))
#         s_features = s_features.mean(dim=1)  # 从 [batch_size, seq_len, d_model] 变为 [batch_size, d_model]
#
#         t_features = model.F(t_inputs.unsqueeze(1))
#         t_features = t_features.mean(dim=1)  # 从 [batch_size, seq_len, d_model] 变为 [batch_size, d_model]
#
#         # 现在所有张量都是2D，可以在dim=1上拼接
#         s_g_input = torch.cat([s_features, s_onehot, z], dim=1)
#         t_g_input = torch.cat([t_features, s_onehot, z], dim=1)
#         # 准备生成器输入
#
#
#         # 生成样本
#         s_recon = model.G(s_g_input)
#         t_recon = model.G(t_g_input)
#
#         # 训练判别器D
#         optimizer_D.zero_grad()
#
#
#         # 真实样本
#         real_domain_out, real_label_out = model.D(s_inputs)
#         real_domain_loss = criterion_bce(real_domain_out, torch.ones_like(real_domain_out))
#         real_label_loss = criterion_ce(real_label_out, s_labels)
#
#         # 生成样本
#         fake_s_domain_out, fake_s_label_out = model.D(s_recon.detach())
#         fake_s_domain_loss = criterion_bce(fake_s_domain_out, torch.zeros_like(fake_s_domain_out))
#
#         fake_t_domain_out, _ = model.D(t_recon.detach())
#         fake_t_domain_loss = criterion_bce(fake_t_domain_out, torch.zeros_like(fake_t_domain_out))
#
#         # 判别器总损失
#         L_D = real_label_loss + real_domain_loss + fake_s_domain_loss + fake_t_domain_loss
#         L_D.backward(retain_graph=True)
#         # 在每个.backward()调用后，添加：
#         # torch.cuda.empty_cache()
#         optimizer_D.step()
#
#         # 清除计算图
#         # del L_D, real_domain_out, real_label_out, fake_s_domain_out, fake_s_label_out, fake_t_domain_out
#
#         # 训练生成器G
#         optimizer_G.zero_grad()
#
#         fake_s_domain_out, fake_s_label_out = model.D(s_recon)
#         fake_t_domain_out, _ = model.D(t_recon)
#
#         L_G = criterion_ce(fake_s_label_out, s_labels) + \
#               criterion_bce(fake_s_domain_out, torch.ones_like(fake_s_domain_out)) + \
#               criterion_bce(fake_t_domain_out, torch.ones_like(fake_t_domain_out))
#         s_labels = s_labels.long()
#
#         L_G.backward(retain_graph=True)
#         # 在每个.backward()调用后，添加：
#         # torch.cuda.empty_cache()
#         optimizer_G.step()
#
#         # 清除计算图
#         # del L_G, real_domain_out, real_label_out, fake_s_domain_out, fake_s_label_out, fake_t_domain_out
#
#         # 训练特征提取器F和分类器C_S, C_T
#         optimizer_F.zero_grad()
#
#         # 源域分类损失
#         s_pred_s, s_pred_t = model(s_inputs.unsqueeze(1), 'source')
#         L_C_S = criterion_ce(s_pred_s, s_labels)
#         # print(f"s_pred_s shape: {s_pred_s.shape}")
#
#         # 目标域熵最小化损失
#         t_pred = model(t_inputs.unsqueeze(1), 'target')
#         # 使用softmax计算概率分布
#         t_probs = F.softmax(t_pred, dim=1)
#         # 计算熵
#         H = -torch.sum(t_probs * torch.log(t_probs + 1e-8), dim=1)
#         # H = -torch.sum(t_pred * torch.log(t_pred + 1e-8), dim=1)
#         L_H_T = torch.mean(H)
#
#         # 对抗损失
#         _, fake_s_label_out = model.D(s_recon)
#         L_class_source = criterion_ce(fake_s_label_out, s_labels)
#
#         fake_t_domain_out, _ = model.D(t_recon)
#         L_F_adv = criterion_bce(fake_t_domain_out, torch.ones_like(fake_t_domain_out))
#
#         # 分类器差异损失
#         discrepancy = model.MLP(s_pred_t)
#         L_discrepancy = torch.mean((s_pred_s - s_pred_t - discrepancy) ** 2)
#
#         # 总损失
#         L_F = L_C_S + alpha * L_class_source + beta * L_F_adv + gamma * L_H_T + L_discrepancy
#         L_F.backward()
#         # 在每个.backward()调用后，添加：
#         # torch.cuda.empty_cache()
#         optimizer_F.step()
#
#         torch.cuda.empty_cache()
#
#     # 验证模型
#     if epoch % 1 == 0:
#         model.eval()
#         total, correct = 0, 0
#         all_preds = []
#         all_labels = []
#         with torch.no_grad():
#             for inputs, labels in test_loader:
#                 inputs, labels = inputs.to("cuda"), labels.to("cuda")
#                 outputs = model(inputs.unsqueeze(1), 'target')
#                 _, predicted = torch.max(outputs.data, 1)
#                 total += labels.size(0)
#                 correct += (predicted == labels).sum().item()
#                 all_preds.extend(predicted.cpu().numpy())
#                 all_labels.extend(labels.cpu().numpy())
#
#         acc = 100 * correct / total
#         f1 = f1_score(all_labels, all_preds, average='binary') * 100
#         precision = precision_score(all_labels, all_preds, average='binary') * 100
#         recall = recall_score(all_labels, all_preds, average='binary') * 100
#         mcc = matthews_corrcoef(all_labels, all_preds)
#
#         print(
#             f"Epoch {epoch}: Accuracy: {acc:.2f}%, F1: {f1:.2f}%, Precision: {precision:.2f}%, Recall: {recall:.2f}%, MCC: {mcc:.2f}")
#
#         # 保存最佳模型
#         if acc > best_accuracy:
#             best_accuracy = acc
#             stop = 0
#             torch.save(model.state_dict(), "best_model.pth")
#             print(f"New best model saved with accuracy: {acc:.2f}%")
#         else:
#             stop += 1
#
#         if stop > early_stop:
#             print("Early stopping triggered")
#             break
#
#
# # 最终测试
# model.eval()
# total, correct = 0, 0
# final_preds = []
# final_labels = []
# with torch.no_grad():
#     for inputs, labels in test_loader:
#         inputs, labels = inputs.to("cuda"), labels.to("cuda")
#         outputs = model(inputs.unsqueeze(1), 'target')
#         _, predicted = torch.max(outputs.data, 1)
#         total += labels.size(0)
#         correct += (labels == predicted).sum().item()
#         final_preds.extend(predicted.cpu().numpy())
#         final_labels.extend(labels.cpu().numpy())
#
# acc = 100 * correct / total
# final_f1 = f1_score(final_labels, final_preds, average='binary') * 100
# final_precision = precision_score(final_labels, final_preds, average='binary') * 100
# final_recall = recall_score(final_labels, final_preds, average='binary') * 100
# final_mcc = matthews_corrcoef(final_labels, final_preds)
# print(f"Final Test -> Accuracy: {acc:.2f}%, F1: {final_f1:.2f}%, "
#       f"Precision: {final_precision:.2f}%, Recall: {final_recall:.2f}%, MCC: {final_mcc:.2f}")