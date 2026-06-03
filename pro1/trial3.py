# # 使用混合的数据集（源域+目标域的训练集）来训练，并在目标域的测试集上进行预测
import random

import math
import numpy as np
import pandas as pd
import torch
from mamba_ssm import Mamba
import torch.nn as nn
from sklearn.model_selection import train_test_split
import os
import sys

from torch import optim
from torch.utils.data import Dataset, DataLoader

from 其他模型和不同编码方式.编码方式.one import util

lr = [0.001, 0.01]
momentum = 0.9
l2_decay = 5e-4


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
        self.log = open(file_name, "w")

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



source_data = pd.read_csv("/mnt/Arab_Pack.csv")
source_pssm = source_data.iloc[:, 1:-1]
source_label = source_data.iloc[:, -1]

target_data = pd.read_csv("/mnt/Oryza_Pack.csv")
target_pssm = target_data.iloc[:, 1:-1]
target_label = target_data.iloc[:, -1]

source_train, source_val, source_train_label, source_val_label = train_test_split(source_pssm, source_label,
                                                                                  test_size=0.3, random_state=42)
target_train, target_val, target_train_label, target_val_label = train_test_split(target_pssm, target_label,
                                                                                  test_size=0.7, random_state=42)

# 把Arab 的训练集和 Oryza 的训练集混合作为训练集，再用Oryza的测试集作为目标预测

#
# source_train_pssm, source_test_pssm, source_train_label, source_test_label = train_test_split(source_pssm,source_label,test_size=0.3, random_state=300)
# target_train_pssm, target_test_pssm, target_train_label, target_test_label = train_test_split(target_pssm,target_label,test_size=0.7, random_state=300)

# 合并成新的训练集,pd.concat() 只接受 Pandas 的 Series 或 DataFrame 对象。
source_train_pssm = pd.concat([source_train, target_train], axis=0)
source_train_label = pd.concat([source_train_label, target_train_label], axis=0)

# 要先将 DataFrame 转换为 NumPy 数组或直接提取其值。可以使用 to_numpy() 方法，或者使用 values 属性
class ProteinDataset(Dataset):
    def __init__(self, pssm, label):
        self.pssm =torch.tensor(pssm.values, dtype=torch.float32)
        self.label = torch.tensor(label.values, dtype=torch.long)

    def __len__(self):
        return len(self.pssm)

    def __getitem__(self, idx):
        return self.pssm[idx], self.label[idx]



source_train_dataset = ProteinDataset(source_train_pssm, source_train_label)
train_dataloader = DataLoader(source_train_dataset, batch_size=32, shuffle=True)


target_test_dataset = ProteinDataset(target_val, target_val_label)
test_dataloader = DataLoader(target_test_dataset, batch_size=32, shuffle=True)

# 定义模型
class MambaModel(nn.Module):

    def __init__(self, d_model, d_state, d_conv, expand, num_classes):
        super(MambaModel, self).__init__()

        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.cls_fc = nn.Linear(d_model, 256)  # 添加线性层
        self.cls_fc1 = nn.Linear(d_model, num_classes)

    def forward(self, source):
        # print("Input1 shape:", source.shape)
        source = self.sharedNet(source)

        source_proxcy = self.cls_fc(source)

        CE = self.cls_fc1(source)
        source_proxcy = torch.squeeze(source_proxcy, dim=1)
        CE = torch.squeeze(CE, dim=1)
        return CE

# 看输出的类别
num_classes = len(np.unique(target_label))
print(f"Number of classes: {num_classes}")

dim = source_pssm.shape[-1]
model = MambaModel(d_model=dim, d_state=16,
                   d_conv=4, expand=2,
                   num_classes=num_classes).to("cuda")

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# optimizer = optim.SGD(
#     model.parameters(),
#     lr=0.01,           # SGD 通常需要比 Adam 更大的初始学习率
#     momentum=0.9,       # 动量加速收敛并减少震荡
#     weight_decay=1e-4   # 正则化防止过拟合
# )
optimizer = torch.optim.SGD([
    {'params': model.sharedNet.parameters()},
    {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    {'params': model.cls_fc1.parameters(), 'lr': lr[1]},

], lr=lr[0], momentum=momentum, weight_decay=l2_decay)


# 设置迭代次数
total_iterations = 800  # 总迭代次数
n_epoch = 100
log_interval = 10  # 每100次迭代打印一次日志
eval_interval = 50  # 每500次迭代评估一次模型
best_accuracy = 0  # 记录最佳准确率
train_iter = iter(train_dataloader)
stop=0




# # 创建数据加载器迭代器


# 训练循环 - 基于迭代次数
for iteration in range(1, total_iterations + 1):
    model.train()
    optimizer.param_groups[0]['lr'] = lr[0] / math.pow((1 + 10 * (iteration - 1) / (total_iterations)), 0.75)
    optimizer.param_groups[1]['lr'] = lr[1] / math.pow((1 + 10 * (iteration - 1) / (total_iterations)), 0.75)

    try:
        # 获取下一个批次
        inputs, labels = next(train_iter)
    except StopIteration:
        # 如果数据加载器耗尽，重新创建迭代器
        train_iter = iter(train_dataloader)
        inputs, labels = next(train_iter)

    inputs, labels = inputs.to("cuda"), labels.to("cuda")

    # 前向传播
    optimizer.zero_grad()
    outputs = model(inputs.unsqueeze(1))
    loss = criterion(outputs, labels)

    # 反向传播和优化
    loss.backward()
    optimizer.step()

    # 打印训练日志
    if iteration % log_interval == 0:
        print(f"Iteration {iteration}/{total_iterations}, Loss: {loss.item():.6f}")

    # 评估模型
    if iteration % eval_interval == 0 or iteration == total_iterations:
        model.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for inputs, labels in test_dataloader:
                inputs, labels = inputs.to("cuda"), labels.to("cuda")
                outputs = model(inputs.unsqueeze(1))
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (labels == predicted).sum().item()

        acc = 100 * correct / total
        print(f"Validation at iteration {iteration}: Accuracy: {acc:.2f}%")

        # 保存最佳模型
        if acc > best_accuracy:
            best_accuracy = acc
            # torch.save(model.state_dict(), "best_model.pth")
            print(f"New best model saved with accuracy: {acc:.2f}%")

print("训练完成！")
print(f"Best validation accuracy: {best_accuracy:.2f}%")

# 最终评估
model.eval()
total, correct = 0, 0
with torch.no_grad():
    for inputs, labels in test_dataloader:
        inputs, labels = inputs.to("cuda"), labels.to("cuda")
        outputs = model(inputs.unsqueeze(1))
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (labels == predicted).sum().item()

acc = 100 * correct / total
print(f"Final accuracy: {acc:.2f}%")


# 开始循环
# num_epochs = 10
# for epoch in range(num_epochs):
#     model.train()
#     running_loss = 0.0
#     for inputs, labels in train_dataloader:
#         inputs, labels = inputs.to("cuda"), labels.to("cuda")
#         optimizer.zero_grad()
#         outputs = model(inputs.unsqueeze(1))
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         running_loss += loss.item()
#
#     print(f"Epoch{epoch + 1}/{num_epochs}, Loss:{running_loss / len(train_dataloader)}")
#
# print("训练完成！")

# torch.save(model.state_dict(), "model_ArabtoOryza.pth")
# torch.save(model, "full_model_ArabtoOryza.pth")
# model.eval()
# total, correct = 0, 0
# with torch.no_grad():
#     for inputs, labels in test_dataloader:
#         inputs, labels = inputs.to("cuda"), labels.to("cuda")
#         outputs = model(inputs.unsqueeze(1))
#         _, predicted = torch.max(outputs.data, 1)
#         total += labels.size(0)
#         correct += (labels == predicted).sum().item()
#
# acc = 100 * correct / total
# print(f"Accuracy: {acc}")
# Number of classes: 2
# Epoch1/10, Loss:0.5579534387865732
# Epoch2/10, Loss:0.42874887273755186
# Epoch3/10, Loss:0.5077769271163053
# Epoch4/10, Loss:0.3703912073789641
# Epoch5/10, Loss:0.3615454930898755
# Epoch6/10, Loss:0.3201711351095244
# Epoch7/10, Loss:0.3300650358893151
# Epoch8/10, Loss:0.3062319156042365
# Epoch9/10, Loss:0.30476645155008447
# Epoch10/10, Loss:0.2853700109692507
# 训练完成！
# Accuracy: 82.84518828451883

# Number of classes: 2
# Epoch1/10, Loss:0.5700886765631233
# Epoch2/10, Loss:0.5712620717723195
# Epoch3/10, Loss:0.5126260126509318
# Epoch4/10, Loss:0.43340625014246964
# Epoch5/10, Loss:0.3572299218759304
# Epoch6/10, Loss:0.34558142976063055
# Epoch7/10, Loss:0.35278849449099564
# Epoch8/10, Loss:0.33286669123463514
# Epoch9/10, Loss:0.33320101659472395
# Epoch10/10, Loss:0.3217889484835834
# 训练完成！
# Accuracy: 84.53237410071942


# Iteration 280/500, Loss: 0.275785
# Iteration 290/500, Loss: 0.351456
# Iteration 300/500, Loss: 0.302367
# Validation at iteration 300: Accuracy: 90.29%
# New best model saved with accuracy: 90.29%
# Iteration 310/500, Loss: 0.307307
# Iteration 320/500, Loss: 0.191691
# Iteration 330/500, Loss: 0.236033
# Iteration 340/500, Loss: 0.370161
# Iteration 350/500, Loss: 0.438008
# Validation at iteration 350: Accuracy: 87.77%
# Iteration 360/500, Loss: 0.275474
# Iteration 370/500, Loss: 0.432679
# Iteration 380/500, Loss: 0.413055
# Iteration 390/500, Loss: 0.258652
# Iteration 400/500, Loss: 0.495950
# Validation at iteration 400: Accuracy: 85.07%
# Iteration 410/500, Loss: 0.331581
# Iteration 420/500, Loss: 0.247458
# Iteration 430/500, Loss: 0.306037
# Iteration 440/500, Loss: 0.428425
# Iteration 450/500, Loss: 0.496762
# Validation at iteration 450: Accuracy: 84.89%
# Iteration 460/500, Loss: 0.480831
# Iteration 470/500, Loss: 0.241788
# Iteration 480/500, Loss: 0.329795
# Iteration 490/500, Loss: 0.372140
# Iteration 500/500, Loss: 0.220108
# Validation at iteration 500: Accuracy: 89.57%
# 训练完成！
# Best validation accuracy: 90.29%
# Final accuracy: 89.57%
#Adam
# 单纯SGD
# Validation at iteration 450: Accuracy: 85.07%
# Iteration 460/500, Loss: 0.694681
# Iteration 470/500, Loss: 0.345059
# Iteration 480/500, Loss: 0.316402
# Iteration 490/500, Loss: 0.424153
# Iteration 500/500, Loss: 0.228768
# Validation at iteration 500: Accuracy: 85.79%
# 训练完成！
# Best validation accuracy: 0.00%
# Final accuracy: 85.79%

# sgd加上训练的时候衰减
# Validation at iteration 400: Accuracy: 79.68%
# Iteration 410/500, Loss: 0.486491
# Iteration 420/500, Loss: 0.372353
# Iteration 430/500, Loss: 0.480590
# Iteration 440/500, Loss: 0.546836
# Iteration 450/500, Loss: 0.752797
# Validation at iteration 450: Accuracy: 80.76%
# Iteration 460/500, Loss: 0.633111
# Iteration 470/500, Loss: 0.434370
# Iteration 480/500, Loss: 0.434565
# Iteration 490/500, Loss: 0.517623
# Iteration 500/500, Loss: 0.378276
# Validation at iteration 500: Accuracy: 82.01%
# 训练完成！
# Best validation accuracy: 0.00%
# Final accuracy: 82.01%
