# 使用源域训练集样本进行模型构建，并直接预测目标域测试集
import random

import math
import torch
import torch.nn as nn
from mamba_ssm import Mamba
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch import optim
from torch.utils.data import Dataset, DataLoader
import os
import sys
from 其他模型和不同编码方式.模型 import rnn as models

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

# 读取数据
# 经过 iFeature 中的 CKSSAP 编码后，输出数据是二维的，形式为 (行数, 列数)，即 (序列数量, 特征数量)。
# 对于深度学习模型，尤其是常见的全连接（Dense）层和卷积层，输入数据的形状通常为 (样本数量, 特征数量)，
# 而对于循环神经网络（RNN）等，输入形状通常为 (样本数量, 时间步长, 特征数量)。

source_data = pd.read_csv("/mnt/Arab_Pack.csv")
source_pssm = source_data.iloc[:, 1:-1].values
source_label = source_data.iloc[:, -1].values

target_data = pd.read_csv("/mnt/Solanum_Pack.csv")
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


# train_set = tf.data.Dataset.from_tensor_slices((source_train, source_train_label))
# test_set = tf.data.Dataset.from_tensor_slices((target_val, target_val_label))

# 先转换成tensor张量
# tensor_sourse_train = torch.tensor(source_train, dtype=torch.float32)
# tensor_sourse_train_label = torch.tensor(source_train_label, dtype=torch.long)
#
# tensor_target_train = torch.tensor(target_train, dtype=torch.float32)
# tensor_target_train_label = torch.tensor(target_train_label, dtype=torch.long)

# 再转换成dataset
train_dataset = ProteinDataset(source_train, source_train_label)
test_dataset = ProteinDataset(target_val, target_val_label)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# # 定义模型
class MambaModel(nn.Module):

    def __init__(self, d_model, d_state, d_conv, expand, num_classes):
        super(MambaModel, self).__init__()

        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.cls_fc = nn.Linear(d_model, 256)  # 添加线性层
        self.cls_fc1 = nn.Linear(d_model, num_classes)

    def forward(self, source):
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
# model = models.RnnModule(d_model=dim, hidden_size=1325, num_layers=1, num_classes=2)
# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
optimizer = torch.optim.SGD([
    {'params': model.sharedNet.parameters()},
    {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    {'params': model.cls_fc1.parameters(), 'lr': lr[1]},

], lr=lr[0], momentum=momentum, weight_decay=l2_decay)
# 设置迭代次数
total_iterations = 500  # 总迭代次数
log_interval = 10  # 每100次迭代打印一次日志
eval_interval = 50  # 每500次迭代评估一次模型
best_accuracy = 0  # 记录最佳准确率

# 创建数据加载器迭代器
train_iter = iter(train_loader)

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
        train_iter = iter(train_loader)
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
            for inputs, labels in test_loader:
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
            torch.save(model.state_dict(), "best_model.pth")
            print(f"New best model saved with accuracy: {acc:.2f}%")

print("训练完成！")
print(f"Best validation accuracy: {best_accuracy:.2f}%")

# 最终评估
model.eval()
total, correct = 0, 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to("cuda"), labels.to("cuda")
        outputs = model(inputs.unsqueeze(1))
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (labels == predicted).sum().item()

acc = 100 * correct / total
print(f"Final accuracy: {acc:.2f}%")


# Iteration 340/500, Loss: 0.195412
# Iteration 350/500, Loss: 0.258579
# Validation at iteration 350: Accuracy: 72.48%
# Iteration 360/500, Loss: 0.282350
# Iteration 370/500, Loss: 0.212690
# Iteration 380/500, Loss: 0.337333
# Iteration 390/500, Loss: 0.266367
# Iteration 400/500, Loss: 0.447645
# Validation at iteration 400: Accuracy: 69.06%
# Iteration 410/500, Loss: 0.438671
# Iteration 420/500, Loss: 0.240041
# Iteration 430/500, Loss: 0.140840
# Iteration 440/500, Loss: 0.358968
# Iteration 450/500, Loss: 0.410759
# Validation at iteration 450: Accuracy: 76.80%
# Iteration 460/500, Loss: 0.222334
# Iteration 470/500, Loss: 0.263029
# Iteration 480/500, Loss: 0.104173
# Iteration 490/500, Loss: 0.292693
# Iteration 500/500, Loss: 0.246298
# Validation at iteration 500: Accuracy: 73.92%
# 训练完成！
# Best validation accuracy: 78.06%
# Final accuracy: 73.92%




# # 开始循环
# num_epochs = 10
# for epoch in range(num_epochs):
#     model.train()
#     running_loss = 0.0
#     for inputs, labels in train_loader:
#         inputs, labels = inputs.to("cuda"), labels.to("cuda")
#         optimizer.zero_grad()
#         outputs = model(inputs.unsqueeze(1))
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         running_loss += loss.item()
#
#     print(f"Epoch{epoch + 1}/{num_epochs}, Loss:{running_loss / len(train_loader)}")
#
# print("训练完成！")
#
# # torch.save(model.state_dict(), "model_ArabtoOryza.pth")
# # torch.save(model, "full_model_ArabtoOryza.pth")
#
# model.eval()
# total, correct = 0, 0
# with torch.no_grad():
#     for inputs, labels in test_loader:
#         inputs, labels = inputs.to("cuda"), labels.to("cuda")
#         outputs = model(inputs.unsqueeze(1))
#         _, predicted = torch.max(outputs.data, 1)
#         total += labels.size(0)
#         correct += (labels == predicted).sum().item()
#
# acc = 100 * correct / total
# print(f"Accuracy: {acc}")
# o
# Number of classes: 2
# Epoch1/10, Loss:0.5404417874181972
# Epoch2/10, Loss:0.5778701699831906
# Epoch3/10, Loss:0.7386950438513475
# Epoch4/10, Loss:0.5099871789707857
# Epoch5/10, Loss:0.3450087295735584
# Epoch6/10, Loss:0.32837410008206086
# Epoch7/10, Loss:0.3105332676102133
# Epoch8/10, Loss:0.3236590097932255
# Epoch9/10, Loss:0.31171210493673296
# Epoch10/10, Loss:0.2953471146962222
# 训练完成！
# Accuracy: 76.2214983713355
#
# Process finished with exit c
# z
# Number of classes: 2
# Epoch1/10, Loss:0.5404417839120416
# Epoch2/10, Loss:0.5779385877882733
# Epoch3/10, Loss:0.6728959407876519
# Epoch4/10, Loss:0.6035476103425026
# Epoch5/10, Loss:0.3775707084466429
# Epoch6/10, Loss:0.3356411544715657
# Epoch7/10, Loss:0.3325811405392254
# Epoch8/10, Loss:0.3309839766691713
# Epoch9/10, Loss:0.31775349531980124
# Epoch10/10, Loss:0.2992602906682912
# 训练完成！
# Accuracy: 76.89075630252101


# zea
# Number of classes: 2
# Epoch1/10, Loss:0.5404417856651194
# Epoch2/10, Loss:0.5778540403527372
# Epoch3/10, Loss:0.7466253208763459
# Epoch4/10, Loss:0.5134081007803187
# Epoch5/10, Loss:0.34229139545384574
# Epoch6/10, Loss:0.3277135079397875
# Epoch7/10, Loss:0.30671680389958267
# Epoch8/10, Loss:0.3282313517787877
# Epoch9/10, Loss:0.3164581771501723
# Epoch10/10, Loss:0.30171049035647335
# 训练完成！
# Accuracy: 73.56115107913669