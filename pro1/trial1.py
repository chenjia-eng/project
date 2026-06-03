# 相当于目标域到目标域
import random

import math
import torch
import torch.nn as nn
from mamba_ssm import Mamba
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch import optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import os
import sys
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef
import numpy as np
# from transformers.models.deprecated.transfo_xl.modeling_transfo_xl import PositionalEmbedding
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")  # 验证设备类型，CPU环境会输出"cpu"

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


# log_path = './Logs/'
# if not os.path.exists(log_path):
#     os.makedirs(log_path)
# # 日志文件名按照程序运行时间设置model11.py
# log_file_name = "ArabtoOryza.log"
# # 记录正常的 print 信息
# sys.stdout = Logger(log_file_name)
# # 记录 traceback 异常信息
# sys.stderr = Logger(log_file_name)

lr = [0.001, 0.01]
momentum = 0.9
l2_decay = 5e-4

# 读取数据
# 经过 iFeature 中的 CKSSAP 编码后，输出数据是二维的，形式为 (行数, 列数)，即 (序列数量, 特征数量)。
# 对于深度学习模型，尤其是常见的全连接（Dense）层和卷积层，输入数据的形状通常为 (样本数量, 特征数量)，
# 而对于循环神经网络（RNN）等，输入形状通常为 (样本数量, 时间步长, 特征数量)。


# source_data = pd.read_csv("/mnt/Arab_Pack.csv")
# source_data = pd.read_csv("/mnt/Medicago_Pack.csv")
source_data = pd.read_csv("/mnt/Solanum_Pack.csv")
# source_data = pd.read_csv("D:\\学姐project1\\pythonProject1\\test2\\Medicago_Pack.csv")

source_pssm = source_data.iloc[:, 1:-1].values
source_label = source_data.iloc[:, -1].values



# target_data = pd.read_csv("/mnt/Zea_Pack.csv")
# target_pssm = target_data.iloc[:, 1:-1].values
# target_label = target_data.iloc[:, -1].values


source_train, source_val, source_train_label, source_val_label = train_test_split(source_pssm, source_label,
                                                                                  test_size=0.7, random_state=42)
# target_train, target_val, target_train_label, target_val_label = train_test_split(target_pssm, target_label,
#                                                                                   test_size=0.7, random_state=42)

class ProteinDataset(Dataset):
    def __init__(self, pssm, label):
        self.pssm = torch.tensor(pssm, dtype=torch.float32)
        self.label = torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.pssm)

    def __getitem__(self, idx):
        return self.pssm[idx], self.label[idx]


# 先转换成tensor张量
# source_feature_tensor = torch.tensor(source_train, dtype=torch.float32)
# tensor_sourse_train_label = torch.tensor(source_train_label, dtype=torch.long)
# source_test_feature_tensor = torch.tensor(source_val, dtype=torch.float32)
#
# source_labels_tensor = torch.tensor(source_train_label.values, dtype=torch.long)
# source_test_labels_tensor = torch.tensor(source_val_label.values, dtype=torch.long)


# source_dataset = TensorDataset(source_feature_tensor, source_labels_tensor)
# train_loader = DataLoader(source_dataset, batch_size=32, shuffle=True)
# test_loader = DataLoader(TensorDataset(source_test_feature_tensor, source_test_labels_tensor), batch_size=32,
#                                     shuffle=True)


# 再转换成dataset
train_dataset = ProteinDataset(source_train, source_train_label)
test_dataset = ProteinDataset(source_val, source_val_label)
# test_dataset = ProteinDataset(target_val, target_val_label)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# # # 定义模型
class MambaModel(nn.Module):

    def __init__(self, d_model, d_state, d_conv, expand, num_classes, dropout_rate=0.3):
        super(MambaModel, self).__init__()
        # self.f = nn.Linear(input_dim, d_model)
        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        # 添加批量归一化
        # self.bn = nn.BatchNorm1d(d_model)

        # 添加更多Dropout层
        self.dropout = nn.Dropout(dropout_rate)

        self.cls_fc = nn.Linear(d_model, 256)  # 添加线性层

        # self.cls_fc1 = nn.Sequential(
        #     nn.Linear(d_model, 512),
        #     nn.Linear(512, 256),
        #     nn.Linear(256, num_classes)
        # )
        # 改进的分类器
        self.cls_fc1 = nn.Sequential(
            nn.Linear(d_model, 256),
            # nn.ReLU(),
            # self.dropout,
            # nn.Linear(256, 128),
            # nn.ReLU(),
            # self.dropout,
            # nn.Linear(128, num_classes)
            nn.Linear(256, num_classes)
        )

    def forward(self, source):
        # print(source.shape)
        # source = self.f(source)
        source = self.sharedNet(source)
        source = source.squeeze(1)
        # source = self.bn(source)
        source = self.dropout(source)
        # print("source.shape", source.shape) # 32,1,1325
        source_proxcy = self.cls_fc(source)
        CE = self.cls_fc1(source)
        # print("CE", CE.shape)  #32,1,2
        source_proxcy = torch.squeeze(source_proxcy, dim=1)
        CE = torch.squeeze(CE, dim=1)
        return CE


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=0.1)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # 计算 div_term（长度自适应奇偶）
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model) )

        # 生成位置编码（处理奇数维度）
        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 0:  # 偶数维度
            pe[:, 1::2] = torch.cos(position * div_term)
        else:  # 奇数维度：奇数列少一列
            pe[:, 1::2] = torch.cos(position * div_term)[:, :-1]

        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class Transformer(nn.Module):  #85.77
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, num_classes):
        super(Transformer, self).__init__()

        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True)

        self.sharedNet = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.cls_fc = nn.Linear(d_model, 256)
        self.cls_fc1 = nn.Linear(d_model, num_classes)

        self.d_model = d_model

    def forward(self, x):
        source = self.positional_encoding(x)
        src_mask = None
        src_key_padding_mask = None
        x = self.sharedNet(x, src_mask, src_key_padding_mask)
        last_output = x[:, -1, :]
        source_proxy = self.cls_fc(last_output)
        CE = self.cls_fc1(last_output)
        return CE

class CnnModel(nn.Module):
    def __init__(self, input_size=1325, num_classes=2, dropout_rate=0.3):
        super(CnnModel, self).__init__()
        # (b, 1, 1325) -> (b, 16, 1325)
        self.sharedNet = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1)
        )

        # self.adaptive = nn.AdaptiveAvgPool1d(1)

        self.cls_fc = nn.Linear(64, 128)
        self.cls_fc1 = nn.Sequential(

            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.sharedNet(x)
        # print(x.shape)
        x = x.view(x.size(0), -1)  # 展平

        source_proxcy = self.cls_fc(x)
        CE = self.cls_fc1(x)
        return CE

class GruModel(nn.Module):
    def __init__(self, d_model, hidden_size, num_layers, num_classes, dropout_rate=0.3):
        super(GruModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.sharedNet = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate

        )
        # 添加BatchNorm和Dropout层
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

        self.cls_fc = nn.Linear(hidden_size, 256)

        # self.cls_fc1 = nn.Linear(hidden_size, num_classes)
        self.cls_fc1 = nn.Sequential(
                    nn.Linear(hidden_size, 256),
                    nn.ReLU(),
                    self.dropout,
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    self.dropout,
                    nn.Linear(128, num_classes)
                )


    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.sharedNet(x, h0)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.dropout(out)
        source_proxcy = self.cls_fc(out)
        CE =  self.cls_fc1(out)
        return CE
#
class RnnModule(nn.Module):
    def __init__(self, input_size, embed_dim, hidden_dim):
        super(RnnModule, self).__init__()
        self.f = nn.Linear(input_size, embed_dim)
        self.sharedNet = nn.RNN(embed_dim, hidden_dim, batch_first=True, num_layers=2, dropout=0.5)
        self.cls_fc = nn.Linear(hidden_dim, 256)
        self.dropout = nn.Dropout(0.5)

        # self.cls_fc1 = nn.Linear(hidden_dim, 2)
        self.cls_fc1 = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            self.dropout,
            nn.Linear(256, 128),
            nn.ReLU(),
            self.dropout,
            nn.Linear(128, num_classes)
            )

    def forward(self, x):
        # x形状batch, seq
        embedded = self.f(x) # b, s, embed_dim
        out,_ = self.sharedNet(embedded) # b, s, h
        last_out = out[:, -1, :] # b, hidden
        source_proxcy = self.cls_fc(last_out)
        CE = self.cls_fc1(last_out)
        return CE



class LstmModel(nn.Module):
    def __init__(self, d_model, hidden_size, num_layers, num_classes, dropout_rate=0.5):
        super(LstmModel, self).__init__()

        self.sharedNet = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True

        )

        # 添加批量归一化
        self.bn = nn.BatchNorm1d(hidden_size)

        # 添加更多Dropout层
        # self.dropout = nn.Dropout(dropout_rate)

        self.cls_fc = nn.Linear(hidden_size, 256)
        # 简化分类器
        self.cls_fc1 = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            # self.dropout,
            nn.Linear(128, num_classes))

        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.sharedNet(x, (h0, c0))
        last_output = out[:, -1, :]
        # 添加批量归一化和Dropout
        last_output = self.bn(last_output)
        # last_output = self.dropout(last_output)
        source_proxcy = self.cls_fc(last_output)
        CE = self.cls_fc1(last_output)

        return CE


# 看输出的类别
num_classes = len(np.unique(source_label))
print(f"Number of classes: {num_classes}")
# d_model = source_pssm.shape[1]
dim = source_pssm.shape[-1]
model = MambaModel(d_model=1325, d_state=16, d_conv=4,
                   expand=2,
                   num_classes=num_classes).to("cuda") # 现在85.15
# model = RnnModule(input_size=dim, embed_dim=128, hidden_dim=256).to("cuda") # 现在83.41
# model = GruModel(dim, 256, 2, num_classes).to("cuda")  # 81.44现在
# model = CnnModel(dim, num_classes).to("cuda")
# model = LstmModel(dim, dim, 1, num_classes, dropout_rate=0.3).to(device)
# model = Transformer(dim, 5, 1, 1, 2).to(device)
# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
optimizer = torch.optim.SGD([
    {'params': model.sharedNet.parameters()},
    {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    {'params': model.cls_fc1.parameters(), 'lr': lr[1]},

], lr=lr[0], momentum=momentum, weight_decay=l2_decay)
# 设置迭代次数
total_iterations = 800  # 总迭代次数
log_interval = 10  # 每100次迭代打印一次日志
eval_interval = 50  # 每500次迭代评估一次模型
best_accuracy = 0  # 记录最佳准确率

# 创建数据加载器迭代器
train_iter = iter(train_loader)

# 训练循环 - 基于迭代次数
for iteration in range(1, total_iterations + 1):
    model.train()
    optimizer.param_groups[0]['lr'] = lr[0] / math.pow((1 + 1 * (iteration - 1) / (total_iterations)), 0.75)
    optimizer.param_groups[1]['lr'] = lr[1] / math.pow((1 + 1 * (iteration - 1) / (total_iterations)), 0.75)

    try:
        # 获取下一个批次
        inputs, labels = next(train_iter)
    except StopIteration:
        # 如果数据加载器耗尽，重新创建迭代器
        train_iter = iter(train_loader)
        inputs, labels = next(train_iter)

    inputs, labels = inputs.to(device), labels.to(device)
    # print(inputs.shape)
    # 前向传播
    optimizer.zero_grad()
    # outputs = model(inputs)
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
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs.unsqueeze(1))
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (labels == predicted).sum().item()
                test_loss = criterion(outputs, labels)

        acc = 100 * correct / total
        print("test_Loss", test_loss)
        print(f"Validation at iteration {iteration}: Accuracy: {acc:.2f}%")

        # 保存最佳模型
        if acc > best_accuracy:
            best_accuracy = acc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"New best model saved with accuracy: {acc:.2f}%")

print("训练完成！")
print(f"Best validation accuracy: {best_accuracy:.2f}%")

# 最终评估
# 最终评估
model.eval()
total, correct = 0, 0
all_labels = []
all_preds = []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs.unsqueeze(1))
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (labels == predicted).sum().item()
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

acc = 100 * correct / total
pre = 100 * precision_score(all_labels, all_preds, average='weighted')
re = 100 * recall_score(all_labels, all_preds, average='weighted')
f1 = 100 * f1_score(all_labels, all_preds, average='weighted')
mcc = 100 * matthews_corrcoef(all_labels, all_preds)

print("训练完成！")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
print(f"Final Evaluation:")
print(f"Accuracy: {acc:.2f}% | Precision: {pre:.2f}% | Recall: {re:.2f}% | F1: {f1:.2f}% | MCC: {mcc:.2f}%")
# model.eval()
# total, correct = 0, 0
# with torch.no_grad():
#     for inputs, labels in test_loader:
#         inputs, labels = inputs.to("cuda"), labels.to("cuda")
#         # print(labels.shape)
#         outputs = model(inputs.unsqueeze(1))
#         _, predicted = torch.max(outputs.data, 1)
#         # print("predicted.shape", predicted.shape)
#         total += labels.size(0)
#         correct += (labels == predicted).sum().item()
#
# acc = 100 * correct / total
# print(f"Final accuracy: {acc:.2f}%")
