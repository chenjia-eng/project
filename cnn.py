import torch
import torch.nn as nn
import torch.nn.functional as F


class CnnModel(nn.Module):
    def __init__(self, input_size=1325, num_classes=2):
        super(CnnModel, self).__init__()
        # (b, 1, 1325) -> (b, 16, 1325)
        self.sharedNet  = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1)
        )

        # self.adaptive = nn.AdaptiveAvgPool1d(1)

        self.cls_fc = nn.Linear(64, 256)
        self.cls_fc1 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.sharedNet(x)
        print(x.shape)
        x = x.view(x.size(0), -1) # 展平

        source_proxcy = self.cls_fc(x)
        CE = self.cls_fc1(x)
        return source_proxcy, CE, x


#
# class CNNModel(nn.Module):
#     def __init__(self, in_channels, num_classes):
#         super(CNNModel, self).__init__()
#
#         self.sharedNet = nn.Sequential(
#             nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=3),
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2),
#
#             nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3),
#             nn.BatchNorm2d(128),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2),
#
#             nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3),
#             nn.BatchNorm2d(256),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2),
#         )
#         self.cls_fc = nn.Linear(256, 256)
#         self.cls_fc1 = nn.Linear(256, num_classes)
#
#         self.dropout = nn.Dropout(0.3)
#
#
#     def forward(self, x):
#         x = self.sharedNet(x) # 特征提取器，【batch_size， 256， 1】
#         x =  x.view(x.size(0), -1) # [batch_size, 256]
#         source = x
#         source_proxcy = self.cls_fc(source)
#         source_proxcy = self.dropout(source_proxcy)
#
#         CE = self.cls_fc1(source)
#
#         return source_proxcy, CE, source

#
# class CnnModel(nn.Module):
#     def __init__(self, input_size=1325, num_classes=2):
#         super(CnnModel, self).__init__()
#         # (32,500,20)
#         self.sharedNet = nn.Sequential(
#             nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(3, 3), padding=(1, 1)),
#             nn.BatchNorm2d(16),
#             nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=(1, 1)),
#             nn.BatchNorm2d(32),
#
#         )
#
#         # self.adaptive = nn.AdaptiveAvgPool1d(1)
#         self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
#
#         # self.cls_fc = nn.Linear(256, 256)
#         self.dropout = nn.Dropout(0.5)
#         self.cls_fc1 = nn.Linear(32, 2)
#
#     def forward(self, x):
#         x = x.unsqueeze(1)
#         x = self.sharedNet(x)
#         x = nn.functional.relu(x)
#         x = self.adaptive_pool(x)
#         # print(x.shape)
#         # x = x.view(x.size(0), -1)  # 展平
#         x = x.squeeze(-1).squeeze(-1)
#
#         # source_proxcy = self.cls_fc(x)
#         x = self.dropout(x)
#         CE = self.cls_fc1(x)
#         return CE


import torch
import torch.nn as nn


# class SimpleCNN(nn.Module):
#     def __init__(self):
#         super(SimpleCNN, self).__init__()
#         self.conv1 = torch.nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1)
#         self.bn1 = torch.nn.BatchNorm1d(32)
#         self.conv2 = torch.nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
#         self.bn2 = torch.nn.BatchNorm1d(64)
#         self.pool = torch.nn.MaxPool1d(2)
#         self.dropout = torch.nn.Dropout(0.5)
#         self.fc1 = torch.nn.Linear(64 * 25, 128)
#         self.fc2 = torch.nn.Linear(128, 2)  # Assuming binary classification
#
#     def forward(self, x):
#         # print("x.shape", x.shape) 64,1,100
#         x = torch.relu(self.bn1(self.conv1(x)))
#         x = self.pool(x)
#         x = self.dropout(x)
#         x = torch.relu(self.bn2(self.conv2(x)))
#         # print("x.shape", x.shape) 64,64,50
#         x = self.pool(x)
#         x = self.dropout(x)
#         x = x.view(x.size(0), -1)
#         # print("x.shape", x.shape) 64,1600
#         x = torch.relu(self.fc1(x))
#         x = self.dropout(x)
#         x = self.fc2(x)
#         return x
# class SimpleCNN(nn.Module):
#     def __init__(self):
#         super(SimpleCNN, self).__init__()
#         self.conv1 = nn.Conv1d(20, 8, kernel_size=3)  # 调整第一个卷积层的输入通道数
#         # self.conv1 = nn.Conv2d(1, 16, kernel_size=(3,3),padding=(1,0))  # 调整第一个卷积层的输入通道数
#         self.conv2 = nn.Conv1d(8, 16, kernel_size=3)
#         # self.conv2 = nn.Conv2d(16, 32, kernel_size=(3,3),padding=(1,0))
#         # self.conv4 = nn.Conv2d(64, 128, kernel_size=(3, 1))
#         self.fc1 = nn.Linear(16*96, 256)  # 根据输入大小调整全连接层的输入大小
#         self.dropout = nn.Dropout(0.5)
#         self.fc2 = nn.Linear(256, 128)  # 根据输入大小调整全连接层的输入大小
#         # self.dropout2 = nn.Dropout(0.5)
#         self.fc3 = nn.Linear(128, 2)  # 由于是二分类问题，最后一层全连接层输出为2
#
#     def forward(self, x):
#         # print("-------1-------")
#         # print(x.shape)
#         x = nn.functional.relu(self.conv1(x))
#         x = nn.functional.relu(self.conv2(x))
#         batch_size = x.size(0)  # 获取动态的 batch_size
#         x = x.view(batch_size, -1)
#         # print("-------6-------")
#         # print(x.shape)
#         x = nn.functional.relu(self.fc1(x))
#         x = self.dropout(x)
#         # print("-------7-------")
#         # print(x.shape)
#         x = nn.functional.relu(self.fc2(x))
#         x = self.dropout(x)
#         x = self.fc3(x)
#         # print("-------8-------")
#         # print(x.shape)
#         return x


# class SimpleCNN(nn.Module):
#     def __init__(self):
#         super(SimpleCNN, self).__init__()
#         # 修改输入通道数为20（氨基酸种类数量）
#         self.conv1 = nn.Conv1d(in_channels=20, out_channels=8, kernel_size=3)
#         self.pool = nn.MaxPool1d(kernel_size=2)
#         self.conv2 = nn.Conv1d(8, 16, kernel_size=3)
#
#         # 计算全连接层输入尺寸
#         # 第一次卷积后：500 - 3 + 1 = 498
#         # 第一次池化后：498 // 2 = 249
#         # 第二次卷积后：249 - 3 + 1 = 247
#         # 第二次池化后：247 // 2 = 123
#         self.fc1 = nn.Linear(16 * 123, 64)  # 16通道 × 123长度
#         self.fc2 = nn.Linear(64, 2)
#         self.dropout = nn.Dropout(0.5)
#
#     def forward(self, x):
#         # 输入x形状: [batch, 20, 500]
#         x = nn.functional.relu(self.conv1(x))
#         x = self.pool(x)
#         x = nn.functional.relu(self.conv2(x))
#         x = self.pool(x)
#         x = torch.flatten(x, 1)  # 展平所有维度（除批次外）
#         x = nn.functional.relu(self.fc1(x))
#         x = self.dropout(x)
#         x = self.fc2(x)
#         return x

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv1d(20, 8, kernel_size=3)  # 调整第一个卷积层的输入通道数
        # self.conv1 = nn.Conv2d(1, 16, kernel_size=(3,3),padding=(1,0))  # 调整第一个卷积层的输入通道数
        self.conv2 = nn.Conv1d(4, 2, kernel_size=3)
        # self.conv2 = nn.Conv2d(16, 32, kernel_size=(3,3),padding=(1,0))
        # self.conv4 = nn.Conv2d(64, 128, kernel_size=(3, 1))
        self.fc1 = nn.Linear(496, 256)  # 根据输入大小调整全连接层的输入大小
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)  # 根据输入大小调整全连接层的输入大小
        # self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(128, 2)  # 由于是二分类问题，最后一层全连接层输出为2

    def forward(self, x):
        # print("-------1-------")
        # print(x.shape)
        x = x.permute(0, 2, 1)
        x = nn.functional.relu(self.conv1(x))
        # print("-------2-------")
        # print(x.shape)
        x = nn.functional.max_pool2d(x, (2, 1))
        # print("-------3-------")
        # print(x.shape)
        x = nn.functional.relu(self.conv2(x))
        # print("-------4-------")
        # print(x.shape)
        x = nn.functional.max_pool2d(x, (2, 1))
        # x = nn.functional.relu(self.conv3(x))
        # x = nn.functional.max_pool2d(x, (2, 1))
        # x = nn.functional.relu(self.conv4(x))
        # x = nn.functional.max_pool2d(x, (2, 1))
        # print("-------5-------")
        # print(x.shape)
        batch_size = x.size(0)  # 获取动态的 batch_size
        x = x.view(batch_size, -1)
        # print("-------6-------")
        # print(x.shape)
        x = nn.functional.relu(self.fc1(x))
        x = self.dropout(x)
        # print("-------7-------")
        # print(x.shape)
        x = nn.functional.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        # print("-------8-------")
        # print(x.shape)
        return x


class SimpleCNN1(nn.Module):
    def __init__(self):
        super(SimpleCNN1, self).__init__()
        self.conv1 = torch.nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = torch.nn.BatchNorm1d(32)
        self.conv2 = torch.nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = torch.nn.BatchNorm1d(64)
        self.pool = torch.nn.MaxPool1d(2)
        self.dropout = torch.nn.Dropout(0.5)
        # self.fc1 = torch.nn.Linear(64 * (1325 // 4), 128)
        self.fc1 = torch.nn.Linear(64 * 331, 128)
        self.fc2 = torch.nn.Linear(128, 2)  # Assuming binary classification

    def forward(self, x):
        # print(x.shape)
        x = torch.relu(self.bn1(self.conv1(x)))
        # print("x.shape", x.shape)
        x = self.pool(x)
        # print("x.shape1", x.shape)
        x = self.dropout(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        # print("x.shape2", x.shape)
        x = self.pool(x)
        # print("x.shape3", x.shape)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        # print("x.shape4", x.shape)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
