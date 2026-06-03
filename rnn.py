import torch
import torch.nn as nn
import torch.nn.functional as F
#
# class RnnModule(nn.Module):
#     def __init__(self, d_model, hidden_size, num_layers, num_classes):
#         super(RnnModule, self).__init__()
#
#         self.sharedNet = nn.RNN(
#             input_size=d_model,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             nonlinearity='relu'
#         )
#
#         self.cls_fc = nn.Linear(hidden_size, 256)
#         self.cls_fc1 = nn.Linear(hidden_size, num_classes)
#
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#
#     def forward(self, x):
#         # print("x.shape", x.shape)
#         h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#
#         out, _ = self.sharedNet(x, h0)
#         # print("out.shape", out.shape)
#         last_output = out[:, -1, :]
#         # print("last_output.shape", last_output.shape)
#         source_proxy = self.cls_fc(last_output)
#         # print("source_proxy.shape", source_proxy.shape)
#
#         CE = self.cls_fc1(last_output)
#         # print("CE.shape", CE.shape)
#         return source_proxy, CE, last_output

# class RnnModule(nn.Module):
#     def __init__(self, input_size, embed_dim, hidden_dim):
#         super(RnnModule, self).__init__()
#         self.f = nn.Linear(input_size, embed_dim)
#         self.sharedNet = nn.RNN(embed_dim, hidden_dim, batch_first=True)
#         self.cls_fc = nn.Linear(hidden_dim, 256)
#         self.cls_fc1 = nn.Linear(hidden_dim, 2)
#
#     def forward(self, x):
#         # x形状batch, seq
#         embedded = self.f(x) # b, s, embed_dim
#         out,_ = self.sharedNet(embedded) # b, s, h
#         last_out = out[:, -1, :] # b, hidden
#         source_proxcy = self.cls_fc(last_out)
#         CE = self.cls_fc1(last_out)
#         return CE



device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class RNNo(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(RNNo, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True,bidirectional=True)
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # print(x.shape)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        out, h = self.rnn(x, h0)
        out = self.fc(out[:, -1, :])
        return out

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,bidirectional=True)
        self.fc = nn.Linear(hidden_size*2, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers*2, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers*2, x.size(0), self.hidden_size).to(device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out
from sklearn import svm
#
# class RNN(nn.Module):
#     def __init__(self, input_size, hidden_size, num_layers, output_size):
#         super(RNN, self).__init__()
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         # self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True,bidirectional=True)
#         self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=0.5, bidirectional=True)
#         self.dropout = nn.Dropout(0.5)
#         # self.bn = nn.BatchNorm1d(hidden_size)
#         # self.fc = nn.Linear(hidden_size, output_size)
#         self.fc = nn.Sequential(
#             nn.Linear(hidden_size * 2, 64),  # 双向需*2
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(64, output_size)
#         )
#
#     def forward(self, x):
#         # print(x.shape)32, 1, 100
#         h0 = torch.zeros(self.num_layers*2, x.size(0), self.hidden_size).to(x.device)
#         out, h = self.rnn(x, h0)
#         out = out[:, -1, :]
#
#         out = self.dropout(out)
#         out = self.fc(out)
#         # out = self.bn(out)
#         return out

# class RnnModule(nn.Module):
#     def __init__(self, input_size, embed_dim, hidden_dim):
#         super(RnnModule, self).__init__()
#         self.embedding = nn.Embedding(input_size, embed_dim)
#         self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
#         self.cls_fc = nn.Linear(hidden_dim, 256)
#         self.cls_fc1 = nn.Linear(hidden_dim, 2)
#
#     def forward(self, x):
#         # x形状batch, seq
#         embedded = self.embedding(x) # b, s, embed_dim
#         out,_ = self.rnn(embedded) # b, s, h
#         last_out = out[:, -1, :] # b, hidden
#         source_proxcy = self.cls_fc(last_out)
#         CE = self.cls_fc1(last_out)
#         return source_proxcy, CE, last_out