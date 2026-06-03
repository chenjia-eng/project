import torch
import torch.nn as nn
import torch.nn.functional as F

# class LstmModel(nn.Module):
#     def __init__(self, d_model, hidden_size, num_layers, num_classes):
#         super(LstmModel, self).__init__()
#
#         self.sharedNet = nn.LSTM(
#             input_size=d_model,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True
#         )
#
#         self.cls_fc = nn.Linear(hidden_size, 256)
#         self.cls_fc1 = nn.Linear(hidden_size, num_classes)
#
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#
#     def forward(self, x):
#         h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#         c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#
#         out, _ = self.sharedNet(x, (h0, c0))
#         last_output = out[:, -1, :]
#         source_proxcy = self.cls_fc(last_output)
#         CE = self.cls_fc1(last_output)
#
#         return source_proxcy, CE, last_output



# class LstmModel(nn.Module):
#     def __init__(self, d_model, hidden_size, num_layers, num_classes):
#         super(LstmModel, self).__init__()
#
#         self.sharedNet = nn.LSTM(
#             input_size=d_model,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True
#         )
#
#         self.cls_fc = nn.Linear(hidden_size, 256)
#         self.cls_fc1 = nn.Linear(hidden_size, num_classes)
#
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#
#     def forward(self, x):
#         h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#         c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#
#         out, _ = self.sharedNet(x, (h0, c0))
#         last_output = out[:, -1, :]
#         source_proxcy = self.cls_fc(last_output)
#         CE = self.cls_fc1(last_output)
#
#         return CE



class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out
from sklearn import svm