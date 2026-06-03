import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from transformers.models.deprecated.transfo_xl.modeling_transfo_xl import PositionalEmbedding


# from transformers.models.deprecated.transfo_xl.modeling_transfo_xl import PositionalEmbedding

# 位置编码实现 (标准Transformer位置编码)
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=5000):
#         super(PositionalEncoding, self).__init__()
#
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         # x: (batch_size, seq_len, d_model)
#         x = x + self.pe[:, :x.size(1), :]
#         return x

# class Transformer(nn.Module):
#     def __init__(self, d_model, nhead, num_layers, dim_feedforward, num_classes):
#         super(Transformer, self).__init__()
#
#         self.positional_encoding = PositionalEmbedding(d_model)
#
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             batch_first=True)
#
#         self.sharedNet = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         self.cls_fc = nn.Linear(d_model, 256)
#         self.cls_fc1 = nn.Linear(d_model, num_classes)
#
#         self.d_model = d_model
#
#     def forward(self, x):
#         source = self.positional_encoding(x)
#         src_mask = None
#         src_key_padding_mask = None
#         x = self.sharedNet(x, src_mask, src_key_padding_mask)
#         last_output = x[:, -1, :]
#         source_proxy = self.cls_fc(last_output)
#         CE = self.cls_fc1(last_output)
#         return source_proxy, CE, last_output
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=5000):
#         super(PositionalEncoding, self).__init__()
#         self.dropout = nn.Dropout(p=0.1)
#
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#
#         # 计算 div_term（长度自适应奇偶）
#         div_term = torch.exp(
#             torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model) )
#
#         # 生成位置编码（处理奇数维度）
#         pe[:, 0::2] = torch.sin(position * div_term)
#
#         if d_model % 2 == 0:  # 偶数维度
#             pe[:, 1::2] = torch.cos(position * div_term)
#         else:  # 奇数维度：奇数列少一列
#             pe[:, 1::2] = torch.cos(position * div_term)[:, :-1]
#
#         pe = pe.unsqueeze(0).transpose(0, 1)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         x = x + self.pe[:x.size(0), :]
#         return self.dropout(x)
#
# class Transformer(nn.Module):  #85.77
#     def __init__(self, d_model, nhead, num_layers, dim_feedforward, num_classes):
#         super(Transformer, self).__init__()
#
#         self.positional_encoding = PositionalEncoding(d_model)
#
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             batch_first=True)
#
#         self.sharedNet = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         self.cls_fc = nn.Linear(d_model, 256)
#         self.cls_fc1 = nn.Linear(d_model, num_classes)
#
#         self.d_model = d_model
#
#     def forward(self, x):
#         source = self.positional_encoding(x)
#         src_mask = None
#         src_key_padding_mask = None
#         x = self.sharedNet(x, src_mask, src_key_padding_mask)
#         last_output = x[:, -1, :]
#         source_proxy = self.cls_fc(last_output)
#         CE = self.cls_fc1(last_output)
#         return CE


# import torch.nn as nn
# import torch
#
# class PTransformer(nn.Module):
#     def __init__(self, input_dim, output_dim, n_heads, n_layers, d_model, d_ff, dropout=0.1):
#         super(PTransformer, self).__init__()
#         self.linear_in = nn.Linear(input_dim, d_model)
#         self.transformer_blocks = nn.ModuleList([
#             nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
#         ])
#         self.fc_out = nn.Linear(d_model, output_dim)
#
#     def forward(self, x):
#         x = self.linear_in(x)
#         for layer in self.transformer_blocks:
#             x = layer(x)
#         x = x.mean(dim=1)  # 取平均以生成固定长度的输出
#         return self.fc_out(x)

class PTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, n_heads, n_layers, d_model, d_ff, dropout=0.1):
        super(PTransformer, self).__init__()
        self.linear_in = nn.Linear(input_dim, d_model)
        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.fc_out = nn.Linear(d_model, output_dim)

    def forward(self, x):
        # print("x.shape", x.shape)
        x = self.linear_in(x)
        # print("x.shape1", x.shape)
        x = x.unsqueeze(1)
        for layer in self.transformer_blocks:
            x = layer(x)
        x = x.mean(dim=1)  # 取平均以生成固定长度的输出
        return self.fc_out(x)
