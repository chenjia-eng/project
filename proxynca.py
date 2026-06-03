import torch
from torch import nn
from torch.nn import Parameter
import torch.nn.functional as F

# 标签二值化，标签1为【0， 1， 0】，标签2为【0， 0 ， 1】
# def binarize_and_smooth_labels(T, nb_classes, smoothing_const = 0.1):
#     # Optional: BNInception uses label smoothing, apply it for retraining also
#     # "Rethinking the Inception Architecture for Computer Vision", p. 6
#     import sklearn.preprocessing
#     T = T.cpu().numpy()
#     T = sklearn.preprocessing.label_binarize(
#         T, classes = range(0, nb_classes)
#     )
#     T = T * (1 - smoothing_const)
#     T[T == 0] = smoothing_const / (nb_classes - 1)
#     T = torch.FloatTensor(T).cuda()
#     return T


def binarize_and_smooth_labels(T, nb_classes, smoothing_const=0.1):
    """将硬标签转换为平滑的概率分布"""
    device = T.device
    T_np = T.cpu().numpy()

    # 二分类特殊处理：直接构建one-hot矩阵

    T_onehot = torch.zeros(len(T), 2, device=device)
    T_onehot.scatter_(1, T.unsqueeze(1), 1.0)

    T_smooth = T_onehot * (1 - smoothing_const) + smoothing_const / nb_classes
    return T_smooth


class ProxyNCA(nn.Module):
    def __init__(self, nb_classes, sz_embedding,
                 smoothing_const=0.1, scaling_x=0.5, scaling_p=1.5):
        """
        ProxyNCA损失函数 - 适配域适应任务的改进版

        参数:
            nb_classes: 类别数量 (二分类为2)
            sz_embedding: 嵌入空间维度
            smoothing_const: 标签平滑系数 (0-1)
            scaling_x: 特征向量缩放因子
            scaling_p: 代理向量缩放因子
        """
        super().__init__()

        # 代理初始化 (Xavier初始化)
        self.proxies = Parameter(torch.empty(nb_classes, sz_embedding))
        nn.init.xavier_uniform_(self.proxies)

        # 可学习的温度参数
        self.temperature = nn.Parameter(torch.tensor(1.0))

        self.smoothing_const = smoothing_const
        self.scaling_x = scaling_x
        self.scaling_p = scaling_p
        self.nb_classes = nb_classes

    def forward(self, X, T, mask=None):
        """
        前向传播

        参数:
            X: 特征向量 [batch_size, sz_embedding]
            T: 标签 [batch_size]
            mask: 样本掩码 (用于域适应加权) [batch_size]
        """
        # 1. 归一化并缩放
        P = F.normalize(self.proxies, p=2, dim=-1) * self.scaling_p
        X = F.normalize(X, p=2, dim=-1) * self.scaling_x

        # 2. 计算欧氏距离并应用温度系数
        D = torch.cdist(X, P) ** 2
        D = D * self.temperature.exp()

        # 3. 标签平滑
        T_smooth = binarize_and_smooth_labels(T, self.nb_classes, self.smoothing_const)

        # 4. 计算损失 (使用平滑标签)
        log_probs = F.log_softmax(-D, dim=-1)
        loss_per_sample = torch.sum(-T_smooth * log_probs, dim=-1)

        # 5. 掩码处理 (域适应加权)
        if mask is None:
            mask = torch.ones_like(loss_per_sample)
        else:
            mask = mask.to(loss_per_sample.device)

        # 6. 添加代理间距正则化 (二分类特化)
        if self.nb_classes == 2:
            proxy_distance = torch.norm(P[0] - P[1], p=2)
            proxy_reg = torch.relu(1.5 - proxy_distance)  # 确保最小间距
            loss_per_sample = loss_per_sample + 0.1 * proxy_reg

        return (loss_per_sample * mask).mean(), P
#
# def binarize_and_smooth_labels(T, nb_classes, smoothing_const=0.05):  # 减小平滑系数
#     device = T.device
#     T_np = T.cpu().numpy()
#
#     # 创建one-hot编码
#     T_onehot = torch.zeros(len(T), nb_classes, device=device)
#     T_onehot.scatter_(1, T.unsqueeze(1), 1.0)
#
#     # 应用标签平滑
#     T_smooth = T_onehot * (1 - smoothing_const) + smoothing_const / nb_classes
#
#     return T_smooth
#
# class ProxyNCA(torch.nn.Module):
#     def __init__(self, nb_classes, sz_embedding, smoothing_const=0.05, scaling_x=1, scaling_p=1):  # 减小平滑
#         super().__init__()
#         # 使用Xavier初始化替代随机初始化
#         self.proxies = Parameter(torch.empty(nb_classes, sz_embedding))
#         nn.init.xavier_uniform_(self.proxies)  # 更好的初始化
#
#         # 添加温度系数
#         self.temperature = nn.Parameter(torch.tensor(1.0))  # 可学习温度系数
#
#         self.smoothing_const = smoothing_const
#         self.scaling_x = scaling_x
#         self.scaling_p = scaling_p
#
#     def forward(self, X, T, mask=None):
#         # 移除缩放，只保留归一化
#         P = F.normalize(self.proxies, p=2, dim=-1)
#         X = F.normalize(X, p=2, dim=-1)
#
#         # 计算余弦相似度（更稳定的度量）
#         sim = torch.mm(X, P.t()) * self.temperature.exp()  # 使用温度系数
#
#         # 标签平滑
#         T_smooth = binarize_and_smooth_labels(T, P.size(0), self.smoothing_const)
#
#         # 使用交叉熵损失
#         loss = F.cross_entropy(sim, T, reduction='none')
#
#         if mask is None:
#             mask = torch.ones_like(loss)
#
#         return (loss * mask).mean(), P
# class ProxyNCA(torch.nn.Module):
#     def __init__(self,
#         nb_classes,
#         sz_embedding,
#         smoothing_const = 0.1,
#         scaling_x = 1,
#         scaling_p = 3
#     ):
#         torch.nn.Module.__init__(self)
#         # initialize proxies s.t. norm of each proxy ~1 through div by 8
#         # i.e. proxies.norm(2, dim=1)) should be close to [1,1,...,1]
#         # TODO: use norm instead of div 8, because of embedding size
#         self.proxies = Parameter(torch.randn(nb_classes, sz_embedding) / 8)
#         # proxies可学习的代理参数，形状为【nb_classes,sz_embedding】，每个代理代表一个类别的特征中心
#         self.smoothing_const = smoothing_const
#         self.scaling_x = scaling_x
#         self.scaling_p = scaling_p
#
#     def forward(self, X, T,mask):
#         # 前向传播函数
#         if mask == None:
#             # mask = torch.ones((32))
#             mask = torch.ones(X.size(0)).cuda()
#
#         P = F.normalize(self.proxies, p = 2, dim = -1) * self.scaling_p
#         X = F.normalize(X, p = 2, dim = -1) * self.scaling_x
#
#         D = torch.cdist(X, P) ** 2
#         # mask  = mask.reshape((32,1))
#         mask = mask.unsqueeze(1).expand_as(D)
#
#         prob = F.softmax(-D, -1).max(1)[0]
#         T = binarize_and_smooth_labels(T, len(P), self.smoothing_const)
#         # note that compared to proxy nca, positive included in denominator
#         loss = torch.sum(-T * F.log_softmax(-D, -1)*mask.cuda(), -1)
#         return loss.mean(),P
if __name__ == '__main__':
    import random
    nb_classes = 2
    sz_batch = 32
    sz_embedding = 256
    X = torch.randn(sz_batch, sz_embedding).cuda()
    P = torch.randn(nb_classes, sz_embedding).cuda()
    print(P.shape)
    T = torch.randint(low=0, high=nb_classes, size=[sz_batch]).cuda()
    criterion = ProxyNCA(nb_classes, sz_embedding).cuda()
    print(criterion)
    loss = criterion(X,T)
    #print(pnca(X, T.view(sz_batch)))