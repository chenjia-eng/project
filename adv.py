import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Function


class LambdaScheduler(nn.Module):
    def __init__(self, gamma=1.0, max_iter=300, **kwargs):
        super(LambdaScheduler, self).__init__()
        self.gamma = gamma
        self.max_iter = max_iter
        self.curr_iter = 0

    def lamb(self):
        p = self.curr_iter / self.max_iter
        lamb = 2. / (1. + np.exp(-self.gamma * p)) - 1
        return lamb

    def step(self):
        self.curr_iter = min(self.curr_iter + 1, self.max_iter)


class AdversarialLoss(nn.Module):
    def __init__(self, gamma=1.0, max_iter=1000, use_lambda_scheduler=True, **kwargs):
        super(AdversarialLoss, self).__init__()
        # 域分类器，输入维度需要与特征维度匹配
        self.domain_classifier = Discriminator(input_dim=1325)
        self.use_lambda_scheduler = use_lambda_scheduler
        if self.use_lambda_scheduler:
            self.lambda_scheduler = LambdaScheduler(gamma, max_iter)

    def forward(self, source, target):
        lamb = 1.0
        if self.use_lambda_scheduler:
            lamb = self.lambda_scheduler.lamb()
            self.lambda_scheduler.step()

        # 计算源域和目标域的对抗损失
        source_loss = self.get_adversarial_result(source, True, lamb)
        target_loss = self.get_adversarial_result(target, False, lamb)
        adv_loss = 0.5 * (source_loss + target_loss)
        return adv_loss

    def get_adversarial_result(self, x, source=True, lamb=1.0):
        device = x.device

        # 1. 计算权重（基于原始特征，无梯度）
        with torch.no_grad():
            domain_pred = torch.sigmoid(self.domain_classifier(x))

            eps = 1e-7
            entropy = -(domain_pred * torch.log2(domain_pred + eps) +
                        (1 - domain_pred) * torch.log2(1 - domain_pred + eps))

            base_weight = 1.0 / (entropy + eps)

            # 归一化到[0.5, 2.0]
            min_w, max_w = 0.5, 2.0
            normalized_weight = min_w + (max_w - min_w) * ((base_weight - base_weight.min()) /
                                                           (base_weight.max() - base_weight.min() + eps)
                                                           )

        # 2. 应用带权重的梯度反转（只反转梯度，不改变前向传播）
        x_reversed = ReverseLayerF.apply(x, lamb, normalized_weight)

        # 3. 通过判别器（只需要一次）
        domain_pred_logits = self.domain_classifier(x_reversed)

        # 4. 计算损失
        domain_label = torch.ones(len(x), 1, device=device) if source \
            else torch.zeros(len(x), 1, device=device)
        return nn.BCEWithLogitsLoss()(domain_pred_logits, domain_label.float())

    # def get_adversarial_result(self, x, source=True, lamb=1.0):
    #     # 获取域分类器的预测结果（logits）
    #     device = x.device
    #
    #     # 1. 无梯度计算权重
    #     with torch.no_grad():
    #         # 计算领域预测概率
    #         domain_pred = torch.sigmoid(self.domain_classifier(x))
    #
    #         # 计算信息熵（混淆程度）
    #         eps = 1e-7
    #         entropy = - (domain_pred * torch.log2(domain_pred + eps) +
    #                      (1 - domain_pred) * torch.log2(1 - domain_pred + eps))
    #
    #         # 计算基础权重（熵的倒数）
    #         base_weight = 1.0 / (entropy + eps)
    #
    #         # 归一化权重到[0.5, 2.0]范围
    #         min_w, max_w = 0.5, 2.0
    #         normalized_weight = min_w + (max_w - min_w) * (
    #                 (base_weight - base_weight.min()) /
    #                 (base_weight.max() - base_weight.min() + eps)
    #         )
    #
    #     # 2. 应用带权重的梯度反转
    #     x = ReverseLayerF.apply(x, lamb, normalized_weight)
    #
    #     # 3. 通过领域判别器
    #     domain_pred_logits = self.domain_classifier(x)
    #
    #     # 4. 计算损失（不加权）
    #     domain_label = torch.ones(len(x), 1, device=device) if source else torch.zeros(len(x), 1, device=device)
    #     return nn.BCEWithLogitsLoss()(domain_pred_logits, domain_label.float())



        # #
        # domain_pred_logits = self.domain_classifier(x)
        #
        # # 计算域标签（源域为1，目标域为0）
        # device = domain_pred_logits.device
        # domain_label = torch.ones(len(x), 1).long() if source else torch.zeros(len(x), 1).long()
        # domain_label = domain_label.to(device)
        #
        # # 1. 计算预测概率（使用sigmoid将logits转为概率）
        # domain_pred = torch.sigmoid(domain_pred_logits)
        #
        # # 2. 计算混淆程度（熵）
        # # 添加小常数避免log(0)
        # eps = 1e-7
        # entropy = - (domain_pred * torch.log2(domain_pred + eps) +
        #              (1 - domain_pred) * torch.log2(1 - domain_pred + eps))
        #
        # # 3. 计算权重：混淆程度高（熵大）的样本权重小，混淆程度低（熵小）的权重大
        # # 使用熵的倒数作为基础权重
        # base_weight = 1.0 / (entropy + eps)
        #
        # # 归一化权重，使权重在0.5到2.0之间
        # min_weight, max_weight = 0.5, 2.0
        # normalized_weight = min_weight + (max_weight - min_weight) * (
        #         (base_weight - base_weight.min()) / (base_weight.max() - base_weight.min() + eps)
        # )
        #
        # # 4. 应用梯度反转层（传入权重）
        # # 注意：这里将归一化后的权重传入梯度反转层
        # x = ReverseLayerF.apply(x, lamb, normalized_weight)
        #
        # # 5. 重新计算域分类结果（经过梯度反转层后）
        # domain_pred_after = self.domain_classifier(x)
        #
        # # 6. 计算对抗损失（使用带权重的BCE损失）
        # loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        # per_sample_loss = loss_fn(domain_pred_after, domain_label.float())
        #
        # # 7. 应用权重到损失（混淆程度高的样本损失权重小）
        # # weighted_loss = per_sample_loss * normalized_weight
        # # loss_adv = weighted_loss.mean()
        #
        #
        # return loss_adv


class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha, weight):
        """
        前向传播：直接返回输入
        - x: 输入特征
        - alpha: 梯度反转强度（标量）
        - weight: 每个样本的权重（向量，形状[batch_size, 1]）
        """
        ctx.save_for_backward(weight)  # 保存权重用于反向传播
        ctx.alpha = alpha
        return x.clone()  # 返回输入的副本

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播：应用梯度反转和加权
        - grad_output: 上一层的梯度
        """
        weight, = ctx.saved_tensors

        # 应用梯度反转和加权
        # 1. 反转梯度方向（取负）
        # 2. 乘以全局强度alpha
        # 3. 乘以每个样本的权重
        grad_input = grad_output.neg() * ctx.alpha * weight

        # 返回梯度，None对应alpha和weight的梯度（不需要）
        return grad_input, None, None


class Discriminator(nn.Module):
    def __init__(self, input_dim=1325, hidden_dim=512):
        super(Discriminator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 域分类器网络结构
        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)  # 输出层不使用sigmoid，返回logits
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        # 确保输入是二维的 [batch_size, features]
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.layers(x)

#
#
# class LambdaSheduler(nn.Module):
#     def __init__(self, gamma=1.0, max_iter=1000, **kwargs):
#         super(LambdaSheduler, self).__init__()
#         self.gamma = gamma
#         self.max_iter = max_iter
#         self.curr_iter = 0
#
#     def lamb(self):
#         p = self.curr_iter / self.max_iter
#         lamb = 2. / (1. + np.exp(-self.gamma * p)) - 1
#         return lamb
#
#     def step(self):
#         self.curr_iter = min(self.curr_iter + 1, self.max_iter)
#
# #
# class AdversarialLoss(nn.Module):
#     '''
#     Acknowledgement: The adversarial loss implementation is inspired by http://transfer.thuml.ai/
#     '''
#
#     def __init__(self, gamma=1.0, max_iter=1000, use_lambda_scheduler=True, **kwargs):
#         super(AdversarialLoss, self).__init__()
#         self.domain_classifier = Discriminator(input_dim=1325)
#         self.use_lambda_scheduler = use_lambda_scheduler
#         if self.use_lambda_scheduler:
#             self.lambda_scheduler = LambdaScheduler(gamma, max_iter)
#
#
#
#     def forward(self, source, target):
#         lamb = 1.0
#         if self.use_lambda_scheduler:
#             lamb = self.lambda_scheduler.lamb()
#             self.lambda_scheduler.step()
#
#
#         source_loss = self.get_adversarial_result(source, True, lamb)
#         target_loss = self.get_adversarial_result(target, False, lamb)
#         adv_loss = 0.5 * (source_loss + target_loss)
#
#         return adv_loss
#
#     def get_adversarial_result(self, x, source=True, lamb=1.0):

    #     device = x.device
    #
    #     # 计算权重
    #     domain_pred = torch.sigmoid(self.domain_classifier(x))
    #     eps = 1e-7
    #     entropy = - (domain_pred * torch.log2(domain_pred + eps) +
    #                  (1 - domain_pred) * torch.log2(1 - domain_pred + eps))
    #     base_weight = 1.0 / (entropy + eps)
    #     normalized_weight = 0.5 + 1.5 * (base_weight - base_weight.min()) /(base_weight.max() - base_weight.min() + eps)
    #
    # # 应用梯度反转层（不带权重）
    #     x = ReverseLayerF.apply(x, lamb, torch.ones_like(normalized_weight))
    #     domain_pred_logits = self.domain_classifier(x)
    #
    #
    # # 计算加权损失
    #     domain_label = torch.ones(len(x), 1, device=device) if source else torch.zeros(len(x), 1, device=device)
    #     loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    #     per_sample_loss = loss_fn(domain_pred_logits, domain_label.float())
    #     return (per_sample_loss * normalized_weight).mean()
#
#         x = ReverseLayerF.apply(x, lamb)
#         domain_pred = self.domain_classifier(x)
#         device = domain_pred.device
#         if source:
#             domain_label = torch.ones(len(x), 1).long()
#         else:
#             domain_label = torch.zeros(len(x), 1).long()
#
#         loss_fn = nn.BCEWithLogitsLoss(reduction='none')  # 返回每个样本的损失
#
# #         # 安全计算信息熵（避免log(0)）
# #         # with torch.no_grad():
# #         #     # 将logits转换为概率
# #         #     prob = torch.sigmoid(domain_pred)
# #         #     # 添加小常数避免log(0)
# #         #     eps = 1e-7
# #         #     entropy = - (prob * torch.log2(prob + eps) + (1 - prob) * torch.log2(1 - prob + eps))
# #         #     weight = 1.0 + entropy  # 信息熵越大，权重越大
# #         #
# #         # # 计算每个样本的损失
# #         # per_sample_loss = loss_fn(domain_pred, domain_label.float())
# #         #
# #         # # 加权损失并聚合为标量
# #         # weighted_loss = weight * per_sample_loss
# #         # loss_adv = weighted_loss.mean()  # 取平均值变成标量
# #         #
# #         # return loss_adv
#
#         # loss_fn = nn.BCEWithLogitsLoss()
#
#
#         weight = domain_pred * torch.log2(domain_pred) + (1 - domain_pred) * torch.log2(1 - domain_pred)
#
#
#         # loss_adv = loss_fn(domain_pred, domain_label.float().to(device))
#         # 梯度加权对抗学习
#         loss_adv = (weight * loss_fn(domain_pred, domain_label.float().to(device)))
#         return loss_adv
# #
#
# class ReverseLayerF(Function):
#     @staticmethod
#     def forward(ctx, x, alpha):
#         ctx.alpha = alpha
#         return x.view_as(x)
#
#     @staticmethod
#     def backward(ctx, grad_output):
#         # output = grad_output.neg() * ctx.alpha*(1+weight)
#         output = grad_output.neg() * ctx.alpha
#         return output, None

#
# class Discriminator(nn.Module):
#     def __init__(self, input_dim=1325, hidden_dim=256):
#         super(Discriminator, self).__init__()
#         self.input_dim = input_dim
#         self.hidden_dim = hidden_dim
#         layers = [
#             nn.Linear(input_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1),
#             nn.Sigmoid()
#         ]
#         self.layers = torch.nn.Sequential(*layers)
#
#     def forward(self, x):
#         x = x.view(x.size(0), -1)
#         return self.layers(x)