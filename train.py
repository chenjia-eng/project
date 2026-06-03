from __future__ import print_function
import argparse
import random

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import f1_score, precision_score, recall_score, matthews_corrcoef, confusion_matrix
from sklearn.model_selection import train_test_split
import os
import math
from xgboost.callback import EarlyStopping
import Mamba as models
# import Mamba2 as models
# from 其他模型和不同编码方式.模型 import rnn as models
from torch.utils import model_zoo
import proxynca
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import adv
from torch.utils.data import Dataset, DataLoader

from 其他模型和不同编码方式.编码方式.one import util

# from zuizhong.test_tsne_domain import checkpoint_path, proxcy_path

no_cuda = False
cuda = torch.cuda.is_available()
from torchvision import datasets, transforms

# Training settings
batch_size = 64
iteration = 800
lr = [0.001, 0.01]
momentum = 0.9
seed = 18
log_interval = 10
l2_decay = 5e-4

src_name = "拟南芥"
tgt_name = "玉米"

torch.manual_seed(seed)
if cuda:
    torch.cuda.manual_seed(seed)

kwargs = {'num_workers': 1, 'pin_memory': True} if cuda else {}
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
# source_data = pd.read_csv("/mnt/Arab_Pack.csv")
# source_data = pd.read_csv("/mnt/Oryza_Pack.csv")
# source_data = pd.read_csv("/mnt/Solanum_Pack.csv")
# source_data = pd.read_csv("/mnt/alll_data.csv")
source_data = pd.read_csv("D:\\python project\\pythonProject3\\zuizhong\\alll_data.csv")
source_pssm = source_data.iloc[:, 1:-1].values
source_label = source_data.iloc[:, -1].values

# target_data = pd.read_csv("/mnt/Oryza_Pack.csv")
# target_data = pd.read_csv("/mnt/Arab_Pack.csv")

# target_data = pd.read_csv("/mnt/Vitis_Pack.csv")
# target_data = pd.read_csv("/mnt/Zea_Pack.csv")
target_data = pd.read_csv("D:\\学姐project1\\pythonProject1\\test2\\Triticum2.csv")
# target_data = pd.read_csv("D:\\python project\\pythonProject3\\data_store\\alll_target_data.csv")
# target_data = pd.read_csv("/mnt/Glycine_Pack.csv")
# target_data = pd.read_csv("/mnt/Sorghum_Pack.csv")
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


# 再转换成dataset
train_dataset = ProteinDataset(source_train, source_train_label)  # 源域训练集0.7
test_dataset = ProteinDataset(target_train, target_train_label)  # 目标域训练集0.3
test_dataset_test = ProteinDataset(target_val, target_val_label)  # 目标域测试集0.7

# src_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)
# tgt_test_loader = DataLoader(test_dataset, batch_size=64, shuffle=True, drop_last=True)
# tgt_test_loader_test = DataLoader(test_dataset_test, batch_size=64, shuffle=True, drop_last=True)
src_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
# tgt_batch_size = int(src_loader.batch_size * (len(test_dataset) / len(train_dataset)))
# tgt_test_loader = DataLoader(test_dataset, batch_size=max(1, tgt_batch_size), shuffle=True)
tgt_test_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)
tgt_test_loader_test = DataLoader(test_dataset_test, batch_size=64, shuffle=True)

len_src_loader = len(src_loader) # 计算源域数据的迭代次数，即总批次数
print(len_src_loader)
# tgt_pseudo_dataset_len = len(tgt_pseudo_loader.dataset)

tgt_loader_len = len(tgt_test_loader)
print(tgt_loader_len)
tgt_dataset_test_len = len(test_dataset_test)

n_epoch = 100
early_stop = 25
len_src_loader = len(src_loader)

total_iterations = n_epoch * len_src_loader

def train(model):
    epoch_train_loss = []
    epoch_test_loss = []
    stop = 0
    class_names = ['class1', 'class2']
    best_acc = 0
    len_src_loader = len(src_loader)

    # 源域原型损失
    criterion = proxynca.ProxyNCA(nb_classes=2,
                                  sz_embedding=256).cuda()
    # 对抗损失
    adv_grl = adv.AdversarialLoss().cuda()

    criterion_tgt = proxynca.ProxyNCA(nb_classes=2,
                                      sz_embedding=256).cuda()

    # 改用余弦退火学习率
    from torch.optim.lr_scheduler import CosineAnnealingLR
    # optimizer = optim.Adam(model.parameters(), lr=0.001) # 84.82

    # optimizer = optim.SGD(
    #     model.parameters(),
    #     lr=0.001,  # SGD 通常需要比 Adam 更大的初始学习率
    #     momentum=0.9,  # 动量加速收敛并减少震荡
    #     weight_decay=1e-4  # 正则化防止过拟合
    # ) #84.63
    #
    optimizer = torch.optim.SGD([
        {'params': model.sharedNet.parameters(), 'lr': lr[0]},
        {'params': model.cls_fc.parameters(), 'lr': lr[1]},
        {'params': model.cls_fc1.parameters(), 'lr': lr[1]},
        {'params': criterion.parameters(), 'lr': lr[1]},
        {'params': criterion_tgt.parameters(), 'lr': lr[1]},
        {'params': adv_grl.parameters(), 'lr': lr[0]},
    ], lr=lr[0], momentum=momentum, weight_decay=l2_decay) # 85.19
    # optimizer = torch.optim.AdamW([
    #     {'params': model.sharedNet.parameters(), 'lr': lr[0]},
    #     {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    #     {'params': model.cls_fc1.parameters(), 'lr': lr[1]},
    #     {'params': criterion.parameters(), 'lr': lr[1]},
    #     {'params': criterion_tgt.parameters(), 'lr': lr[1]},
    #     {'params': adv_grl.parameters(), 'lr': lr[0]},
    # ], lr=lr[0], weight_decay=l2_decay) # 85.19

    # 替换原来的手动调整
    # scheduler = CosineAnnealingLR(optimizer, T_max=total_iterations, eta_min=1e-6)
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)

    # optimizer = torch.optim.Adam(
    #     params=model.parameters(),
    #     lr=0.001,  # 默认学习率，兼顾速度与稳定性
    #     betas=(0.9, 0.999),  # 默认动量参数，平衡动量与噪声
    #     eps=1e-08,  # 默认数值稳定性
    #     weight_decay=1e-4,  # 轻度正则化防止过拟合
    #     amsgrad=False  # 先尝试标准 Adam
    # )

    for epoch in range(1, n_epoch + 1):
        model.train()
        train_loss = util.AverageMeter()
        src_iter = iter(src_loader)
        tgt_iter = iter(tgt_test_loader)

        for batch_idx in range(len_src_loader):
            iteration = (epoch - 1) * len_src_loader + batch_idx
            total_iterations = n_epoch * len_src_loader

            optimizer.param_groups[0]['lr'] = lr[0] / math.pow((1 + 10 * (iteration - 1) / total_iterations), 0.75)
            optimizer.param_groups[1]['lr'] = lr[1] / math.pow((1 + 10 * (iteration - 1) / total_iterations), 0.75)

            try:
                src_data, src_label = next(src_iter)
            except Exception as err:
                src_iter = iter(src_loader)
                src_data, src_label = next(src_iter)

            if cuda:
                src_data, src_label = src_data.cuda(), src_label.cuda()
                # tgt_data, tgt_label = tgt_data.cuda(), tgt_label.cuda()

            try:
                tgt_data, tgt_label = next(tgt_iter)

            except Exception as err:
                tgt_iter = iter(tgt_test_loader)
                tgt_data, tgt_label = next(tgt_iter)
            if cuda:
                tgt_data, tgt_label = tgt_data.cuda(), tgt_label.cuda()

            # src_data = src_data.unsqueeze(1)
            optimizer.zero_grad()

            src_pred, src_ce, src_feat = model(src_data)

            src_loss, src_proxcy = criterion(src_pred, src_label.cuda(), None)
            src_ce_loss = F.nll_loss(F.log_softmax(src_ce, dim=1), src_label)

            # tgt_data = tgt_data.unsqueeze(1)
            tgt_pred, tgt_ce, tgt_feat = model(tgt_data)
            tgt_loss, tgt_proxcy = criterion_tgt(tgt_pred, tgt_label.cuda(), None)
            _, proxcy = criterion_tgt(src_pred, src_label.cuda(), None)
            # class_dis = mmd.mmd_rbf_noaccelerate(src_proxcy,tgt_proxcy)
            class_dis = proxcy_dis(src_proxcy, tgt_proxcy)
            # class_dis = proxcy_dis_contra1(src_proxcy, tgt_proxcy)
            tgt_ce_loss = F.nll_loss(F.log_softmax(tgt_ce, dim=1), tgt_label)
            adv_loss = adv_grl(src_feat, tgt_feat)

            current_progress = iteration / total_iterations
            ce_weight = 0.5 * (1 - current_progress)  # 随训练进度减少对抗损失权重
            adv_weight = 0.5 + current_progress * 0.5  # 增加分类损失权重

            loss_all = (src_loss + tgt_loss +
                        ce_weight * (src_ce_loss + tgt_ce_loss) +
                        adv_weight * adv_loss +
                        0.3 * class_dis)  # 降低原型对齐权重
            # loss_all = (tgt_loss + src_loss + 0.5 * class_dis + 0.5 * adv_loss + 0.5 * src_ce_loss + 0.5 * tgt_ce_loss)

            loss_all.backward()
            optimizer.step()
            # scheduler.step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 裁剪到最大范数 1.0
            train_loss.update(loss_all.item())

        # for name, param in model.named_parameters():
        #     if param.grad is not None:
        #         print(f"Gradient norm of {name}: {param.grad.norm()}")

        epoch_train_loss.append(train_loss.avg)

        model.eval()
        correct, test_loss, f1, p1, r1, m1, final_preds, final_labels = test(model, proxcy)
        # scheduler.step(correct)

        total = 0
        # test_loss = util.AverageMeter()

        epoch_test_loss.append(test_loss.avg)

        print(f'Epoch: [{epoch:2d}/{n_epoch}], Loss: {train_loss.avg:.4f}, '
              f'Test Acc: {correct:.4f}, tgt_loss:{tgt_loss:.2f}, adv_loss:{adv_loss:.2f}, src_loss:{src_loss:.2f}')

    # 早停机制
        if correct > best_acc:
            best_acc = correct
            stop = 0
            # plot_confusion_matrix(final_labels, final_preds, class_names, 'con.png')
            print(
                f'Epoch: [{epoch:2d}/{n_epoch}], Loss: {train_loss.avg:.4f}, '
                f'Test Acc: {correct:.4f}, f1:{f1:.4f}, p1:{p1:.4f}, r1:{r1:.4f}, m1:{m1:.4f}')
            # 保存最佳模型 (可选)
            # torch.save(model.state_dict(), 'best_model.pth')
        else:
            stop += 1

        # if stop >= early_stop:
        #     # print(f"Early stopping at epoch {epoch}")
        #
        #     # plot_confusion_matrix(final_labels, final_preds, class_names, 'con.png')
        #
        #     break


        # 绘制损失曲线
    # plt.figure(figsize=(10, 6))
    plt.figure(figsize=(8, 8))
    # plt.subplot(1, 2, 1)

    plt.plot(range(1, len(epoch_train_loss) + 1), epoch_train_loss, 'b-', alpha=0.5, label='Training Loss')
    # plt.plot(range(1, iteration + 1), loss_history, 'b-', alpha=0.5, label='Training Loss')
    plt.xlabel('Epochs', fontsize=20)
    plt.ylabel('Loss', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    # plt.title('Training Loss')
    plt.legend(fontsize=20)
    # plt.savefig("训练损失-小麦", dpi=300, bbox_inches='tight')
    # plt.grid(True)
    plt.show()


    # plt.subplot(1, 2, 2)
    plt.figure(figsize=(8, 8))
    plt.plot(range(1, len(epoch_test_loss) + 1), epoch_test_loss, 'r-', label='Test Loss')
    plt.xlabel('Epochs', fontsize=20)
    plt.ylabel('Loss', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    # plt.title('Train and Test Loss')
    plt.legend(fontsize=20)
    # plt.savefig("测试损失", dpi=300, bbox_inches='tight')
    # plt.grid(True)
    # plt.show()
    # plt.tight_layout(pad=3.0)
    # plt.savefig("损失.png", dpi=300, bbox_inches='tight')
    # plt.savefig("测试损失-小麦.png", dpi=300, bbox_inches='tight')
    plt.show()
    # plt.savefig("损失-zea", dpi=300, bbox_inches='tight')

    print(f'Best Transfer Accuracy: {best_acc:.4f}')
    return best_acc

def proxcy_dis(source, target):
    sim = torch.cosine_similarity(source, target)
    dis = 1 - sim
    loss = torch.mean(dis)
    return loss

def proxcy_dis_contra1(source, target):
    sim = torch.mm(source, target.t())
    dis = 1 - sim
    T = torch.eye(2).cuda()
    loss = torch.sum(-T * F.log_softmax(-dis, -1), -1)
    return loss.mean()

def test(model, proxcy):
    model.eval()
    correct = 0
    correct1 = 0
    class_names = ['Class0', 'Class1']
    features = []  # 存储特征
    domain_labels = [] # 存储域标签
    target = []
    pred_all = []
    total = 0
    test_loss = util.AverageMeter()
    final_preds = []
    final_labels = []
    with torch.no_grad():
        bs_index = 0
        for tgt_test_data, tgt_test_label in tgt_test_loader_test:
            # tgt_test_data = tgt_test_data.unsqueeze(1)

            if cuda:
                tgt_test_data, tgt_test_label = tgt_test_data.cuda(), tgt_test_label.cuda()
            # tgt_test_data, tgt_test_label = Variable(tgt_test_data), Variable(tgt_test_label)
            tgt_pred, ce_pred, feat = model(tgt_test_data)
            features.append(feat.cpu().numpy())
            domain_labels.extend([1] * len(tgt_test_label))

            # 计算二分类交叉熵损失
            loss = F.cross_entropy(ce_pred, tgt_test_label)

            distances = torch.cdist(tgt_pred, proxcy)
            prob = F.softmax(-distances, -1).max(1)[0]

            pred = distances.data.min(1)[1]  # get the index of the max log-probability
            ###change the labels of dataloader
            pred_np = np.array(pred.cpu())
            # tgt_test_loader.dataset.targets[0+32*bs_index:31+32*bs_index]= pred_np
            correct += pred.eq(tgt_test_label.data.view_as(pred)).cpu().sum()

            total += tgt_test_label.size(0)
            # test_loss.update(loss.item())
            test_loss.update(loss.item(), n=tgt_test_label.size(0))
            final_preds.extend(pred.cpu().numpy())
            final_labels.extend(tgt_test_label.cpu().numpy())
            # test_loss += loss.item() * tgt_test_label .size(0)

    # avg_loss = test_loss / total
    accuracy = correct / total
    final_f1 = f1_score(final_labels, final_preds, average='binary') * 100
    final_precision = precision_score(final_labels, final_preds, average='binary') * 100
    final_recall = recall_score(final_labels, final_preds, average='binary') * 100
    final_mcc = matthews_corrcoef(final_labels, final_preds)
    return accuracy, test_loss, final_f1, final_precision, final_recall, final_mcc, final_preds, final_labels


import seaborn as sns
# 绘制混淆矩阵
def plot_confusion_matrix(true_labels, pred_labels, classes, filename="混淆矩阵图.png"):
    cm = confusion_matrix(true_labels, pred_labels)

    plt.figure(figsize=(6, 6))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes,
                yticklabels=classes,
                annot_kws={"size": 20})

    # 获取颜色条对象并设置其标签字体大小
    cbar = ax.collections[0].colorbar
    # cbar.ax.tick_params(labelsize=20)  # 颜色条刻度标签大小
    # cbar.set_label('Count', fontsize=14)

    ax.set_xticklabels(ax.get_xticklabels(), fontsize=20)  # X轴类别标签
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=20)  # Y轴类别标签

    # plt.title('Confusion Matrix')
    plt.ylabel('True Label', fontsize=20)
    plt.xlabel('Predicted Label', fontsize=20)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    # model = models.DANNet(num_classes=10)
    dim = source_pssm.shape[-1]
    model = models.TransferNet(d_model=dim, d_state=16,
                              d_conv=4, expand=2,
                              num_classes=2).to("cuda")
    # model = models.MambaModel(d_model=dim, d_state=16, d_conv=4, expand=2, num_classes=2).to("cuda")

    # optimizer = model.get_optimizer()


    print(model)
    if cuda:
        model.cuda()
    train(model)

# putao:Adamw+test_acc更新
# 大豆玉米：sgd
# 高粱：