import argparse
import math
import torch.nn.functional as F
import torch
import os
# import data_loader
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# import models
import util
import numpy as np
import random
import pandas as pd
import os
import sys
from gensim.models import Word2Vec
from sklearn.decomposition import PCA
import adv
from zuizhong import proxynca, Mamba3
from 其他模型和不同编码方式.模型 import mamba_model, transfotmer
from 其他模型和不同编码方式.模型 import rnn
from 其他模型和不同编码方式.模型.cnn import SimpleCNN
from 其他模型和不同编码方式.模型.gru import GruModel
from 其他模型和不同编码方式.模型.lstm import LSTM

# from 其他模型和不同编码方式.模型.transfotmer import  PTransformer

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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
# log_file_name = "Mamba_O_new.log"
# # 记录正常的 print 信息
# sys.stdout = Logger(log_file_name)
# # 记录 traceback 异常信息
# sys.stderr = Logger(log_file_name)
# torch.backends.cudnn.enabled = False

# log = open('log.txt', mode='a',encoding='utf-8')
iteration = 800
lr = [0.001, 0.001]
momentum = 0.9
n_epoch = 100
early_stop = 20
log_interval = 10
l2_decay = 5e-4


def test(model, proxcy):
    model.eval()
    test_loss = util.AverageMeter()
    correct = 0
    criterion = torch.nn.CrossEntropyLoss()
    len_target_dataset = len(target_test_loader.dataset)
    hidden_size = 64  # 二分类
    num_layers = 2
    with torch.no_grad():
        for data, target in target_test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            tgt_pred, s_output, feat = model(
                data)
            # s_output = model(data.unsqueeze(1))
            # s_output = model(data)
            loss = criterion(s_output, target)
            distance = torch.cdist(tgt_pred, proxcy)

            test_loss.update(loss.item())
            pred = distance.data.min(1)[1]
            # pred = torch.max(s_output, 1)[1]
            correct += torch.sum(pred == target)
    acc = 100. * correct / len_target_dataset
    return acc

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

def train(source_loader, target_loader, model, optimizer):
    len_src_loader = len(source_loader)
    # len_target_loader = len(target_train_loader)
    best_acc = 0
    stop = 0
    hidden_size = 64
    num_layers = 2

    # 源域原型损失
    criterion = proxynca.ProxyNCA(nb_classes=2,
                                  sz_embedding=256).cuda()
    # 对抗损失
    adv_grl = adv.AdversarialLoss().cuda()

    criterion_tgt = proxynca.ProxyNCA(nb_classes=2,
                                      sz_embedding=256).cuda()

    optimizer = torch.optim.SGD([
        {'params': model.sharedNet.parameters(), 'lr': lr[0]},
        {'params': model.cls_fc.parameters(), 'lr': lr[1]},
        {'params': model.cls_fc1.parameters(), 'lr': lr[1]},
        {'params': criterion.parameters(), 'lr': lr[1]},
        {'params': criterion_tgt.parameters(), 'lr': lr[1]},
        {'params': adv_grl.parameters(), 'lr': lr[0]},
    ], lr=lr[0], momentum=momentum, weight_decay=l2_decay)

    for epoch in range(1, n_epoch + 1):
        model.train()
        train_loss = util.AverageMeter()
        src_iter = iter(source_loader)
        tgt_iter = iter(target_test_loader)

        for batch_idx in range(len_src_loader):
            iteration = (epoch - 1) * len_src_loader + batch_idx
            total_iterations = n_epoch * len_src_loader

            optimizer.param_groups[0]['lr'] = lr[0] / math.pow((1 + 10 * (iteration - 1) / total_iterations), 0.75)
            optimizer.param_groups[1]['lr'] = lr[1] / math.pow((1 + 10 * (iteration - 1) / total_iterations), 0.75)

            try:
                src_data, src_label = next(src_iter)
                # tgt_data, tgt_label = tgt_iter.next()

            except Exception as err:
                src_iter = iter(source_loader)
                src_data, src_label = next(src_iter)

            src_data, src_label = src_data.cuda(), src_label.cuda()

            # if cuda:
            #     src_data, src_label = src_data.cuda(), src_label.cuda()
            # tgt_data, tgt_label = tgt_data.cuda(), tgt_label.cuda()

            try:
                tgt_data, tgt_label = next(tgt_iter)

            except Exception as err:
                tgt_iter = iter(target_loader)
                tgt_data, tgt_label = next(tgt_iter)

            tgt_data, tgt_label = tgt_data.cuda(), tgt_label.cuda()
            # if cuda:
            #     tgt_data, tgt_label = tgt_data.cuda(), tgt_label.cuda()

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
            ce_weight = 0.4 * (1 - current_progress)  # 随训练进度减少对抗损失权重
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

        model.eval()
        correct, test_loss, f1, p1, r1, m1 = test(model, proxcy)
        # scheduler.step(correct)

        print(f'Epoch: [{epoch:2d}/{n_epoch}], Loss: {train_loss.avg:.4f}, Test Acc: {correct:.4f}')

        # 早停机制
        if best_acc < correct:
            best_acc = correct
            stop = 0
        if stop >= early_stop:
            break
        print('Transfer result: {:.4f}'.format(best_acc))


amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
amino_acid_to_index = {amino_acid: idx for idx, amino_acid in enumerate(amino_acids)}


def encode_sequence(sequence, max_length=500):
    """
    对蛋白质序列进行one-hot编码，填充和截断。

    参数:
        sequence (str): 蛋白质序列
        max_length (int): 最大序列长度

    返回:
        numpy.ndarray: one-hot编码后的序列
    """
    # 将序列截断或填充至最大长度
    if len(sequence) > max_length:
        sequence = sequence[:max_length]
    else:
        sequence = sequence.ljust(max_length, 'X')  # 使用'X'表示填充的部分

    # 创建one-hot编码矩阵
    one_hot_encoded = np.zeros((max_length, len(amino_acids)), dtype=int)

    for i, amino_acid in enumerate(sequence):
        if amino_acid in amino_acid_to_index:
            index = amino_acid_to_index[amino_acid]
            one_hot_encoded[i, index] = 1

    return one_hot_encoded


# 示例序列


# 对所有序列进行编码
amino_acid_to_vec = {
    'A': 1,
    'C': 2,
    'D': 3,
    'E': 4,
    'F': 5,
    'G': 6,
    'H': 7,
    'I': 8,
    'K': 9,
    'L': 10,
    'M': 11,
    'N': 12,
    'P': 13,
    'Q': 14,
    'R': 15,
    'S': 16,
    'T': 17,
    'V': 18,
    'W': 19,
    'Y': 20
}


def encode_sequence1(sequence, amino_acid_to_vec):
    return [amino_acid_to_vec[aa] for aa in sequence if aa in amino_acid_to_vec]


def pad_or_truncate(sequence, target_length=500):
    # 截断
    if len(sequence) > target_length:
        sequence = sequence[:target_length]
    # 补齐
    elif len(sequence) < target_length:
        # padding_length = target_length - len(sequence)
        # padding = [np.zeros(sequence[0].shape)] * padding_length
        sequence += [0] * (target_length - len(sequence))
    return sequence


def process_sequences(sequences, amino_acid_to_vec, target_length=500):
    encoded_sequences = [encode_sequence1(seq, amino_acid_to_vec) for seq in sequences]
    padded_sequences = [pad_or_truncate(seq, target_length) for seq in encoded_sequences]
    return np.array(padded_sequences)


# 定义将蛋白质序列转换为嵌入向量的函数
def protein_to_embedding(protein_sequence, model):
    # 获取每个氨基酸的嵌入向量
    embedding_vectors = [model.wv[amino_acid] for amino_acid in protein_sequence if amino_acid in model.wv]
    # 如果序列中有模型未见过的氨基酸，embedding_vectors可能为空，这里进行检查
    if not embedding_vectors:
        return np.zeros(model.vector_size)
    # 将所有氨基酸的嵌入向量平均，得到蛋白质序列的嵌入表示
    protein_embedding = np.mean(embedding_vectors, axis=0)
    return protein_embedding


if __name__ == '__main__':
    SEED = 0
    random.seed(SEED)

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # src_domain, tar_domain = args.src, args.tar

    source_data = pd.read_csv("/mnt/pycharm_project_558/AllData.csv")

    # source_data = pd.read_csv("/mnt/pycharm_project_558/zuizhong/Arab_Pack.csv")
    # source_data = pd.read_csv("../data/Arab_Pack.csv")
    # source_sequences = source_data.iloc[:,1].values
    source_sequences = source_data.iloc[:, 1].values
    source_labels = source_data.iloc[:, -1]

    encoded_sequences = [encode_sequence(seq) for seq in source_sequences]
    # processed_sequences = process_sequences(source_sequences, amino_acid_to_vec, target_length=500)
    # sentences = [list(protein_sequence) for protein_sequence in source_sequences]

    target_data = pd.read_csv("/mnt/pycharm_project_558/Glycine_Pack.csv")
    target_sequences = target_data.iloc[:, 1].values
    target_labels = target_data.iloc[:, -1]

    target_sequences = [encode_sequence(seq) for seq in target_sequences]

    source_train, source_test, source_train_label, source_test_label, = train_test_split(encoded_sequences,
                                                                                         source_labels, test_size=0.3,
                                                                                         random_state=300)
    target_train, target_test, target_train_label, target_test_label, = train_test_split(target_sequences,
                                                                                         target_labels, test_size=0.7,
                                                                                         random_state=300)


    # 转换为张量
    source_feature_tensor = torch.tensor(source_train, dtype=torch.float32)
    source_test_feature_tensor = torch.tensor(source_test, dtype=torch.float32)
    target_feature_tensor = torch.tensor(target_train, dtype=torch.float32)
    test_feature_tensor = torch.tensor(target_test, dtype=torch.float32)
    source_labels_tensor = torch.tensor(source_train_label.values, dtype=torch.long)
    source_test_labels_tensor = torch.tensor(source_test_label.values, dtype=torch.long)
    target_labels_tensor = torch.tensor(target_train_label.values, dtype=torch.long)
    test_labels_tensor = torch.tensor(target_test_label.values, dtype=torch.long)

    # 定义数据集和加载器
    source_dataset = TensorDataset(source_feature_tensor, source_labels_tensor)
    source_loader = DataLoader(source_dataset, batch_size=32, shuffle=True)
    source_test_loader = DataLoader(TensorDataset(source_test_feature_tensor, source_test_labels_tensor), batch_size=32,
                                    shuffle=True)
    test_dataset = TensorDataset(test_feature_tensor, test_labels_tensor)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

    target_dataset = TensorDataset(target_feature_tensor, target_labels_tensor)
    target_train, target_test = train_test_split(target_dataset, test_size=0.7, random_state=300)
    target_loader = DataLoader(target_dataset, batch_size=32, shuffle=True)
    target_test_loader = DataLoader(TensorDataset(test_feature_tensor, test_labels_tensor), batch_size=32, shuffle=True)





    d_model = 20
    model = Mamba3.TransferNet(
        d_model=d_model, d_state=16, d_conv=4, expand=2, num_classes=2).to(DEVICE)
    optimizer = model.get_optimizer()

    # weight_decay = 0.001
    # learning_rate = 0.001
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # d_model = source_sequences.shape[1]

    # optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # train(source_loader, target_loader,
    #       target_test_loader, model, optimizer)
    train(source_loader, source_test_loader, model, optimizer)
    # torch.save(model.state_dict(), 'HHModel2.pkl')