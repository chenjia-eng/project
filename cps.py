import argparse
import torch
import os

from numpy.lib.utils import source
from sklearn.metrics import f1_score, recall_score, precision_score, matthews_corrcoef
# import data_loader
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# import models
from 其他模型和不同编码方式.编码方式.one import util
import numpy as np
import random
import pandas as pd
import os
import sys
# from gensim.models import Word2Vec
from sklearn.decomposition import PCA
from 其他模型和不同编码方式.模型 import mamba_model, transfotmer, mamba_model1
from 其他模型和不同编码方式.模型 import rnn
from 其他模型和不同编码方式.模型.cnn import SimpleCNN, SimpleCNN1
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

# Command setting
# parser = argparse.ArgumentParser(description='DDC_DCORAL')
# parser.add_argument('--model', type=str, default='resnet50')
# parser.add_argument('--batchsize', type=int, default=32)
# parser.add_argument('--src', type=str, default='amazon')
# parser.add_argument('--tar', type=str, default='webcam')
# parser.add_argument('--n_class', type=int, default=31)
# parser.add_argument('--lr', type=float, default=1e-3)
# parser.add_argument('--n_epoch', type=int, default=100)
# parser.add_argument('--momentum', type=float, default=0.9)
# parser.add_argument('--decay', type=float, default=5e-4)
# parser.add_argument('--data', type=str,
#                     default='../111')
# parser.add_argument('--early_stop', type=int, default=20)
# parser.add_argument('--lamb', type=float, default=.01)
# parser.add_argument('--trans_loss', type=str, default='dann')
# args = parser.parse_args()
n_epoch = 100
early_stop=20
def test(model, target_test_loader):
    model.eval()
    test_loss = util.AverageMeter()
    correct = 0
    final_labels = []
    final_preds = []
    criterion = torch.nn.CrossEntropyLoss()
    len_target_dataset = len(target_test_loader.dataset)
    # hidden_size = 64  # 二分类
    num_layers = 2
    with torch.no_grad():
        for data, target in target_test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            # h0 = torch.zeros(num_layers*2, data.size(0), hidden_size).to(DEVICE)
            # s_output = model.predict(data)
            # s_output = model(data,h0)
            # s_output = model(torch.reshape(data, (data.size(0), 1, -1)))
            # s_output = model(
            #     data)
            # s_output = model(data.unsqueeze(1))

            s_output = model(data)
            loss = criterion(s_output, target)

            test_loss.update(loss.item())
            pred = torch.max(s_output, 1)[1]
            correct += torch.sum(pred == target)


            final_preds.extend(pred.cpu().numpy())
            final_labels.extend(target.cpu().numpy())


    # print("Unique labels:", np.unique(final_labels))
    # print("Label counts:", np.bincount(final_labels))
    acc = 100. * correct / len_target_dataset
    final_f1 = f1_score(final_labels, final_preds, average='binary') * 100
    final_precision = precision_score(final_labels, final_preds, average='binary') * 100
    final_recall = recall_score(final_labels, final_preds, average='binary') * 100
    final_mcc = matthews_corrcoef(final_labels, final_preds)
    # return acc
    return acc, final_f1, final_precision, final_recall, final_mcc


def train(source_loader, source_test_loader, model, optimizer):
    len_source_loader = len(source_loader)
    # len_target_loader = len(target_train_loader)
    best_acc = 0
    stop = 0
    # hidden_size=64
    num_layers=2
    for e in range(n_epoch):
        stop += 1
        train_loss_clf = util.AverageMeter()
        # train_loss_transfer = utils.AverageMeter()
        # train_loss_total = utils.AverageMeter()
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        for src_batch in source_loader:
            data_source, label_source = src_batch[0].to("cuda"), src_batch[1].to("cuda")
            # print("l",data_source.shape)
            # h0 = torch.zeros(num_layers*2, data_source.size(0), hidden_size).to(DEVICE)
            # data_target, _ = tgt_batch[0].to("cuda"), tgt_batch[1].to("cuda")
            # data_source, label_source = data_source.to(
            #     DEVICE), label_source.to(DEVICE)
            # data_target = data_target.to(DEVICE)

            optimizer.zero_grad()
            # label_source_pred= model(data_source,h0)
            # label_source_pred = model(torch.reshape(data_source, (data_source.size(0), 1, -1)))
            # label_source_pred= model(
            #     data_source)
            # label_source_pred= model(data_source.unsqueeze(1))
            label_source_pred= model(data_source)
            clf_loss = criterion(label_source_pred, label_source)
            loss = clf_loss
            # 检查输出
            if torch.isnan(label_source_pred).any():
                print("跳过含NaN的批次")
                continue
            # 检查损失
            if torch.isnan(loss):
                print("检测到NaN损失，跳过更新")
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            loss.backward()
            optimizer.step()
            train_loss_clf.update(loss.item())
            # train_loss_transfer.update(transfer_loss.item())
            # train_loss_total.update(loss.item())
        # Test
        acc, f1, p1, r1, mcc = test(model, source_test_loader)
        # acc = test(model, source_test_loader)
        # log.append(
        #     [e, train_loss_clf.avg, train_loss_transfer.avg, train_loss_total.avg, acc.cpu().numpy()])
        # pd.DataFrame.from_dict(log).to_csv('train_log.csv', header=[
        #     'Epoch', 'Cls_loss', 'Transfer_loss', 'Total_loss', 'Tar_acc'])
        print(f'Epoch: [{e:2d}/{n_epoch}], cls_loss: {train_loss_clf.avg:.4f}, acc: {acc:.4f}')
        if best_acc < acc or e==99:
            best_acc = acc
            stop = 0
            print(f'epoch{e}/{n_epoch}, acc:{acc:4f}, f1:{f1:4f}, p1；{p1:4f}, r1:{r1:4f}, mcc:{mcc}')
        # if stop >= early_stop:
        #     break
    print('Transfer result: {:.4f}'.format(best_acc))
    # print(f'epoch{e}/{n_epoch}, acc:{acc:4f}, f1:{f1:4f}, p1；{p1:4f}, r1:{r1:4f}, mcc:{mcc}')



# def load_data(src, tar, root_dir):
#     folder_src = os.path.join(root_dir, src)
#     folder_tar = os.path.join(root_dir, tar)
#     source_loader = data_loader.load_data(
#         folder_src, args.batchsize, True, {'num_workers': 4})
#     target_train_loader = data_loader.load_data(
#         folder_tar, args.batchsize, True, {'num_workers': 4})
#     target_test_loader = data_loader.load_data(
#         folder_tar, args.batchsize, False, {'num_workers': 4})
#     return source_loader, target_train_loader, target_test_loader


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
        sequence += [0]*(target_length-len(sequence))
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


    # source_data = pd.read_csv("/mnt/Arab_Pack.csv")
    source_data = pd.read_csv("/mnt/Solanum_Pack.csv")
    # source_data = pd.read_csv("/mnt/Oryza_Pack.csv")

    # source_data = pd.read_csv("/mnt/pycharm_project_558/zuizhong/Arab_Pack.csv")
    # source_data = pd.read_csv("../data/Arab_Pack.csv")
    # source_sequences = source_data.iloc[:,1].values
    source_sequences = source_data.iloc[:, 1:-1].values
    print("g", source_sequences.shape)
    source_labels = source_data.iloc[:, -1]

    # encoded_sequences = [encode_sequence(seq) for seq in source_sequences]
    # processed_sequences = process_sequences(source_sequences, amino_acid_to_vec, target_length=500)
    # sentences = [list(protein_sequence) for protein_sequence in source_sequences]

    # 训练Word2Vec模型
    # vector_size: 嵌入向量的维度
    # window: 上下文窗口大小
    # min_count: 忽略总频率低于此值的所有单词
    # workers: 训练模型时使用的线程数
    # model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4)

    # 将示例蛋白质序列转换为嵌入向量
    # for protein_sequence in source_sequences:
    #     embedding = protein_to_embedding(protein_sequence, model)
    # processed_sequences = [protein_to_embedding(protein_sequence, model) for protein_sequence in source_sequences]
    # processed_sequences=np.array(processed_sequences)
    # target_data = pd.read_csv("../data_S/HHData.csv")
    # target_sequences = target_data.iloc[:, 1:-1].values
    # target_labels = target_data.iloc[:, -1]

    # source_data2 = pd.read_csv("Arab_ESM.csv")
    # source_sequences2 = source_data2.iloc[:, 1:-1].values
    # source_labels2 = source_data2.iloc[:, -1]
    #
    # target_data2 = pd.read_csv("Oryza_ESM.csv")
    # target_sequences2 = target_data2.iloc[:, 1:-1].values
    # target_labels2 = target_data2.iloc[:, -1]

    # pca = PCA(n_components=100)
    # source_sequences2 = pca.fit_transform(source_sequences2)
    # target_sequences2 = pca.fit_transform(target_sequences2)

    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    #


    # scaler = StandardScaler()
    # source_sequences = scaler.fit_transform(source_sequences)
    # target_sequences = scaler.transform(target_sequences)

    # scaler2 = StandardScaler()
    # source_sequences2 = scaler2.fit_transform(source_sequences)
    # target_sequences2 = scaler2.transform(target_sequences)
    #
    # source_sequences=np.concatenate([source_sequences,source_sequences2],axis=1)
    # target_sequences=np.concatenate([target_sequences,target_sequences2],axis=1)

    source_train, source_test, source_train_label, source_test_label, = train_test_split(source_sequences,
                                                                                         source_labels, test_size=0.7,
                                                                                         random_state=300)
    # target_train, target_test, target_train_label, target_test_label, = train_test_split(target_sequences,
    #                                                                                      target_labels, test_size=0.7,
    #                                                                                      random_state=300)

    # target_data = pd.read_csv("data2/Glycine_Test.csv")
    # test_sequences = target_data.iloc[:, 1:-1].values
    # test_labels = target_data.iloc[:, -1]

    # from sklearn.preprocessing import MinMaxScaler,StandardScaler
    # scaler=MinMaxScaler()
    # source_sequences=scaler.fit_transform(source_sequences)
    # target_sequences=scaler.fit_transform(target_sequences)

    # 转换为张量
    source_feature_tensor = torch.tensor(source_train, dtype=torch.float32)
    source_test_feature_tensor = torch.tensor(source_test, dtype=torch.float32)
    # target_feature_tensor = torch.tensor(target_train, dtype=torch.float32)
    # test_feature_tensor = torch.tensor(target_test, dtype=torch.float32)
    source_labels_tensor = torch.tensor(source_train_label.values, dtype=torch.long)
    source_test_labels_tensor = torch.tensor(source_test_label.values, dtype=torch.long)
    # target_labels_tensor = torch.tensor(target_train_label.values, dtype=torch.long)
    # test_labels_tensor = torch.tensor(target_test_label.values, dtype=torch.long)

    # 定义数据集和加载器
    source_dataset = TensorDataset(source_feature_tensor, source_labels_tensor)
    source_loader = DataLoader(source_dataset, batch_size=32, shuffle=True)
    source_test_loader = DataLoader(TensorDataset(source_test_feature_tensor, source_test_labels_tensor), batch_size=32,
                                    shuffle=True)
    # test_dataset = TensorDataset(test_feature_tensor, test_labels_tensor)
    # test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

    # target_dataset = TensorDataset(target_feature_tensor, target_labels_tensor)
    # target_train, target_test = train_test_split(target_dataset, test_size=0.7, random_state=300)
    # target_loader = DataLoader(target_dataset, batch_size=32, shuffle=True)
    # target_test_loader = DataLoader(TensorDataset(test_feature_tensor, test_labels_tensor), batch_size=32, shuffle=True)

    # print(f'Src: {src_domain}, Tar: {tar_domain}')
    # source_loader, target_train_loader, target_test_loader = load_data(
    #     src_domain, tar_domain, args.data)
    # # d_model = source_sequences.shape[1]
    # hidden_size = 64  # 二分类
    # # # hidden_size = 128 #四分类
    # num_layers = 2
    # output_size = 2
    # # # model = rnn.RNN(10000, hidden_size, num_layers, output_size).to(DEVICE)
    # model = rnn.LSTM(1325, hidden_size, num_layers, output_size).to(DEVICE)



    # d_model = 1325sferNet(
    #     d_model=d_model, d_state=16, d_conv=4, expand=2, num_classes=2).to(DEVICE)
    # optimizer = model.get_opt
    # model = mamba_model1.Tranimizer()


    input_dim = 1325  # 20种氨基酸
    output_dim = 2  # 根据你的任务调整
    n_heads = 8
    n_layers = 6
    d_model = 64
    d_ff = 512
    dropout = 0.1
    batch_size = 32
    num_epochs = 10
    model = transfotmer.PTransformer(input_dim, output_dim, n_heads, n_layers, d_model, d_ff, dropout).to(DEVICE)



    # # # criterion = nn.CrossEntropyLoss()  # Use BCEWithLogitsLoss for binary classification
    # model = SimpleCNN1().to(DEVICE)

    # params = [
    #     {'params': self.mamba.parameters()},
    #     {'params': self.fc1.parameters()},
    #     {'params': self.fc2.parameters()},
    #     {'params': self.fc3.parameters()},
    # ]
    # optimizer = torch.optim.Adam(params, lr=0.0003)

    # weight_decay = 0.001
    # learning_rate = 0.001
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # d_model = source_sequences.shape[1]
    # model=SimpleCNN().to(DEVICE)
    # # model = TransferNet.TransferNet(
    # #     d_model=d_model, d_state=16, d_conv=4, expand=2, num_classes=2).to(DEVICE)
    # # optimizer = model.get_optimizer(args)
    # optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # optimizer = torch.optim.SGD([
    #     {'params': model.sharedNet.parameters()},
    #     {'params': model.cls_fc.parameters(), 'lr': lr[1]},
    #     {'params': model.cls_fc1.parameters(), 'lr': lr[1]},
    #
    # ], lr=lr[0], momentum=momentum, weight_decay=l2_decay)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    # train(source_loader, target_loader,
    #       target_test_loader, model, optimizer)
    train(source_loader, source_test_loader, model, optimizer)
    # torch.save(model.state_dict(), 'HHModel2.pkl')

# log.close()