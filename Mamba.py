import torch
import torch.nn as nn
from mamba_ssm import Mamba

#
class MambaModel(nn.Module):

    def __init__(self, d_model, d_state, d_conv, expand, num_classes):
        super(MambaModel, self).__init__()

        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.cls_fc = nn.Linear(d_model, 256)  # 添加线性层
        self.cls_fc1 = nn.Linear(d_model, num_classes)
        # self.cls_fc1 = nn.Linear(256, 2)

        # self.cls_fc1 = nn.Sequential(
        #     nn.Linear(d_model, 512),  # 增加维度
        #     nn.GELU(),  # 添加非线性激活
        #     nn.Dropout(0.3),
        #     nn.Linear(512, 256),
        #     nn.GELU(),
        #     nn.Dropout(0.3),
        #     nn.Linear(256, num_classes)
        # )# num_class应该设置为二，
        self.dropout = nn.Dropout(p=0.3)  # 例如，30% 的 dropout

    def forward(self, source):
        # print("Input1 shape:", source.shape)
        source = self.sharedNet(source)
        # print("After shareNet:", source.shape)
        # x = self.mamba(x)
        # x = self.fc(x)  # 最后的输出层
        source_proxcy = self.cls_fc(source)
        source_proxcy = self.dropout(source_proxcy)  # 例如，30% 的 dropout
        source = self.dropout(source)
        # print("final:", source.shape)
        CE = self.cls_fc1(source)
        # print("final:", source.shape)
        source = torch.squeeze(source, dim=1)  # 去掉多余的维度
        source_proxcy = torch.squeeze(source_proxcy, dim=1)
        CE = torch.squeeze(CE, dim=1)
        return source_proxcy,CE, source



class TransferNet(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand, num_classes):
        super(TransferNet, self).__init__()
        self.sharedNet = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(d_model, 512)
        self.relu = nn.ReLU()
        self.cls_fc = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.cls_fc1 = nn.Linear(128, 2)
        self.num_class=num_classes
        # self.transfer_loss = transfer_loss


    def forward(self, source):
        # print(source.shape)
        # source = self.mamba(source.reshape[len(source),100,1280])
        # target = self.mamba(target.reshape[len(source),100,1280])
        source=self.sharedNet(source.unsqueeze(1))
        # print(source.shape)
        # target=self.mamba(target.unsqueeze(1))
        features_source=source.squeeze(1)
        # print(features_source.shape)
        features_source = self.dropout(features_source)
        features_source = self.fc1(features_source)
        # print(features_source.shape)
        features_source = self.relu(features_source)
        source_proxcy = self.cls_fc(features_source)
        # print(source_proxcy.shape)
        features_source = self.relu(source_proxcy)
        features_source = self.fc3(features_source)
        # print(features_source.shape)
        features_source = self.relu(features_source)
        source_clf = self.cls_fc1(features_source)
        # print(source_clf.shape)
        # source_clf = self.relu(source_clf)
        # target_clf = self.classifier_layer(features_target)
        # source_clf = self.classifier_layer2(source_clf)

        # target_logits = torch.nn.functional.softmax(target_clf, dim=1)

        # transfer_loss = AdversarialLoss()(source_clf, target_clf)
        # transfer_loss = CORAL_Loss(source_clf, target_clf)
        # transfer_loss = MMDLoss()(source_clf, target_clf)
        # transfer_loss = LMMDLoss(self.num_class)(source_clf,target_clf,source_label,target_logits)
        return source_proxcy, source_clf, source

    def get_optimizer(self):
        params = [
            {'params': self.sharedNet.parameters()},
            {'params': self.fc1.parameters()},
            {'params': self.cls_fc.parameters()},
            {'params': self.fc3.parameters()},
        ]
        optimizer = torch.optim.Adam(params, lr=0.0003)
        return optimizer
