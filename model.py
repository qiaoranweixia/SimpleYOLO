import torch
import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights


class ResNetYOLO(nn.Module):
    def __init__(self, split_size=7, num_boxes=2, num_classes=3):
        super(ResNetYOLO, self).__init__()
        self.S = split_size
        self.B = num_boxes
        self.C = num_classes

        # 1. 加载预训练的 ResNet34
        # weights="DEFAULT" 会自动下载在 ImageNet 上训练好的参数
        self.backbone = resnet34(weights=ResNet34_Weights.DEFAULT)

        # 2. 修改网络结构
        # ResNet34 最后两层是 avgpool 和 fc，我们不需要，去掉它们
        # 剩下的部分输出特征图大小：
        # 如果输入 448x448，ResNet34 输出 (512, 14, 14)
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])

        # 3. 添加额外的层，把 14x14 变成 7x7
        self.conv_reduce = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1),  # 下采样: 14x14 -> 7x7
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
            nn.Conv2d(1024, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
        )

        # 4. 检测头 (Fully Connected)
        self.fcs = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * self.S * self.S, 496),
            nn.Dropout(0.5),
            nn.LeakyReLU(0.1),
            nn.Linear(496, self.S * self.S * (self.C + self.B * 5)),
        )

    def forward(self, x):
        x = self.features(x)  # ResNet 提取特征
        x = self.conv_reduce(x)  # 调整尺寸到 7x7
        x = self.fcs(x)  # 输出预测
        return x


# 别忘了为了兼容之前的代码，把类名映射一下
SimpleYOLO = ResNetYOLO