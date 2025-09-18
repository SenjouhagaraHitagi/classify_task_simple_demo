#ResNet18手动实现
import torch
import torch.nn as nn

def resnet_block(input_channels, output_channels, num_residuals, first_block=False):   #第一个块需要下采样
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(ResidualBlock(input_channels, output_channels, stride=2, useconv11=True))
        else:
            blk.append(ResidualBlock(output_channels, output_channels))
    return nn.Sequential(*blk)


class ResidualBlock(nn.Module):
    def __init__(self, input_channels, output_channels, stride=1, useconv11=False):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, output_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(output_channels, output_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(output_channels)

        if useconv11:
            self.conv3 = nn.Conv2d(input_channels, output_channels, kernel_size=1, stride=stride, padding=0, bias=False)
        else:
            self.conv3 = None

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.conv3 is not None:
            x = self.conv3(x)
        out += x
        return self.relu(out)

class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        #后续为残差块的实现 [2,2,2,2]
        self.conv2_x = resnet_block(64, 64, 2, first_block=True)
        self.conv3_x = resnet_block(64, 128, 2)
        self.conv4_x = resnet_block(128, 256, 2)
        self.conv5_x = resnet_block(256, 512, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        #out = self.maxpool(out)
        out = self.conv2_x(out)
        out = self.conv3_x(out)
        out = self.conv4_x(out)
        out = self.conv5_x(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

        