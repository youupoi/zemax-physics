import torch
import torch.nn as nn
from config import INPUT_CHANNELS, OUTPUT_CHANNELS, MODEL_FEATURES


class DoubleConv(nn.Module):
    """两层卷积块，每层后接批归一化和 ReLU 激活。"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class WavefrontUNet(nn.Module):
    """用于从多方向阴影图回归连续波前相位图的 U-Net。"""
    def __init__(self, in_channels=INPUT_CHANNELS, out_channels=OUTPUT_CHANNELS, init_features=MODEL_FEATURES):
        super().__init__()
        features = init_features
        # 编码器逐级下采样并增加通道数，提取由局部到全局的特征。
        self.encoder1 = DoubleConv(in_channels, features)
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = DoubleConv(features, features * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.encoder3 = DoubleConv(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.encoder4 = DoubleConv(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(2)

        # 瓶颈层位于最深的空间尺度。
        self.bottleneck = DoubleConv(features * 8, features * 16)

        # 解码器逐级上采样，并与同尺度编码特征拼接以保留空间细节。
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, 2, stride=2)
        self.decoder4 = DoubleConv(features * 16, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, 2, stride=2)
        self.decoder3 = DoubleConv(features * 8, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, 2, stride=2)
        self.decoder2 = DoubleConv(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, 2, stride=2)
        self.decoder1 = DoubleConv(features * 2, features)

        # 不加输出激活，使网络能回归有正有负的连续波前值（单位为波长）。
        self.conv_out = nn.Conv2d(features, out_channels, 1)

    def forward(self, x):
        # 编码阶段保存各尺度特征，供解码阶段的跳跃连接使用。
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))
        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return self.conv_out(dec1)


if __name__ == "__main__":
    # 直接运行本文件时，用随机输入检查网络的输出形状并打印结构。
    model = WavefrontUNet()
    x = torch.randn(1, INPUT_CHANNELS, 256, 256)  # 假设输入图像大小为 256x256
    output = model(x)
    print(output.shape)  # 输出形状应为 (1, OUTPUT_CHANNELS, 256, 256)
    print(model)  # 打印模型结构
