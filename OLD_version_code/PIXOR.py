import torch.optim as optim
from load_data import *
# from PIXOR import PIXOR
import torch.nn as nn
import time
import numpy as np
import copy

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, 
                                   stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x):
        # print("Input shape to DepthwiseSeparableConv:", x.shape)
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class BasisBlock(nn.Module):
    def __init__(self, n_input_channels):
        super(BasisBlock, self).__init__()
        self.conv1 = DepthwiseSeparableConv(n_input_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = DepthwiseSeparableConv(32, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x

class ResidualUnit(nn.Module):
    def __init__(self, n_input, n_output, downsample=False):
        super(ResidualUnit, self).__init__()
        self.conv1 = DepthwiseSeparableConv(n_input, n_output, kernel_size=3, stride=(2 if downsample else 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(n_output)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = DepthwiseSeparableConv(n_output, n_output, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(n_output)

        # Downsample input
        self.downsample = None
        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(n_input, n_output, kernel_size=1, stride=2, bias=False),
                nn.BatchNorm2d(n_output)
            )
        else:
            self.identity_channels = nn.Conv2d(n_input, n_output, kernel_size=1, bias=False)

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)

        if self.downsample is not None:
            identity = self.downsample(identity)
        else:
            identity = self.identity_channels(identity)

        x += identity
        x = self.relu(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, n_units, n_input, n_output, downsample=False):
        super(ResidualBlock, self).__init__()
        self.units = nn.Sequential(
            ResidualUnit(n_input, n_output, downsample=downsample),
            *[ResidualUnit(n_output, n_output) for _ in range(n_units - 1)]
        )

    def forward(self, x):
        return self.units(x)


class FPNBlock(nn.Module):
    def __init__(self, bottom_up_channels, top_down_channels, fused_channels):
        super(FPNBlock, self).__init__()
        intermediate_channels = 196
        # print('FPNBlock - BU channels:', bottom_up_channels, '\nTD channels:', top_down_channels, '\nFused channels:', fused_channels)
        if top_down_channels > 196:
            self.channel_conv_td = DepthwiseSeparableConv(top_down_channels, intermediate_channels, kernel_size=1, stride=1, bias=False)
        else:
            self.channel_conv_td = None

        self.channel_conv_bu = DepthwiseSeparableConv(bottom_up_channels, fused_channels, kernel_size=1, stride=1, bias=False)

        if fused_channels == 128:
            out_pad = (1, 1)
        else:
            out_pad = (0, 1)
        if self.channel_conv_td is not None:
            self.deconv = nn.ConvTranspose2d(intermediate_channels, fused_channels, kernel_size=3, stride=2, padding=1, output_padding=out_pad)
        else:
            self.deconv = nn.ConvTranspose2d(top_down_channels, fused_channels, kernel_size=3, stride=2, padding=1, output_padding=out_pad)

    def forward(self, x_td, x_bu):
        if self.channel_conv_td is not None:
            x_td = self.channel_conv_td(x_td)
        # print('Shape of x_td before deconv:', x_td.shape)
        x_td = self.deconv(x_td)
        # print("x_td shape after deconv:", x_td.shape)
        # print("x_bu shape before channel_conv_bu:", x_bu.shape)
        x_bu = self.channel_conv_bu(x_bu)
        # print("x_bu shape after channel_conv_bu:", x_bu.shape)
        x = x_td + x_bu
        return x


class DetectionHeader(nn.Module):
    def __init__(self, n_input, n_output):
        super(DetectionHeader, self).__init__()
        basic_block = nn.Sequential(
            DepthwiseSeparableConv(n_input, n_output, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(n_output),
            nn.ReLU(inplace=True)
        )
        self.conv1 = basic_block
        self.conv2 = copy.deepcopy(basic_block)
        self.conv3 = copy.deepcopy(basic_block)
        self.conv4 = copy.deepcopy(basic_block)
        self.classification = nn.Conv2d(n_output, 1, kernel_size=3, padding=1)
        self.regression = nn.Conv2d(n_output, 6, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        class_output = self.sigmoid(self.classification(x))
        regression_output = self.regression(x)
        return class_output, regression_output


class CustomModel(nn.Module):      # Custom model
    def __init__(self, n_classes=1):
        super(CustomModel, self).__init__()
        self.basis_block = BasisBlock(36)
        self.residual_block = ResidualBlock(3, 32, 64, downsample=True)
        self.fpn_block = FPNBlock(64, 64, 128)
        self.detection_header = DetectionHeader(128, 128)

    def forward(self, x):
        x = self.basis_block(x)
        x = self.residual_block(x)
        x_td = x  
        x_bu = x  
        x = self.fpn_block(x_td, x_bu)
        class_output, regression_output = self.detection_header(x)
        return class_output, regression_output
    

