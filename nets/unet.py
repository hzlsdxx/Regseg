import os.path

import torch
import torch.nn as nn
import cv2
import numpy as np
from nets.efficientvit import efficientvit_b1
# from nets.vgg import VGG16
# from modules.bn import InPlaceABNSync as BatchNorm2d
import torch.nn.functional as F
# from nets.stdcnet import STDCNet1446,STDCNet813

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class unetUp(nn.Module):
    def __init__(self, in_size, out_size):
        super(unetUp, self).__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs1, inputs2):
        outputs = torch.cat([inputs1, self.up(inputs2)], 1)
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)
        return outputs



class Unet(nn.Module):
    def __init__(self, num_classes=21, pretrained=False, backbone='vgg', ):
        super(Unet, self).__init__()

        self.eff = efficientvit_b1()

        self.c1 = conv1x1(16, 2)
        self.c2 = conv1x1(32, 2)
        self.c3 = conv1x1(64, 2)
        self.c4 = conv1x1(128, 2)
        self.c5 = conv1x1(256, 2)


        self.up1 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.up2 = nn.UpsamplingBilinear2d(scale_factor=4)
        self.up3 = nn.UpsamplingBilinear2d(scale_factor=8)
        self.up4 = nn.UpsamplingBilinear2d(scale_factor=16)
        self.up5 = nn.UpsamplingBilinear2d(scale_factor=32)




    def forward(self, inputs):
        [feat1, feat2, feat3, feat4, feat5] = self.eff.forward(inputs)
        f = self.c5(self.up5(feat5)) + self.c4(self.up4(feat4)) + self.c3(self.up3(feat3)) + self.c2(self.up2(feat2))+ self.c1(self.up1(feat1))


        return f

    def freeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = False
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self):
        if self.backbone == "vgg":
            for param in self.vgg.parameters():
                param.requires_grad = True
        elif self.backbone == "resnet50":
            for param in self.resnet.parameters():
                param.requires_grad = True



