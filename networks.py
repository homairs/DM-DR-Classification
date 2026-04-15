#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  7 12:45:00 2021

@author: homai
"""

import os
import torch
import torchvision
import torch.nn as nn
from torchvision.models.segmentation.deeplabv3 import DeepLabHead


# location where pretrained models will be downloaded
os.environ['TORCH_HOME'] = "../data/models/"

def _cuda_enabled(model):
    if torch.cuda.is_available():
        print('========= Model was sent to CUDA.. yay :) =========')
        model = model.cuda()
    if torch.cuda.device_count() > 1:
        print('========= nn.DataParallel is being used yay :) =========')
        model = nn.DataParallel(model)
    return model

def mobilenet_v2(in_channels, out_features):
    model = torchvision.models.mobilenet_v2(pretrained=True)
    model.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
    model.classifier[1] = nn.Linear(in_features=1280, out_features=out_features, bias=True)
    return _cuda_enabled(model)

def resnet18(in_channels, out_features):
    model = torchvision.models.resnet18(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=5, stride=1, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    return _cuda_enabled(model)

def resnet50(in_channels, out_features):
    model = torchvision.models.resnet50(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    return _cuda_enabled(model)

def resnet50_2(in_channels, out_features, fc_nodes= 256):
    model = torchvision.models.resnet50(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=5, stride=1, padding=5, bias=False)
    model.fc = nn.Sequential(nn.Linear(in_features=2048, out_features=fc_nodes), 
                             nn.BatchNorm1d(fc_nodes),
                             nn.ReLU(inplace=True), 
                             nn.Dropout(p=0.5),
                             nn.Linear(in_features=fc_nodes, out_features=out_features))
    return _cuda_enabled(model)
    
def resnet101(in_channels, out_features):
    model = torchvision.models.resnet101(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    return _cuda_enabled(model)

def wide_resnet50_2(in_channels, out_features):
    model = torchvision.models.wide_resnet50_2(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    return _cuda_enabled(model)

def wide_resnet101_2(in_channels, out_features):
    model = torchvision.models.wide_resnet101_2(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    return _cuda_enabled(model)

def densenet121(in_channels, out_features, cuda=True):
    model = torchvision.models.densenet121(pretrained=True, drop_rate=0.5)
    model.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    model.classifier = nn.Linear(in_features=1024, out_features=out_features, bias=True)
    return _cuda_enabled(model)


def deeplabv3_ResNet50(in_channels=3, out_features=1, cuda=True):
    model = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True, progress=True)
    model.backbone.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.classifier = DeepLabHead(2048, out_features)
    
    model.aux_classifier[4] = nn.Conv2d(256, out_features, kernel_size=(1,1), stride=(1,1))
    
    print('output_channels: ', out_features)
    print('in_channels: ', in_channels)
    return _cuda_enabled(model) if cuda else model


def UNet(in_channels=3, out_features=1, cuda=True):
    model    = build_unet()
    model.e1 = encoder_block(in_channels, 64)
    model.outputs = nn.Conv2d(64, out_features, kernel_size=1, padding=0)
    
    print('output_channels: ', out_features)
    print('in_channels: ', in_channels)
    return _cuda_enabled(model) if cuda else model


""" Convolutional block:
    It follows a two 3x3 convolutional layer, each followed by a batch normalization and a relu activation.
"""
class conv_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)

        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.relu = nn.ReLU()

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x

""" Encoder block:
    It consists of an conv_block followed by a max pooling.
    Here the number of filters doubles and the height and width half after every block.
"""
class encoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv = conv_block(in_c, out_c)
        self.pool = nn.MaxPool2d((2, 2))

    def forward(self, inputs):
        x = self.conv(inputs)
        p = self.pool(x)

        return x, p

""" Decoder block:
    The decoder block begins with a transpose convolution, followed by a concatenation with the skip
    connection from the encoder block. Next comes the conv_block.
    Here the number filters decreases by half and the height and width doubles.
"""
class decoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.conv = conv_block(out_c+out_c, out_c)

    def forward(self, inputs, skip):
        x = self.up(inputs)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)

        return x


class build_unet(nn.Module):
    def __init__(self):
        super().__init__()

        """ Encoder """
        self.e1 = encoder_block(3, 64)
        self.e2 = encoder_block(64, 128)
        self.e3 = encoder_block(128, 256)
        self.e4 = encoder_block(256, 512)

        """ Bottleneck """
        self.b = conv_block(512, 1024)

        """ Decoder """
        self.d1 = decoder_block(1024, 512)
        self.d2 = decoder_block(512, 256)
        self.d3 = decoder_block(256, 128)
        self.d4 = decoder_block(128, 64)

        """ Classifier """
        self.outputs = nn.Conv2d(64, 1, kernel_size=1, padding=0)

    def forward(self, inputs):
        """ Encoder """
        s1, p1 = self.e1(inputs)
        s2, p2 = self.e2(p1)
        s3, p3 = self.e3(p2)
        s4, p4 = self.e4(p3)

        """ Bottleneck """
        b = self.b(p4)

        """ Decoder """
        d1 = self.d1(b, s4)
        d2 = self.d2(d1, s3)
        d3 = self.d3(d2, s2)
        d4 = self.d4(d3, s1)

        """ Classifier """
        outputs = self.outputs(d4)

        return outputs









