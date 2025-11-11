# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/11
# @description: 
from turtle import forward
import torch
import torchvision
import torch.nn as nn
vgg16 = torchvision.models.vgg16(weights = None)
# 方式1，模型结构+模型参数
torch.save(vgg16, "vgg16_method1.pth")
# 方式2，模型参数（官方推荐）
torch.save(vgg16.state_dict(), "vgg16_method2.pth")

class Tudui(nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3)

    def forward(self, x):
        x = self.conv1(x)
        return x
    
tudui = Tudui()
torch.save(tudui, "tudui_method1.pth")