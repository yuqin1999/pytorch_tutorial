# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/11
# @description: 
import torch
import torchvision
from model_save import * 

# model1 = torch.load("vgg16_method1.pth", weights_only = False)
# print(model1)

# model2 = torch.load("vgg16_method2.pth", weights_only = False)
# print(model2)

tudui = torch.load("tudui_method1.pth", weights_only = False)
print(tudui)