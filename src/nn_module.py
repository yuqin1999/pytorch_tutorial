#-*- coding: utf-8 -*-
#author: yuuorz
#date: 2025/10/29
# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/01
# @description: 

from turtle import forward
from torch import nn
import torch
# class Tudui(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, input):
#         output = input + 1
#         return output
class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        print("初始化完成")

    def __call__(self, input):
        print("自动调用forward")
        return self.forward(input)

    def forward(self, input):
        return input + 1  # 自然而然就+1了

tudui = Tudui()
x = torch.tensor(1.0)
output = tudui(x)
print(output)