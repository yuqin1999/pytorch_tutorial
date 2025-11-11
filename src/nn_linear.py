# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/01
# @description: 
from sympy import true
import torch
import torch.nn as nn
from torch.nn import ReLU
from torch.nn import RReLU
from torch.nn import Sigmoid
from torch.nn import Linear
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

dataset = torchvision.datasets.CIFAR10(root='./dataset', train=False, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset=dataset, batch_size=64, drop_last=True)

class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = Linear(196608, 10)

    def forward(self, input):
        output = self.linear1(input)
        return output

writer = SummaryWriter('./logs_linear')

tudui = Tudui()
step = 0

for data in dataloader:
    imgs, targets = data
    print(imgs.shape)

    output = torch.flatten(imgs)
    print(output.shape)
    output = tudui(output)
    print(output.shape)
    print(f'-------{step}')
    step += 1
    # writer.add_images("input_linear", imgs, global_step=step)
    # writer.add_images("output_linear", output, global_step=step)

writer.close()