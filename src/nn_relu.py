# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/01
# @description: 

from os import write
import torch
import torch.nn as nn
from torch.nn import ReLU
from torch.nn import RReLU
from torch.nn import Sigmoid
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

dataset = torchvision.datasets.CIFAR10(root='./dataset', train=False, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset=dataset, batch_size=64)

class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu1 = RReLU()
        self.sigmod1 = Sigmoid()
    def forward(self, input):
        output = self.relu1(input)
        return output

writer = SummaryWriter('./logs_relu')

tudui = Tudui()
step = 0
for data in dataloader:
    imgs, targets = data
    output = tudui(imgs)
    print(imgs)
    print(output)
    print(imgs.shape)
    print(output.shape)

    writer.add_images("input_relu", imgs, global_step=step)
    writer.add_images("output_relu", output, global_step=step)
    step += 1

writer.close()