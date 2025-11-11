# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/01
# @description: 

from os import write
import torch
import torch.nn as nn
from torch.nn import MaxPool2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

dataset = torchvision.datasets.CIFAR10(root='./dataset', train=False, transform=torchvision.transforms.ToTensor())
dataloader = DataLoader(dataset=dataset, batch_size=64)

class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool1 = MaxPool2d(kernel_size=3, ceil_mode=True)

    def forward(self, input):
        output = self.maxpool1(input)
        return output
writer = SummaryWriter('./logs')

tudui = Tudui()
step = 0
for data in dataloader:
    imgs, targets = data
    output = tudui(imgs)
    print(imgs)
    print(output)
    print(imgs.shape)
    print(output.shape)

    writer.add_images("input", imgs, global_step=step)
    writer.add_images("output", output, global_step=step)
    step += 1

writer.close()

