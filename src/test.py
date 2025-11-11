# -*- coding: utf-8 -*-
# @author: yuuorz
# @date: 2025/11/11
# @description: 

import torch
from torch import nn
import torchvision
from PIL import Image

image_path = "../imgs/dog.png"
image = Image.open(image_path)
print(image)
transform = torchvision.transforms.Compose([torchvision.transforms.Resize((32, 32)),
                                            torchvision.transforms.ToTensor()])

image = transform(image)
print(image.shape)
image = torch.reshape(image, (1,3,32,32))
print(image.shape)

device = torch.device("cuda")

class Tudui(nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 5, 1, 2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 5, 1, 2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64*4*4, 64),
            nn.Linear(64,10)
        )

    def forward(self, x):
        x = self.model(x)
        return x

model = torch.load("tudui_9.pth", weights_only=False, map_location='cpu')
print(model)
model.eval()

with torch.no_grad():
    output = model(image)
    print(output)

print(output.argmax(1))