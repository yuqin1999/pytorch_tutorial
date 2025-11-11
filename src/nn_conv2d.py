import torch
import torchvision
from torch import nn
from torch.nn import Conv2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10(root='./dataset', train=False, transform=torchvision.transforms.ToTensor(),  
                                        download=False)
dataloader = DataLoader(dataset, batch_size=64)


class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Conv2d(in_channels=3, out_channels=6, kernel_size=3,stride=1,padding=0)

    def forward(self, input):
        x = self.conv1(input)
        return x

tudui = Tudui()

write = SummaryWriter("./logs")

step = 0
for data in dataloader:
    imgs, targets = data
    output = tudui(imgs)
    print(imgs.shape)
    print(output.shape)

    write.add_images("input", imgs, global_step=step)
    write.add_images("output", torch.reshape(output, (-1, 3, 30, 30)), global_step=step)
    
    step += 1
    print("step:", step)

write.close()