
import time
import torch
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import *
# 准备数据，加载数据，准备模型，设置损失函数，设置优化器，开始训练，最后验证，结果聚合展示

train_data = torchvision.datasets.CIFAR10(root='./dataset', train=True, transform=transforms.ToTensor(), download=False)
test_data = torchvision.datasets.CIFAR10(root='./dataset', train=False, transform=transforms.ToTensor(), download=False)

train_data_len = len(train_data) 
test_data_len = len(test_data)

print(f"训练数据集的长度为：{train_data_len}")
print(f"测试数据集的长度为：{test_data_len}")

train_dataloader = DataLoader(train_data, batch_size = 64)
test_dataloader = DataLoader(test_data, batch_size = 64)
print(f"torch.cuda.is_available():{torch.cuda.is_available()}")
tudui = Tudui()
if torch.cuda.is_available():
    tudui = tudui.cuda()

#损失函数
#学习率
#优化器
loss_fn = nn.CrossEntropyLoss()

if torch.cuda.is_available():
    loss_fn = loss_fn.cuda()

learning_rate = 1e-2
optimizer = torch.optim.SGD(tudui.parameters(), lr = learning_rate)

#训练参数
epoch = 10
total_train_step = 0
total_test_step = 0 

writer = SummaryWriter('logs_train')
start_time = time.time()
for i in range(epoch):
    print(f"-----------第{i+1}轮训练开始-----------------")
    #训练步骤开始
    for data in train_dataloader:
        imgs, targets = data
        if torch.cuda.is_available():
            imgs = imgs.cuda()
            targets = targets.cuda()
        outputs = tudui(imgs)
        loss = loss_fn(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_step = total_train_step + 1
        if (total_train_step % 100 == 0):
            print(f"训练次数：{total_train_step}，Loss:{loss.item()}")
            print(f"训练时间：{time.time() - start_time}")
            writer.add_scalar("train_loss", loss.item(), total_train_step)

    #测试步骤开始
    total_test_loss = 0
    total_accuracy = 0

    with torch.no_grad():
        for data in test_dataloader:
            imgs, targets = data
            if torch.cuda.is_available():
                imgs = imgs.cuda()
                targets = targets.cuda()
            outputs = tudui(imgs)
            loss = loss_fn(outputs, targets)
            total_test_loss = total_test_loss + loss.item()
            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy = accuracy + total_accuracy

    print(f"整体测试集上的Loss:{total_test_loss}")
    print(f"整体测试集上的accuracy:{total_accuracy/test_data_len}")
    writer.add_scalar("test_loss", total_test_loss, total_test_step)
    writer.add_scalar("total_accuracy", total_accuracy/test_data_len, total_test_step)

    total_test_step = total_test_step +1

    torch.save(tudui, f"tudui_{i}.pth")

writer.close()