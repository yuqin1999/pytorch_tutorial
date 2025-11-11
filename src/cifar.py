import torchvision
from torch.utils.tensorboard import SummaryWriter

data_transforms = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()
])

train_set = torchvision.datasets.CIFAR10(root='./dataset', train=True, transform=data_transforms, download=False)
test_set = torchvision.datasets.CIFAR10(root='./dataset', train=False, transform=data_transforms, download=False)

writer = SummaryWriter('p10')
for i in range(10):
    img, label = train_set[i]
    writer.add_image(f'test_set', img)