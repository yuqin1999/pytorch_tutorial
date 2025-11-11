from PIL import Image
from torchvision import transforms 
from torch.utils.tensorboard import SummaryWriter

img_path = "/root/code/2510/smallDirt/hymenoptera_data/train/ants/0013035.jpg"
img = Image.open(img_path)

writer = SummaryWriter("logs")

tensor_trans = transforms.ToTensor()
tensor_img = tensor_trans(img)

writer.add_image("Tensor_img", tensor_img)
writer.close()

print(type(tensor_img))
print(tensor_img.shape)  # C H W
print(tensor_img)
print(tensor_img.dtype)