from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image

writer = SummaryWriter("logs")
image_path = "/root/code/2510/smallDirt/hymenoptera_data/train/bees/16838648_415acd9e3f.jpg"
# image_path = "/root/code/2510/smallDirt/hymenoptera_data/train/ants/0013035.jpg"
img_PIL = Image.open(image_path)
img_array = np.array(img_PIL)
print(type(img_array))
print(img_array.shape)

writer.add_image("train", img_array, 2, dataformats = 'HWC')

for i in range(100):

    writer.add_scalar("y=2x", 2*i, i)

writer.close()