from torch.utils.data import Dataset
from PIL import Image
img_path = "/root/code/2510/smallDirt/hymenoptera_data/train/ants/0013035.jpg"
img = Image.open(img_path)
print(img.size)