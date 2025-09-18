#用于加载/预处理数据集(手动加载)
#注意路径需根据实际情况修改
'''
CIFAR-10 下载后，默认解压在 ./data/cifar-10-batches-py/，包含以下文件：
data_batch_1
data_batch_2
...
data_batch_5
test_batch
batches.meta
每个 data_batch_* 是一个 Python pickle 文件，包含：
data: 一个 (10000, 3072) 的 numpy 数组 → 每行是一个 32x32x3 图像（按 R/G/B 通道平铺）
labels: 一个长度为 10000 的列表，每个元素是 0~9 的类别索引'''


import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
from PIL import Image
import os
import pickle
from torch.utils.data import DataLoader

class cifar10self(Dataset):
    def __init__(self, root='../datasets', train=True, transform=None):
        #读取数据集（pickle文件）
        self.transform = transform
        self.images = []
        self.labels = []

        #根据train参数选择训练集或测试集
        if train:
            batch_file_names = [f'data_batch_{i}' for i in range(1,6)]
        else:
            batch_file_names = ['test_batch']
        
        #遍历数据集
        for batch_file_name in batch_file_names:
            file_path = os.path.join(root, batch_file_name)

            with open(file_path, 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
            
            #获取图像和标签
            images = batch[b'data']
            labels = batch[b'labels']

            #重组为HWC格式
            images = images.reshape(-1, 3, 32, 32).transpose(0,2,3,1)  #（N,H,W,C）

            #添加到数据集
            self.images.append(images)
            self.labels.extend(labels)

        #合并batch
        self.images = np.concatenate(self.images, axis=0)
        self.labels = np.array(self.labels, dtype=np.int64)

        print(f"{'训练' if train else '测试'}数据集加载完成，共{len(self)}张图片")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        image = Image.fromarray(image)

        if self.transform:
            image = self.transform(image)

        return image, label

def get_cifar10_dataloaders(batch_size=128, train=True, num_workers=2):
    if train:
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    dataset = cifar10self(root='../datasets', train=train, transform=transform)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=num_workers)
    
    return dataloader

#测试代码,非必需
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("🧪 正在测试数据加载...")

    # 测试原始图像（无 transform）
    dataset_raw = cifar10self(train=False, transform=None)
    img, label = dataset_raw[0]
    print(f"🖼️  第一张图类型: {type(img)}, 尺寸: {img.size}, 标签: {label}")

    # 显示图像
    plt.imshow(img)
    plt.title(f"Raw Image - Label: {label}")  
    plt.axis('off')
    plt.savefig("cifar10_sample.png", dpi=150, bbox_inches='tight') 
    print("✅ 图像已保存为 cifar10_sample.png")

    # 测试带 transform 的 DataLoader
    print("\n🧪 正在测试 DataLoader...")
    loader = get_cifar10_dataloaders(train=False, batch_size=4)
    for data, target in loader:
        print(f"📦 Batch 数据形状: {data.shape}, 标签形状: {target.shape}")
        print(f"📊 数据值范围: min={data.min():.3f}, max={data.max():.3f}")
        break