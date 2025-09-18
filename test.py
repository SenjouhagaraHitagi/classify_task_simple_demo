import os
import torch
from model import ResNet18
import cv2
from torchvision import transforms

classes = [ 'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck' ]
device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
model = ResNet18(num_classes=10).to(device)
state_dict = torch.load('./model/best_model.pth', map_location=device)
model.load_state_dict(state_dict)
model.eval()  # 👈 推理模式！必须加！
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


folder_path = './testimg'
files = os.listdir(folder_path)
img_files = []

for file in files:
    img_files.append(os.path.join(folder_path, file))

for img_path in img_files:
    img = cv2.imread(img_path)
    img = cv2.resize(img, (32, 32))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = transform(img)
    img = torch.reshape(img, (1, 3, 32, 32))
    img = img.to(device)
    output = model(img)
    probability = torch.softmax(output, dim=1)
    value, index = torch.max(probability, 1)
    print("文件名：{:<18}, 预测概率：{:.3f}, 预测标签：{}, 预测结果：{}".format(os.path.basename(img_path), value.item(), index.item(), classes[index.item()]))
