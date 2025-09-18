import torch
import torch.nn as nn
import torch.optim as optim
from datasets import get_cifar10_dataloaders
from model import ResNet18
import os
import time
import matplotlib.pyplot as plt

'''
    训练大致步骤：
        1. 加载数据集
        2. 定义模型
        3. 定义损失函数和优化器
        4. 设置训练参数（主要是hyperparameters）
        5. 训练模型（epoch）
    注意：训练一般在GPU上进行
'''

#设置超参数（方便后续使用）
batch_size = 256
lr = 0.1
epochs = 100
device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")

#加载数据集
train_loader = get_cifar10_dataloaders(batch_size=batch_size, train=True,  num_workers=4)
test_loader  = get_cifar10_dataloaders(batch_size=batch_size, train=False, num_workers=4)

#定义模型、损失函数、优化器
model = ResNet18(num_classes=10)
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
lossfn = nn.CrossEntropyLoss()
model = model.to(device)
best_acc = 0.0

#画图用
train_loss_list = []
train_acc_list = []
test_loss_list = []
test_acc_list = []

#训练过程（epoch) 靠循环进行
for epoch in range(epochs):
    train_loss = 0.0
    test_loss = 0.0
    train_true_num = 0.0
    test_true_num = 0.0
    total_train_samples = 0.0
    total_test_samples = 0.0
    epoch_start_time = time.time()
    for train_data, train_label in train_loader:
        train_data, train_label = train_data.to(device), train_label.to(device)
        output = model(train_data)

        loss_of_train = lossfn(output, train_label)  #计算损失
        optimizer.zero_grad()  #清空梯度
        loss_of_train.backward()  #反向传播
        optimizer.step()  #更新参数

        #计算train loss、train acc、test acc
        #train_loss计算：
        train_batch_samples_num = train_data.size(0)
        train_loss += loss_of_train.item()*train_batch_samples_num #tensor类型转为Python数据类型,同时计算batch的loss
        total_train_samples += train_batch_samples_num

        #train acc计算：
        _, pred_idx = output.max(dim=1)
        train_true_num += (pred_idx == train_label).sum().item() #tensor格式
    epoch_avg_train_loss = train_loss/total_train_samples
    epoch_train_acc = train_true_num/total_train_samples

    #画图用
    train_loss_list.append(epoch_avg_train_loss)
    train_acc_list.append(epoch_train_acc)

    with torch.no_grad():  #测试
        for test_data, test_label in test_loader:
            test_data, test_label = test_data.to(device), test_label.to(device)
            output = model(test_data)

            loss_of_test =lossfn(output, test_label)

            test_batch_samples_num = test_data.size(0)
            test_loss += loss_of_test.item() * test_batch_samples_num
            total_test_samples += test_batch_samples_num

            _, pred_idx = output.max(dim=1)
            test_true_num +=(pred_idx == test_label).sum().item()
        epoch_avg_test_loss = test_loss/total_test_samples
        epoch_test_acc = test_true_num/total_test_samples

        #画图用
        test_loss_list.append(epoch_avg_test_loss)
        test_acc_list.append(epoch_test_acc)
    epoch_time = time.time() - epoch_start_time

    print(f'Epoch: {epoch+1:03d}/{epochs:03d} | '
          f'Train_loss: {epoch_avg_train_loss:.3f}, Train_acc: {epoch_train_acc:.3f} | '
          f'Test_loss: {epoch_avg_test_loss:.3f}, Test_acc: {epoch_test_acc:.3f} | '
          f'Time: {epoch_time:.3f}')
    
    #保存最佳模型参数
    if epoch_test_acc > best_acc:
        best_acc = epoch_test_acc
        torch.save(model.state_dict(), './model/best_model.pth')
        print('最佳模型已保存!')

#画图
fig = plt.figure(figsize=(10, 6))
ax1 = fig.add_subplot(111)   # 1行1列的第1个子图
ax1.plot(range(1, epochs+1), train_loss_list, label='Train Loss', color='blue', linewidth=2)
ax1.plot(range(1, epochs+1), test_loss_list, label='Test Loss', color='red', linestyle="--", linewidth=2)

ax2 = ax1.twinx()
ax2.plot(range(1, epochs+1), train_acc_list, label='Train Acc', color='green', linewidth=2)
ax2.plot(range(1, epochs+1), test_acc_list, label='Test Acc', color='orange', linestyle='--', linewidth=2)

plt.title('Train & Test Results', fontsize=16, fontweight='bold')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12, color='black')
ax2.set_ylabel('Accuracy', fontsize=12, color='black')

lines1, labels1 = ax1.get_legend_handles_labels()   # 左轴
lines2, labels2 = ax2.get_legend_handles_labels()         # 右轴
plt.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig("train_test_results.png", dpi=150, bbox_inches='tight')
plt.show()