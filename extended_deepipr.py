import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np

# ====================== 1. 定义核心Passport层（论文的核心创新） ======================
class PassportLayer(nn.Module):
    def __init__(self, channels):
        super(PassportLayer, self).__init__()
        # scale factor 就是论文中的通行证，初始化为1（正常状态）
        self.scale = nn.Parameter(torch.ones(channels))  

    def forward(self, x):
        # 对每个通道应用scale factor（保证维度匹配）
        return self.scale.view(1, -1, 1, 1) * x

# ====================== 2. 定义带通行证的简化ResNet18（适配CIFAR10） ======================
class SimpleResNet(nn.Module):
    def __init__(self):
        super(SimpleResNet, self).__init__()
        # 基础卷积层
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.passport1 = PassportLayer(16)  # 嵌入第一个通行证
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.passport2 = PassportLayer(32)  # 嵌入第二个通行证
        
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # 前向传播：Conv → Passport → ReLU → Pool
        x = self.pool(self.relu(self.passport1(self.conv1(x))))
        x = self.pool(self.relu(self.passport2(self.conv2(x))))
        x = x.view(-1, 32 * 8 * 8)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ====================== 3. 数据加载（CIFAR10，轻量易跑） ======================
def load_cifar10():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=32, shuffle=True, num_workers=0  # num_workers=0避免新手环境报错
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=32, shuffle=False, num_workers=0
    )
    return trainloader, testloader

# ====================== 4. 模型训练函数 ======================
def train_model(model, trainloader, epochs=5, device='cpu'):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("开始训练带通行证的模型...")
    for epoch in range(epochs):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 200 == 199:  # 每200批次打印一次
                print(f'[{epoch + 1}, {i + 1}] loss: {running_loss / 200:.3f}')
                running_loss = 0.0
    print("训练完成！")
    return model

# ====================== 5. 准确率测试函数 ======================
def test_accuracy(model, testloader, device='cpu'):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    print(f'准确率: {acc:.2f}%')
    return acc

# ====================== 6. 模拟攻击函数（论文核心实验） ======================
# 攻击1：随机生成伪造通行证（对应论文随机攻击）
def random_attack(model, device='cpu'):
    model.eval()
    print("\n执行随机攻击（伪造通行证）...")
    for layer in model.modules():
        if isinstance(layer, PassportLayer):
            # 随机生成scale factor（模拟攻击者瞎造通行证）
            layer.scale.data = torch.randn_like(layer.scale.data).to(device)
    return model

# 攻击2：翻转scale factor符号（对应论文符号翻转攻击）
def flip_sign_attack(model, flip_ratio=0.5, device='cpu'):
    model.eval()
    print(f"\n执行符号翻转攻击（翻转{flip_ratio*100}%符号）...")
    for layer in model.modules():
        if isinstance(layer, PassportLayer):
            s = layer.scale.data
            # 生成随机掩码，控制翻转比例
            mask = torch.rand_like(s) < flip_ratio
            s[mask] *= -1  # 翻转符号
            layer.scale.data = s.to(device)
    return model

# ====================== 7. 主函数（一键运行所有核心实验） ======================
if __name__ == '__main__':
    # 设备选择（自动检测GPU，没有就用CPU）
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 1. 加载数据
    trainloader, testloader = load_cifar10()
    
    # 2. 初始化模型
    model = SimpleResNet()
    
    # 3. 训练模型（正常通行证）
    model = train_model(model, trainloader, epochs=5, device=device)
    
    # 4. 测试正常模型准确率（论文：正确通行证→高准确率）
    print("\n===== 实验1：正常通行证 =====")
    normal_acc = test_accuracy(model, testloader, device=device)
    
    # 5. 随机攻击测试（论文：随机伪造通行证→准确率暴跌至随机水平）
    model_random = random_attack(model, device=device)
    print("\n===== 实验2：随机攻击 =====")
    random_acc = test_accuracy(model_random, testloader, device=device)
    
    # 6. 符号翻转攻击（论文：翻转50%符号→准确率大幅下降）
    # 先重置模型参数（避免随机攻击的影响）
    model = SimpleResNet()
    model = train_model(model, trainloader, epochs=5, device=device)
    model_flip = flip_sign_attack(model, flip_ratio=0.5, device=device)
    print("\n===== 实验3：50%符号翻转攻击 =====")
    flip_acc = test_accuracy(model_flip, testloader, device=device)
    
    # 打印最终结果总结
    print("\n========== 核心实验结果总结 ==========")
    print(f"正常通行证准确率: {normal_acc:.2f}%")
    print(f"随机攻击后准确率: {random_acc:.2f}%（接近随机猜测10%）")
    print(f"50%符号翻转后准确率: {flip_acc:.2f}%")
