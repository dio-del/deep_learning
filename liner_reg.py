import random
import torch
from d2l import torch as d2l
from matplotlib import pyplot as plt


def synthetic_data(w, b, num_exaples):
    """生成 y = Xw + b + 噪声"""
    X = torch.normal(0, 1, (num_exaples, len(w)))
    print("X.shape:", X.shape)
    y = torch.matmul(X, w) + b
    print("y.shape:", y.shape)
    y += torch.normal(0, 0.01, y.shape)
    print("y.shape:", y.shape)
    return X, y.reshape((-1, 1))


def data_iter(batch_size, features, labels):
    num_examples = len(features)  # 样本个数
    indices = list(range(num_examples))  # 样本索引
    # 这些样本是随即读取的,没有特定的顺序
    random.shuffle(indices)  # 把索引随即打乱
    for i in range(0, num_examples, batch_size):
        batch_indices = torch.tensor(indices[i:min(i + batch_size, num_examples)])  # 当i+batch_size超出时,取num_examples
        yield features[batch_indices], labels[batch_indices]  # 此处使用yield 生成器可以防止一次返回所有数据,降低内存开销


# 定义模型
def linreg(X, w, b):
    """线性回归模型"""
    return torch.matmul(X, w) + b


# 定义损失函数
def squared_loss(y_hat, y):
    """均方损失"""
    return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2  # 将y统一成与y_hat一样同尺寸


# 定义优化算法
def sgd(params, lr, batch_size):
    """小批量随即梯度下降"""
    with torch.no_grad():  # 不要产生梯度计算,减少内存消耗
        for param in params:  # 每个参数进行遍历
            param -= lr * param.grad / batch_size  # 每个参数进行更新,损失函数没有求均值,所以这里除以 batch_size 求了均值。由于乘法的线性关系,这里除以放在loss的除以是等价的。
            param.grad.zero_()  # 每个参数的梯度清零


if __name__ == '__main__':

    true_w = torch.tensor([2, -3.4])
    true_b = 4.2
    features, labels = synthetic_data(true_w, true_b, 1000)
    print("features.shape:", features.shape)
    print("labels.shape:", labels.shape)

    d2l.set_figsize()
    d2l.plt.scatter(features[:, 1].detach().numpy(), labels.detach().numpy(), 1)
    plt.show()

    batch_size = 10
    for X, y in data_iter(batch_size, features, labels):
        print(X, '\n', y)  # 取一个批次后,就break跳出了
        break

    # 定义初始化模型参数
    w = torch.normal(0, 0.01, size=(2, 1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    # 训练过程
    lr = 0.03
    num_epochs = 3
    net = linreg  # 这里用线性模型,这样写是很方便net赋予其他模型,只需要改一处,不需要下面所有网络模型名称都改
    loss = squared_loss

    # 训练过程
    for epoch in range(num_epochs):
        for X, y in data_iter(batch_size, features, labels):
            l = loss(net(X, w, b), y)  # x和y的小批量损失
            # 因为l是形状是(batch_size,1),而不是一个标量。l中所有元素被加到一起
            # 并以此计算关于[w,b]的梯度
            l.sum().backward()
            sgd([w, b], lr, batch_size)  # 使用参数的梯度更新参数
        with torch.no_grad():
            train_l = loss(net(features, w, b), labels)
            print(f'epoch{epoch + 1},loss{float(train_l.mean()):f}')

            # 比较真实参数和通过训练学到的参数来评估训练的成功程度
    print(f'w的估计误差：{true_w - w.reshape(true_w.shape)}')
    print(f'b的估计误差：{true_b - b}')
