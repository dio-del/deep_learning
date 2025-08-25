import torch
import torchvision
from torch.utils import data
from torchvision import transforms
from d2l import torch as d2l

class Mnist:
    d2l.use_svg_display()
    trans = transforms.ToTensor()
    mnist_train = torchvision.datasets.FashionMNIST(root="../data", train=True,transform=trans,download=False)
    mnist_test = torchvision.datasets.FashionMNIST(root="../data", train=False,transform=trans,download=False)
    batch_size = 256

    @staticmethod
    def get_fashion_mnist_labels(labels): #@save
        """返回Fashion-MNIST数据集的文本标签"""
        text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
        'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
        return [text_labels[int(i)] for i in labels]

    @staticmethod
    def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):  # @save
        """绘制图像列表"""
        figsize = (num_cols * scale, num_rows * scale)
        _, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)
        axes = axes.flatten()
        for i, (ax, img) in enumerate(zip(axes, imgs)):
            if torch.is_tensor(img):
                # 图片张量
                ax.imshow(img.numpy())
            else:
                # PIL图片
                ax.imshow(img)
            ax.axes.get_xaxis().set_visible(False)
            ax.axes.get_yaxis().set_visible(False)
            if titles:
                ax.set_title(titles[i])
        return axes

    def plt_image(self):
        X, y = next(iter(data.DataLoader(self.mnist_train, batch_size=18)))
        self.show_images(X.reshape(18, 28, 28), 2, 9, titles=self.get_fashion_mnist_labels(y))
        d2l.plt.show()


    def get_dataloader_workers(self): #@save
         """使用4个进程来读取数据"""
         return 4

    def count_time(self):
        train_iter = data.DataLoader(self.mnist_train, self.batch_size, shuffle=True,num_workers=self.get_dataloader_workers())

        timer = d2l.Timer()
        for X, y in train_iter:
            continue
        print(f'{timer.stop():.2f} sec')

    def load_data_fashion_mnist(self,batch_size, resize=None):  # @save
        """下载Fashion-MNIST数据集，然后将其加载到内存中"""
        trans = [transforms.ToTensor()]
        if resize:
            trans.insert(0, transforms.Resize(resize))
        trans = transforms.Compose(trans)
        mnist_train = torchvision.datasets.FashionMNIST(root="../data", train=True, transform=trans, download=True)
        mnist_test = torchvision.datasets.FashionMNIST(root="../data", train=False, transform=trans, download=True)
        return (data.DataLoader(mnist_train, batch_size, shuffle=True,num_workers=self.get_dataloader_workers()),
                data.DataLoader(mnist_test, batch_size, shuffle=False, num_workers=self.get_dataloader_workers()))

    def test_resize(self):
        train_iter, test_iter = self.load_data_fashion_mnist(32, resize=64)
        for X, y in train_iter:
            print(X.shape, X.dtype, y.shape, y.dtype)
            break

if __name__ == '__main__':
    mnist = Mnist()
    # mnist.plt_image()
    # mnist.count_time()
    mnist.test_resize()
