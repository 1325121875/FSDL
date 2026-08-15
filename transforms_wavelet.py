import random
import numpy as np
import pywt
from PIL import Image


class WaveletMix(object): #定义一个类，继承object
    def __init__(self, p=0.5, wave="haar", alpha_min=0.5, alpha_max=1.5):
        self.p = float(p) #定义概率p，表示进行变换的概率
        self.wave = str(wave) #定义小波变换的类型，默认为"haar"
        self.alpha_min = float(alpha_min) #定义alpha的最小值，默认为0.5
        self.alpha_max = float(alpha_max)#定义alpha的最大值，默认为1.5
    def _mix_channel(self, ch):
        cA, (cH, cV, cD) = pywt.dwt2(ch, self.wave) #对输入的单通道图像进行二维小波变换，得到近似系数cA和细节系数cH、cV、cD
        alpha = random.uniform(self.alpha_min, self.alpha_max) #在alpha_min和alpha_max之间随机生成一个alpha值
        cH = cH * alpha
        cV = cV * alpha
        cD = cD * alpha
        rec = pywt.idwt2((cA, (cH, cV, cD)), self.wave) #使用修改后的细节系数进行二维小波逆变换，得到增强后的图像
        return rec

    def __call__(self, img):
        if random.random() > self.p: #以概率p进行变换，如果随机数大于p，则直接返回原图像
            return img

        if not isinstance(img, Image.Image): #如果输入的图像不是PIL.Image.Image类型，则将其转换为PIL.Image.Image类型
            img = Image.fromarray(img) #将输入的图像转换为PIL.Image.Image类型

        img_np = np.array(img) #将输入的图像转换为NumPy数组，以便进行小波变换
        if img_np.ndim == 2:
            h, w = img_np.shape #如果输入的图像是单通道图像，则直接对其进行小波变换和逆变换
            rec = self._mix_channel(img_np.astype(np.float32)) #对输入的单通道图像进行小波变换和逆变换，得到增强后的图像
            rec = rec[:h, :w] #裁剪增强后的图像，使其与原图像的大小一致
            rec = np.clip(rec, 0, 255).astype(np.uint8) #将增强后的图像的像素值限制在0到255之间，并转换为uint8类型
            return Image.fromarray(rec) #将增强后的图像转换为PIL.Image.Image类型并返回

        h, w, c = img_np.shape #如果输入的图像是多通道图像，则对每个通道分别进行小波变换和逆变换，最后将增强后的通道合并成一张图像
        rec_chs = [] #定义一个空列表，用于存储增强后的通道
        for i in range(c):
            rec = self._mix_channel(img_np[:, :, i].astype(np.float32)) #对输入的多通道图像的每个通道进行小波变换和逆变换，得到增强后的通道
            rec = rec[:h, :w] #裁剪增强后的通道，使其与原图像的大小一致
            rec_chs.append(rec) #将增强后的通道添加到列表中
        rec = np.stack(rec_chs, axis=2) #将增强后的通道沿着第三维度堆叠成一张图像
        rec = np.clip(rec, 0, 255).astype(np.uint8) #将增强后的图像的像素值限制在0到255之间，并转换为uint8类型
        return Image.fromarray(rec) #将增强后的图像转换为PIL.Image.Image类型并返回

    def __repr__(self):
        return "{}(p={}, wave={}, alpha_min={}, alpha_max={})".format(
            self.__class__.__name__, self.p, self.wave, self.alpha_min, self.alpha_max 
        ) #定义类的字符串表示方法，返回类的名称和参数值的字符串表示形式
