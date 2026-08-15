import os
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pywt
from PIL import Image
import random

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

def test_wavelet_mix_with_heatmap(image_path, p=1.0, alpha_min=0.5, alpha_max=1.5):
    if not os.path.exists(image_path):
        print(f"错误: 找不到文件 {image_path}")
        return

    # 1. 加载原图并转为数组
    raw_img = Image.open(image_path).convert('RGB')
    raw_np = np.array(raw_img).astype(np.float32)
    
    # 2. 执行 WaveletMix
    augmentor = WaveletMix(p=p, alpha_min=alpha_min, alpha_max=alpha_max)
    mixed_img_pil = augmentor(raw_img)
    mixed_np = np.array(mixed_img_pil).astype(np.float32)
    
    # 3. 计算热力图 (Difference Map)
    # 计算两个图像之间的欧几里得距离或绝对差值，反映变换的强度
    diff = np.abs(mixed_np - raw_np)
    heatmap = np.mean(diff, axis=2)  # 对RGB通道取平均，得到单通道热力图

    # 4. 可视化对比
    plt.figure(figsize=(18, 6))
    
    # 子图1：原图
    plt.subplot(1, 3, 1)
    plt.imshow(raw_img)
    plt.title("Original Image")
    plt.axis('off')
    
    # 子图2：增强后的图
    plt.subplot(1, 3, 2)
    plt.imshow(mixed_img_pil)
    plt.title(f"WaveletMix (alpha: {alpha_min}-{alpha_max})")
    plt.axis('off')
    
    # 子图3：热力图（显示哪些地方发生了变化）
    plt.subplot(1, 3, 3)
    # 使用 'jet' 或 'magma' 颜色映射，更符合热力图视觉
    im = plt.imshow(heatmap, cmap='jet') 
    plt.title("Change Intensity (Heatmap)")
    plt.colorbar(im, fraction=0.046, pad=0.04) # 添加颜色条
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

    # 保存结果
    plt.savefig("wavelet_analysis.png")
    print("分析完成，热力图已生成并保存为 wavelet_analysis.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WaveletMix 热力图生成脚本")
    parser.add_argument("--img", type=str, required=True, help="输入图片的路径")
    parser.add_argument("--amin", type=float, default=0.2, help="Alpha 最小值")
    parser.add_argument("--amax", type=float, default=3.0, help="Alpha 最大值") # 调大范围热力图更明显
    
    args = parser.parse_args()
    test_wavelet_mix_with_heatmap(args.img, alpha_min=args.amin, alpha_max=args.amax)