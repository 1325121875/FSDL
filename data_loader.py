import numpy as np
from PIL import Image
import torch.utils.data as data
import os

class DN348Data(data.Dataset):
    def __init__(self, data_dir, trial, transform=None, colorIndex = None, thermalIndex = None):
        train_day_list   = os.path.join(data_dir, 'train_test_split', 'train_list_day.txt')
        train_night_list = os.path.join(data_dir, 'train_test_split', 'train_list_night.txt')
        train_day_path = os.path.join(data_dir, 'day')
        train_night_path = os.path.join(data_dir, 'night')

        day_img_file, train_day_label = load_data1(train_day_list)
        night_img_file, train_night_label = load_data1(train_night_list)
        
        train_day_image = []
        for i in range(len(day_img_file)):
            try:
                img = Image.open(os.path.join(train_day_path, day_img_file[i])).convert('RGB')
                img = img.resize((256, 256), Image.LANCZOS)
                pix_array = np.array(img)
                train_day_image.append(pix_array)
            except: pass
        train_day_image = np.array(train_day_image) 
        
        train_night_image = []
        for i in range(len(night_img_file)):
            try:
                img = Image.open(os.path.join(train_night_path, night_img_file[i])).convert('RGB')
                img = img.resize((256, 256), Image.LANCZOS)
                pix_array = np.array(img)
                train_night_image.append(pix_array)
            except: pass
        train_night_image = np.array(train_night_image)
        
        self.train_color_image = train_day_image  
        self.train_color_label = train_day_label
        self.train_thermal_image = train_night_image
        self.train_thermal_label = train_night_label
        self.transform = transform
        self.cIndex = colorIndex
        self.tIndex = thermalIndex

    def __getitem__(self, index):
        img01,  target1 = self.train_color_image[self.cIndex[index]],  self.train_color_label[self.cIndex[index]]
        img02,  target2 = self.train_thermal_image[self.tIndex[index]], self.train_thermal_label[self.tIndex[index]]
        img1 = self.transform(img01)
        img2 = self.transform(img02)
        return img1, img2, img01, img02, target1, target2

    def __len__(self):
        return len(self.train_day_label)

# --- 核心修复：测试集加载器 ---
class TestDataOld1(data.Dataset):
    def __init__(self, data_dir, test_img_file, test_label, transform=None, img_size = (256,256)):
        test_image = []
        test_label_valid = []
        
        print(f"正在加载测试数据 (总数: {len(test_img_file)})...")
        # 打印第一张图的预期路径，方便调试
        if len(test_img_file) > 0:
            first_path = os.path.join(data_dir, test_img_file[0])
            print(f"DEBUG: 尝试加载第一张图: {first_path}")

        for i in range(len(test_img_file)):
            rel_path = test_img_file[i]
            # 如果文件名里已经包含了 'day/' 或 'night/'，而 data_dir 里也有，就去掉一个
            if data_dir.endswith('day') and rel_path.startswith('day/'):
                rel_path = rel_path.replace('day/', '', 1)
            elif data_dir.endswith('night') and rel_path.startswith('night/'):
                rel_path = rel_path.replace('night/', '', 1)
            
            full_path = os.path.join(data_dir, rel_path)
            
            try:
                img = Image.open(full_path).convert('RGB')
                img = img.resize((img_size[0], img_size[1]), Image.LANCZOS)
                pix_array = np.array(img)
                test_image.append(pix_array)
                test_label_valid.append(test_label[i])
            except Exception as e:
                if i == 0:
                    print(f"DEBUG: 加载失败! {e}")
                pass
        self.test_image = np.array(test_image)
        self.test_label = np.array(test_label_valid)
        self.transform = transform
        print(f"加载完成，有效样本: {len(self.test_image)}")

    def __getitem__(self, index):
        img01,  target1 = self.test_image[index],  self.test_label[index]
        img1 = self.transform(img01)
        return img1, img01, target1

    def __len__(self):
        return len(self.test_image)  

def load_data1(input_data_path):
    with open(input_data_path, 'r') as f:
        data_file_list = f.read().splitlines()
    file_image = [s.split(' ')[0] for s in data_file_list]
    file_label = [int(s.split('/')[0]) for s in data_file_list]
    pid_container= set()
    for i in range(len(file_label)):            
        pid = int(file_label[i])
        pid_container.add(pid)
    pid2label = {pid: label for label, pid in enumerate(pid_container)}
    for i in range(len(file_label)):
        pid = int(file_label[i])
        pid = pid2label[pid]
        file_label[i]=pid
    return file_image, np.array(file_label)
