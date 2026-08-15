import numpy as np
from PIL import Image
import os

# -------------------------- 1. 核心配置（只改这里！） --------------------------
DATA_ROOT = r'C:\Users\13251\Desktop\DN-ReID-main\dataany\data_path\dn348'
TRAIN_LIST = 'train_list_night.txt'  # 处理night时改为'train_list_night.txt'
IMG_W, IMG_H = 144, 288
# --------------------------------------------------------------------------------

def get_train_ids_and_paths():
    train_list_path = os.path.join(DATA_ROOT, 'train_test_split', TRAIN_LIST)
    if not os.path.exists(train_list_path):
        print(f"❌ 训练集列表不存在：{train_list_path}")
        return [], []
    
    modal = 'day' if 'day' in TRAIN_LIST else 'night'
    img_paths = []
    train_ids = []
    
    with open(train_list_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f.readlines(), 1):
            line = line.strip()
            if not line:
                continue
            rel_path = line.split(' ')[0]
            full_path = os.path.join(DATA_ROOT, modal, rel_path)
            pid = rel_path.split('/')[0]
            
            img_paths.append(full_path)
            train_ids.append(pid)
    
    print(f"✅ 成功读取{modal}模态训练列表：")
    print(f"   - 列表文件：{train_list_path}")
    print(f"   - 总样本数：{len(img_paths)}")
    print(f"   - 示例路径：{img_paths[0] if img_paths else '无'}")
    return img_paths, modal

def process_images(img_paths, modal):
    if not img_paths:
        return None, None
    
    # 生成标签映射
    unique_pids = sorted(list(set([path.split('/')[-2] for path in img_paths])))
    pid2label = {pid: idx for idx, pid in enumerate(unique_pids)}
    print(f"✅ 标签映射完成：共{len(unique_pids)}个类别")
    
    # 读取并处理图像
    train_imgs = []
    train_labels = []
    missing_count = 0
    
    for path in img_paths:
        if not os.path.exists(path):
            print(f"⚠️  跳过不存在的图像：{path}")
            missing_count += 1
            continue
        
        try:
            img = Image.open(path)
            # 关键修复：用Resampling.LANCZOS替代ANTIALIAS
            img = img.resize((IMG_W, IMG_H), Image.Resampling.LANCZOS)
            img_np = np.array(img)
            train_imgs.append(img_np)
            
            # 生成标签
            pid = path.split('/')[-2]
            train_labels.append(pid2label[pid])
        except Exception as e:
            print(f"⚠️  处理图像失败：{path}，错误：{str(e)}")
            missing_count += 1
            continue
    
    train_imgs = np.array(train_imgs)
    train_labels = np.array(train_labels)
    
    print(f"✅ 图像处理完成：")
    print(f"   - 有效图像数：{len(train_imgs)}（跳过{missing_count}个无效文件）")
    print(f"   - 图像形状：{train_imgs.shape}（H={IMG_H}, W={IMG_W}）")
    print(f"   - 标签范围：0~{len(unique_pids)-1 if unique_pids else 0}")
    return train_imgs, train_labels

def save_npy(imgs, labels, modal):
    if imgs is None or labels is None:
        print("❌ 无有效数据，不保存npy文件")
        return
    
    img_filename = 'train_rgb_resized_img.npy' if modal == 'day' else 'train_ir_resized_img.npy'
    label_filename = 'train_rgb_resized_label.npy' if modal == 'day' else 'train_ir_resized_label.npy'
    
    img_save_path = os.path.join(DATA_ROOT, img_filename)
    label_save_path = os.path.join(DATA_ROOT, label_filename)
    
    np.save(img_save_path, imgs)
    np.save(label_save_path, labels)
    
    print(f"\n✅ npy文件保存完成：")
    print(f"   - 图像文件：{img_save_path}")
    print(f"   - 标签文件：{label_save_path}")

if __name__ == "__main__":
    print("="*50)
    print("        DN348数据集预处理脚本        ")
    print("="*50)
    
    img_paths, modal = get_train_ids_and_paths()
    if not img_paths:
        exit()
    
    train_imgs, train_labels = process_images(img_paths, modal)
    save_npy(train_imgs, train_labels, modal)
    
    print("\n" + "="*50)
    print("          预处理全部完成！          ")
    print("="*50)
