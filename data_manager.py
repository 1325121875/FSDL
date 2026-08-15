from __future__ import print_function, absolute_import
import os
import numpy as np

# --- 复现必需函数 1 ---
def GenIdx(train_color_label, train_thermal_label):
    color_pos = []
    unique_label_color = np.unique(train_color_label)
    for i in range(len(unique_label_color)):
        tmp_pos = [k for k,v in enumerate(train_color_label) if v==unique_label_color[i]]
        color_pos.append(tmp_pos)
    
    thermal_pos = []
    unique_label_thermal = np.unique(train_thermal_label)
    for i in range(len(unique_label_thermal)):
        tmp_pos = [k for k,v in enumerate(train_thermal_label) if v==unique_label_thermal[i]]
        thermal_pos.append(tmp_pos)
    return color_pos, thermal_pos

# --- 复现必需函数 2 ---
def process_test_dn348(img_dir, modal='day'):
    if modal == 'day':
        input_data_path = os.path.join(img_dir, 'train_test_split', 'test_list_day.txt')
    elif modal == 'night':
        input_data_path = os.path.join(img_dir, 'train_test_split', 'test_list_night.txt')
    
    with open(input_data_path, 'rt') as f:
        data_file_list = f.read().splitlines()
        
    file_image = [s.split(' ')[0] for s in data_file_list]
    file_label = [int(s.split('/')[0]) for s in data_file_list]
    
    # 这一步 mapping 很关键，必须有！
    pid_container = sorted(set(file_label))
    pid2label = {pid: idx for idx, pid in enumerate(pid_container)}
    file_label = [pid2label[pid] for pid in file_label]
    return file_image, np.array(file_label)
