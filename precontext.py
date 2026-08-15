from PIL import Image
import os

print("脚本开始执行")

def resize_or_enlarge_image(input_path, output_path, target_size=(256, 256)):
    try:
        # 打开图片
        img = Image.open(input_path)
    except Exception as e:
        print(f"Error opening image {input_path}: {e}")
        return  # 如果打开图片失败，跳过该图片
    
    # 获取原图的尺寸
    img_width, img_height = img.size
    print(f"Processing {input_path} - Original image size: {img_width}x{img_height}")

    # 如果图像尺寸大于目标尺寸，进行缩放
    if img_width > target_size[0] or img_height > target_size[1]:
        print(f"Image size larger than {target_size}, resizing to {target_size}...")
        img = img.resize(target_size, Image.Resampling.LANCZOS)  # 使用 LANCZOS 缩放
    else:
        # 如果图像尺寸小于目标尺寸，放大到目标尺寸
        print(f"Image size smaller than {target_size}, enlarging to {target_size}...")
        img = img.resize(target_size, Image.Resampling.LANCZOS)  # 这里也使用 LANCZOS 放大

    # 保存处理后的图像
    img.save(output_path)
    print(f"Image saved to: {output_path}")

def process_directory(input_dir, output_dir, target_size=(256, 256)):
    # 遍历目录中的所有文件和子文件夹
    for root, dirs, files in os.walk(input_dir):
        for filename in files:
            # 如果是图片文件
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):  
                input_path = os.path.join(root, filename)
                
                # 获取相对路径来确保输出路径结构与输入路径相同
                relative_path = os.path.relpath(root, input_dir)
                output_subdir = os.path.join(output_dir, relative_path)
                
                # 创建输出子目录（如果不存在）
                os.makedirs(output_subdir, exist_ok=True)

                # 构建输出路径
                output_path = os.path.join(output_subdir, filename)
                
                # 进行缩放或放大并保存图像
                resize_or_enlarge_image(input_path, output_path, target_size)
            else:
                print(f"Skipping non-image file: {filename}")

# 输入目录和输出目录路径
input_dir = "C:\\Users\\13251\\Desktop\\DN-ReID-main\\dataany\\data_path\\dn348yuan"  # 替换为输入文件夹路径
output_dir = "C:\\Users\\13251\\Desktop\\DN-ReID-main\\dataany\\data_path\\dn348_out"  # 替换为输出文件夹路径

process_directory(input_dir, output_dir, target_size=(256, 256))

print("脚本执行完毕")
