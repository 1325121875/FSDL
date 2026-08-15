from PIL import Image
import os

def check_image_size(root_dir, target_size=(256, 256)):
    """
    遍历文件夹下所有图片，检查尺寸是否符合目标尺寸
    :param root_dir: 要遍历的根文件夹路径
    :param target_size: 目标尺寸，默认(256, 256)
    """
    # 记录不符合尺寸的图片
    invalid_images = []
    # 支持的图片格式
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
    
    print(f"开始遍历文件夹：{root_dir}")
    print(f"目标图片尺寸：{target_size[0]}x{target_size[1]}")
    print("=" * 80)

    # 遍历根文件夹下所有文件和子文件夹
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            # 只处理支持格式的图片
            if filename.lower().endswith(supported_formats):
                # 构建图片完整路径
                img_path = os.path.join(dirpath, filename)
                try:
                    # 打开图片并获取尺寸
                    with Image.open(img_path) as img:
                        img_size = img.size  # (宽度, 高度)
                        # 检查尺寸是否符合目标
                        if img_size != target_size:
                            # 记录不符合的图片信息（路径、实际尺寸）
                            invalid_images.append({
                                "name": filename,
                                "path": img_path,
                                "actual_size": f"{img_size[0]}x{img_size[1]}"
                            })
                            # 实时打印不符合的图片
                            print(f"❌ 不符合：{filename} | 实际尺寸：{img_size[0]}x{img_size[1]} | 路径：{img_path}")
                except Exception as e:
                    # 处理图片打开失败的情况（如损坏文件）
                    print(f"⚠️  处理失败：{filename} | 错误：{str(e)} | 路径：{img_path}")
    
    print("=" * 80)
    print(f"遍历完成！共发现 {len(invalid_images)} 张图片尺寸不符合要求")
    
    # 汇总输出所有不符合的图片（方便查看）
    if invalid_images:
        print("\n【不符合尺寸的图片汇总】")
        for idx, img_info in enumerate(invalid_images, 1):
            print(f"{idx}. 名称：{img_info['name']} | 实际尺寸：{img_info['actual_size']} | 路径：{img_info['path']}")
    else:
        print("\n✅ 所有图片尺寸均符合要求！")

# -------------------------- 请修改这里的路径 --------------------------
# 替换为你要检查的图片根文件夹路径（例如你处理后的 dn348_out 或原始 dn348yuan）
target_folder = r"C:\Users\13251\Desktop\DN-ReID-main\data_path\night"
# ---------------------------------------------------------------------

# 执行检查
if __name__ == "__main__":
    check_image_size(target_folder, target_size=(256, 256))