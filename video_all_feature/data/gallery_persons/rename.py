import os
import glob

# 设置文件夹路径
folder = "."  # 当前目录

# 支持的图片格式
exts = ['jpg', 'jpeg', 'png', 'bmp', 'gif', 'tiff', 'webp']
files = []

# 收集所有图片文件
for ext in exts:
    # 查找图片文件
    pattern = os.path.join(folder, f"*.{ext}")
    files.extend(glob.glob(pattern))

    # 查找大写扩展名
    pattern_upper = os.path.join(folder, f"*.{ext.upper()}")
    files.extend(glob.glob(pattern_upper))

# 去重并按文件名排序
files = sorted(set(files), key=lambda x: x.lower())

print(f"找到 {len(files)} 个图片文件")

# 重命名
for i, f in enumerate(files, 1):
    # 获取文件扩展名
    ext = os.path.splitext(f)[1]
    # 生成新文件名
    new_name = f"frame_{i:04d}{ext}"
    # 构建完整的新文件路径
    new_path = os.path.join(os.path.dirname(f), new_name)

    try:
        # 执行重命名
        os.rename(f, new_path)
        print(f"{os.path.basename(f)} -> {new_name}")
    except Exception as e:
        print(f"重命名失败 {f}: {e}")

print(f"完成！成功重命名了 {len(files)} 个文件")