import os
import pandas as pd

# 数据集根目录名称 (根据你的实际解压文件夹名修改)
DATASET_ROOT = "rock_data"


def create_csv(split_name, output_name):
    """
    读取指定分割 (train/valid/test) 的图片和标签，生成 CSV
    """
    # 构建路径: data/rock_data/train/images
    # 注意：这里我们生成相对路径，方便 dataset01.py 读取
    images_path = os.path.join(DATASET_ROOT, split_name, "images")
    labels_path = os.path.join(DATASET_ROOT, split_name, "labels")

    if not os.path.exists(images_path):
        print(f"Skipping {split_name}: folder not found.")
        return

    data = []

    # 获取所有图片
    image_files = [f for f in os.listdir(images_path) if f.endswith((".jpg", ".png", ".jpeg"))]

    for img_file in image_files:
        # 对应的 label 文件名 (例如 001.jpg -> 001.txt)
        label_file = img_file.rsplit(".", 1)[0] + ".txt"

        # 检查 label 是否存在
        if os.path.exists(os.path.join(labels_path, label_file)):
            # 存入 CSV 的是相对路径：rock_data/train/images/001.jpg
            img_rel_path = os.path.join(DATASET_ROOT, split_name, "images", img_file)
            label_rel_path = os.path.join(DATASET_ROOT, split_name, "labels", label_file)
            data.append([img_rel_path, label_rel_path])

    df = pd.DataFrame(data, columns=["img_path", "label_path"])
    df.to_csv(output_name, index=False)
    print(f"Successfully created {output_name} with {len(data)} samples.")


# 生成 train.csv 和 test.csv
create_csv("train", "train.csv")
create_csv("valid", "test.csv")  # 用 valid 验证集做测试