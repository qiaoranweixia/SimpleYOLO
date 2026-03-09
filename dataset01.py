import torch
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class YOLODataset(Dataset):
    def __init__(self, csv_file, img_dir, label_dir, S=7, B=2, C=3, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.S = S
        self.B = B
        self.C = C

        # 预加载数据到内存
        print(f"正在加载 {len(self.annotations)} 张图片到内存...")
        self.cached_data = []
        for index in range(len(self.annotations)):
            img_rel_path = self.annotations.iloc[index, 0]
            label_rel_path = self.annotations.iloc[index, 1]
            img_path = os.path.join(self.img_dir, img_rel_path)
            label_path = os.path.join(self.img_dir, label_rel_path)

            try:
                image = Image.open(img_path).convert("RGB")
                boxes = []
                if os.path.exists(label_path):
                    with open(label_path) as f:
                        for line in f.readlines():
                            vals = line.replace("\n", "").split()
                            class_label = int(float(vals[0]))
                            x, y, w, h = [float(v) for v in vals[1:]]
                            boxes.append([class_label, x, y, w, h])
                self.cached_data.append((image, boxes))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
        print("数据加载完成！")

    def __len__(self):
        return len(self.cached_data)

    def __getitem__(self, index):
        image, boxes = self.cached_data[index]

        if self.transform:
            image = self.transform(image)

        target_matrix = torch.zeros((self.S, self.S, self.C + 5))
        for box in boxes:
            class_label, x, y, w, h = box
            class_label = int(class_label)

            i, j = int(self.S * y), int(self.S * x)
            x_cell, y_cell = self.S * x - j, self.S * y - i

            if i < self.S and j < self.S:
                if target_matrix[i, j, self.C] == 0:
                    target_matrix[i, j, self.C] = 1
                    target_matrix[i, j, self.C + 1:self.C + 5] = torch.tensor([x_cell, y_cell, w, h])
                    if class_label < self.C:
                        target_matrix[i, j, class_label] = 1
        return image, target_matrix