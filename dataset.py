import torch
import os
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class YOLODataset(Dataset):
    def __init__(self, csv_file, img_dir, label_dir, S=7, B=2, C=3, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.S = S
        self.B = B
        self.C = C

        # === 定义强力数据增强 ===
        # 即使外部没传 transform，我们也默认用这个
        self.transform = A.Compose([
            A.Resize(448, 448),
            A.HorizontalFlip(p=0.5),  # 随机水平翻转
            A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.1, rotate_limit=15, p=0.5),  # 随机旋转缩放
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),  # 随机改变光照
            A.Blur(blur_limit=3, p=0.1),  # 随机模糊 (模拟摄像头失焦)
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ResNet 标准归一化
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='yolo', min_visibility=0.4, label_fields=[]))

        # 预加载逻辑
        print(f"正在加载 {len(self.annotations)} 张图片...")
        self.cached_data = []
        for index in range(len(self.annotations)):
            img_rel_path = self.annotations.iloc[index, 0]
            label_rel_path = self.annotations.iloc[index, 1]
            img_path = os.path.join(self.img_dir, img_rel_path)
            label_path = os.path.join(self.img_dir, label_rel_path)

            try:
                # Albumentations 需要 Numpy 数组
                image = np.array(Image.open(img_path).convert("RGB"))
                boxes = []
                if os.path.exists(label_path):
                    with open(label_path) as f:
                        for line in f.readlines():
                            vals = line.replace("\n", "").split()
                            class_label = int(float(vals[0]))
                            x, y, w, h = [float(v) for v in vals[1:]]
                            boxes.append([x, y, w, h, class_label])  # 注意顺序: A库要求 class 在最后或单独传
                self.cached_data.append((image, boxes))
            except Exception as e:
                pass
        print("加载完成！")

    def __len__(self):
        return len(self.cached_data)

    def __getitem__(self, index):
        image, boxes = self.cached_data[index]

        # 应用增强
        augmented = self.transform(image=image, bboxes=boxes)
        image = augmented["image"]
        boxes = augmented["bboxes"]

        target_matrix = torch.zeros((self.S, self.S, self.C + 5))
        for box in boxes:
            x, y, w, h, class_label = box  # 取出数据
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