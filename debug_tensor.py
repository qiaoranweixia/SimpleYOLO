import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from dataset01 import YOLODataset

# 配置
CSV_FILE = "data/train.csv"
IMG_DIR = "data"
LABEL_DIR = "data"
S = 7


def plot_tensor_box(image_tensor, target_matrix):
    """
    image_tensor: (3, 448, 448) 归一化后的 tensor
    target_matrix: (7, 7, 8)  [C, C, C, Conf, x, y, w, h]
    """
    # 1. Tensor 转回 numpy 图片
    img = image_tensor.permute(1, 2, 0).numpy()
    img = np.ascontiguousarray(img * 255, dtype=np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    h_img, w_img, _ = img.shape

    # 2. 解析 Target 矩阵
    # 查找所有 Conf=1 的格子
    # target 结构: [class1, class2, class3, conf, x, y, w, h] (假设C=3)
    # 我们之前的 dataset01.py 把 conf 放在了第 C 位 (索引3)
    C = 3
    conf_mask = target_matrix[..., C] == 1

    # 获取索引
    indices = torch.nonzero(conf_mask)

    print(f"这张图中包含 {len(indices)} 个目标")

    for idx in indices:
        i, j = idx[0].item(), idx[1].item()  # grid y, grid x
        box = target_matrix[i, j, C + 1:C + 5]  # x, y, w, h
        x_cell, y_cell, w, h = box

        # 还原坐标
        # x_cell 是相对于网格的偏移 (0-1)，需要加回网格索引 j，再除以 S
        x_final = (x_cell + j) / S
        y_final = (y_cell + i) / S

        # 打印一下数值，检查是否有异常（比如大于1）
        print(f"Grid({i},{j}): x={x_final:.2f}, y={y_final:.2f}, w={w:.2f}, h={h:.2f}")

        # 画框
        x1 = int((x_final - w / 2) * w_img)
        y1 = int((y_final - h / 2) * h_img)
        x2 = int((x_final + w / 2) * w_img)
        y2 = int((y_final + h / 2) * h_img)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.circle(img, (int(x_final * w_img), int(y_final * h_img)), 3, (0, 255, 0), -1)

    cv2.imshow("Debug Tensor", img)
    cv2.waitKey(0)


def main():
    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
    ])

    dataset = YOLODataset(
        CSV_FILE, IMG_DIR, LABEL_DIR,
        S=S, B=2, C=3,
        transform=transform
    )

    # 随机看 5 张
    for i in range(5):
        idx = np.random.randint(0, len(dataset))
        img, target = dataset[idx]
        print(f"\n检查第 {idx} 张图片...")
        plot_tensor_box(img, target)


if __name__ == "__main__":
    main()