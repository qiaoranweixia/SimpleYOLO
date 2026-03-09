# debug_data.py
import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from dataset01 import YOLODataset
from utils import non_max_suppression  # 确保 utils.py 在旁边

# 配置
IMG_DIR = "data"
LABEL_DIR = "data"
CSV_FILE = "data/train.csv"
NUM_CLASSES = 3


def plot_image(image, boxes):
    """画图验证"""
    img = np.array(image)
    height, width, _ = img.shape

    for box in boxes:
        # box: [class, x, y, w, h] (均为 0-1)
        cls, x, y, w, h = box
        print(f"Label: Class={cls}, x={x:.2f}, y={y:.2f}, w={w:.2f}, h={h:.2f}")

        # 转换回像素坐标
        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, str(int(cls)), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Debug Image", img)
    cv2.waitKey(0)


def main():
    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        # 注意：这里不要 ToTensor，方便我们用 OpenCV 画图，或者画完再转
        # 为了简单，我们手动把 dataset 里的 transform 先关掉，或者手动处理
    ])

    # 这里我们不用 transform，直接读取原始 PIL 图片
    dataset = YOLODataset(
        CSV_FILE, IMG_DIR, LABEL_DIR,
        S=7, B=2, C=NUM_CLASSES,
        transform=None
    )

    print("按任意键查看下一张图片，按 Q 退出...")

    # 随机看 10 张图
    for i in range(10):
        idx = np.random.randint(0, len(dataset))

        # 获取原始数据 (Dataset 内部存储的是 (PIL, boxes))
        # 注意：如果你用了最新版的 dataset01.py (RAM Caching)，dataset.cached_data[idx] 返回 (image, boxes)
        image, boxes = dataset.cached_data[idx]

        # OpenCV 需要 BGR，PIL 是 RGB
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        image_cv = cv2.resize(image_cv, (448, 448))

        plot_image(image_cv, boxes)


if __name__ == "__main__":
    main()