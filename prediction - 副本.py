import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from model01 import SimpleYOLO
from utils import non_max_suppression

# ================= 配置区域 =================
# 待检测的图片路径 (修改这里！)
IMAGE_PATH = "data/rock_data/test/images/egohands-public-1620849847487_png.rf.cac65f49478a0af5a91fc30a2a602648.jpg"

# 模型权重路径
MODEL_PATH = "my_checkpoint.pth.tar"

# 类别名称 (必须与训练时顺序一致)
CLASS_LABELS = ["Paper", "Rock", "Scissors"]

# 阈值设置
CONF_THRESHOLD = 0.01  # 置信度 (0.5 表示 50%把握才显示)
IOU_THRESHOLD = 0.5  # NMS 重叠去除阈值
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===========================================

def convert_cellboxes(predictions, S=7, C=3):
    """
    将模型输出的 Tensor 转换为具体的边界框坐标
    """
    predictions = predictions.to("cpu")
    batch_size = predictions.shape[0]

    # 取出预测数据
    # 格式: [Class(0-2), Conf1, x1, y1, w1, h1, Conf2, x2, y2, w2, h2]
    confidence1 = predictions[..., C:C + 1]
    box1 = predictions[..., C + 1:C + 5]
    confidence2 = predictions[..., C + 5:C + 6]
    box2 = predictions[..., C + 6:C + 10]

    # 拼接两个框的置信度，取最好的那个
    scores = torch.cat((confidence1, confidence2), dim=-1)
    best_box = scores.argmax(-1).unsqueeze(-1)

    best_boxes = box1 * (1 - best_box) + box2 * best_box
    best_confidence = confidence1 * (1 - best_box) + confidence2 * best_box

    # 计算图像上的绝对位置
    cell_indices = torch.arange(7).repeat(batch_size, 7, 1).unsqueeze(-1)

    x = (best_boxes[..., 0:1] + cell_indices) / S
    y = (best_boxes[..., 1:2] + cell_indices.permute(0, 2, 1, 3)) / S
    w_h = best_boxes[..., 2:4]

    converted_bboxes = torch.cat((x, y, w_h), dim=-1)
    predicted_class = predictions[..., :C].argmax(-1).unsqueeze(-1)

    # 结果: [class_index, confidence, x, y, w, h]
    converted_preds = torch.cat((predicted_class, best_confidence, converted_bboxes), dim=-1)
    return converted_preds.reshape(batch_size, -1, 6)


def predict_and_draw(img_path, model):
    # 1. 读取图片
    original_img = cv2.imread(img_path)
    if original_img is None:
        print(f"❌ 错误：无法找到图片 {img_path}")
        return

    # 备份一份原图用于画框 (保持原始分辨率)
    h_orig, w_orig, _ = original_img.shape

    # 2. 预处理 (Resize -> Tensor)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
    ])

    # OpenCV (BGR) -> RGB
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)  # 增加 Batch 维度

    # 3. 推理
    model.eval()
    with torch.no_grad():
        predictions = model(img_tensor)

    # 4. 维度重塑 (重要！)
    # 模型输出是 Flatten 的 (1, 637)，需要变回 (1, 7, 7, 13)
    predictions = predictions.reshape(1, 7, 7, 3 + 2 * 5)

    # 5. 解码坐标
    bboxes = convert_cellboxes(predictions, S=7, C=3)
    bboxes = bboxes[0].tolist()  # 取出 batch 中的第一张图

    # 6. NMS (去除重叠框)
    bboxes = non_max_suppression(bboxes, iou_threshold=IOU_THRESHOLD, threshold=CONF_THRESHOLD, box_format="midpoint")

    # 7. 画框
    if not bboxes:
        print("未检测到任何目标。")

    for box in bboxes:
        class_idx = int(box[0])
        conf = box[1]
        x, y, w, h = box[2], box[3], box[4], box[5]

        # 转换回原始图片的像素坐标
        x1 = int((x - w / 2) * w_orig)
        y1 = int((y - h / 2) * h_orig)
        x2 = int((x + w / 2) * w_orig)
        y2 = int((y + h / 2) * h_orig)

        label = CLASS_LABELS[class_idx]
        print(f"检测到: {label} (置信度: {conf:.2f})")

        # 画矩形
        cv2.rectangle(original_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 写文字
        text = f"{label} {conf:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(original_img, (x1, y1 - 25), (x1 + text_w, y1), (0, 255, 0), -1)
        cv2.putText(original_img, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # 8. 显示结果
    cv2.imshow("Prediction Result", original_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 可选：保存结果
    cv2.imwrite("prediction_result.jpg", original_img)
    print("结果已保存为 prediction_result.jpg")


def main():
    print("正在加载模型...")
    # 实例化模型 (参数需与训练时一致)
    model = SimpleYOLO(split_size=7, num_boxes=2, num_classes=3).to(DEVICE)

    try:
        # 加载权重 (weights_only=False 解决警告)
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print("✅ 模型加载成功！")
    except FileNotFoundError:
        print(f"❌ 错误：找不到模型文件 {MODEL_PATH}")
        print("请先运行 train.py 进行训练。")
        return

    # 开始预测
    predict_and_draw(IMAGE_PATH, model)


if __name__ == "__main__":
    main()