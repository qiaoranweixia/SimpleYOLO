import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from model import SimpleYOLO
from utils import non_max_suppression

# ================= 配置区域 =================
IMAGE_PATH = "data/rock_data/valid/images/egohands-public-1621214692829_png.rf.6dfe34878f1ee44be4a39844b6fd6373.jpg"  # 待测图片路径
MODEL_PATH = "my_checkpoint.pth.tar"  # 必须是 ResNet 训练出来的权重
CLASS_LABELS = ["Paper", "Rock", "Scissors"]  # 类别顺序要对
CONF_THRESHOLD = 0.1
IOU_THRESHOLD = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===========================================

def convert_cellboxes(predictions, S=7, C=3):
    """解码预测结果"""
    predictions = predictions.to("cpu")
    batch_size = predictions.shape[0]
    # Reshape: (Batch, 7, 7, 13)
    predictions = predictions.reshape(batch_size, 7, 7, C + 10)

    # === 关键修正 1: 必须加 Sigmoid 激活 ===
    # 因为 ResNet 输出的是 logits (负无穷到正无穷)，我们需要把它映射回 0-1
    predictions[..., C:] = torch.sigmoid(predictions[..., C:])

    # 取出数据
    confidence1 = predictions[..., C:C + 1]
    box1 = predictions[..., C + 1:C + 5]
    confidence2 = predictions[..., C + 5:C + 6]
    box2 = predictions[..., C + 6:C + 10]

    scores = torch.cat((confidence1, confidence2), dim=-1)
    best_box = scores.argmax(-1).unsqueeze(-1)

    best_boxes = box1 * (1 - best_box) + box2 * best_box
    best_confidence = confidence1 * (1 - best_box) + confidence2 * best_box

    cell_indices = torch.arange(7).repeat(batch_size, 7, 1).unsqueeze(-1)
    x = (best_boxes[..., 0:1] + cell_indices) / S
    y = (best_boxes[..., 1:2] + cell_indices.permute(0, 2, 1, 3)) / S
    w_h = best_boxes[..., 2:4]

    converted_bboxes = torch.cat((x, y, w_h), dim=-1)
    predicted_class = predictions[..., :C].argmax(-1).unsqueeze(-1)

    return torch.cat((predicted_class, best_confidence, converted_bboxes), dim=-1).reshape(batch_size, -1, 6)


def predict_and_draw(img_path, model):
    original_img = cv2.imread(img_path)
    if original_img is None:
        print(f"❌ 找不到图片: {img_path}")
        return

    h_orig, w_orig, _ = original_img.shape

    # === 关键修正 2: 加入 Normalize ===
    # 必须与 Dataset 和 ResNet 的要求一致
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        # ResNet 标准归一化参数
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        out = model(img_tensor)
        bboxes = convert_cellboxes(out, S=7, C=3)
        bboxes = non_max_suppression(bboxes[0].tolist(), IOU_THRESHOLD, CONF_THRESHOLD, box_format="midpoint")

    if not bboxes:
        print("未检测到目标 (请检查训练是否充分，或降低阈值)")

    for box in bboxes:
        class_idx = int(box[0])
        conf = box[1]
        x, y, w, h = box[2], box[3], box[4], box[5]

        x1 = int((x - w / 2) * w_orig)
        y1 = int((y - h / 2) * h_orig)
        x2 = int((x + w / 2) * w_orig)
        y2 = int((y + h / 2) * h_orig)

        label = CLASS_LABELS[class_idx]
        print(f"Found: {label} ({conf:.2f})")

        cv2.rectangle(original_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(original_img, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Prediction", original_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    # 加载 ResNetYOLO
    model = SimpleYOLO(split_size=7, num_boxes=2, num_classes=3).to(DEVICE)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print("✅ 模型加载成功")
    except FileNotFoundError:
        print("❌ 模型文件未找到")
        return

    predict_and_draw(IMAGE_PATH, model)


if __name__ == "__main__":
    main()