import torch
import cv2
import numpy as np
import random
import time
import torchvision.transforms as transforms
from model import SimpleYOLO
from utils import non_max_suppression

# ================= 配置 =================
CLASS_LABELS = ["Paper", "Rock", "Scissors"]
MODEL_PATH = "my_checkpoint.pth.tar"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONF_THRESHOLD = 0.5  # 既然用了 ResNet，阈值可以设高点，比如 0.5
IOU_THRESHOLD = 0.5


# =======================================

def convert_cellboxes(predictions, S=7, C=3):
    predictions = predictions.to("cpu")
    batch_size = predictions.shape[0]
    predictions = predictions.reshape(batch_size, 7, 7, C + 10)

    # === 关键修正: Sigmoid 激活 ===
    predictions[..., C:] = torch.sigmoid(predictions[..., C:])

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


def get_game_result(player, computer):
    if player == computer: return "Draw"
    if (player == "Paper" and computer == "Rock") or \
            (player == "Rock" and computer == "Scissors") or \
            (player == "Scissors" and computer == "Paper"):
        return "You Win!"
    return "Computer Wins!"


def main():
    print("加载 ResNet 模型...")
    model = SimpleYOLO(split_size=7, num_boxes=2, num_classes=3).to(DEVICE)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print("模型加载成功！")
    except Exception as e:
        print(f"加载失败: {e}")
        return

    model.eval()
    cap = cv2.VideoCapture(0)

    # === 关键修正: 加入 ResNet Normalize ===
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        # ResNet 必须加这个！
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    game_state = "WAITING"
    countdown_start = 0
    result_start_time = 0
    player_choice = "None"
    computer_choice = ""
    game_result = ""

    print("游戏启动！按空格开始，按Q退出")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # 预处理
        img_tensor = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = transform(img_tensor).unsqueeze(0).to(DEVICE)

        # 预测
        with torch.no_grad():
            out = model(img_tensor)
            bboxes = convert_cellboxes(out, S=7, C=3)
            bboxes = non_max_suppression(bboxes[0].tolist(), IOU_THRESHOLD, CONF_THRESHOLD, box_format="midpoint")

        # 获取结果
        label = None
        if bboxes:
            box = bboxes[0]  # 取置信度最高的
            label = CLASS_LABELS[int(box[0])]
            conf = box[1]

            # 画框
            x, y, bw, bh = box[2], box[3], box[4], box[5]
            x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
            x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)

            if game_state != "RESULT":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 游戏逻辑
        if game_state == "WAITING":
            cv2.putText(frame, "Ready? Press Space!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            key = cv2.waitKey(1)
            if key == ord(' '):
                game_state = "COUNTDOWN"
                countdown_start = time.time()
            elif key == ord('q'):
                break

        elif game_state == "COUNTDOWN":
            elapsed = time.time() - countdown_start
            if elapsed < 3:
                cv2.putText(frame, str(3 - int(elapsed)), (w // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 4)
            else:
                game_state = "RESULT"
                result_start_time = time.time()
                computer_choice = random.choice(CLASS_LABELS)
                player_choice = label if label else "None"
                game_result = get_game_result(player_choice, computer_choice) if label else "No Hand"

        elif game_state == "RESULT":
            cv2.putText(frame, f"You: {player_choice}", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"PC: {computer_choice}", (50, 170), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # 结果大字
            color = (0, 255, 255)
            if "You Win" in game_result: color = (0, 255, 0)
            if "Computer" in game_result: color = (0, 0, 255)

            cv2.putText(frame, game_result, (w // 2 - 180, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, color, 3)

            if time.time() - result_start_time > 3:
                game_state = "WAITING"

        cv2.imshow("Rock Paper Scissors", frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()