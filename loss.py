import torch
import torch.nn as nn
from utils import intersection_over_union


class YoloLoss(nn.Module):
    def __init__(self, S=7, B=2, C=3):
        super(YoloLoss, self).__init__()
        self.mse = nn.MSELoss(reduction="sum")
        self.S = S
        self.B = B
        self.C = C

        # 增大坐标权重，逼模型预测得更准
        self.lambda_coord = 5.0
        self.lambda_noobj = 0.5

    def forward(self, predictions, target):
        # predictions are reshaped to (Batch, 7, 7, 13)
        predictions = predictions.reshape(-1, self.S, self.S, self.C + self.B * 5)

        # === 核心修改：对预测的坐标和置信度做 Sigmoid ===
        # 这样能强制它们在 0-1 之间，匹配归一化的标签
        c_len = self.C

        # 处理 Box 1 (Conf, x, y, w, h)
        predictions[..., c_len] = torch.sigmoid(predictions[..., c_len])  # Conf
        predictions[..., c_len + 1:c_len + 5] = torch.sigmoid(predictions[..., c_len + 1:c_len + 5])  # x,y,w,h

        # 处理 Box 2
        predictions[..., c_len + 5] = torch.sigmoid(predictions[..., c_len + 5])  # Conf
        predictions[..., c_len + 6:c_len + 10] = torch.sigmoid(predictions[..., c_len + 6:c_len + 10])  # x,y,w,h

        # === 1. 计算 IoU ===
        iou_b1 = intersection_over_union(predictions[..., c_len + 1:c_len + 5], target[..., c_len + 1:c_len + 5])
        iou_b2 = intersection_over_union(predictions[..., c_len + 6:c_len + 10], target[..., c_len + 1:c_len + 5])
        ious = torch.cat([iou_b1.unsqueeze(0), iou_b2.unsqueeze(0)], dim=0)

        iou_maxes, bestbox = torch.max(ious, dim=0)
        exists_box = target[..., c_len].unsqueeze(3)  # (N, S, S, 1)

        # === 2. Box 坐标损失 ===
        box_predictions = exists_box * (
                bestbox * predictions[..., c_len + 6:c_len + 10] + (1 - bestbox) * predictions[..., c_len + 1:c_len + 5]
        )
        box_targets = exists_box * target[..., c_len + 1:c_len + 5]

        # 去掉根号，直接算 MSE，更稳定
        box_loss = self.mse(torch.flatten(box_predictions, end_dim=-2),
                            torch.flatten(box_targets, end_dim=-2))

        # === 3. Object Loss (有物体) ===
        pred_box = (bestbox * predictions[..., c_len + 5:c_len + 6] + (1 - bestbox) * predictions[..., c_len:c_len + 1])
        object_loss = self.mse(
            torch.flatten(exists_box * pred_box),
            torch.flatten(exists_box * target[..., c_len:c_len + 1]),
        )

        # === 4. No Object Loss (无物体) ===
        no_object_loss = self.mse(
            torch.flatten((1 - exists_box) * predictions[..., c_len:c_len + 1], start_dim=1),
            torch.flatten((1 - exists_box) * target[..., c_len:c_len + 1], start_dim=1),
        )
        no_object_loss += self.mse(
            torch.flatten((1 - exists_box) * predictions[..., c_len + 5:c_len + 6], start_dim=1),
            torch.flatten((1 - exists_box) * target[..., c_len:c_len + 1], start_dim=1)
        )

        # === 5. Class Loss ===
        class_loss = self.mse(
            torch.flatten(exists_box * predictions[..., :c_len], end_dim=-2),
            torch.flatten(exists_box * target[..., :c_len], end_dim=-2),
        )

        loss = (
                self.lambda_coord * box_loss
                + object_loss
                + self.lambda_noobj * no_object_loss
                + class_loss
        )

        return loss