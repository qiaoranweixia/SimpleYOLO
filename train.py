import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast  # 混合精度加速
from tqdm import tqdm  # 进度条库(可选)

# 引入你的项目文件
from model import SimpleYOLO  # 这里实际上导入的是 model.py 里定义的 ResNetYOLO
from dataset import YOLODataset
from loss import YoloLoss

# ================= 超参数设置 =================
# 学习率：迁移学习通常不需要太大的学习率，1e-4 很合适
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Batch Size: ResNet34 显存占用适中，16 或 32 都可以
# 如果爆显存(OOM)，改成 8
BATCH_SIZE = 16
EPOCHS = 30  # 迁移学习收敛很快，30轮通常足够，想更准可以跑 50
NUM_WORKERS = 0  # Windows 下必须为 0，否则报错或卡死
PIN_MEMORY = True
NUM_CLASSES = 3  # 石头、剪刀、布
IMG_DIR = "data"
LABEL_DIR = "data"
SAVE_PATH = "my_checkpoint.pth.tar"

# 开启矩阵乘法精度优化 (PyTorch 2.0+)
torch.set_float32_matmul_precision('medium')


def save_checkpoint(state, filename=SAVE_PATH):
    print(f"=> Saving checkpoint to {filename}")
    torch.save(state, filename)


def train_fn(train_loader, model, optimizer, loss_fn, scaler):
    model.train()
    loop = tqdm(train_loader, leave=True)
    mean_loss = []

    for batch_idx, (x, y) in enumerate(loop):
        x, y = x.to(DEVICE), y.to(DEVICE)

        # === 混合精度训练 (AMP) ===
        # 使用 autocast 自动把 float32 转 float16 加速
        with autocast():
            out = model(x)
            loss = loss_fn(out, y)

        mean_loss.append(loss.item())

        # 反向传播
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 更新进度条
        loop.set_postfix(loss=loss.item())

    # 返回本轮平均 Loss
    return sum(mean_loss) / len(mean_loss)


def main():
    print(f"Using Device: {DEVICE}")

    # 1. 实例化模型
    # 注意：请确保你的 model.py 已经是 ResNet 版本
    model = SimpleYOLO(split_size=7, num_boxes=2, num_classes=NUM_CLASSES).to(DEVICE)

    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 损失函数
    loss_fn = YoloLoss(C=NUM_CLASSES)

    # 混合精度 Scaler
    scaler = GradScaler()

    # 2. 加载数据集
    # 注意：这里 transform=None，因为 dataset.py 内部已经使用了 Albumentations
    print("开始加载数据集 (RAM Caching + Albumentations)...")
    try:
        train_dataset = YOLODataset(
            "data/train.csv",
            transform=None,
            img_dir=IMG_DIR,
            label_dir=LABEL_DIR,
            C=NUM_CLASSES,
        )
    except Exception as e:
        print(f"❌ 数据集加载失败: {e}")
        print("请检查 data/train.csv 路径，以及是否安装了 albumentations")
        return

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=True,
        drop_last=True,
    )

    print(f"开始训练，共 {EPOCHS} 个 Epoch...")

    best_loss = 9999.0

    for epoch in range(EPOCHS):
        print(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===")

        avg_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler)
        print(f"Mean Loss: {avg_loss:.4f}")

        # 保存模型 (始终保存最新的)
        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        save_checkpoint(checkpoint)

        # 如果是历史最低 Loss，可以额外保存一个 best
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(checkpoint, filename="best_checkpoint.pth.tar")
            print("🔥 发现新低 Loss，已保存为 best_checkpoint.pth.tar")


if __name__ == "__main__":
    main()