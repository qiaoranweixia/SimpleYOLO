import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from model01 import SimpleYOLO
from dataset01 import YOLODataset
from loss import YoloLoss

# 超参数
LEARNING_RATE = 2e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
EPOCHS = 100  # 跑久一点
NUM_WORKERS = 0  # Windows 必须 0
PIN_MEMORY = True
NUM_CLASSES = 3
IMG_DIR = "data"
LABEL_DIR = "data"
SAVE_PATH = "my_checkpoint.pth.tar"

torch.set_float32_matmul_precision('medium')


def save_checkpoint(state, filename=SAVE_PATH):
    print(f"=> Saving checkpoint")
    torch.save(state, filename)


def train_fn(train_loader, model, optimizer, loss_fn, scaler):
    model.train()
    mean_loss = []

    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(DEVICE), y.to(DEVICE)

        with autocast(device_type='cuda', dtype=torch.float16):
            out = model(x)
            loss = loss_fn(out, y)

        mean_loss.append(loss.item())
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}: Train Loss = {loss.item():.4f}")

    return sum(mean_loss) / len(mean_loss)


def main():
    model = SimpleYOLO(split_size=7, num_boxes=2, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = YoloLoss(C=NUM_CLASSES)
    scaler = GradScaler()

    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
    ])

    train_dataset = YOLODataset(
        "data/train.csv", transform=transform, img_dir=IMG_DIR, label_dir=LABEL_DIR, C=NUM_CLASSES
    )

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY, shuffle=True, drop_last=True
    )

    for epoch in range(EPOCHS):
        print(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===")
        avg_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler)
        print(f"Mean Loss: {avg_loss:.4f}")

        save_checkpoint({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        })


if __name__ == "__main__":
    main()