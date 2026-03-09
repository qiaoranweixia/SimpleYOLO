# 🪨📄✂️ YOLO from Scratch: Rock-Paper-Scissors Detector

这是一个从零开始手写构建的 YOLO (You Only Look Once) 目标检测项目。本项目使用 PyTorch 框架，实现了一个能够实时检测“石头、剪刀、布”手势，并能与玩家进行实时摄像头猜拳游戏的 AI 模型。

本项目非常适合作为**深度学习和目标检测的入门练手项目**，代码结构清晰，抛弃了复杂的大型框架封装，保留了 YOLO 最核心的底层逻辑（网格划分、自定义 Loss、NMS 非极大值抑制等）。

## ✨ 项目亮点

- **从零构建 YOLO 逻辑**：手写 `YoloLoss` 损失函数、Target 矩阵编码（$7 \times 7$ 网格）、IoU 计算与 NMS（非极大值抑制）后处理。
- **迁移学习提速**：Backbone 使用了 PyTorch 官方的 `ResNet34`，大幅提升特征提取能力，几十个 Epoch 即可收敛。
- **强力数据增强**：集成 `Albumentations` 库，支持随机旋转、亮度变换、模糊等，让模型无惧摄像头复杂环境。
- **内存级缓存加速**：自定义 `Dataset` 实现 RAM Caching，彻底解决 Windows 下多进程 DataLoader 的报错与卡顿问题。
- **趣味互动**：内置 `play_game.py`，调用本地摄像头，通过 AI 视觉与电脑进行实时的“石头剪刀布”对战。

## 📁 项目目录结构

```text
SimpleYOLO/
├── data/                       # 数据集存放目录
│   ├── train.csv               # 训练集索引 (需用脚本生成)
│   ├── test.csv                # 测试集索引 (需用脚本生成)
│   └── rock_data/              # 从 Roboflow 下载的数据集
│       ├── train/              # 包含 images/ 和 labels/
│       ├── valid/
│       └── test/
├── model.py                    # ResNetYOLO 网络架构定义
├── loss.py                     # 自定义 YOLO 损失函数
├── dataset.py                  # 数据加载器 (包含 Albumentations 增强)
├── utils.py                    # 工具箱 (IoU, NMS 算法)
├── train.py                    # 模型训练主脚本 (支持 AMP 与断点续训)
├── prediction.py               # 单张图片预测与可视化脚本
├── play_game.py                # 🎮 核心应用：调用摄像头实时对战游戏
└── my_checkpoint.pth.tar       # 训练好的模型权重 (运行 train.py 后生成)
```

## 🛠️ 环境依赖与安装

确保你的电脑已安装 Python 3.8+，并推荐使用支持 CUDA 的 NVIDIA 显卡进行训练。

```
# 安装 PyTorch (请根据你的 CUDA 版本去官网获取对应安装命令)
pip install torch torchvision

# 安装其他依赖库
pip install opencv-python pandas numpy pillow albumentations tqdm
```

## 📦 数据集准备

1. 前往[Roboflow Universe](https://www.google.com/url?sa=E&q=https%3A%2F%2Funiverse.roboflow.com%2F) 搜索 Rock Paper Scissors 目标检测数据集。

2. 以 **YOLO v5 PyTorch** 格式下载（ZIP压缩包）。

3. 将解压后的文件夹重命名为 rock_data，并放入项目的 data/ 目录下。

4. 编写或运行 CSV 生成脚本，生成 data/train.csv，格式如下：

   ```
   img_path,label_path
   rock_data/train/images/001.jpg,rock_data/train/labels/001.txt
   ...
   ```

## 🚀 快速开始

### 1. 训练模型

如果环境中没有 my_checkpoint.pth.tar，需要先进行训练：

```
python train.py
```

*提示：代码已内置断点续训功能，按 Ctrl+C 中断后再次运行会接着上次的进度继续训练。*

### 2. 单张图片测试

找一张带有手势的测试图片命名为 test.jpg 放入 data/ 目录，然后运行：

```
python prediction.py
```

程序会弹出一个窗口，展示画好边界框和置信度的图片。

### 3. 开始游戏 (Webcam对战) 🎮

确保摄像头连接正常，运行以下代码开启游戏：

```
python play_game.py
```

**怎么玩：**

- 将手放在摄像头画面中，确保能看到绿色的识别框。
- 按下 **空格键 (Space)** 开始倒计时 3... 2... 1...
- 保持手势，电脑会随机出拳，并在屏幕中心宣布比赛结果！
- 按 **Q 键** 退出游戏。

## ⚙️ 常见问题 (FAQ)

**Q1: 为什么摄像头里画出的框类别全是错的（比如出石头显示布）？**

> Roboflow 导出的类别索引顺序可能不同（通常按首字母排序）。请打开 play_game.py 和 prediction.py，修改 CLASS_LABELS 列表的顺序，例如 ["Paper", "Rock", "Scissors"]。

**Q2: 为什么训练时 Loss 卡在 20 左右不降，且预测不出框？**

> 这是模型发生了“坍塌”，全预测为背景。目前的 loss.py 已经加入了 Sigmoid 激活限制坐标范围，并加大了 lambda_coord 权重。如果仍有问题，请调低 train.py 中的 LEARNING_RATE 并增加 EPOCHS。

**Q3: 为什么 Windows 下训练报错 PermissionError 或卡死？**

> PyTorch 在 Windows 下的多进程读取较弱。train.py 中已默认设置 NUM_WORKERS = 0，配合 dataset.py 中的 RAM Caching（内存缓存技术），既保证了稳定性又保证了训练极速。

## 📚 致谢与参考

- **YOLOv1 论文**: *You Only Look Once: Unified, Real-Time Object Detection* (Joseph Redmon et al.)
- 数据集提供方: [Roboflow Universe](https://www.google.com/url?sa=E&q=https%3A%2F%2Funiverse.roboflow.com%2F)