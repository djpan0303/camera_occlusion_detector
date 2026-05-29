# AI Camera Occlusion Detection

摄像头遮挡检测系统，支持深度学习推理与 SVM（combined 特征）推理。

## 目录结构

```text
occlusion_check/
├── train/                     # Python 训练代码
│   ├── dataset.py             # 数据加载、增强、采集工具
│   ├── train_ml.py            # 方案一：HOG + SVM 传统机器学习
│   ├── train_ml_verify.py     # 方案一模型效果快速验收（PASS/FAIL）
│   ├── train_cnn.py           # 方案二：MobileNetV3 单帧分类（推荐）
│   ├── train_temporal.py      # 方案三：CNN + BiLSTM 时序模型
│   ├── export_onnx.py         # PyTorch → ONNX 导出
│   └── requirements.txt       # Python 依赖
├── inference/                 # C++ 推理库
│   ├── occlusion_detector.h   # 检测器头文件
│   ├── occlusion_detector.cpp # TensorRT / OpenCV DNN / Classic-ML 三后端实现
│   ├── example.cpp            # 命令行示例程序
│   └── CMakeLists.txt         # 构建配置
├── data/                      # 训练数据（需自行准备）
│   ├── normal/                # 正常画面
│   └── occluded/              # 被遮挡画面
│   └── verify/                # collect_data.sh下载图片目录
├── models/                    # 训练好的模型
└── build/                     # C++ 构建产物
```

## 三种方案对比

| 方案   | 模型        | 推理速度                   | 准确率 | 部署要求              | 适用场景               |
| ------ | ----------- | -------------------------- | ------ | --------------------- | ---------------------- |
| 方案一 | HOG+SVM     | <1ms                       | ★★☆    | OpenCV only           | 遮挡形式固定，数据量少 |
| 方案二 | MobileNetV3 | ~2ms(TensorRT) / ~8ms(DNN) | ★★★    | PyTorch→ONNX→TensorRT | **推荐：性价比最高**   |
| 方案三 | CNN+BiLSTM  | ~5ms(TensorRT)             | ★★★★   | 同上，需时序数据      | 对误判率要求极低的场景 |

## 最小闭环（推荐）

如果你只想最快跑通“Python训练 + C++部署验证”，直接执行以下三条命令：

```bash
# 1) 训练 combined SVM，并导出 C++ 单文件模型
python3 train/train_ml.py --data_dir data/ --output models/ml_svm_combined.pkl --feature combined --export_cpp_single models/ml_svm_combined.ocm

# 2) 编译 C++ example推理程序
cd build && cmake --build . -j

# 3) cpp 批量验证（normal / occluded）
cd ..
./build/occlusion_example --benchmark models/ml_svm_combined.ocm data/normal/
./build/occlusion_example --benchmark models/ml_svm_combined.ocm data/occluded/

# 4) python 端验证
python train/train_ml_verify.py data/verify/
```

说明：C++ 侧只需加载一个 `models/ml_svm_combined.ocm` 文件。

### 性能参考（当前数据实测）

在当前数据集与当前代码配置下，使用 `--benchmark` 实测 Classic-ML（SVM combined）平均耗时：

- `data/normal/`：约 **23.75 ms/张**
- `data/occluded/`：约 **23.47 ms/张**
- 综合可按 **23~24 ms/张（CPU）** 估算

> 说明：该数值会受 CPU 性能、OpenCV 编译选项、输入分辨率和系统负载影响。

## 快速开始

### 1. 安装 Python 依赖

```bash
cd train
pip install -r requirements.txt
```

### 2. 准备数据

将摄像头画面按以下结构放置：

```text
data/
├── normal/       # 正常无遮挡的画面
│   ├── cam0_001.jpg
│   ├── cam0_002.jpg
│   └── ...
└── occluded/     # 被遮挡的画面（手捂、物品遮挡等）
    ├── cam0_001.jpg
    ├── cam0_002.jpg
    └── ...
```

数据采集工具（从视频文件抽帧）：

```python
from dataset import DataCollector
collector = DataCollector("../data")
collector.from_video("normal_video.mp4", label="normal", sample_every_n=5)
collector.from_video("occluded_video.mp4", label="occluded", sample_every_n=5)
```

**数据量建议**：每类至少 500 张，建议 2000+ 张以获得较好效果。

### 3. 训练模型

**方案一：传统 ML（无需 GPU）**

```bash
# 使用 combined 特征 + SVM（推荐）
python train_ml.py --data_dir ../data --model svm --feature combined --output ../models/ml_model.pkl

# 同时导出 C++ 单文件模型（推荐，部署只需 1 个文件）
python train_ml.py --data_dir ../data --model svm --feature combined --output ../models/ml_model.pkl --export_cpp_single ../models/ml_svm_combined.ocm

# 或使用 Random Forest
python train_ml.py --data_dir ../data --model rf --output ../models/ml_rf.pkl

# 训练后快速验收（默认读取 ../models/ml_svm.pkl，输出每张图的 occlusion_prob 与 PASS/FAIL）
python train_ml_verify.py ../data/normal ../data/occluded
```

**方案二：CNN 单帧分类（推荐，需 GPU）**

```bash
python train_cnn.py --data_dir ../data --epochs 40 --batch_size 32
# 最佳模型保存到 ../models/cnn_best.pth
```

**方案三：时序模型（需 GPU + 序列数据）**

时序数据需整理为：

```text
data/sequences/
├── normal/seq_000/*.jpg   (≥16 帧连续画面)
└── occluded/seq_000/*.jpg
```

```bash
python train_temporal.py --data_dir ../data --epochs 40 --seq_len 16
# 最佳模型保存到 ../models/temporal_best.pth
```

### 4. 导出 ONNX

```bash
# CNN 模型导出
python export_onnx.py --model cnn --checkpoint ../models/cnn_best.pth --output ../models/cnn_model.onnx

# 时序模型导出
python export_onnx.py --model temporal --checkpoint ../models/temporal_best.pth --output ../models/temporal_model.onnx

# （可选）ML 模型导出 ONNX（需额外安装 skl2onnx）
python export_onnx.py --model ml --checkpoint ../models/ml_model.pkl --output ../models/ml_model.onnx
```

### 5. 构建 C++ 推理库

**开发机（CPU only，OpenCV DNN 后端）**：

```bash
mkdir build && cd build
cmake ../inference -DHAS_TENSORRT=OFF
make -j$(nproc)
```

**Orin 平台（TensorRT 后端）**：

```bash
mkdir build && cd build
cmake ../inference -DHAS_TENSORRT=ON -DTENSORRT_DIR=/usr/src/tensorrt
make -j$(nproc)
```

### 6. 运行示例

```bash
# TensorRT 推理
./build/occlusion_example models/cnn_model.trt test.jpg

# OpenCV DNN 推理（CPU）
./build/occlusion_example models/cnn_model.onnx test.jpg

# Classic-ML（SVM）推理（加载 train_ml.py 导出的单文件）
./build/occlusion_example --classic-ml models/ml_svm_combined.ocm test.jpg

# 批量测试
./build/occlusion_example --benchmark models/cnn_model.onnx /path/to/images/

# 批量测试（Classic-ML 单文件）
./build/occlusion_example --benchmark models/ml_svm_combined.ocm /path/to/images/
```

### 7. 实时摄像头遮挡检测

使用笔记本自带摄像头或 USB 摄像头，实时检测画面遮挡并自动保存被遮挡帧。

**前置条件：**

- ROS2 Humble + `usb_cam` 包
- 已训练好的模型 (`models/ml_svm_combined.pkl`)

**步骤：**

```bash
# 终端 1：启动摄像头（推荐 MJPEG 格式，画质更好）
ros2 run usb_cam usb_cam_node_exe --ros-args \
  -p video_device:=/dev/video0 \
  -p pixel_format:=mjpeg2rgb \
  -p image_width:=640 \
  -p image_height:=480

# 终端 2：运行实时遮挡检测
cd /home/ubt/occlusion_check
python3 train/detect_camera_occlussion.py --topic /image_raw
```

**参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--topic` | `/image_raw` | 摄像头 ROS2 topic 名称 |
| `--model` | `models/ml_svm_combined.pkl` | 训练好的模型路径 |
| `--threshold` | `0.5` | 遮挡判定阈值（0~1，越高越不容易触发） |
| `--cooldown` | `1.0` | 保存图片的最小间隔（秒），避免重复保存 |
| `--save-dir` | `data/verify` | 被遮挡帧保存目录 |

**行为说明：**

- 每秒打印一次状态行（帧数、当前遮挡概率、遮挡率）
- 当 `occlusion_prob > threshold` 时，控制台打印 `OCCLUSION DETECTED` 警告
- 遮挡帧自动保存到 `--save-dir`，文件名格式 `occluded_YYYYMMDD_HHMMSS.png`
- 冷却时间内连续遮挡不会重复保存
- `Ctrl+C` 停止，打印总帧数和遮挡统计

**支持的摄像头消息类型：**

- `sensor_msgs/msg/Image`（usb_cam 默认）
- `shm_msgs/msg/Image1m` / `shm_msgs/msg/Image2m`（机器人平台）

## C++ API 使用

```cpp
#include "occlusion_detector.h"

// 初始化
occlusion::OcclusionDetector detector;
detector.init("model.trt", occlusion::Backend::TENSORRT,
              occlusion::ModelType::SINGLE_FRAME, 224, 0.5);

// 单帧检测
cv::Mat frame = ...;  // BGR 格式
auto result = detector.detect(frame);

// result.occlusion_prob  // 0.0=正常, 1.0=遮挡
// result.is_occluded     // 是否超过阈值
// result.inference_ms    // 推理耗时(ms)
```

## 三个后端切换

```cpp
// TensorRT（GPU加速，最快）
detector.init("model.trt", occlusion::Backend::TENSORRT);

// OpenCV DNN（CPU，无需 GPU）
detector.init("model.onnx", occlusion::Backend::OPENCV_DNN);

// Classic-ML（CPU，加载 train_ml.py 导出的 .ocm/.xml）
detector.init("model.ocm", occlusion::Backend::CLASSIC_ML);
```


## 预处理说明

所有模型使用相同的预处理流水线（与 ImageNet 一致）：

1. BGR → RGB
2. Resize 到 224×224
3. 归一化: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

## 常见问题

**Q: 训练时 CUDA out of memory？**
减小 batch_size: `--batch_size 16` 或 `--batch_size 8`

**Q: 没有 GPU 如何训练和部署？**
使用方案一（train_ml.py），仅需 CPU 和 scikit-learn；训练后导出 `.ocm`，C++ 侧只加载这一个文件

**Q: OpenCV DNN 推理速度慢？**
正常。Orin 上按 TensorRT 部署可达 <2ms/帧

**Q: 如何判断是否被遮挡？**
训练好的模型输出 occlusion_prob，建议阈值 0.5（可在运行时调整）

**Q: 支持哪些图片格式？**
JPG、PNG、BMP，建议使用摄像头原始分辨率采集
