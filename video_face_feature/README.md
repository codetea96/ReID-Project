# 运行说明（仅使用 best_metric_model.pth）

本目录只保留两份核心文件：

- `face3_mtcnn.py`
- `best_metric_model.pth`

请始终使用该度量学习模型进行检索，不使用其他 `.pt/.pth` 模型。

## 1. 进入目录


## 2. 安装依赖（一次即可）

```bash
pip install torch torchvision opencv-python pillow numpy
```

## 3. 运行命令（固定模型）

### 图像检索视频（推荐）

```bash
python face3_mtcnn.py --task image2video --feature_mode face --query query/query.jpg --library video_lib --model_path best_metric_model.pth --threshold 0.25 --frame_interval 30
```

### 图像检索图像

```bash
python face3_mtcnn.py --task image2image --feature_mode face --query query/query.jpg --library ImgLib --model_path best_metric_model.pth --threshold 0.25
```

## 4. 结果输出

运行后会生成：

- `results.txt`：文本检索结果
- `Found/`：命中结果图像
- `MTCNN_Output/`：检测/对齐可视化（若启用 face 模式）

## 5. 常见问题

1) `无法读取查询图像`
- 检查 `--query` 路径是否正确（例如 `query/query.jpg`）。

2) `No module named 'cv2'`
- 安装 OpenCV：`pip install opencv-python`

3) 命中太少
- 降低阈值（如 `--threshold 0.15`）
- 减小抽帧间隔（如 `--frame_interval 15`）
