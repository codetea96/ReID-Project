# MTCNN 数据集制作（视频抽帧 + 对齐人脸）

本目录用于从视频中抽帧采样，并用 MTCNN 检测/对齐人脸，生成后续训练数据。

## 依赖

本脚本复用项目根目录 `face/` 下的 MTCNN 实现，因此只要你的环境里已有 `torch/torchvision/opencv-python/Pillow/numpy` 即可运行。

## 准备视频

把视频放到 `data/videos/` 下，例如：

```
data/videos/
└── 08_x264.mp4
```

## 抽帧采样与输出

在项目根目录执行：

```bash
python3 data_prep/mtcnn_video_sampling/sample_faces_from_video.py --video data/videos/08_x264.mp4 --sampling_freq 30
```

参数说明：

- `--video`：输入视频路径
- `--sampling_freq`：每隔多少帧采一次（数值越大，采样越稀疏）

输出目录：

```
artifacts/data_prep/video_output/<video_stem>/*.jpg
```

  

