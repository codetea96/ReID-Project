# ReID-Project

本仓库现在包含四个独立检索模块，以及一个统一的本地 Web 界面入口：

- `image_face_feature/`：图像库 - 人脸特征检索
- `video_face_feature/`：视频库 - 人脸特征检索
- `image_all_feature/`：图像库 - 不限特征检索
- `video_all_feature/`：视频库 - 不限特征检索
- `app.py`：四任务统一界面

## 启动统一界面

先安装界面依赖和各任务运行依赖：

```bash
python3 -m pip install gradio pillow numpy
python3 -m pip install torch torchvision opencv-python tqdm scipy scikit-learn torchreid
```

然后在仓库根目录运行：

```bash
python3 app.py
```

默认会启动本地 Web 服务，并提供四个 Tab：

- `图像库-人脸特征`
- `视频库-人脸特征`
- `图像库-不限特征`
- `视频库-不限特征`

## 四个任务的默认数据目录

- `image_face_feature`
  - 查询图：界面上传
  - 图库：`image_face_feature/data/face/all/`
- `video_face_feature`
  - 查询图：界面上传
  - 视频库：`video_face_feature/video_lib/`
- `image_all_feature`
  - 查询图：界面上传
  - 图库：`image_all_feature/data/gallery/`
- `video_all_feature`
  - 查询图：界面上传
  - 帧图库：`video_all_feature/data/gallery_persons/`

## 运行输出

每次通过界面检索，都会生成独立输出目录：

```text
ui_runs/<task>/<timestamp>/
```

其中至少包含：

- `results.json`
- `summary.txt`
- `log.txt`
- 检索结果图片目录

## 说明

- 统一界面尽量不改动原有四个模块的核心检索逻辑；已有脚本继续按原方式调用。
- `image_all_feature` 和 `video_all_feature` 额外补了薄推理适配层，用于给界面提供统一的结构化结果。
- 若本地缺少 `torch`、`opencv-python`、`gradio` 等依赖，界面会返回明确错误信息。
