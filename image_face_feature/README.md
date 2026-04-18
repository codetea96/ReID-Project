# 人脸检测与识别/检索（MTCNN + VGG16 + ArcFace Embedding）

本项目把内容按「代码 / 数据 / 模型 / 产物」拆分管理：

- `face/`：人脸检测/对齐（MTCNN）+ 分类识别（VGG16），含 open-set `Unknown` 拒识与简单检索 demo
- `data_prep/`：可选的数据制作脚本（视频抽帧采样 + 对齐）
- `pedestrian_search/`：行人 ReID 的两个脚本 demo
- `data/`：数据
- `models/`：训练好的模型
- `artifacts/`：运行产物（识别结果图、Found、混淆矩阵等）

## 目录结构

```text
.
├─ face/
│  ├─ mtcnn.py
│  ├─ mtcnn_pytorch/
│  ├─ face_utils.py
│  ├─ arcface_onnx.py
│  ├─ build_face_gallery.py
│  ├─ split_face_dataset.py
│  ├─ train_face_classifier.py
│  ├─ infer_face_crop.py
│  ├─ infer_face_align.py
│  ├─ infer_face_openset.py
│  ├─ retrieve_face_similarity.py
│  ├─ infer_face_metric.py
│  ├─ retrieve_face_metric.py
│  └─ examples/
│     ├─ two_faces.jpg
│     └─ multi_faces.jpg
├─ data/
│  ├─ face/
│  │  ├─ all/<class>/*.jpg
│  │  ├─ train/<class>/*.jpg
│  │  ├─ valid/<class>/*.jpg
│  │  └─ test/<class>/*.jpg
│  └─ videos/
│     └─ 08_x264.mp4
├─ models/
│  ├─ face_classifier_vgg16.pt
│  ├─ face_gallery_arcface.npz
│  ├─ arcface/              # 下载并解压后的 buffalo_s onnx 模型
│  └─ archive/
├─ artifacts/
│  ├─ face/
│  │  ├─ infer/
│  │  ├─ debug/
│  │  ├─ found/
│  │  └─ metrics/
│  ├─ pedestrian_search/
│  └─ data_prep/
└─ data_prep/
   └─ mtcnn_video_sampling/
      ├─ sample_faces_from_video.py
      └─ README.md
```

## 运行环境

建议使用 conda/venv，至少需要：

- Python 3.10+（已在 3.12 环境验证）
- `torch`, `torchvision`
- `opencv-python`（提供 `cv2`）
- `Pillow`, `numpy`

说明：

- 训练脚本保存的是 **整模型对象**（`torch.save(model, ...)`），推理侧已显式 `weights_only=False` 以兼容 PyTorch 2.6+ 的默认行为。

## 快速流程（推荐）

### 1) 准备数据到 `data/face/all/`

把对齐后的人脸图片按类别放到：

```text
data/face/all/<class_name>/*.jpg
```

`<class_name>` 就是类别名/人名（例如 `Chen meijia`、`Hu yifei`）。

如果要做 open-set（陌生人拒识），在 `data/face/all/Unknown/` 放入“非已知人”的人脸图片。

### 2) 划分训练/验证/测试集（8/1/1）

```bash
python3 face/split_face_dataset.py --clear
```

默认对每个类别分别打乱（seed=42）后按 **8/1/1** 复制到 `data/face/train|valid|test/`，保留 `all/` 不变。

### 3) 训练分类模型（VGG16）

```bash
python3 face/train_face_classifier.py --epochs 10 --num-workers 0
```

输出模型：

```text
models/face_classifier_vgg16.pt
```

混淆矩阵等指标图默认输出到：

```text
artifacts/face/metrics/<timestamp>/
```

### 4) 推理（识别/检索）

1) bbox 裁剪后分类（不对齐）

```bash
python3 face/infer_face_crop.py --image face/examples/two_faces.jpg
```

2) 5 点对齐后分类（更稳）

```bash
python3 face/infer_face_align.py --image face/examples/two_faces.jpg --all-faces
```

3) open-set 识别（Unknown 拒识）

```bash
python3 face/infer_face_openset.py --image face/examples/two_faces.jpg --all-faces --accept-thresh 0.7 --margin 0.15
```

4) 相似度检索 demo（递归扫描库目录）

```bash
python3 face/retrieve_face_similarity.py --query face/examples/two_faces.jpg --library data/face/all --found-dir artifacts/face/found --clear-found --threshold 0.9
```

### 5) ArcFace embedding（推荐用于 open-set / 检索）

ArcFace 使用 ONNXRuntime（CPU）跑预训练 embedding，不依赖你当前的 VGG16 分类网络中间层特征。

1) 安装依赖（在 `dip_face_wmh` 环境）

```bash
conda run -n dip_face_wmh python -m pip install onnxruntime
```

2) 构建 centroid gallery + 在 valid/Unknown 上标定阈值（FAR）

```bash
conda run -n dip_face_wmh python face/build_face_gallery.py
```

输出：

```text
models/face_gallery_arcface.npz
```

3) open-set 推理（ArcFace embedding + centroid）

```bash
conda run -n dip_face_wmh python face/infer_face_metric.py --image face/examples/two_faces.jpg --all-faces
```

4) 检索（ArcFace embedding 的 cosine similarity）

```bash
conda run -n dip_face_wmh python face/retrieve_face_metric.py --query face/examples/Hu1.png --library artifacts/data_prep/video_output/08_x264 --clear-found
```

## 脚本区别（face）

- `infer_face_crop.py`：MTCNN 检测 bbox 后做 bbox 扩展裁剪直接分类；优点是简单、支持多脸；缺点是不做对齐，对姿态/偏转更敏感。
- `infer_face_align.py`：在检测基础上使用关键点做 5 点对齐（`warp_and_crop_face` 到 112x112）再分类；通常比 crop 更稳。
- `retrieve_face_similarity.py`：在对齐基础上，从 VGG16 中间层抽取特征并做相似度检索；这是一个 demo（不是标准的人脸 embedding 网络）。
- `infer_face_openset.py`：在对齐基础上，支持 Unknown 拒识（open-set）；推荐训练时包含 `Unknown` 类，并可用 `--accept-thresh/--margin` 做额外拒识规则。
- `build_face_gallery.py` / `infer_face_metric.py` / `retrieve_face_metric.py`：使用 ArcFace 预训练 embedding（ONNX）+ centroid 原型分类，实现更标准的 open-set 与检索流程。

## 常用命令与参数说明

说明：对任意脚本执行 `python3 <script.py> --help` 可查看完整参数列表。

### `face/split_face_dataset.py`

```bash
python3 face/split_face_dataset.py --clear
```

- `--data-dir`：数据根目录（默认 `data/face`）
- `--seed`：随机种子（默认 42）
- `--train-ratio/--valid-ratio/--test-ratio`：划分比例（默认 0.8/0.1/0.1）
- `--clear`：清空 `train/valid/test` 后重划分

### `face/train_face_classifier.py`

```bash
python3 face/train_face_classifier.py --epochs 10 --batch-size 16 --lr 0.02 --num-workers 0
```

- `--data-dir`：数据根目录（默认 `data/face`）
- `--out-model`：模型输出路径（默认 `models/face_classifier_vgg16.pt`）
- `--pretrained/--no-pretrained`：是否用 ImageNet 预训练（默认 True）
- `--early-stop-patience`：早停 patience（默认 5；0 关闭）
- `--eval-only`：不训练，仅评估并输出混淆矩阵图
- `--metrics-dir`：混淆矩阵图输出目录（默认 `artifacts/face/metrics/<timestamp>/`）

### `face/infer_face_align.py` / `face/infer_face_crop.py` / `face/infer_face_openset.py`

- `--image`：输入图片
- `--model`：分类模型（默认 `models/face_classifier_vgg16.pt`）
- `--save`：输出标注结果图（默认输出到 `artifacts/face/infer/`）
- `--min-face-size`：MTCNN 最小人脸大小（默认 30）
- `--all-faces`：处理所有检测到的人脸
- `--select`：多脸时主脸选择策略（`main|largest|score|center`，默认 `main`）
- `infer_face_openset.py` 额外：
  - `--unknown-class-name`（默认 `Unknown`）
  - `--accept-thresh` / `--margin`：拒识规则（默认 0 表示关闭）

## 备注

- 类别名包含空格时，命令行请用引号包起来（例如 `--image "data/face/test/Chen meijia/3840.jpg"`）。
