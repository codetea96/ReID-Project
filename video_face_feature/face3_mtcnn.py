import argparse
import os
import shutil
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (
    SCRIPT_DIR,
    os.path.join(SCRIPT_DIR, "大作业资料", "face"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from mtcnn import MTCNN
except ModuleNotFoundError as _mtcnn_err:
    raise ModuleNotFoundError(
        "未找到 mtcnn 模块。请确认存在 mtcnn.py（当前目录或 大作业资料/face），"
        "或安装第三方包后再运行。"
    ) from _mtcnn_err

_ALIGN_MODULE_FOUND = False
for _p in (
    SCRIPT_DIR,
    os.path.join(SCRIPT_DIR, "大作业资料", "face"),
):
    if os.path.isdir(os.path.join(_p, "mtcnn_pytorch")) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from mtcnn_pytorch.src.align_trans import get_reference_facial_points, warp_and_crop_face
    _ALIGN_MODULE_FOUND = True
except ModuleNotFoundError:
    _ALIGN_MODULE_FOUND = False
    get_reference_facial_points = None
    warp_and_crop_face = None

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
classification_model = None
arcface_model = None
metric_model = None
_METRIC_MODEL_SCANNED = False
mtcnn_output_dir = None
mtcnn_face_output_dir = None
DEFAULT_MODEL_DIR = r"C:\Users\asus\Desktop\图像识别大作业\图像识别大作业\trained_model"
CUSTOM_MODEL_PATH = None

mtcnn = MTCNN()
reference_points = get_reference_facial_points() if _ALIGN_MODULE_FOUND else None

face_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize([224, 224]),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

arcface_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize([112, 112]),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-5)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-5)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-5)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return out


class IResNet(nn.Module):
    def __init__(self, layers, dropout=0, num_features=512):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes, eps=1e-5)
        self.prelu = nn.PReLU(self.inplanes)
        self.layer1 = self._make_layer(64, layers[0], stride=2)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.bn2 = nn.BatchNorm2d(512 * IBasicBlock.expansion, eps=1e-5)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512 * IBasicBlock.expansion * 7 * 7, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-5)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * IBasicBlock.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * IBasicBlock.expansion, stride),
                nn.BatchNorm2d(planes * IBasicBlock.expansion, eps=1e-5),
            )

        layers = [IBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * IBasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(IBasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.bn2(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.features(x)
        return x


def iresnet50(num_features=512):
    return IResNet(layers=[3, 4, 14, 3], num_features=num_features)


class MetricEmbeddingNet(nn.Module):
    def __init__(self, backbone_name="resnet18", embedding_dim=256):
        super().__init__()
        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=None)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "resnet50":
            backbone = models.resnet50(weights=None)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported metric backbone: {backbone_name}")

        self.backbone = backbone
        self.embedding = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, x):
        feat = self.backbone(x)
        emb = self.embedding(feat)
        emb = F.normalize(emb, p=2, dim=1)
        return emb


def strip_prefix(state_dict, prefix):
    if not any(k.startswith(prefix) for k in state_dict.keys()):
        return state_dict
    plen = len(prefix)
    return {(k[plen:] if k.startswith(prefix) else k): v for k, v in state_dict.items()}


def torch_load_compat(model_path, map_location):
    try:
        return torch.load(model_path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(model_path, map_location=map_location)


def get_model_dir_candidates():
    candidates = [
        DEFAULT_MODEL_DIR,
        os.path.join(SCRIPT_DIR, "trained_model"),
        os.path.join("trained_model"),
        os.path.join("大作业资料", "face", "trained_model"),
    ]
    if CUSTOM_MODEL_PATH:
        if os.path.isdir(CUSTOM_MODEL_PATH):
            candidates.insert(0, CUSTOM_MODEL_PATH)
        else:
            parent = os.path.dirname(CUSTOM_MODEL_PATH)
            if parent:
                candidates.insert(0, parent)
    uniq = []
    for p in candidates:
        norm = os.path.normpath(p)
        if norm not in uniq:
            uniq.append(norm)
    return uniq


def infer_metric_model_config(state_dict):
    embedding_dim = None
    if "embedding.4.weight" in state_dict and len(state_dict["embedding.4.weight"].shape) == 2:
        embedding_dim = int(state_dict["embedding.4.weight"].shape[0])
    elif "embedding.0.weight" in state_dict and len(state_dict["embedding.0.weight"].shape) == 2:
        embedding_dim = int(state_dict["embedding.0.weight"].shape[0])

    backbone_name = "resnet50" if "backbone.layer1.0.conv3.weight" in state_dict else "resnet18"

    return backbone_name, embedding_dim


def load_metric_model():
    global metric_model
    global _METRIC_MODEL_SCANNED

    if metric_model is not None:
        return metric_model
    if _METRIC_MODEL_SCANNED:
        return None

    _METRIC_MODEL_SCANNED = True

    model_paths = []
    custom_is_file = CUSTOM_MODEL_PATH and os.path.isfile(CUSTOM_MODEL_PATH)
    if custom_is_file:
        model_paths.append(CUSTOM_MODEL_PATH)
    else:
        for model_dir in get_model_dir_candidates():
            model_paths.append(os.path.join(model_dir, "best_metric_model.pth"))
            model_paths.append(os.path.join(model_dir, "last_metric_model.pth"))

    uniq_paths = []
    seen = set()
    for p in model_paths:
        npth = os.path.normpath(p)
        if npth in seen:
            continue
        seen.add(npth)
        uniq_paths.append(p)

    for model_path in uniq_paths:
        if not os.path.exists(model_path):
            continue

        loaded = torch_load_compat(model_path, map_location=DEVICE)
        if not isinstance(loaded, dict) or "model_state" not in loaded or not isinstance(loaded["model_state"], dict):
            continue

        state_dict = strip_prefix(loaded["model_state"], "module.")
        ckpt_args = loaded.get("args", {}) if isinstance(loaded.get("args", {}), dict) else {}

        backbone_name = ckpt_args.get("backbone", None)
        embedding_dim = ckpt_args.get("embedding_dim", None)

        if backbone_name not in ("resnet18", "resnet50") or not isinstance(embedding_dim, int):
            inferred_backbone, inferred_dim = infer_metric_model_config(state_dict)
            if backbone_name not in ("resnet18", "resnet50"):
                backbone_name = inferred_backbone
            if not isinstance(embedding_dim, int):
                embedding_dim = inferred_dim

        if embedding_dim is None:
            continue

        model = MetricEmbeddingNet(backbone_name=backbone_name, embedding_dim=embedding_dim).to(DEVICE)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            continue

        model.eval()
        metric_model = model
        print(f"加载度量学习模型: {model_path} (backbone={backbone_name}, embedding_dim={embedding_dim})")
        return metric_model

    if custom_is_file:
        print(f"提示: {CUSTOM_MODEL_PATH} 不是度量学习checkpoint（无 model_state），将继续尝试 ArcFace/分类模型加载")
    return None


def load_arcface_model():
    global arcface_model
    if arcface_model is not None:
        return arcface_model

    model_paths = []
    if CUSTOM_MODEL_PATH and os.path.isfile(CUSTOM_MODEL_PATH):
        model_paths.append(CUSTOM_MODEL_PATH)
    for model_dir in get_model_dir_candidates():
        model_paths.append(os.path.join(model_dir, "backbone.pth"))
        model_paths.append(os.path.join(model_dir, "ms1mv3_arcface_r50_fp16", "backbone.pth"))

    for model_path in model_paths:
        if not os.path.exists(model_path):
            continue

        loaded = torch_load_compat(model_path, map_location=DEVICE)
        if not isinstance(loaded, dict):
            continue

        state_dict = loaded["state_dict"] if "state_dict" in loaded and isinstance(loaded["state_dict"], dict) else loaded
        state_dict = strip_prefix(state_dict, "module.")

        if not any(k.startswith("layer1.") for k in state_dict.keys()):
            continue

        if "fc.weight" in state_dict and len(state_dict["fc.weight"].shape) == 2:
            if int(state_dict["fc.weight"].shape[1]) != 25088:
                continue

        model = iresnet50().to(DEVICE)
        try:
            missing, _ = model.load_state_dict(state_dict, strict=False)
        except RuntimeError:
            continue
        model_key_count = len(model.state_dict())
        loaded_key_count = model_key_count - len(missing)
        if loaded_key_count / max(model_key_count, 1) < 0.8:
            continue

        model.eval()
        arcface_model = model
        print(f"加载 ArcFace backbone: {model_path}")
        return arcface_model

    return None


def load_classification_model():
    global classification_model
    if classification_model is not None:
        return classification_model

    model_paths = []
    if CUSTOM_MODEL_PATH and os.path.isfile(CUSTOM_MODEL_PATH):
        model_paths.append(CUSTOM_MODEL_PATH)
    for model_dir in get_model_dir_candidates():
        model_paths.append(os.path.join(model_dir, "FaceClassifaction.pt"))
        model_paths.append(os.path.join(model_dir, "FaceClassifaction.pth"))

    def build_model_from_state(state_dict):
        state_dict = strip_prefix(state_dict, "module.")

        if any(k.startswith("features.") for k in state_dict.keys()):
            model = models.vgg16(weights=None)
            if "classifier.6.weight" in state_dict:
                out_dim = int(state_dict["classifier.6.weight"].shape[0])
                model.classifier[6] = torch.nn.Linear(4096, out_dim)
            model.load_state_dict(state_dict, strict=False)
            model.eval()
            return model

        if any(k.startswith("conv1.") for k in state_dict.keys()) or any(k.startswith("layer1.") for k in state_dict.keys()):
            model = models.resnet50(weights=None)
            if "fc.weight" in state_dict:
                out_dim = int(state_dict["fc.weight"].shape[0])
                model.fc = torch.nn.Linear(model.fc.in_features, out_dim)
            model.load_state_dict(state_dict, strict=False)
            model.eval()
            return model

        return None

    for model_path in model_paths:
        if os.path.exists(model_path):
            loaded = torch_load_compat(model_path, map_location=DEVICE)

            if isinstance(loaded, torch.nn.Module):
                classification_model = loaded
                classification_model.eval()
                print(f"加载模型: {model_path}")
                return classification_model

            if isinstance(loaded, dict):
                if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
                    candidate_state = loaded["state_dict"]
                else:
                    candidate_state = loaded

                model = build_model_from_state(candidate_state)
                if model is not None:
                    classification_model = model.to(DEVICE)
                    print(f"加载模型: {model_path}")
                    return classification_model

    return None


def cosine_similarity(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def make_safe_name(name):
    safe = []
    for ch in str(name):
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe)


def save_mtcnn_debug_image(image_rgb, boxes, landmarks, best_idx, debug_tag):
    if mtcnn_output_dir is None:
        return

    draw = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if boxes is not None and len(boxes) > 0:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2, score = box.astype(int)
            color = (0, 255, 0) if i == best_idx else (0, 255, 255)
            cv2.rectangle(draw, (x1, y1), (x2, y2), color, 2)
            cv2.putText(draw, f"{float(score):.3f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            if landmarks is not None and len(landmarks) > i:
                for j in range(5):
                    lx = int(landmarks[i][j])
                    ly = int(landmarks[i][j + 5])
                    cv2.circle(draw, (lx, ly), 2, color, -1)
    else:
        cv2.putText(draw, "no face", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    out_name = f"{make_safe_name(debug_tag)}.jpg"
    out_path = os.path.join(mtcnn_output_dir, out_name)
    cv2.imencode(".jpg", draw)[1].tofile(out_path)


def save_aligned_face_image(face_rgb, debug_tag):
    if mtcnn_face_output_dir is None:
        return
    out_name = f"{make_safe_name(debug_tag)}_face.jpg"
    out_path = os.path.join(mtcnn_face_output_dir, out_name)
    face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
    cv2.imencode(".jpg", face_bgr)[1].tofile(out_path)


def crop_face_by_box(image_rgb, box):
    h, w = image_rgb.shape[:2]
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(0, min(w, int(box[2])))
    y2 = max(0, min(h, int(box[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return image_rgb[y1:y2, x1:x2].copy()


def extract_face_feature(person_img):
    metric = load_metric_model()
    if metric is not None:
        img_tensor = face_transform(person_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            features = metric(img_tensor)
        return features.squeeze(0).cpu().numpy()

    arcface = load_arcface_model()
    if arcface is not None:
        img_tensor = arcface_transform(person_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            features = arcface(img_tensor)
            features = features / torch.norm(features, dim=1, keepdim=True)
        return features.squeeze(0).cpu().numpy()

    model = load_classification_model()
    if model is None:
        return None

    img_tensor = face_transform(person_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if hasattr(model, "features") and hasattr(model, "classifier"):
            features = model.features(img_tensor)
            features = features.view(features.size(0), -1)
            features = model.classifier[:4](features)
        elif hasattr(model, "fc"):
            x = model.conv1(img_tensor)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            features = torch.flatten(x, 1)
        else:
            return None
        features = features / torch.norm(features, dim=1, keepdim=True)
    return features.squeeze(0).cpu().numpy()


def extract_face_fallback_feature(face_rgb):
    resized = cv2.resize(face_rgb, (128, 128))
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 12, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
    return hist


def extract_global_feature(image_rgb):
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 16, 16], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
    return hist


def extract_single_face_deep_feature(image_rgb, box, landmark, debug_tag, face_idx):
    face_crop = crop_face_by_box(image_rgb, box)
    if face_crop is None or face_crop.size == 0:
        return None, None

    feature_face = face_crop
    if landmark is not None and len(landmark) >= 10:
        try:
            facial5points = [[landmark[j], landmark[j + 5]] for j in range(5)]
            warped_face = warp_and_crop_face(
                image_rgb,
                facial5points,
                reference_points,
                crop_size=(112, 112),
            )
            feature_face = np.array(warped_face)
            save_aligned_face_image(feature_face, f"{debug_tag}_p{face_idx}")
        except Exception as align_err:
            print(f"[{debug_tag}] face#{face_idx} 人脸对齐失败，改用检测框裁剪特征: {align_err}")

    try:
        deep_feature = extract_face_feature(feature_face)
    except Exception as feat_err:
        print(
            f"[{debug_tag}] face#{face_idx} 深度特征提取失败，跳过该人脸: "
            f"{type(feat_err).__name__}: {repr(feat_err)}"
        )
        return None, None

    if deep_feature is None:
        return None, None
    return deep_feature, face_crop


def detect_and_extract_faces(image_rgb, debug_tag="frame"):
    pil_img = Image.fromarray(image_rgb)
    try:
        try:
            boxes, landmarks = mtcnn.detect_faces(pil_img)
        except ValueError as det_err:
            if "concatenate" in str(det_err):
                save_mtcnn_debug_image(image_rgb, None, None, -1, f"{debug_tag}_noface")
                return []
            raise

        if boxes is None or len(boxes) == 0:
            save_mtcnn_debug_image(image_rgb, None, None, -1, f"{debug_tag}_noface")
            return []

        boxes = np.asarray(boxes)
        landmarks = np.asarray(landmarks) if landmarks is not None else None
        if len(boxes) == 0:
            save_mtcnn_debug_image(image_rgb, None, None, -1, f"{debug_tag}_noface")
            return []

        best_idx = int(np.argmax(boxes[:, 4]))
        save_mtcnn_debug_image(image_rgb, boxes, landmarks, best_idx, f"{debug_tag}_det")
        candidates = []
        for i, box in enumerate(boxes):
            landmark = landmarks[i] if landmarks is not None and len(landmarks) > i else None
            deep_feature, face_crop = extract_single_face_deep_feature(
                image_rgb,
                box,
                landmark,
                debug_tag,
                i,
            )
            if deep_feature is None:
                continue
            candidates.append((deep_feature, face_crop, float(box[4]), i))

        return candidates
    except Exception as e:
        print(f"[{debug_tag}] 人脸特征提取异常: {type(e).__name__}: {repr(e)}")
        save_mtcnn_debug_image(image_rgb, None, None, -1, f"{debug_tag}_error")
        return []


def detect_and_extract_face(image_rgb, debug_tag="frame"):
    candidates = detect_and_extract_faces(image_rgb, debug_tag=debug_tag)
    if len(candidates) == 0:
        return None, None
    best_feature, best_face_crop, _, _ = max(candidates, key=lambda x: x[2])
    return best_feature, best_face_crop


def extract_feature_by_mode(image_rgb, feature_mode, debug_tag="frame"):
    if feature_mode == "face":
        feature, _ = detect_and_extract_face(image_rgb, debug_tag=debug_tag)
        return feature
    return extract_global_feature(image_rgb)


def search_in_image_library(query_feature, image_library_path, feature_mode, threshold):
    results = []
    total = 0
    valid = 0

    for img_file in os.listdir(image_library_path):
        if not img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        total += 1
        img_path = os.path.join(image_library_path, img_file)
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        img_rgb = frame[..., ::-1]
        face_crop = None
        if feature_mode == "face":
            candidates = detect_and_extract_faces(img_rgb, debug_tag=f"img_{os.path.splitext(img_file)[0]}")
            if len(candidates) == 0:
                continue
            valid += 1

            best_similarity = -1.0
            best_face_crop = None
            for feature, candidate_crop, _, _ in candidates:
                similarity = cosine_similarity(query_feature, feature)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_face_crop = candidate_crop

            if best_similarity >= threshold:
                results.append((img_path, best_similarity, best_face_crop))
            continue
        else:
            feature = extract_feature_by_mode(img_rgb, feature_mode, debug_tag=f"img_{os.path.splitext(img_file)[0]}")
        if feature is None:
            continue
        valid += 1

        similarity = cosine_similarity(query_feature, feature)
        if similarity >= threshold:
            results.append((img_path, similarity, face_crop))

    results.sort(key=lambda x: x[1], reverse=True)
    return results, total, valid


def search_in_video_library(query_feature, video_library_path, feature_mode, threshold, frame_interval):
    results = []
    total = 0
    valid = 0

    for video_file in os.listdir(video_library_path):
        if not video_file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            continue

        video_path = os.path.join(video_library_path, video_file)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        frame_index = 0
        ok, frame = cap.read()
        while ok:
            if frame_index % frame_interval == 0:
                total += 1
                img_rgb = frame[..., ::-1]
                face_crop = None
                if feature_mode == "face":
                    candidates = detect_and_extract_faces(
                        img_rgb,
                        debug_tag=f"{os.path.splitext(video_file)[0]}_f{frame_index}",
                    )
                    if len(candidates) == 0:
                        frame_index += 1
                        ok, frame = cap.read()
                        continue

                    valid += 1
                    best_similarity = -1.0
                    best_face_crop = None
                    for feature, candidate_crop, _, _ in candidates:
                        similarity = cosine_similarity(query_feature, feature)
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_face_crop = candidate_crop

                    if best_similarity >= threshold:
                        second = frame_index / fps
                        results.append((video_file, frame_index, second, best_similarity, frame.copy(), best_face_crop))

                    frame_index += 1
                    ok, frame = cap.read()
                    continue
                else:
                    feature = extract_feature_by_mode(
                        img_rgb,
                        feature_mode,
                        debug_tag=f"{os.path.splitext(video_file)[0]}_f{frame_index}",
                    )
                if feature is not None:
                    valid += 1
                    similarity = cosine_similarity(query_feature, feature)
                    if similarity >= threshold:
                        second = frame_index / fps
                        results.append((video_file, frame_index, second, similarity, frame.copy(), face_crop))

            frame_index += 1
            ok, frame = cap.read()

        cap.release()

    results.sort(key=lambda x: x[3], reverse=True)
    return results, total, valid


def prepare_output_dir(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for f in os.listdir(output_dir):
        file_path = os.path.join(output_dir, f)
        if os.path.isfile(file_path):
            os.remove(file_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="图像-视频的人检索应用")
    parser.add_argument("--task", choices=["image2image", "image2video"], default="image2image", help="检索任务类型")
    parser.add_argument("--feature_mode", choices=["face", "global"], default="face", help="特征模式：仅人脸 / 不限特征")
    parser.add_argument("--query", default="Hu2.jpg", help="查询图像路径")
    parser.add_argument("--library", default="ImgLib", help="图库路径或视频库路径")
    parser.add_argument("--threshold", type=float, default=0.6, help="相似度阈值")
    parser.add_argument("--frame_interval", type=int, default=300, help="视频抽帧间隔")
    parser.add_argument("--output", default="Found", help="检索结果输出目录")
    parser.add_argument("--mtcnn_output", default="MTCNN_Output", help="MTCNN检测可视化输出目录")
    parser.add_argument("--model_path", default=None, help="指定模型文件路径（.pt/.pth）或模型目录")
    args = parser.parse_args()

    if args.model_path:
        CUSTOM_MODEL_PATH = os.path.normpath(args.model_path)
        print(f"使用自定义模型路径: {CUSTOM_MODEL_PATH}")

    if args.feature_mode == "face":
        if not _ALIGN_MODULE_FOUND:
            print("警告: 未找到 mtcnn_pytorch，对齐功能不可用，将使用检测框裁剪进行特征提取")
        mtcnn_output_dir = args.mtcnn_output
        prepare_output_dir(mtcnn_output_dir)
        mtcnn_face_output_dir = os.path.join(mtcnn_output_dir, "aligned_faces")
        os.makedirs(mtcnn_face_output_dir, exist_ok=True)

    query_bgr = cv2.imread(args.query)
    if query_bgr is None:
        raise FileNotFoundError(f"无法读取查询图像: {args.query}")
    query_rgb = query_bgr[..., ::-1]

    query_feature = extract_feature_by_mode(query_rgb, args.feature_mode, debug_tag="query")
    if query_feature is None:
        if args.feature_mode == "face":
            print("查询图像人脸特征提取失败，自动回退到 global 特征模式")
            args.feature_mode = "global"
            query_feature = extract_feature_by_mode(query_rgb, args.feature_mode, debug_tag="query_global")
        if query_feature is None:
            raise RuntimeError("查询图像未能提取到有效特征（face/global 均失败）")

    prepare_output_dir(args.output)
    start = time.time()
    log_lines = []

    if args.task == "image2image":
        matched_images, total_count, valid_count = search_in_image_library(
            query_feature,
            args.library,
            args.feature_mode,
            args.threshold,
        )

        summary_line = f"候选图像: {total_count}, 有效特征图像: {valid_count}, 命中: {len(matched_images)}"
        print(summary_line)
        log_lines.append(summary_line)
        for img_path, score, face_crop in matched_images:
            line = f"{img_path} | 相似度={score:.4f}"
            print(f"  {img_path} (相似度: {score:.4f})")
            log_lines.append(line)
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            ext = os.path.splitext(os.path.basename(img_path))[1]
            shutil.copy(img_path, os.path.join(args.output, f"{base_name}{ext}"))
            if face_crop is not None and face_crop.size > 0:
                face_out = os.path.join(args.output, f"{base_name}_face.jpg")
                face_bgr = cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR)
                cv2.imencode(".jpg", face_bgr)[1].tofile(face_out)

    else:
        matched_frames, total_count, valid_count = search_in_video_library(
            query_feature,
            args.library,
            args.feature_mode,
            args.threshold,
            args.frame_interval,
        )

        summary_line = f"候选视频帧: {total_count}, 有效特征帧: {valid_count}, 命中: {len(matched_frames)}"
        print(summary_line)
        log_lines.append(summary_line)
        for idx, (video_name, frame_id, second, score, frame_bgr, face_crop) in enumerate(matched_frames, start=1):
            out_name = f"{idx:03d}_{os.path.splitext(video_name)[0]}_f{frame_id}_t{second:.2f}_s{score:.4f}.jpg"
            out_path = os.path.join(args.output, out_name)
            cv2.imencode(".jpg", frame_bgr)[1].tofile(out_path)
            if face_crop is not None and face_crop.size > 0:
                face_name = f"{idx:03d}_{os.path.splitext(video_name)[0]}_f{frame_id}_t{second:.2f}_s{score:.4f}_face.jpg"
                face_path = os.path.join(args.output, face_name)
                face_bgr = cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR)
                cv2.imencode(".jpg", face_bgr)[1].tofile(face_path)
            line = f"{video_name} | frame={frame_id} | t={second:.2f}s | 相似度={score:.4f}"
            print(f"  {line}")
            log_lines.append(line)

    elapsed = time.time() - start
    done_line = f"检索完成，耗时: {elapsed:.2f}s"
    print(done_line)
    log_lines.append(done_line)

    try:
        with open("results.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")
        print("结果已保存到 results.txt")
    except Exception as e:
        print(f"写入 results.txt 失败: {e}")
