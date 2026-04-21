from __future__ import annotations

import shutil
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from torchvision.models import resnet50

    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on local environment
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    transforms = None  # type: ignore[assignment]
    resnet50 = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


if nn is not None:
    class PCB_ReID(nn.Module):
        def __init__(self, num_classes: int, parts: int = 6):
            super().__init__()
            self.parts = parts

            resnet = resnet50(weights=None)
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            self.pool = nn.AdaptiveAvgPool2d((parts, 1))
            self.bns = nn.ModuleList([nn.BatchNorm1d(2048) for _ in range(parts)])
            self.classifiers = nn.ModuleList([nn.Linear(2048, num_classes) for _ in range(parts)])

        def forward(self, x):
            feat_map = self.backbone(x)
            pooled = self.pool(feat_map)

            part_feats = []
            logits_list = []
            for idx in range(self.parts):
                feat = pooled[:, :, idx, 0]
                feat = self.bns[idx](feat)
                logits = self.classifiers[idx](feat)
                part_feats.append(feat)
                logits_list.append(logits)

            feat = torch.cat(part_feats, dim=1)
            feat = F.normalize(feat, dim=1)
            return feat, logits_list


def _ensure_dependencies() -> None:
    if _IMPORT_ERROR is not None or torch is None or transforms is None or Image is None or np is None:
        raise RuntimeError(
            "image_all_feature 运行依赖缺失，请先安装 torch、torchvision、numpy、Pillow。"
        ) from _IMPORT_ERROR


def _find_images(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMG_SUFFIXES
    )


def _build_transform():
    return transforms.Compose(
        [
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def _infer_num_classes(state_dict: dict) -> int:
    key = "classifiers.0.weight"
    if key not in state_dict:
        raise RuntimeError("无法从 reid_model3.pt 推断类别数：缺少 classifiers.0.weight。")
    return int(state_dict[key].shape[0])


def _load_model(model_path: Path, device):
    state = torch.load(str(model_path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise RuntimeError("reid_model3.pt 不是可识别的 state_dict 格式。")

    num_classes = _infer_num_classes(state)
    model = PCB_ReID(num_classes=num_classes, parts=6).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _extract_features(model, image_paths: list[Path], transform, device):
    features = []
    valid_paths: list[Path] = []
    skipped: list[str] = []

    with torch.no_grad():
        for image_path in image_paths:
            try:
                image = Image.open(image_path).convert("RGB")
                tensor = transform(image).unsqueeze(0).to(device)
                feat, _ = model(tensor)
                flipped = torch.flip(tensor, dims=[3])
                feat_flip, _ = model(flipped)
                feat = F.normalize(feat + feat_flip, dim=1)
                features.append(feat.cpu().numpy().flatten())
                valid_paths.append(image_path)
            except Exception as exc:  # pragma: no cover - image decode failures are data-dependent
                skipped.append(f"{image_path}: {exc}")

    if not features:
        return np.empty((0, 0), dtype=np.float32), valid_paths, skipped
    return np.vstack(features).astype(np.float32), valid_paths, skipped


def run_search(
    query_path: str,
    gallery_dir: str,
    model_path: str,
    output_dir: str,
    top_k: int = 50,
) -> dict:
    _ensure_dependencies()

    query = Path(query_path).resolve()
    gallery = Path(gallery_dir).resolve()
    model = Path(model_path).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    if not query.exists():
        raise FileNotFoundError(f"查询图片不存在: {query}")
    if not model.exists():
        raise FileNotFoundError(f"模型文件不存在: {model}")
    if not gallery.exists():
        raise FileNotFoundError(f"图库目录不存在: {gallery}")

    gallery_images = _find_images(gallery)
    log_lines = [
        "PCB 图像检索适配层启动",
        f"query={query}",
        f"gallery={gallery}",
        f"model={model}",
        f"gallery_count={len(gallery_images)}",
    ]

    if not gallery_images:
        summary = f"图库为空：{gallery}"
        log_lines.append(summary)
        return {"summary": summary, "items": [], "log_text": "\n".join(log_lines) + "\n"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_lines.append(f"device={device}")

    retrieval_model = _load_model(model, device)
    eval_transform = _build_transform()

    query_features, valid_query_paths, query_skipped = _extract_features(
        retrieval_model,
        [query],
        eval_transform,
        device,
    )
    if query_skipped:
        log_lines.extend(f"query_skip={line}" for line in query_skipped)
    if not valid_query_paths:
        raise RuntimeError("查询图片特征提取失败。")

    gallery_features, valid_gallery_paths, gallery_skipped = _extract_features(
        retrieval_model,
        gallery_images,
        eval_transform,
        device,
    )
    if gallery_skipped:
        log_lines.extend(f"gallery_skip={line}" for line in gallery_skipped)
    if not valid_gallery_paths:
        raise RuntimeError("图库图像特征提取失败。")

    scores = np.dot(gallery_features, query_features[0])
    ranking = np.argsort(scores)[::-1][: min(int(top_k), len(valid_gallery_paths))]

    items = []
    for rank, index in enumerate(ranking, start=1):
        source = valid_gallery_paths[int(index)]
        score = float(scores[int(index)])
        destination = output / f"{rank:03d}_s{score:.4f}__{source.name}"
        if destination.exists():
            destination = output / f"{rank:03d}_s{score:.4f}__{source.stem}_{index}{source.suffix.lower()}"
        shutil.copy2(str(source), str(destination))
        try:
            label = str(source.relative_to(gallery))
        except ValueError:
            label = source.name
        items.append(
            {
                "path": str(destination),
                "label": label,
                "score": score,
            }
        )

    summary = (
        f"图库共 {len(gallery_images)} 张，成功提取特征 {len(valid_gallery_paths)} 张，"
        f"输出 Top-{len(items)} 结果。"
    )
    log_lines.append(summary)
    return {"summary": summary, "items": items, "log_text": "\n".join(log_lines) + "\n"}

