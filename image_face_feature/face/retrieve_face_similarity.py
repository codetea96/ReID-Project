from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mtcnn import MTCNN
from face_utils import select_face_indices
from mtcnn_pytorch.src.align_trans import get_reference_facial_points, warp_and_crop_face

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _resolve_path(path: Path, script_dir: Path) -> Path:
    if path.exists():
        return path
    candidate = script_dir / path
    if candidate.exists():
        return candidate
    return path


def load_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    # PyTorch>=2.6 defaults `weights_only=True`, which can't load full model objects.
    # This project saves full model objects (torch.save(model, ...)), so we opt into trusted loading.
    try:
        model = torch.load(str(model_path), map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(str(model_path), map_location=device)
    model.eval()
    return model


def extract_face_feature(
    classification_model: torch.nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    person_img_rgb: np.ndarray,
) -> np.ndarray:
    img_tensor = transform(person_img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        # Use VGG16 internals as a simple embedding extractor.
        features = classification_model.features(img_tensor)
        features = features.view(features.size(0), -1)
        features = classification_model.classifier[:4](features)
        features = features / torch.norm(features, dim=1, keepdim=True)
    return features.cpu().numpy()  # shape (1, d)


def extract_face_feature_and_pred(
    classification_model: torch.nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    person_img_rgb: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    """
    Returns:
      - embedding (1, d) L2-normalized
      - predicted class index
      - predicted class probability (softmax)
    """
    img_tensor = transform(person_img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = classification_model.features(img_tensor)
        feats = feats.view(feats.size(0), -1)
        mid = classification_model.classifier[:4](feats)
        emb = mid / torch.norm(mid, dim=1, keepdim=True)

        if isinstance(classification_model.classifier, torch.nn.Sequential):
            logits = classification_model.classifier[4:](mid)
        else:
            logits = classification_model(img_tensor)

        probs = torch.nn.functional.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        conf = float(probs[pred].item())

    return emb.cpu().numpy(), pred, conf


def detect_and_extract(
    mtcnn: MTCNN,
    classification_model: torch.nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    image_path: Path,
    min_face_size: float,
    select: str,
) -> tuple[np.ndarray, int, float] | None:
    refrence = get_reference_facial_points()

    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        return None

    img_rgb = frame_bgr[..., ::-1]
    # Many pipelines (including data_prep) already output aligned single-face crops (e.g. 112x112).
    # For such small images, skip re-running MTCNN and just treat the whole image as the face.
    if min(img_rgb.shape[0], img_rgb.shape[1]) <= 160:
        return extract_face_feature_and_pred(classification_model, transform, device, img_rgb)
    pil_img = Image.fromarray(img_rgb)

    try:
        boxes, landmarks = mtcnn.detect_faces(pil_img, min_face_size=min_face_size)
    except Exception:
        return None

    if len(boxes) == 0:
        return None

    indices = select_face_indices(boxes, img_rgb.shape, all_faces=False, strategy=select)
    if not indices:
        return None
    i = indices[0]
    lm = landmarks[i]
    facial5points = [[lm[j], lm[j + 5]] for j in range(5)]
    warped_face = warp_and_crop_face(img_rgb, facial5points, refrence, crop_size=(112, 112))
    face_rgb = np.array(warped_face)
    return extract_face_feature_and_pred(classification_model, transform, device, face_rgb)


def search_similar_images(
    mtcnn: MTCNN,
    classification_model: torch.nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    query_image_path: Path,
    image_library_path: Path,
    threshold: float,
    min_face_size: float,
    select: str,
    filter_by_query_class: bool,
    min_class_prob: float,
    unknown_class_name: str,
) -> list[tuple[Path, float]]:
    query_out = detect_and_extract(mtcnn, classification_model, transform, device, query_image_path, min_face_size, select)
    if query_out is None:
        print("未检测到人脸 (query)")
        return []
    query_feature, query_pred, query_conf = query_out

    class_names = getattr(classification_model, "class_names", None) or []
    query_name = class_names[query_pred] if 0 <= query_pred < len(class_names) else str(query_pred)
    if filter_by_query_class and unknown_class_name and query_name == unknown_class_name:
        print(f"Query predicted '{unknown_class_name}', disable class filtering.")
        filter_by_query_class = False
    if filter_by_query_class:
        print(f"Filter by query class: {query_name} (p={query_conf:.2f}), min_class_prob={float(min_class_prob):.2f}")

    results: list[tuple[Path, float]] = []
    for img_path in sorted(image_library_path.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue
        lib_out = detect_and_extract(mtcnn, classification_model, transform, device, img_path, min_face_size, select)
        if lib_out is None:
            continue
        lib_feature, lib_pred, lib_conf = lib_out
        if filter_by_query_class and lib_pred != query_pred:
            continue
        if filter_by_query_class and float(min_class_prob) > 0.0 and lib_conf < float(min_class_prob):
            continue

        # Features are already L2-normalized -> dot product is cosine similarity.
        similarity = float(np.dot(query_feature, lib_feature.T).reshape(-1)[0])
        if similarity > threshold:
            results.append((img_path, similarity))

    results.sort(key=lambda x: x[1], reverse=True)
    return results


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Face embedding search using a VGG16-based feature extractor.")
    parser.add_argument(
        "--query",
        type=Path,
        default=repo_root / "face" / "examples" / "Hu1.png",
        help="Query image path.",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=repo_root / "artifacts" / "data_prep" / "video_output" / "08_x264",
        help="Directory with candidate images (will be searched recursively).",
    )
    parser.add_argument(
        "--found-dir",
        type=Path,
        default=repo_root / "artifacts" / "face" / "found",
        help="Root directory to copy matched images into (results go under <found_dir>/<query_stem>/).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=repo_root / "models" / "face_classifier_vgg16.pt",
        help="Trained model path (.pt).",
    )
    # Cosine similarity threshold (higher -> fewer matches).
    # For the current Hu1 query on the sampled video faces, 0.82-0.85 is a reasonable starting point.
    parser.add_argument("--threshold", type=float, default=0.82)
    parser.add_argument("--min-face-size", type=float, default=30.0)
    parser.add_argument(
        "--filter-by-query-class",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only keep library images whose predicted class matches the query (default: true).",
    )
    parser.add_argument(
        "--min-class-prob",
        type=float,
        default=0.9,
        help="When filtering by query class, require predicted class prob >= this value (0 disables; default: 0.9).",
    )
    parser.add_argument("--unknown-class-name", type=str, default="Unknown", help="Unknown class name (default: Unknown).")
    parser.add_argument(
        "--select",
        type=str,
        default="main",
        choices=["main", "largest", "score", "center"],
        help="Face selection strategy when multiple faces are detected (default: main).",
    )
    parser.add_argument("--clear-found", action="store_true", help="Clear found-dir before copying matches.")
    args = parser.parse_args()

    query_path = _resolve_path(args.query, script_dir)
    library_path = _resolve_path(args.library, script_dir)
    model_path = _resolve_path(args.model, script_dir)
    found_root = _resolve_path(args.found_dir, script_dir)
    found_dir = found_root / query_path.stem

    if not library_path.exists() or not library_path.is_dir():
        raise FileNotFoundError(f"Library dir not found: {library_path}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    classification_model = load_model(model_path, device)
    mtcnn = MTCNN()

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    matches = search_similar_images(
        mtcnn=mtcnn,
        classification_model=classification_model,
        transform=transform,
        device=device,
        query_image_path=query_path,
        image_library_path=library_path,
        threshold=args.threshold,
        min_face_size=args.min_face_size,
        select=args.select,
        filter_by_query_class=bool(args.filter_by_query_class),
        min_class_prob=float(args.min_class_prob),
        unknown_class_name=str(args.unknown_class_name),
    )

    found_dir.mkdir(parents=True, exist_ok=True)
    if args.clear_found:
        for p in found_dir.iterdir():
            if p.is_file():
                p.unlink()

    print(f"找到 {len(matches)} 张匹配图像:")
    for img_path, score in matches:
        print(f"  {img_path} (相似度: {score:.2f})")
        shutil.copy2(str(img_path), str(found_dir / img_path.name))
    print(f"Saved {len(matches)} matches to: {found_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
