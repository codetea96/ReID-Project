from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mtcnn import MTCNN
from mtcnn_pytorch.src.align_trans import get_reference_facial_points, warp_and_crop_face


def _resolve_path(path: Path, script_dir: Path) -> Path:
    if path.exists():
        return path
    candidate = script_dir / path
    if candidate.exists():
        return candidate
    return path


def _imwrite(path: Path, bgr_img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", bgr_img)
    if not ok:
        raise RuntimeError(f"Failed to encode jpg for: {path}")
    encoded.tofile(str(path))


def load_model(model_path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str]]:
    # PyTorch>=2.6 defaults `weights_only=True`, which can't load full model objects.
    # This project saves full model objects (torch.save(model, ...)), so we opt into trusted loading.
    try:
        model = torch.load(str(model_path), map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(str(model_path), map_location=device)
    model.eval()
    class_names = getattr(model, "class_names", None)
    if not class_names:
        # Fallback only; preferred is saving class_names into the model during training.
        class_names = ["Chen meijia", "Hu yifei"]
    return model, list(class_names)


def select_face_indices(
    boxes: np.ndarray | list,
    image_shape: tuple[int, int, int],
    *,
    all_faces: bool,
    strategy: str,
) -> list[int]:
    """
    Pick which detected face(s) to process.

    strategy:
      - main: score * area (default)
      - largest: max bbox area
      - score: max score
      - center: nearest to image center
    """
    if boxes is None:
        return []
    n = len(boxes)
    if n == 0:
        return []
    if all_faces:
        return list(range(n))

    b = np.asarray(boxes, dtype=np.float32)
    if b.ndim != 2 or b.shape[0] == 0:
        return []

    h, w = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    scores = b[:, 4] if b.shape[1] >= 5 else np.ones((b.shape[0],), dtype=np.float32)

    bw = np.maximum(0.0, x2 - x1)
    bh = np.maximum(0.0, y2 - y1)
    area = bw * bh

    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    dx = (cx - (w * 0.5)) / max(float(w), 1.0)
    dy = (cy - (h * 0.5)) / max(float(h), 1.0)
    center_dist2 = dx * dx + dy * dy

    strategy = (strategy or "main").lower().strip()
    if strategy == "largest":
        idx = int(np.argmax(area))
    elif strategy == "score":
        idx = int(np.argmax(scores))
    elif strategy == "center":
        idx = int(np.argmin(center_dist2))
    elif strategy == "main":
        idx = int(np.argmax(scores * (area + 1e-6)))
    else:
        raise ValueError(f"Unknown select strategy: {strategy}")

    return [idx]


def classify_openset(
    classification_model: torch.nn.Module,
    class_names: list[str],
    unknown_class_name: str,
    accept_thresh: float,
    margin: float,
    transform: transforms.Compose,
    device: torch.device,
    face_rgb: np.ndarray,
) -> tuple[str, float]:
    img_tensor = transform(face_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        output = classification_model(img_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)[0]

    k = 2 if probs.numel() >= 2 else 1
    topv, topi = torch.topk(probs, k=k)
    top1_prob = float(topv[0].item())
    top1_idx = int(topi[0].item())
    top2_prob = float(topv[1].item()) if k >= 2 else 0.0

    pred_name = class_names[top1_idx] if 0 <= top1_idx < len(class_names) else str(top1_idx)

    unknown_idx = None
    if unknown_class_name and unknown_class_name in class_names:
        unknown_idx = class_names.index(unknown_class_name)

    # 1) If the model predicts Unknown explicitly, accept it.
    if unknown_idx is not None and top1_idx == unknown_idx:
        return unknown_class_name, top1_prob

    # 2) Otherwise, optional rejection rules.
    reject = False
    if float(accept_thresh) > 0.0 and top1_prob < float(accept_thresh):
        reject = True
    if float(margin) > 0.0 and (top1_prob - top2_prob) < float(margin):
        reject = True

    if reject:
        return unknown_class_name, top1_prob

    return pred_name, top1_prob


def detect_and_recognize(
    mtcnn: MTCNN,
    classification_model: torch.nn.Module,
    class_names: list[str],
    transform: transforms.Compose,
    device: torch.device,
    image_path: Path,
    min_face_size: float,
    thresholds: list[float],
    all_faces: bool,
    select: str,
    unknown_class_name: str,
    accept_thresh: float,
    margin: float,
    debug_face_path: Path | None,
) -> np.ndarray | None:
    refrence = get_reference_facial_points()

    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        print(f"无法读取图像: {image_path}")
        return None

    img_rgb = frame_bgr[..., ::-1]
    pil_img = Image.fromarray(img_rgb)

    try:
        boxes, landmarks = mtcnn.detect_faces(
            pil_img,
            min_face_size=min_face_size,
            thresholds=thresholds,
        )
    except Exception as e:
        print(f"MTCNN 检测失败: {e}")
        return None

    if len(boxes) == 0:
        print("未检测到人脸")
        return frame_bgr

    indices = select_face_indices(boxes, img_rgb.shape, all_faces=all_faces, strategy=select)
    for out_i, det_i in enumerate(indices):
        box = boxes[det_i]
        x1, y1, x2, y2 = box[:4].astype(int).tolist()

        lm = landmarks[det_i]
        facial5points = [[lm[j], lm[j + 5]] for j in range(5)]
        warped_face = warp_and_crop_face(img_rgb, facial5points, refrence, crop_size=(112, 112))
        face_rgb = np.array(warped_face)

        per_face_debug = None
        if debug_face_path is not None:
            suffix = f".{out_i}" if all_faces else ""
            per_face_debug = debug_face_path.with_name(debug_face_path.stem + suffix + debug_face_path.suffix)
            _imwrite(per_face_debug, face_rgb[..., ::-1])

        person_name, confidence = classify_openset(
            classification_model=classification_model,
            class_names=class_names,
            unknown_class_name=unknown_class_name,
            accept_thresh=accept_thresh,
            margin=margin,
            transform=transform,
            device=device,
            face_rgb=face_rgb,
        )

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{person_name} ({confidence:.2f})"
        cv2.putText(frame_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(f"检测到: {person_name}, 置信度: {confidence:.2f}")

    return frame_bgr


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Open-set face recognition (MTCNN align + classification + Unknown reject).")
    parser.add_argument(
        "--image",
        type=Path,
        default=repo_root / "face" / "examples" / "two_faces.jpg",
        help="Input image path.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=repo_root / "models" / "face_classifier_vgg16.pt",
        help="Trained model path (.pt).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Output annotated image path (default: artifacts/face/infer/<image_stem>_openset.jpg).",
    )
    parser.add_argument("--show", action="store_true", help="Show OpenCV window (may fail on headless).")
    parser.add_argument("--debug-face", type=Path, default=None, help="Save aligned face crop(s) for debugging.")

    parser.add_argument("--min-face-size", type=float, default=30.0)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs=3,
        default=[0.5, 0.6, 0.7],
        metavar=("P", "R", "O"),
        help="MTCNN thresholds for P/R/O-Net (default: 0.5 0.6 0.7).",
    )

    parser.add_argument("--all-faces", action="store_true", help="Process all detected faces (default: pick one).")
    parser.add_argument(
        "--select",
        type=str,
        default="main",
        choices=["main", "largest", "score", "center"],
        help="Face selection strategy when multiple faces are detected (default: main).",
    )

    parser.add_argument("--unknown-class-name", type=str, default="Unknown", help="Unknown class name (default: Unknown).")
    parser.add_argument(
        "--accept-thresh",
        type=float,
        default=0.0,
        help="Reject to Unknown if max prob < thresh (0 disables; default: 0).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="Reject to Unknown if top1-top2 prob < margin (0 disables; default: 0).",
    )

    args = parser.parse_args()

    image_path = _resolve_path(args.image, script_dir)
    model_path = _resolve_path(args.model, script_dir)
    debug_face_path = None if args.debug_face is None else _resolve_path(args.debug_face, script_dir)
    save_path = args.save
    if save_path is None:
        save_path = repo_root / "artifacts" / "face" / "infer" / f"{image_path.stem}_openset.jpg"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    classification_model, class_names = load_model(model_path, device)
    mtcnn = MTCNN()

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    result_img = detect_and_recognize(
        mtcnn=mtcnn,
        classification_model=classification_model,
        class_names=class_names,
        transform=transform,
        device=device,
        image_path=image_path,
        min_face_size=float(args.min_face_size),
        thresholds=list(args.thresholds),
        all_faces=bool(args.all_faces),
        select=str(args.select),
        unknown_class_name=str(args.unknown_class_name),
        accept_thresh=float(args.accept_thresh),
        margin=float(args.margin),
        debug_face_path=debug_face_path,
    )

    if result_img is None:
        return 2

    _imwrite(save_path, result_img)
    print(f"结果已保存到: {save_path}")

    if args.show:
        try:
            cv2.imshow("Open-Set Face Recognition Result", result_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"OpenCV 显示失败: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
