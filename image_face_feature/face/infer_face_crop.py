from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from mtcnn import MTCNN
from face_utils import select_face_indices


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
        class_names = ["Chen meijia", "Hu yifei"]
    return model, list(class_names)


def recognize_person(
    classification_model: torch.nn.Module,
    class_names: list[str],
    transform: transforms.Compose,
    device: torch.device,
    person_img_rgb: np.ndarray,
) -> tuple[str, float]:
    img_tensor = transform(person_img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        output = classification_model(img_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)[0]
        pred = int(probs.argmax().item())
        confidence = float(probs[pred].item())

    person_name = class_names[pred] if pred < len(class_names) else str(pred)
    return person_name, confidence


def detect_and_recognize(
    mtcnn: MTCNN,
    classification_model: torch.nn.Module,
    class_names: list[str],
    transform: transforms.Compose,
    device: torch.device,
    image_path: Path,
    min_face_size: float,
    all_faces: bool,
    select: str,
) -> np.ndarray | None:
    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        print(f"无法读取图像: {image_path}")
        return None

    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    boxes, landmarks = mtcnn.detect_faces(pil_img, min_face_size=min_face_size)
    if len(boxes) == 0:
        print("未检测到人脸")
        return frame_bgr

    indices = select_face_indices(boxes, img_rgb.shape, all_faces=all_faces, strategy=select)
    for idx in indices:
        box = boxes[idx]
        x1, y1, x2, y2 = box[:4].astype(int).tolist()

        # Expand crop region to include more context (no alignment in this script).
        width = x2 - x1
        height = y2 - y1
        expand_w = int(width * 0.3)
        expand_h = int(height * 0.3)

        x1 = max(0, x1 - expand_w)
        y1 = max(0, y1 - expand_h)
        x2 = min(img_rgb.shape[1], x2 + expand_w)
        y2 = min(img_rgb.shape[0], y2 + expand_h)

        person_crop = img_rgb[y1:y2, x1:x2]
        if person_crop.size == 0:
            continue

        person_name, confidence = recognize_person(
            classification_model, class_names, transform, device, person_crop
        )

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{person_name} ({confidence:.2f})"
        cv2.putText(frame_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(f"检测到: {person_name}, 置信度: {confidence:.2f}")

    return frame_bgr


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Detect (bbox crop) + classify a face image.")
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
        help="Output annotated image path (default: artifacts/face/infer/<image_stem>_crop.jpg).",
    )
    parser.add_argument("--min-face-size", type=float, default=30.0)
    parser.add_argument("--all-faces", action="store_true", help="Process all detected faces (default: pick one).")
    parser.add_argument(
        "--select",
        type=str,
        default="main",
        choices=["main", "largest", "score", "center"],
        help="Face selection strategy when multiple faces are detected (default: main).",
    )
    parser.add_argument("--show", action="store_true", help="Show OpenCV window (may fail on headless).")
    args = parser.parse_args()

    image_path = _resolve_path(args.image, script_dir)
    model_path = _resolve_path(args.model, script_dir)
    save_path = args.save
    if save_path is None:
        save_path = repo_root / "artifacts" / "face" / "infer" / f"{image_path.stem}_crop.jpg"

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
        min_face_size=args.min_face_size,
        all_faces=args.all_faces,
        select=args.select,
    )

    if result_img is None:
        return 2

    _imwrite(save_path, result_img)
    print(f"结果已保存到: {save_path}")

    if args.show:
        try:
            cv2.imshow("Person Recognition Result", result_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"OpenCV 显示失败: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
