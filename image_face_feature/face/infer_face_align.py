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


def recognize_person(
    classification_model: torch.nn.Module,
    class_names: list[str],
    transform: transforms.Compose,
    device: torch.device,
    person_img_rgb: np.ndarray,
    debug_face_path: Path | None,
) -> tuple[str, float]:
    if debug_face_path is not None:
        _imwrite(debug_face_path, person_img_rgb[..., ::-1])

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
        boxes, landmarks = mtcnn.detect_faces(pil_img, min_face_size=min_face_size)
    except Exception as e:
        print(f"MTCNN 检测失败: {e}")
        return None

    if len(boxes) == 0:
        print("未检测到人脸")
        return frame_bgr

    indices = select_face_indices(boxes, img_rgb.shape, all_faces=all_faces, strategy=select)
    for i in indices:
        box = boxes[i]
        x1, y1, x2, y2, score = box.astype(int)
        lm = landmarks[i]
        facial5points = [[lm[j], lm[j + 5]] for j in range(5)]

        warped_face = warp_and_crop_face(img_rgb, facial5points, refrence, crop_size=(112, 112))
        face_rgb = np.array(warped_face)

        per_face_debug = None
        if debug_face_path is not None:
            # If multiple faces, suffix by index.
            suffix = f".{i}" if all_faces else ""
            per_face_debug = debug_face_path.with_name(debug_face_path.stem + suffix + debug_face_path.suffix)

        person_name, confidence = recognize_person(
            classification_model, class_names, transform, device, face_rgb, per_face_debug
        )

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{person_name} ({confidence:.2f})"
        cv2.putText(frame_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(f"检测到: {person_name}, 置信度: {confidence:.2f}")

    return frame_bgr


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Detect + align (5-point) + classify a face image.")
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
        help="Output annotated image path (default: artifacts/face/infer/<image_stem>_align.jpg).",
    )
    parser.add_argument("--min-face-size", type=float, default=30.0)
    parser.add_argument("--all-faces", action="store_true", help="Process all detected faces (default: first only).")
    parser.add_argument(
        "--select",
        type=str,
        default="main",
        choices=["main", "largest", "score", "center"],
        help="Face selection strategy when multiple faces are detected (default: main).",
    )
    parser.add_argument(
        "--debug-face",
        type=Path,
        default=None,
        help="If set, save the aligned face crop(s) for debugging.",
    )
    parser.add_argument("--show", action="store_true", help="Show OpenCV window (may fail on headless).")
    args = parser.parse_args()

    image_path = _resolve_path(args.image, script_dir)
    model_path = _resolve_path(args.model, script_dir)
    debug_face_path = None if args.debug_face is None else _resolve_path(args.debug_face, script_dir)
    save_path = args.save
    if save_path is None:
        save_path = repo_root / "artifacts" / "face" / "infer" / f"{image_path.stem}_align.jpg"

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
        debug_face_path=debug_face_path,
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
