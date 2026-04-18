from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from arcface_onnx import ArcFaceONNX
from face_utils import select_face_indices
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


def _load_gallery(path: Path) -> tuple[list[str], np.ndarray, float | None]:
    data = np.load(str(path))
    class_names = [str(x) for x in data["class_names"].tolist()]
    centroids = np.asarray(data["centroids"], dtype=np.float32)
    thresh = None
    if "threshold" in data:
        thresh = float(np.asarray(data["threshold"]).reshape(-1)[0])
    # Ensure centroids normalized
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
    return class_names, centroids, thresh


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Open-set face recognition using ArcFace embeddings + centroid gallery.")
    parser.add_argument("--image", type=Path, default=repo_root / "face" / "examples" / "two_faces.jpg")
    parser.add_argument("--save", type=Path, default=None, help="Output annotated image path (default: artifacts/face/infer/<stem>_metric.jpg).")
    parser.add_argument("--show", action="store_true", help="Show the result in an OpenCV window.")
    parser.add_argument("--gallery", type=Path, default=repo_root / "models" / "face_gallery_arcface.npz")
    parser.add_argument("--arcface-model-root", type=Path, default=repo_root / "models" / "arcface")
    parser.add_argument("--threshold", type=float, default=None, help="Accept threshold on cosine similarity (default: use gallery threshold).")
    parser.add_argument("--margin", type=float, default=0.0, help="Reject if top1-top2 < margin (default: 0).")
    parser.add_argument("--unknown-label", type=str, default="Unknown")
    parser.add_argument("--min-face-size", type=float, default=30.0)
    parser.add_argument("--thresholds", type=float, nargs=3, default=[0.5, 0.6, 0.7], help="MTCNN thresholds p r o (default: 0.5 0.6 0.7).")
    parser.add_argument("--all-faces", action="store_true", help="Process all detected faces (default: only one).")
    parser.add_argument(
        "--select",
        type=str,
        default="main",
        choices=["main", "largest", "score", "center"],
        help="Face selection strategy when multiple faces are detected (default: main).",
    )
    parser.add_argument("--prefer-gpu", action=argparse.BooleanOptionalAction, default=False, help="Use CUDAExecutionProvider if available.")
    args = parser.parse_args()

    image_path = _resolve_path(args.image, script_dir)
    gallery_path = _resolve_path(args.gallery, script_dir)
    arcface_root = _resolve_path(args.arcface_model_root, script_dir)
    if args.save is None:
        out = repo_root / "artifacts" / "face" / "infer" / f"{image_path.stem}_metric.jpg"
    else:
        out = _resolve_path(args.save, script_dir)

    class_names, centroids, gallery_thresh = _load_gallery(gallery_path)
    threshold = float(args.threshold) if args.threshold is not None else gallery_thresh
    if threshold is None:
        raise RuntimeError("No threshold provided and gallery has no 'threshold'. Pass --threshold or rebuild gallery.")

    device = "cuda" if bool(args.prefer_gpu) else "cpu"
    print(f"ArcFace providers prefer: {device}")
    arc = ArcFaceONNX(arcface_root, prefer_gpu=bool(args.prefer_gpu))
    mtcnn = MTCNN()
    reference = get_reference_facial_points()

    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    h0, w0 = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    # If the input is already a small aligned crop (e.g. 112x112), skip MTCNN.
    if min(h0, w0) <= 160:
        face_bgr = frame_bgr
        if h0 != 112 or w0 != 112:
            face_bgr = cv2.resize(face_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        emb = arc.embed(face_bgr).astype(np.float32, copy=False)
        sims = centroids @ emb
        top1 = int(np.argmax(sims))
        top1_sim = float(sims[top1])
        top2_sim = float(np.partition(sims, -2)[-2]) if sims.size >= 2 else -1.0

        label = class_names[top1] if 0 <= top1 < len(class_names) else str(top1)
        reject = top1_sim < float(threshold)
        if float(args.margin) > 0.0 and sims.size >= 2 and (top1_sim - top2_sim) < float(args.margin):
            reject = True
        if reject:
            label = str(args.unknown_label)

        cv2.putText(
            frame_bgr,
            f"{label} ({top1_sim:.2f})",
            (5, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        print(f"pred={label} top1_sim={top1_sim:.4f} thr={float(threshold):.4f} (aligned input)")
        _imwrite(out, frame_bgr)
        print(f"Saved: {out}")
        return 0

    img_rgb = frame_bgr[..., ::-1]
    pil_img = Image.fromarray(img_rgb)
    boxes, landmarks = mtcnn.detect_faces(pil_img, min_face_size=float(args.min_face_size), thresholds=list(args.thresholds))
    if len(boxes) == 0:
        print("未检测到人脸")
        _imwrite(out, frame_bgr)
        print(f"Saved: {out}")
        return 0

    indices = select_face_indices(boxes, img_rgb.shape, all_faces=bool(args.all_faces), strategy=str(args.select))
    for out_i, det_i in enumerate(indices):
        box = np.asarray(boxes[det_i], dtype=np.float32)
        x1, y1, x2, y2 = box[:4].astype(int).tolist()

        lm = landmarks[det_i]
        facial5points = [[lm[j], lm[j + 5]] for j in range(5)]
        warped_face = warp_and_crop_face(img_rgb, facial5points, reference, crop_size=(112, 112))
        face_rgb = np.asarray(warped_face)
        face_bgr = face_rgb[..., ::-1]

        emb = arc.embed(face_bgr).astype(np.float32, copy=False)
        sims = centroids @ emb  # (K,)
        top1 = int(np.argmax(sims))
        top1_sim = float(sims[top1])
        top2_sim = float(np.partition(sims, -2)[-2]) if sims.size >= 2 else -1.0

        label = class_names[top1] if 0 <= top1 < len(class_names) else str(top1)
        reject = top1_sim < float(threshold)
        if float(args.margin) > 0.0 and sims.size >= 2 and (top1_sim - top2_sim) < float(args.margin):
            reject = True
        if reject:
            label = str(args.unknown_label)

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame_bgr,
            f"{label} ({top1_sim:.2f})",
            (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        print(f"Face#{out_i}: pred={label} top1_sim={top1_sim:.4f} thr={float(threshold):.4f}")

    _imwrite(out, frame_bgr)
    print(f"Saved: {out}")
    if args.show:
        cv2.imshow("result", frame_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
