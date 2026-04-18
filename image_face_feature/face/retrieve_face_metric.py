from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from arcface_onnx import ArcFaceONNX
from face_utils import select_face_indices
from mtcnn import MTCNN
from mtcnn_pytorch.src.align_trans import get_reference_facial_points, warp_and_crop_face


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _resolve_path(path: Path, script_dir: Path) -> Path:
    if path.exists():
        return path
    candidate = script_dir / path
    if candidate.exists():
        return candidate
    return path


def _load_gallery(path: Path) -> tuple[list[str], np.ndarray, float | None]:
    data = np.load(str(path))
    class_names = [str(x) for x in data["class_names"].tolist()]
    centroids = np.asarray(data["centroids"], dtype=np.float32)
    thresh = None
    if "threshold" in data:
        thresh = float(np.asarray(data["threshold"]).reshape(-1)[0])
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
    return class_names, centroids, thresh


def _imread_bgr(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        return None
    return img


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def _align_face_bgr(
    mtcnn: MTCNN,
    reference: np.ndarray,
    image_path: Path,
    *,
    min_face_size: float,
    select: str,
) -> np.ndarray | None:
    bgr = _imread_bgr(image_path)
    if bgr is None:
        return None
    h, w = int(bgr.shape[0]), int(bgr.shape[1])

    # Many pipelines already output aligned single-face crops (e.g. 112x112).
    if min(h, w) <= 160:
        if h != 112 or w != 112:
            bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        return bgr

    img_rgb = bgr[..., ::-1]
    pil_img = Image.fromarray(img_rgb)
    boxes, landmarks = mtcnn.detect_faces(pil_img, min_face_size=float(min_face_size))
    if len(boxes) == 0:
        return None
    indices = select_face_indices(boxes, img_rgb.shape, all_faces=False, strategy=str(select))
    if not indices:
        return None
    det_i = indices[0]
    lm = landmarks[det_i]
    facial5points = [[lm[j], lm[j + 5]] for j in range(5)]
    warped_face = warp_and_crop_face(img_rgb, facial5points, reference, crop_size=(112, 112))
    face_rgb = np.asarray(warped_face)
    return face_rgb[..., ::-1]


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Retrieve similar faces using ArcFace embeddings (cosine similarity).")
    parser.add_argument("--query", type=Path, default=repo_root / "face" / "examples" / "Hu1.png")
    parser.add_argument("--library", type=Path, default=repo_root / "artifacts" / "data_prep" / "video_output" / "08_x264")
    parser.add_argument("--found-dir", type=Path, default=repo_root / "artifacts" / "face" / "found")
    parser.add_argument("--gallery", type=Path, default=repo_root / "models" / "face_gallery_arcface.npz")
    parser.add_argument("--arcface-model-root", type=Path, default=repo_root / "models" / "arcface")
    parser.add_argument("--threshold", type=float, default=None, help="Cosine similarity threshold (default: gallery threshold if present).")
    parser.add_argument("--min-face-size", type=float, default=30.0)
    parser.add_argument(
        "--filter-by-query-class",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter library candidates to the same centroid class as query (default: true).",
    )
    parser.add_argument(
        "--select",
        type=str,
        default="main",
        choices=["main", "largest", "score", "center"],
        help="Face selection strategy when multiple faces are detected (default: main).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of library images to scan (0 = no limit).")
    parser.add_argument("--clear-found", action="store_true", help="Clear found-dir/<query_stem> before copying.")
    parser.add_argument("--prefer-gpu", action=argparse.BooleanOptionalAction, default=False, help="Use CUDAExecutionProvider if available.")
    args = parser.parse_args()

    query_path = _resolve_path(args.query, script_dir)
    library_path = _resolve_path(args.library, script_dir)
    found_root = _resolve_path(args.found_dir, script_dir)
    gallery_path = _resolve_path(args.gallery, script_dir)
    arcface_root = _resolve_path(args.arcface_model_root, script_dir)

    if not library_path.exists() or not library_path.is_dir():
        raise FileNotFoundError(f"Library dir not found: {library_path}")

    class_names, centroids, gallery_thresh = _load_gallery(gallery_path)
    threshold = float(args.threshold) if args.threshold is not None else gallery_thresh
    if threshold is None:
        raise RuntimeError("No threshold provided and gallery has no 'threshold'. Pass --threshold or rebuild gallery.")

    arc = ArcFaceONNX(arcface_root, prefer_gpu=bool(args.prefer_gpu))
    mtcnn = MTCNN()
    reference = get_reference_facial_points()

    query_face = _align_face_bgr(mtcnn, reference, query_path, min_face_size=float(args.min_face_size), select=str(args.select))
    if query_face is None:
        print("未检测到人脸 (query)")
        return 0
    query_emb = arc.embed(query_face).astype(np.float32, copy=False)

    query_sims_to_centroids = centroids @ query_emb
    query_cls = int(np.argmax(query_sims_to_centroids))
    query_cls_name = class_names[query_cls] if 0 <= query_cls < len(class_names) else str(query_cls)
    print(f"Query class (centroid): {query_cls_name} sim={float(query_sims_to_centroids[query_cls]):.4f}")

    results: list[tuple[Path, float]] = []
    processed = 0
    for img_path in sorted(library_path.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
            continue
        processed += 1
        if int(args.limit) > 0 and processed > int(args.limit):
            break

        face = _align_face_bgr(mtcnn, reference, img_path, min_face_size=float(args.min_face_size), select=str(args.select))
        if face is None:
            continue
        emb = arc.embed(face).astype(np.float32, copy=False)

        if bool(args.filter_by_query_class):
            lib_cls = int(np.argmax(centroids @ emb))
            if lib_cls != query_cls:
                continue

        sim = float(np.dot(query_emb, emb))
        if sim >= float(threshold):
            results.append((img_path, sim))

        if processed % 300 == 0:
            print(f"Scanned {processed} images, matches so far: {len(results)}")

    results.sort(key=lambda x: x[1], reverse=True)

    found_dir = found_root / query_path.stem
    found_dir.mkdir(parents=True, exist_ok=True)
    if args.clear_found:
        for p in found_dir.iterdir():
            if p.is_file():
                p.unlink()

    print(f"threshold={float(threshold):.4f}, scanned={processed}, matches={len(results)}")
    for p, s in results:
        score_str = f"{float(s):.4f}"
        # Put similarity first so filename sorting groups by match score.
        dst_name = f"sim_{score_str}__{p.stem}{p.suffix.lower()}"
        dst_path = found_dir / dst_name
        if dst_path.exists():
            # Avoid accidental overwrites when library has duplicate basenames.
            dst_name = f"sim_{score_str}__{p.stem}__{_short_hash(str(p))}{p.suffix.lower()}"
            dst_path = found_dir / dst_name
        shutil.copy2(str(p), str(dst_path))
    print(f"Saved {len(results)} matches to: {found_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
