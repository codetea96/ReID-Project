from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from arcface_onnx import ArcFaceONNX


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _iter_images(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def _load_bgr(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        return None
    return img


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(x) + 1e-12)
    return x / n


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Build ArcFace centroid gallery and calibrate unknown threshold.")
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data" / "face")
    parser.add_argument("--out", type=Path, default=repo_root / "models" / "face_gallery_arcface.npz")
    parser.add_argument("--arcface-model-root", type=Path, default=repo_root / "models" / "arcface")
    parser.add_argument(
        "--exclude-class",
        type=str,
        action="append",
        default=["Unknown"],
        help="Class names to exclude from gallery (can pass multiple; default: Unknown).",
    )
    parser.add_argument("--target-far", type=float, default=0.01, help="Target false accept rate on valid/Unknown.")
    parser.add_argument("--prefer-gpu", action=argparse.BooleanOptionalAction, default=False, help="Use CUDAExecutionProvider if available.")
    args = parser.parse_args()

    train_root = args.data_dir / "train"
    valid_unknown_root = args.data_dir / "valid" / "Unknown"
    if not train_root.exists():
        raise FileNotFoundError(f"Missing: {train_root} (run face/split_face_dataset.py first)")

    exclude = {c.strip() for c in (args.exclude_class or []) if c and c.strip()}
    class_dirs = [d for d in sorted(train_root.iterdir()) if d.is_dir() and d.name not in exclude]
    if not class_dirs:
        raise RuntimeError(f"No class dirs under {train_root} after excluding: {sorted(exclude)}")

    arc = ArcFaceONNX(args.arcface_model_root, prefer_gpu=bool(args.prefer_gpu))

    class_names: list[str] = []
    centroids: list[np.ndarray] = []

    for cls_dir in class_dirs:
        paths = _iter_images(cls_dir)
        if not paths:
            continue
        embs: list[np.ndarray] = []
        for p in paths:
            bgr = _load_bgr(p)
            if bgr is None:
                continue
            emb = arc.embed(bgr)
            embs.append(emb)
        if not embs:
            continue

        E = np.stack(embs, axis=0)  # (n,512)
        c = _l2_normalize(E.mean(axis=0))
        class_names.append(cls_dir.name)
        centroids.append(c.astype(np.float32))
        print(f"Class {cls_dir.name}: n={len(embs)} centroid_norm={float(np.linalg.norm(c)):.3f}")

    if not centroids:
        raise RuntimeError("No centroids built (no valid images).")

    centroids_arr = np.stack(centroids, axis=0).astype(np.float32)
    centroids_arr = centroids_arr / (np.linalg.norm(centroids_arr, axis=1, keepdims=True) + 1e-12)

    threshold = None
    if float(args.target_far) > 0.0 and valid_unknown_root.exists():
        unknown_paths = _iter_images(valid_unknown_root)
        if unknown_paths:
            scores: list[float] = []
            for p in unknown_paths:
                bgr = _load_bgr(p)
                if bgr is None:
                    continue
                emb = arc.embed(bgr).astype(np.float32, copy=False)
                sims = centroids_arr @ emb  # cosine
                scores.append(float(np.max(sims)))

            if scores:
                q = 1.0 - float(args.target_far)
                threshold = float(np.quantile(np.asarray(scores, dtype=np.float32), q))
                print(
                    f"Calibrated threshold on valid/Unknown: target_far={float(args.target_far):.4f} "
                    f"quantile={q:.4f} -> threshold={threshold:.4f} (n={len(scores)})"
                )
                print(f"Unknown max_cosine stats: min={min(scores):.4f} mean={float(np.mean(scores)):.4f} max={max(scores):.4f}")
        else:
            print(f"Skip calibration: no images under {valid_unknown_root}")
    else:
        print("Skip calibration: --target-far <= 0 or missing valid/Unknown")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {
        "class_names": np.asarray(class_names),
        "centroids": centroids_arr,
    }
    if threshold is not None:
        save_kwargs["threshold"] = np.asarray(threshold, dtype=np.float32)
    np.savez(str(args.out), **save_kwargs)
    print(f"Saved gallery: {args.out} (classes={len(class_names)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

