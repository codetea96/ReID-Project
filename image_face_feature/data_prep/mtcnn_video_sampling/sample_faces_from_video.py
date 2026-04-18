#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

"""
Sample aligned faces from a video using face/mtcnn.py (MTCNN).

Example:
  python3 data_prep/mtcnn_video_sampling/sample_faces_from_video.py \\
    --video data/videos/08_x264.mp4 --sampling_freq 30

Output:
  artifacts/data_prep/video_output/<video_stem>/*.jpg
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")


def _imwrite_jpg(path: Path, bgr_img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", bgr_img)
    if not ok:
        raise RuntimeError(f"Failed to encode jpg for: {path}")
    encoded.tofile(str(path))


def _pick_main_face(boxes: np.ndarray) -> int:
    # main = score * area (same heuristic as face scripts)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    scores = boxes[:, 4] if boxes.shape[1] >= 5 else np.ones((boxes.shape[0],), dtype=np.float32)
    area = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    return int(np.argmax(scores * (area + 1e-6)))


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    # script_dir = <repo_root>/data_prep/mtcnn_video_sampling
    repo_root = script_dir.parents[1]

    # Reuse the MTCNN implementation under face/ (no duplicate third-party code here).
    sys.path.insert(0, str(repo_root / "face"))
    from mtcnn import MTCNN  # noqa: E402
    from mtcnn_pytorch.src.align_trans import (  # noqa: E402
        get_reference_facial_points,
        warp_and_crop_face,
    )

    parser = argparse.ArgumentParser(description="Sample aligned faces from a video (MTCNN).")
    parser.add_argument(
        "--video",
        type=Path,
        default=repo_root / "data" / "videos" / "08_x264.mp4",
        help="Input video path.",
    )
    parser.add_argument("--sampling_freq", type=int, default=30, help="Sample every N frames (>=1).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: artifacts/data_prep/video_output/<video_stem>).",
    )
    parser.add_argument("--min-face-size", type=float, default=20.0, help="MTCNN min_face_size.")
    args = parser.parse_args()

    video_path = args.video
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    sampling_freq = max(int(args.sampling_freq), 1)
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = repo_root / "artifacts" / "data_prep" / "video_output" / video_path.stem

    if out_dir.exists():
        for p in out_dir.iterdir():
            if p.is_file():
                p.unlink()
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("VIDEO INFO:")
    print(f"Path:{video_path}\nFPS:{fps}\nframeCount:{frame_count}\nsize:{size[0]}x{size[1]}\n")
    print(f"Sampling every {sampling_freq} frames -> output: {out_dir}")

    mtcnn = MTCNN()
    reference = get_reference_facial_points()

    success, frame = cap.read()
    index = 0
    captured = 0
    failed = 0
    tic = time.time()

    while success:
        if index % sampling_freq == 0:
            img_rgb = frame[..., ::-1]
            pil_img = Image.fromarray(img_rgb)
            try:
                boxes, landmarks = mtcnn.detect_faces(pil_img, min_face_size=float(args.min_face_size))
                if len(boxes) == 0:
                    failed += 1
                else:
                    b = np.asarray(boxes, dtype=np.float32)
                    det_i = _pick_main_face(b)
                    lm = landmarks[det_i]
                    facial5points = [[lm[j], lm[j + 5]] for j in range(5)]
                    warped_face = warp_and_crop_face(img_rgb, facial5points, reference, crop_size=(112, 112))
                    face_rgb = np.asarray(warped_face)
                    _imwrite_jpg(out_dir / f"{index}.jpg", face_rgb[..., ::-1])
                    captured += 1
            except Exception:
                failed += 1

            if (captured + failed) % 200 == 0:
                elapsed = time.time() - tic
                print(f"Processed {index}/{frame_count} frames, saved {captured}, no-face {failed}, {elapsed:.1f}s")

        index += 1
        success, frame = cap.read()

    cap.release()
    elapsed = time.time() - tic
    print(f"Done. Saved {captured} faces, no-face {failed}. Elapsed {elapsed:.1f}s. Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
