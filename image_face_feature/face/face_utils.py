from __future__ import annotations

import numpy as np


def select_face_indices(
    boxes: np.ndarray | list,
    image_shape: tuple[int, int, int],
    *,
    all_faces: bool,
    strategy: str,
) -> list[int]:
    """
    Pick which detected face(s) to process.

    Args:
        boxes: MTCNN boxes, typically shape (n, 5) as (x1,y1,x2,y2,score).
        image_shape: (H, W, C) for center-based heuristics.
        all_faces: if True, return indices for all faces.
        strategy:
            - "main": score * area (default best-guess for the primary face)
            - "largest": largest bbox area
            - "score": highest detection score
            - "center": closest to image center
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
        # Prefer faces that are both confident and large.
        idx = int(np.argmax(scores * (area + 1e-6)))
    else:
        raise ValueError(f"Unknown select strategy: {strategy}")

    return [idx]

