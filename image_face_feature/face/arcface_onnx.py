from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None


BUFFALO_S_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
BUFFALO_S_SHA256 = None  # optional integrity check (can be filled in later)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    print(f"Downloading: {url}")
    print(f"To: {out_path}")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        read = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            read += len(chunk)
            if total > 0:
                pct = read * 100.0 / total
                sys.stdout.write(f"\r  {pct:5.1f}% ({read/1024/1024:.1f}MB/{total/1024/1024:.1f}MB)")
                sys.stdout.flush()
        if total > 0:
            sys.stdout.write("\n")

    tmp.replace(out_path)


def ensure_buffalo_s(model_root: Path) -> Path:
    """
    Ensures the InsightFace 'buffalo_s' model pack is available under:
      <model_root>/buffalo_s/
    """
    buffalo_dir = model_root / "buffalo_s"
    # Some buffalo_s zips extract directly into model_root (no subfolder).
    if buffalo_dir.exists() and any(buffalo_dir.rglob("*.onnx")):
        return buffalo_dir
    if model_root.exists() and any(model_root.glob("*.onnx")):
        return model_root

    zip_path = model_root / "buffalo_s.zip"
    if not zip_path.exists():
        _download(BUFFALO_S_URL, zip_path)
    if BUFFALO_S_SHA256:
        got = _sha256(zip_path)
        if got.lower() != str(BUFFALO_S_SHA256).lower():
            raise RuntimeError(f"SHA256 mismatch for {zip_path}: got {got}, expected {BUFFALO_S_SHA256}")

    print(f"Extracting: {zip_path} -> {model_root}")
    model_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(model_root))

    # Post-extract: accept either layout.
    if buffalo_dir.exists() and any(buffalo_dir.rglob("*.onnx")):
        return buffalo_dir
    if any(model_root.glob("*.onnx")):
        return model_root
    raise RuntimeError(
        "buffalo_s extraction failed or missing .onnx. "
        f"Expected under: {buffalo_dir} or directly under: {model_root}"
    )


def _get_providers(prefer_gpu: bool) -> list[str]:
    assert ort is not None
    avail = ort.get_available_providers()
    if prefer_gpu and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _is_112_input(shape: list | tuple) -> bool:
    # Accept (N, 3, 112, 112) with possible dynamic dims.
    if not shape or len(shape) != 4:
        return False
    c = shape[1]
    h = shape[2]
    w = shape[3]
    if c not in (3, None, "None"):
        return False
    if h not in (112, None, "None"):
        return False
    if w not in (112, None, "None"):
        return False
    return True


def _looks_like_512_output(shape: list | tuple) -> bool:
    if not shape:
        return False
    # Common: (N, 512) or (1, 512) or (512,)
    if len(shape) == 2 and shape[1] in (512, None, "None"):
        return True
    if len(shape) == 1 and shape[0] in (512, None, "None"):
        return True
    return False


def _score_model_path(path: Path) -> tuple[int, int, str]:
    name = path.name.lower()
    # Prefer typical recognition model names.
    bonus = 0
    if "w600k" in name or "arcface" in name or "r50" in name or "glint" in name:
        bonus -= 1
    # Smaller is often better to load first, but recognition models may still be larger.
    size = int(path.stat().st_size) if path.exists() else 0
    return (bonus, size, str(path))


@dataclass
class ArcFaceModelInfo:
    model_path: Path
    input_name: str
    output_name: str
    providers: list[str]


class ArcFaceONNX:
    """
    ArcFace-style embedding extractor via ONNXRuntime.

    Input: aligned face crop in BGR uint8, shape (112, 112, 3).
    Preprocess: optionally swap BGR->RGB, then (img - 127.5) / 128.0, NCHW.
    Output: 512-d L2-normalized embedding.
    """

    def __init__(
        self,
        model_root: Path,
        *,
        prefer_gpu: bool = False,
        swap_rb: bool = True,
    ) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime not installed. Run: conda run -n dip_face_wmh python -m pip install onnxruntime")

        self.model_root = Path(model_root)
        self.swap_rb = bool(swap_rb)
        self.providers = _get_providers(prefer_gpu=bool(prefer_gpu))

        buffalo_dir = ensure_buffalo_s(self.model_root)
        onnx_paths = sorted(buffalo_dir.rglob("*.onnx"), key=_score_model_path)
        if not onnx_paths:
            raise FileNotFoundError(f"No .onnx found under: {buffalo_dir}")

        info = self._pick_model(onnx_paths)
        self.info = info
        self.session = ort.InferenceSession(str(info.model_path), providers=info.providers)
        self.input_name = info.input_name
        self.output_name = info.output_name

    def _pick_model(self, paths: list[Path]) -> ArcFaceModelInfo:
        for p in paths:
            try:
                session = ort.InferenceSession(str(p), providers=self.providers)
                inputs = session.get_inputs()
                outputs = session.get_outputs()
                if not inputs or not outputs:
                    continue
                in0 = inputs[0]
                out0 = outputs[0]
                if not _is_112_input(in0.shape):
                    continue
                if not _looks_like_512_output(out0.shape):
                    # Fallback: run a dummy forward to validate output dim.
                    dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
                    out = session.run(None, {in0.name: dummy})
                    if not out:
                        continue
                    y = np.asarray(out[0])
                    if y.size % 512 != 0:
                        continue
                # Confirm by running once; if it works, accept.
                dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
                out = session.run(None, {in0.name: dummy})
                y = np.asarray(out[0]).reshape(-1)
                if y.size < 512:
                    continue
                if y.size != 512 and y.size % 512 != 0:
                    continue
                return ArcFaceModelInfo(
                    model_path=p,
                    input_name=in0.name,
                    output_name=out0.name,
                    providers=self.providers,
                )
            except Exception:
                continue
        raise RuntimeError(
            "Failed to find a 112x112->512 ArcFace recognition model under buffalo_s. "
            "Make sure models/arcface/buffalo_s contains the recognition .onnx."
        )

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr is None:
            raise ValueError("face_bgr is None")
        if face_bgr.ndim != 3 or face_bgr.shape[2] != 3:
            raise ValueError(f"Expected BGR image with shape (H,W,3), got: {getattr(face_bgr, 'shape', None)}")

        img = face_bgr
        if img.shape[0] != 112 or img.shape[1] != 112:
            import cv2

            img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)

        img = img.astype(np.float32, copy=False)
        if self.swap_rb:
            img = img[..., ::-1]  # BGR -> RGB
        img = (img - 127.5) / 128.0
        blob = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32, copy=False)

        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        emb = np.asarray(out).reshape(-1).astype(np.float32, copy=False)
        norm = float(np.linalg.norm(emb) + 1e-12)
        emb = emb / norm
        return emb
