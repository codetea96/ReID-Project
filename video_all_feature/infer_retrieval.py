from __future__ import annotations

import importlib
import importlib.util
import io
import shutil
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ui_app.storage import pushd

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED_MODULES = ("numpy", "torch", "torchvision", "torchreid", "PIL", "tqdm", "scipy", "sklearn")


def _ensure_dependencies() -> None:
    missing = []
    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception:
            missing.append(module_name)
    if missing:
        raise RuntimeError(
            "video_all_feature 运行依赖缺失，请先安装: " + ", ".join(missing)
        )


def _load_main_module(module_path: Path):
    module_name = "video_all_feature_main_ui"
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _find_images(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMG_SUFFIXES
    )


def _parse_frame_id(filename: str) -> int | None:
    stem = Path(filename).stem
    if stem.startswith("frame_"):
        try:
            return int(stem.split("_", 1)[1])
        except ValueError:
            return None
    return None


def run_search(
    query_path: str,
    gallery_dir: str,
    output_dir: str,
    threshold: float = 0.7,
    max_matches: int = 50,
) -> dict:
    _ensure_dependencies()

    query = Path(query_path).resolve()
    gallery = Path(gallery_dir).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    if not query.exists():
        raise FileNotFoundError(f"查询图片不存在: {query}")
    if not gallery.exists():
        raise FileNotFoundError(f"图库目录不存在: {gallery}")

    gallery_images = _find_images(gallery)
    log_lines = [
        "Enhanced OSNet 视频帧检索适配层启动",
        f"query={query}",
        f"gallery={gallery}",
        f"gallery_count={len(gallery_images)}",
        f"threshold={threshold}",
        f"top_k={max_matches}",
    ]

    if not gallery_images:
        summary = f"图库为空：{gallery}"
        log_lines.append(summary)
        return {"summary": summary, "items": [], "log_text": "\n".join(log_lines) + "\n"}

    captured_output = io.StringIO()
    module_path = Path(__file__).resolve().parent / "main.py"
    with redirect_stdout(captured_output), redirect_stderr(captured_output):
        with pushd(module_path.parent):
            main_module = _load_main_module(module_path)
            original_install = main_module.EnhancedOSNetSystem.install_dependencies
            main_module.EnhancedOSNetSystem.install_dependencies = lambda self: None
            try:
                system = main_module.EnhancedOSNetSystem()
            finally:
                main_module.EnhancedOSNetSystem.install_dependencies = original_install

        query_features = system.extract_features_enhanced([str(query)], use_local=system.use_local_features)
        gallery_features = system.extract_features_enhanced(gallery_images, use_local=system.use_local_features)

    captured_text = captured_output.getvalue().strip()
    if captured_text:
        log_lines.append("---- captured stdout/stderr ----")
        log_lines.append(captured_text)

    if len(query_features["paths"]) == 0:
        raise RuntimeError("查询图片特征提取失败。")
    if len(gallery_features["paths"]) == 0:
        raise RuntimeError("图库图像特征提取失败。")

    similarity_matrix = system.compute_enhanced_similarity(query_features, gallery_features)

    matches = []
    for query_idx in range(len(query_features["paths"])):
        for gallery_idx in range(len(gallery_features["paths"])):
            matches.append(
                {
                    "query_idx": query_idx,
                    "gallery_idx": gallery_idx,
                    "similarity": float(similarity_matrix[query_idx, gallery_idx]),
                    "query_path": query_features["paths"][query_idx],
                    "gallery_path": gallery_features["paths"][gallery_idx],
                }
            )

    filtered_matches = system.filter_matches(matches, min_similarity=float(threshold), max_matches=int(max_matches))
    items = []
    for rank, match in enumerate(filtered_matches, start=1):
        source = Path(match["gallery_path"]).resolve()
        score = float(match["similarity"])
        camera = source.parent.name
        frame_id = _parse_frame_id(source.name)
        destination = output / f"{rank:03d}_s{score:.4f}__{camera}__{source.name}"
        if destination.exists():
            destination = output / f"{rank:03d}_s{score:.4f}__{camera}__{source.stem}_{rank}{source.suffix.lower()}"
        shutil.copy2(str(source), str(destination))
        items.append(
            {
                "path": str(destination),
                "label": f"{camera}/{source.name}",
                "score": score,
                "camera": camera,
                "frame_id": frame_id,
            }
        )

    summary = (
        f"图库共 {len(gallery_images)} 张帧图，成功提取特征 {len(gallery_features['paths'])} 张，"
        f"命中 {len(items)} 张。"
    )
    log_lines.append(summary)
    return {"summary": summary, "items": items, "log_text": "\n".join(log_lines) + "\n"}
