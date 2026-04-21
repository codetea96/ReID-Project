from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .models import SearchResult

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = REPO_ROOT / "ui_runs"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_run_dir(task_key: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return ensure_dir(RUNS_ROOT / task_key / timestamp)


def stage_query_image(query_path: str, run_dir: Path) -> Path:
    if not query_path:
        raise ValueError("请先上传查询图片。")

    source = Path(query_path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"查询图片不存在: {source}")
    if not source.is_file():
        raise ValueError(f"查询路径不是文件: {source}")

    query_dir = ensure_dir(run_dir / "query")
    staged = query_dir / f"{source.stem}{source.suffix.lower()}"
    if source.resolve() != staged.resolve():
        shutil.copy2(str(source), str(staged))
    return staged


def write_search_result(result: SearchResult) -> None:
    run_dir = ensure_dir(Path(result.run_dir))
    (run_dir / "summary.txt").write_text(result.summary + "\n", encoding="utf-8")
    (run_dir / "log.txt").write_text(result.log_text, encoding="utf-8")
    (run_dir / "results.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def list_image_files(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def add_pythonpath(env: dict[str, str], *paths: Path) -> dict[str, str]:
    env = dict(env)
    current = env.get("PYTHONPATH", "")
    prefix = os.pathsep.join(str(path) for path in paths if path)
    if current and prefix:
        env["PYTHONPATH"] = prefix + os.pathsep + current
    elif prefix:
        env["PYTHONPATH"] = prefix
    return env


@contextmanager
def pushd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)

