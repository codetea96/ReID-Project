from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from .models import ResultItem, SearchResult
from .storage import REPO_ROOT, add_pythonpath, create_run_dir, list_image_files, stage_query_image, write_search_result


def _load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_subprocess(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    full_env = os.environ.copy()
    full_env["PYTHONUNBUFFERED"] = "1"
    if env:
        full_env.update(env)

    proc = subprocess.run(
        command,
        cwd=str(cwd),
        env=full_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_text = proc.stdout or ""
    if proc.returncode != 0:
        raise RuntimeError(
            f"命令执行失败（exit={proc.returncode}）:\n{' '.join(command)}\n\n{log_text}".strip()
        )
    return log_text


@dataclass
class BaseAdapter:
    task_key: str
    title: str
    description: str
    table_columns: tuple[str, ...]

    def run(self, query_path: str | None) -> SearchResult:
        run_dir = create_run_dir(self.task_key)
        staged_query = str(query_path or "")
        try:
            staged = stage_query_image(str(query_path or ""), run_dir)
            staged_query = str(staged)
            result = self._run_impl(staged, run_dir)
        except Exception as exc:
            result = SearchResult(
                task_key=self.task_key,
                summary=f"{self.title} 检索失败：{exc}",
                items=[],
                output_dir=str(run_dir),
                log_text=traceback.format_exc(),
                query_path=staged_query,
                run_dir=str(run_dir),
                error=str(exc),
            )

        write_search_result(result)
        return result

    def _run_impl(self, staged_query: Path, run_dir: Path) -> SearchResult:
        raise NotImplementedError

    def build_table_rows(self, result: SearchResult) -> list[list[object]]:
        rows: list[list[object]] = []
        for item in result.items:
            data = item.to_dict()
            row = []
            for column in self.table_columns:
                value = data.get(column, "")
                if value is None:
                    value = ""
                row.append(value)
            rows.append(row)
        return rows

    def build_gallery_items(self, result: SearchResult) -> list[tuple[str, str]]:
        return [(item.path, item.caption()) for item in result.items if Path(item.path).exists()]

    def build_summary_markdown(self, result: SearchResult) -> str:
        header = f"### {self.title}"
        lines = [header, "", result.summary]
        if result.error:
            lines.extend(["", f"**错误**: `{result.error}`"])
        return "\n".join(lines)


class ImageFaceAdapter(BaseAdapter):
    def __init__(self) -> None:
        super().__init__(
            task_key="image_face_feature",
            title="图像库-人脸特征",
            description="调用 ArcFace 检索图像库中的匹配人脸。",
            table_columns=("label", "score", "path"),
        )

    def _run_impl(self, staged_query: Path, run_dir: Path) -> SearchResult:
        script = REPO_ROOT / "image_face_feature" / "face" / "retrieve_face_metric.py"
        library = REPO_ROOT / "image_face_feature" / "data" / "face" / "all"
        gallery = REPO_ROOT / "image_face_feature" / "models" / "face_gallery_arcface.npz"
        arcface_root = REPO_ROOT / "image_face_feature" / "models" / "arcface"
        output_root = run_dir / "results"
        output_root.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            str(script),
            "--query",
            str(staged_query),
            "--library",
            str(library),
            "--found-dir",
            str(output_root),
            "--gallery",
            str(gallery),
            "--arcface-model-root",
            str(arcface_root),
            "--clear-found",
        ]
        log_text = _run_subprocess(command, cwd=run_dir)

        found_dir = output_root / staged_query.stem
        items: list[ResultItem] = []
        score_re = re.compile(r"^sim_(?P<score>\d+(?:\.\d+)?)__")
        for image_path in list_image_files(found_dir):
            match = score_re.match(image_path.name)
            score = float(match.group("score")) if match else None
            items.append(ResultItem(path=str(image_path.resolve()), label=image_path.name, score=score))

        summary_match = re.search(
            r"threshold=(?P<threshold>\d+(?:\.\d+)?), scanned=(?P<scanned>\d+), matches=(?P<matches>\d+)",
            log_text,
        )
        if summary_match:
            summary = (
                f"扫描 {summary_match.group('scanned')} 张图库图像，"
                f"阈值 {summary_match.group('threshold')}，"
                f"命中 {summary_match.group('matches')} 张。"
            )
        else:
            summary = f"检索完成，命中 {len(items)} 张匹配图像。"

        return SearchResult(
            task_key=self.task_key,
            summary=summary,
            items=items,
            output_dir=str(found_dir if found_dir.exists() else output_root),
            log_text=log_text,
            query_path=str(staged_query),
            run_dir=str(run_dir),
            metadata={"library_dir": str(library)},
        )


class VideoFaceAdapter(BaseAdapter):
    def __init__(self) -> None:
        super().__init__(
            task_key="video_face_feature",
            title="视频库-人脸特征",
            description="调用度量学习脚本在视频库中检索匹配帧。",
            table_columns=("label", "score", "video_name", "frame_id", "time_sec", "path"),
        )

    def _run_impl(self, staged_query: Path, run_dir: Path) -> SearchResult:
        script = REPO_ROOT / "video_face_feature" / "face3_mtcnn.py"
        library = REPO_ROOT / "video_face_feature" / "video_lib"
        model_path = REPO_ROOT / "video_face_feature" / "best_metric_model.pth"
        output_dir = run_dir / "results"
        mtcnn_output = run_dir / "mtcnn_output"
        output_dir.mkdir(parents=True, exist_ok=True)

        env = add_pythonpath(os.environ, REPO_ROOT / "image_face_feature" / "face")
        command = [
            sys.executable,
            str(script),
            "--task",
            "image2video",
            "--feature_mode",
            "face",
            "--query",
            str(staged_query),
            "--library",
            str(library),
            "--model_path",
            str(model_path),
            "--threshold",
            "0.25",
            "--frame_interval",
            "30",
            "--output",
            str(output_dir),
            "--mtcnn_output",
            str(mtcnn_output),
        ]
        log_text = _run_subprocess(command, cwd=run_dir, env=env)

        line_re = re.compile(
            r"^(?P<video>.+?) \| frame=(?P<frame>\d+) \| t=(?P<time>\d+(?:\.\d+)?)s \| 相似度=(?P<score>\d+(?:\.\d+)?)$"
        )
        result_lines = [line.strip() for line in log_text.splitlines() if " | frame=" in line]
        result_images = [
            image_path
            for image_path in list_image_files(output_dir)
            if not image_path.stem.endswith("_face")
        ]

        items: list[ResultItem] = []
        for line, image_path in zip(result_lines, result_images):
            match = line_re.match(line)
            if not match:
                continue
            video_name = match.group("video")
            frame_id = int(match.group("frame"))
            time_sec = float(match.group("time"))
            score = float(match.group("score"))
            items.append(
                ResultItem(
                    path=str(image_path.resolve()),
                    label=image_path.name,
                    score=score,
                    video_name=video_name,
                    frame_id=frame_id,
                    time_sec=time_sec,
                )
            )

        summary_line = next((line.strip() for line in log_text.splitlines() if "候选视频帧:" in line), "")
        summary = summary_line or f"检索完成，命中 {len(items)} 帧。"

        return SearchResult(
            task_key=self.task_key,
            summary=summary,
            items=items,
            output_dir=str(output_dir),
            log_text=log_text,
            query_path=str(staged_query),
            run_dir=str(run_dir),
            metadata={"library_dir": str(library), "threshold": 0.25, "frame_interval": 30},
        )


class ImageAllAdapter(BaseAdapter):
    def __init__(self) -> None:
        super().__init__(
            task_key="image_all_feature",
            title="图像库-不限特征",
            description="复用 PCB ReID 特征逻辑，对图像库做 Top-K 检索。",
            table_columns=("label", "score", "path"),
        )

    def _run_impl(self, staged_query: Path, run_dir: Path) -> SearchResult:
        module = _load_module(
            "image_all_feature_infer_retrieval",
            REPO_ROOT / "image_all_feature" / "infer_retrieval.py",
        )
        gallery_dir = REPO_ROOT / "image_all_feature" / "data" / "gallery"
        model_path = REPO_ROOT / "image_all_feature" / "reid_model3.pt"
        output_dir = run_dir / "results"

        payload = module.run_search(
            query_path=str(staged_query),
            gallery_dir=str(gallery_dir),
            model_path=str(model_path),
            output_dir=str(output_dir),
            top_k=50,
        )

        items = [
            ResultItem(path=item["path"], label=item["label"], score=item.get("score"))
            for item in payload["items"]
        ]

        return SearchResult(
            task_key=self.task_key,
            summary=payload["summary"],
            items=items,
            output_dir=str(output_dir),
            log_text=payload["log_text"],
            query_path=str(staged_query),
            run_dir=str(run_dir),
            metadata={"gallery_dir": str(gallery_dir), "top_k": 50},
        )


class VideoAllAdapter(BaseAdapter):
    def __init__(self) -> None:
        super().__init__(
            task_key="video_all_feature",
            title="视频库-不限特征",
            description="复用 Enhanced OSNet 逻辑，对视频帧库做 Top-K 检索。",
            table_columns=("label", "score", "camera", "frame_id", "path"),
        )

    def _run_impl(self, staged_query: Path, run_dir: Path) -> SearchResult:
        module = _load_module(
            "video_all_feature_infer_retrieval",
            REPO_ROOT / "video_all_feature" / "infer_retrieval.py",
        )
        gallery_dir = REPO_ROOT / "video_all_feature" / "data" / "gallery_persons"
        output_dir = run_dir / "results"

        payload = module.run_search(
            query_path=str(staged_query),
            gallery_dir=str(gallery_dir),
            output_dir=str(output_dir),
            threshold=0.7,
            max_matches=50,
        )

        items = [
            ResultItem(
                path=item["path"],
                label=item["label"],
                score=item.get("score"),
                camera=item.get("camera"),
                frame_id=item.get("frame_id"),
            )
            for item in payload["items"]
        ]

        return SearchResult(
            task_key=self.task_key,
            summary=payload["summary"],
            items=items,
            output_dir=str(output_dir),
            log_text=payload["log_text"],
            query_path=str(staged_query),
            run_dir=str(run_dir),
            metadata={"gallery_dir": str(gallery_dir), "threshold": 0.7, "top_k": 50},
        )


TASKS = [
    ImageFaceAdapter(),
    VideoFaceAdapter(),
    ImageAllAdapter(),
    VideoAllAdapter(),
]

TASKS_BY_KEY = {task.task_key: task for task in TASKS}
