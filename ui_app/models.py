from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResultItem:
    path: str
    label: str
    score: float | None = None
    video_name: str | None = None
    frame_id: int | None = None
    time_sec: float | None = None
    camera: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "path": self.path,
            "label": self.label,
        }
        if self.score is not None:
            data["score"] = float(self.score)
        if self.video_name is not None:
            data["video_name"] = self.video_name
        if self.frame_id is not None:
            data["frame_id"] = int(self.frame_id)
        if self.time_sec is not None:
            data["time_sec"] = float(self.time_sec)
        if self.camera is not None:
            data["camera"] = self.camera
        data.update(self.extra)
        return data

    def caption(self) -> str:
        parts = [self.label]
        if self.score is not None:
            parts.append(f"score={self.score:.4f}")
        if self.video_name:
            parts.append(self.video_name)
        if self.frame_id is not None:
            parts.append(f"frame={self.frame_id}")
        if self.time_sec is not None:
            parts.append(f"t={self.time_sec:.2f}s")
        if self.camera:
            parts.append(f"camera={self.camera}")
        return " | ".join(parts)


@dataclass
class SearchResult:
    task_key: str
    summary: str
    items: list[ResultItem]
    output_dir: str
    log_text: str
    query_path: str
    run_dir: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "summary": self.summary,
            "items": [item.to_dict() for item in self.items],
            "output_dir": self.output_dir,
            "log_text": self.log_text,
            "query_path": self.query_path,
            "run_dir": self.run_dir,
            "error": self.error,
            "metadata": self.metadata,
        }

