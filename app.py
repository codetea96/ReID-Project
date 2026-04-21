from __future__ import annotations

from pathlib import Path

from ui_app import TASKS, TASKS_BY_KEY


def _ensure_gradio():
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise SystemExit(
            "未安装 gradio。请先执行: python3 -m pip install gradio"
        ) from exc
    return gr


def _run_task(task_key: str, query_path: str | None):
    task = TASKS_BY_KEY[task_key]
    result = task.run(query_path)
    return (
        task.build_summary_markdown(result),
        task.build_gallery_items(result),
        task.build_table_rows(result),
        result.output_dir,
        result.log_text,
    )


def build_demo():
    gr = _ensure_gradio()

    with gr.Blocks(title="图像-视频人检索统一界面") as demo:
        gr.Markdown(
            "\n".join(
                [
                    "# 图像-视频人检索统一界面",
                    "",
                    "上传查询图片后，点击对应任务的“开始检索”。",
                    "每次运行都会在 `ui_runs/<task>/<timestamp>/` 下保存结构化结果、日志和输出图片。",
                ]
            )
        )

        for task in TASKS:
            with gr.Tab(task.title):
                gr.Markdown(task.description)
                query_image = gr.Image(type="filepath", label="上传查询图片")
                run_button = gr.Button("开始检索", variant="primary")
                summary = gr.Markdown(value=f"### {task.title}\n\n等待检索。")
                gallery = gr.Gallery(label="检索结果", columns=4, height="auto")
                table = gr.Dataframe(
                    headers=list(task.table_columns),
                    datatype=["str"] * len(task.table_columns),
                    interactive=False,
                    wrap=True,
                    label="检索明细",
                )
                output_dir = gr.Textbox(label="输出目录", interactive=False)
                log_text = gr.Textbox(label="原始日志", lines=16, interactive=False)

                run_button.click(
                    fn=lambda image_path, task_key=task.task_key: _run_task(task_key, image_path),
                    inputs=[query_image],
                    outputs=[summary, gallery, table, output_dir, log_text],
                )

    demo.queue()
    return demo


def main() -> None:
    demo = build_demo()
    demo.launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()
