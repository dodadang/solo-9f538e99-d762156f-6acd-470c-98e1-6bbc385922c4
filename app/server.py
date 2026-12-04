"""Flask 推理页与 JSON API。

交互流程（暂停/继续由值班员手动控制）
------------------------------------
1. POST /api/jobs 提交灰度行 → 只完成分配，不推理，单子停在 READY
   （或 QUEUED 等区 / REJECTED 退回），相当于"拿到工作区后暂停"；
2. POST /api/jobs/<id>/resume 继续该单，跑完两层卷积后释放区段；
3. 页面展示各单状态、原宽、实算宽度、工作区占用（含闲置字节）与分配次数。
"""

from __future__ import annotations

import os

import numpy as np
from flask import Flask, jsonify, render_template, request

from .workspace import WorkspaceFullError, WorkspaceManager

DEFAULT_WORKSPACE_BYTES = 1200  # 150 个 float64，单行最大宽度 50


def _parse_row(payload) -> np.ndarray:
    """接受 {"row": [..]} 或 {"row": "1, 2 3.."} 两种提交格式。"""
    if not isinstance(payload, dict) or "row" not in payload:
        raise ValueError("请求体需要包含 row 字段")
    raw = payload["row"]
    if isinstance(raw, list):
        values = raw
    elif isinstance(raw, str):
        values = raw.replace(",", " ").split()
    else:
        raise ValueError("row 需为数组或逗号/空格分隔的字符串")
    try:
        arr = np.asarray([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"灰度值解析失败: {exc}") from exc
    if arr.size == 0:
        raise ValueError("灰度行为空")
    return arr


def create_app(workspace_bytes: int | None = None) -> Flask:
    app = Flask(__name__)
    total = workspace_bytes if workspace_bytes is not None else int(
        os.environ.get("WS_TOTAL_BYTES", DEFAULT_WORKSPACE_BYTES)
    )
    manager = WorkspaceManager(total)
    app.config["WORKSPACE_MANAGER"] = manager

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            limit=manager.total_bytes,
            max_width=manager.total_bytes // (3 * 8),
        )

    @app.get("/api/status")
    def status():
        return jsonify(manager.snapshot())

    @app.post("/api/jobs")
    def submit_job():
        try:
            row = _parse_row(request.get_json(force=True, silent=True) or {})
            job = manager.submit(row)
        except WorkspaceFullError as exc:
            # 单独也放不下：退回，HTTP 422
            return jsonify({"error": str(exc)}), 422
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(job.to_dict()), 201

    @app.post("/api/jobs/<job_id>/resume")
    def resume_job(job_id: str):
        try:
            job = manager.resume(job_id)
        except KeyError:
            return jsonify({"error": "单子不存在"}), 404
        except WorkspaceFullError as exc:
            return jsonify({"error": str(exc)}), 422
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify(job.to_dict())

    @app.post("/api/clear")
    def clear_history():
        manager.clear_history()
        return jsonify(manager.snapshot())

    @app.errorhandler(404)
    def not_found(_):  # pragma: no cover - 兜底
        return jsonify({"error": "not found"}), 404

    return app


if __name__ == "__main__":  # pragma: no cover
    create_app().run(host="0.0.0.0", port=5000)
