"""Flask API 冒烟测试（test client，不起真实端口）。"""

import numpy as np
import pytest

from app.model import score_standalone
from app.server import create_app


@pytest.fixture()
def client():
    app = create_app(workspace_bytes=240)  # 30 元素，最大宽 10
    app.testing = True
    return app.test_client()


def test_submit_pause_resume_full_flow(client):
    row = [12, 45, 8, 33, 0, 27]
    r = client.post("/api/jobs", json={"row": row})
    assert r.status_code == 201
    job = r.get_json()
    assert job["state"] == "ready"          # 提交即暂停
    assert job["width"] == 6
    assert job["compute_width"] == 7        # 借到宽区 W=n+1
    assert job["idle_bytes"] == 3 * 8
    assert job["scores"] is None

    r2 = client.post(f"/api/jobs/{job['id']}/resume")
    done = r2.get_json()
    assert r2.status_code == 200 and done["state"] == "done"
    np.testing.assert_allclose(done["scores"], score_standalone(np.array(row)))

    snap = client.get("/api/status").get_json()
    assert snap["used_bytes"] == 0 and snap["total_allocations"] == 1


def test_accepts_delimited_string_row(client):
    r = client.post("/api/jobs", json={"row": "1, 2 3 4"})
    assert r.status_code == 201 and r.get_json()["width"] == 4


def test_rejected_when_job_alone_cannot_fit(client):
    r = client.post("/api/jobs", json={"row": list(range(11))})  # 超最大宽 10
    assert r.status_code == 422
    assert "超过工作区上限" in r.get_json()["error"]
    assert client.get("/api/status").get_json()["used_bytes"] == 0


def test_queued_then_served_after_release(client):
    r1 = client.post("/api/jobs", json={"row": list(range(9))})  # 占 27/30
    assert r1.get_json()["state"] == "ready"
    r2 = client.post("/api/jobs", json={"row": list(range(5))})  # 需 15，暂放不下
    assert r2.get_json()["state"] == "queued"

    client.post(f"/api/jobs/{r1.get_json()['id']}/resume")
    r3 = client.post(f"/api/jobs/{r2.get_json()['id']}/resume")
    assert r3.get_json()["state"] == "done"


def test_duplicate_resume_returns_409_and_done_retry_is_idempotent(client):
    """重复继续立即 409 忙；DONE 后重试返回同一份分数，不二次推理。"""
    import threading

    r = client.post("/api/jobs", json={"row": [1.0, 2.0, 3.0, 4.0]})
    jid = r.get_json()["id"]
    responses = []

    def slow_resume():
        # 卷积前挂 1 秒，制造在途窗口
        resp = client.post(
            f"/api/jobs/{jid}/resume", headers={"X-Compute-Delay": "1"}
        )
        responses.append(resp)

    t = threading.Thread(target=slow_resume)
    t.start()
    # 等单子进入 running
    snap = client.get("/api/status").get_json()
    assert any(j["id"] == jid and j["resume_requested"] for j in snap["jobs"])

    dup = client.post(f"/api/jobs/{jid}/resume")
    assert dup.status_code == 409 and "继续在途" in dup.get_json()["error"]
    t.join(3)
    first = responses[0].get_json()
    assert first["state"] == "done"

    # 完成后重试：200 + 同一份原宽分数
    retry = client.post(f"/api/jobs/{jid}/resume")
    assert retry.status_code == 200
    assert retry.get_json()["scores"] == first["scores"]
    snap = client.get("/api/status").get_json()
    assert snap["total_allocations"] == 1  # 始终只分配/推理一次


def test_invalid_compute_delay_header_is_400(client):
    r = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    jid = r.get_json()["id"]
    bad = client.post(f"/api/jobs/{jid}/resume", headers={"X-Compute-Delay": "x"})
    assert bad.status_code == 400


def test_bad_requests(client):
    assert client.post("/api/jobs", json={}).status_code == 400
    assert client.post("/api/jobs", json={"row": ""}).status_code == 400
    assert client.post("/api/jobs/nope/resume").status_code == 404


def test_clear_history(client):
    r = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    client.post(f"/api/jobs/{r.get_json()['id']}/resume")  # DONE 后才可清理
    client.post("/api/clear")
    assert client.get("/api/status").get_json()["jobs"] == []

    # 活跃（暂停）单不受清理影响
    r2 = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    client.post("/api/clear")
    jobs = client.get("/api/status").get_json()["jobs"]
    assert [j["id"] for j in jobs] == [r2.get_json()["id"]]
