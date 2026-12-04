"""端到端场景自测。

场景一：宽区复用——同一物理宽区反复分给不同宽度的短行，每次的原宽
        各列分数都必须与"按原宽单独计算"完全一致。
场景二：宽区空闲时先暂停短行、再提交长行——短行只切走按需的一段，
        长行若在剩余空闲里放得下应并行 READY；若总量不够则 QUEUED，
        短行继续并释放后自动安置。另外覆盖"单独放不下即退回"。
"""

import threading

import numpy as np

from app.model import score_standalone
from app.workspace import JobState, WorkspaceFullError, WorkspaceManager


def test_scenario1_wide_region_reuse_scores_remain_consistent():
    rng = np.random.default_rng(42)
    mgr = WorkspaceManager(480)  # 60 元素，最大宽 20

    for cycle in range(6):
        n = int(rng.integers(1, 12))
        row = rng.integers(0, 100, size=n).astype(np.float64)
        job = mgr.submit(row)
        assert job.state == JobState.READY
        w = job.compute_width
        assert w >= n  # 借更宽的工作区按全宽计算
        done = mgr.resume(job.id)
        assert done.state == JobState.DONE
        np.testing.assert_allclose(
            np.asarray(done.scores),
            score_standalone(row),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"第 {cycle} 轮复用宽区：n={n} W={w} 分数偏离原宽单算",
        )

    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0                      # 每轮都释放
    assert snap["free_regions_elements"] == [[0, 60]]   # 区段合并、完整复用
    assert snap["total_allocations"] == 6


def test_scenario2_pause_short_then_submit_long():
    mgr = WorkspaceManager(480)  # 60 元素，最大宽 20

    # 1) 短行提交后即暂停，只按需切走 3*(4+1)=15 元素，宽区仍有空闲
    short = mgr.submit(np.array([3.0, 1.0, 4.0, 1.0]))
    assert short.state == JobState.READY
    assert short.compute_width == 5
    snap = mgr.snapshot()
    assert snap["free_bytes"] == 480 - 15 * 8

    # 2a) 再提交一个在剩余空闲里放得下的长行 → 照跑，并行 READY
    fit_long = mgr.submit(np.arange(12, dtype=np.float64))  # 需 36 元素
    assert fit_long.state == JobState.READY
    assert fit_long.region_start == 15
    assert mgr.snapshot()["used_bytes"] == (15 + 39) * 8    # 长行 W=13
    mgr.resume(fit_long.id)

    # 2b) 再提交一个剩余空间放不下、但总量放得下的长行 → 排队等待
    blocked = mgr.submit(np.arange(16, dtype=np.float64))  # 需 48 元素 > 剩余 45
    assert blocked.state == JobState.QUEUED

    result = {}
    t = threading.Thread(target=lambda: result.update(mgr.resume(blocked.id).to_dict()))
    t.start()
    t.join(timeout=0.5)
    assert t.is_alive()  # 短行仍暂停独占，排队单继续等

    # 3) 继续短行 → 释放并合并区段 → 排队单自动拿到区并跑完
    short_done = mgr.resume(short.id)
    np.testing.assert_allclose(
        np.asarray(short_done.scores),
        score_standalone(np.array([3.0, 1.0, 4.0, 1.0])),
    )
    t.join(timeout=2)
    assert not t.is_alive()
    assert result["state"] == "done"
    np.testing.assert_allclose(
        np.asarray(result["scores"]),
        score_standalone(np.arange(16, dtype=np.float64)),
    )

    # 4) 单独也放不下的单 → 立即退回，不进队列、不占区
    try:
        mgr.submit(np.arange(21, dtype=np.float64))
        raise AssertionError("应退回超限单")
    except WorkspaceFullError:
        pass
    rejected = [j for j in mgr.snapshot()["jobs"] if j["state"] == "rejected"]
    assert len(rejected) == 1
