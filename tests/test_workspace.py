"""工作区分配器：字节记账、按需切分、排队/退回、暂停期间并行分配。"""

import threading

import numpy as np
import pytest

from app.workspace import JobState, WorkspaceFullError, WorkspaceManager


def make(total_bytes=240):  # 30 个 float64，单行最大宽 10
    return WorkspaceManager(total_bytes)


def test_byte_accounting_includes_idle_region():
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64))  # 需 3*4*8=96B
    assert job.state == JobState.READY
    # 容得下额外一列 → 借宽区按 W=n+1=5 全宽计算，独占 15 元素
    assert job.compute_width == 5
    assert job.held_bytes == 15 * 8                     # 闲置列也计入
    assert job.required_bytes == 12 * 8
    assert job.idle_bytes == 3 * 8                      # 仅多出的一列为闲置
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 15 * 8
    assert snap["free_bytes"] == 240 - 15 * 8
    assert snap["free_regions_elements"] == [[15, 30]]
    assert job.allocations == 1 and snap["total_allocations"] == 1


def test_exact_fit_when_no_room_for_extra_column():
    mgr = make(240)  # 30 元素
    # 宽 10：需 30 元素恰好等于容量，额外一列需 33 → 放不下，按精确 n 切
    job = mgr.submit(np.arange(10, dtype=np.float64))
    assert job.compute_width == 10
    assert job.held_bytes == 30 * 8
    assert job.idle_bytes == 0
    assert mgr.snapshot()["free_regions_elements"] == []


def test_paused_job_keeps_region_and_other_fitting_job_runs():
    mgr = make(240)
    short = mgr.submit(np.arange(4, dtype=np.float64))  # 占 15 元素，暂停中
    assert short.state == JobState.READY
    # 暂停期间持续独占
    assert mgr.snapshot()["free_regions_elements"] == [[15, 30]]
    # 另一张放得下的单照常分配（剩余 15 元素容得下宽 4 的 12 元素需求）
    other = mgr.submit(np.ones(4, dtype=np.float64))
    assert other.state == JobState.READY
    assert other.region_start == 15
    # 两个暂停单各占 15 元素，工作区打满
    assert mgr.snapshot()["used_bytes"] == 240
    # 两单互不干扰，各自分数正确
    d1 = mgr.resume(short.id)
    d2 = mgr.resume(other.id)
    assert d1.state == d2.state == JobState.DONE
    assert len(d1.scores) == 4 and len(d2.scores) == 4


def test_temporarily_unfull_job_queues_then_dispatched():
    mgr = make(240)
    short = mgr.submit(np.arange(4, dtype=np.float64))   # 暂停，占 15
    other = mgr.submit(np.ones(4, dtype=np.float64))     # 暂停，占 15 → 打满
    long_job = mgr.submit(np.arange(9, dtype=np.float64))  # 需 27，暂时放不下
    assert long_job.state == JobState.QUEUED

    result = {}
    t = threading.Thread(target=lambda: result.update(mgr.resume(long_job.id).to_dict()))
    t.start()
    t.join(timeout=0.5)
    assert t.is_alive()  # 仍在等区

    mgr.resume(short.id)  # 只释放 15 元素：共 15 空闲，仍不够 27，继续排队
    t.join(timeout=1)
    assert t.is_alive() and long_job.state == JobState.QUEUED
    mgr.resume(other.id)  # 再释放 → 合并为整段 30 元素，排队单自动安置
    t.join(timeout=2)
    assert not t.is_alive()
    assert result["state"] == "done" and len(result["scores"]) == 9


def test_oversized_job_rejected_immediately():
    mgr = make(240)  # 最大宽 10
    with pytest.raises(WorkspaceFullError):
        mgr.submit(np.arange(11, dtype=np.float64))
    rejected = mgr.snapshot()["jobs"][0]
    assert rejected["state"] == "rejected"
    # 退回不占区，正常单照样能跑
    ok = mgr.submit(np.arange(3, dtype=np.float64))
    assert ok.state == JobState.READY


def test_release_merges_adjacent_free_regions_and_reuses():
    mgr = make(480)  # 60 元素
    j1 = mgr.submit(np.arange(6, dtype=np.float64))  # 切 [0,21)，W=7
    j2 = mgr.submit(np.arange(4, dtype=np.float64))  # 切 [21,36)，W=5
    assert mgr.snapshot()["free_regions_elements"] == [[36, 60]]
    mgr.resume(j2.id)
    mgr.resume(j1.id)
    # 相邻区段释放后合并回完整一段，宽区可复用
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 60]]
    again = mgr.submit(np.arange(19, dtype=np.float64))  # 需 57，+3=60 → 借到 W=20
    assert again.state == JobState.READY
    assert again.region_start == 0 and again.compute_width == 20
    assert mgr.snapshot()["free_regions_elements"] == []


def test_resume_is_idempotent_for_done_job():
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64))
    done = mgr.resume(job.id)
    again = mgr.resume(job.id)
    assert again.state == JobState.DONE
    assert again.scores == done.scores
