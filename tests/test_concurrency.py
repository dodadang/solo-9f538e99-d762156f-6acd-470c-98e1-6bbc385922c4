"""并发「继续」与占区单释放时的成对分配自测。

覆盖需求
--------
1. 排队单的两次「继续」：重复请求立即忙（409 语义），首次继续等拿区
   并算完才回分；每单只推理一次，DONE 后重试返回同一份原宽分数；
   区段只归还一次，复用该区的新单分数仍与原宽单算一致。
2. 占区单释放时，队首两单都已点「继续」且按原宽能同放进一个空闲
   区段 → 本轮各分一块；先单借宽须给后单留够空间。
3. 后单未点「继续」→ 不触发成对分配，先单照原规则借宽、后单继续排队。
4. 有独占区段可用的其他单，能在先单卷积结束前先回分。
"""

import threading

import numpy as np
import pytest

from app import model
from app.model import score_standalone
from app.workspace import JobBusyError, JobState, WorkspaceManager


def make(total_bytes=240):  # 30 个 float64，单行最大宽 10
    return WorkspaceManager(total_bytes)


class ComputeGate:
    """包装 score_in_workspace：按原宽放行/阻塞，并记录执行次数。"""

    def __init__(self, monkeypatch):
        self.events: dict[int, threading.Event] = {}
        self.calls: list[int] = []
        self._orig = model.score_in_workspace
        monkeypatch.setattr(model, "score_in_workspace", self._gated)

    def gate(self, width: int) -> threading.Event:
        ev = threading.Event()
        self.events[width] = ev
        return ev

    def _gated(self, inp, hid, out, width):
        self.calls.append(width)
        ev = self.events.get(width)
        if ev is not None:
            ev.wait(5)
        return self._orig(inp, hid, out, width)


# --------------------------------------------------------------------------- #
# 1. 同一排队单的两次「继续」
# --------------------------------------------------------------------------- #
def test_duplicate_resume_on_queued_job_busy_then_single_compute(monkeypatch):
    mgr = make(240)
    gate = ComputeGate(monkeypatch)

    holder = mgr.submit(np.arange(10, dtype=np.float64))  # 精确占满 30 元素
    row = np.arange(4, dtype=np.float64)
    queued = mgr.submit(row)
    assert queued.state == JobState.QUEUED

    first_result = {}
    t = threading.Thread(
        target=lambda: first_result.update(mgr.resume(queued.id).to_dict())
    )
    t.start()
    # 排队期间的重复「继续」：立即提示忙，不进入等待
    with pytest.raises(JobBusyError):
        mgr.resume(queued.id)
    assert queued.resume_requested is True
    assert t.is_alive()  # 首次继续仍在等区

    g4 = gate.gate(4)
    mgr.resume(holder.id)  # 放行占区单，排队单拿区并进入卷积
    gate.calls.clear()     # 只统计排队单自身的卷积
    t.join(timeout=1)
    assert t.is_alive()  # 卷积被 gate 挂起，首次继续尚未回分
    assert queued.state == JobState.RUNNING

    # 推理中的重复「继续」同样立即忙
    with pytest.raises(JobBusyError):
        mgr.resume(queued.id)

    g4.set()  # 放行卷积
    t.join(timeout=2)
    assert not t.is_alive()
    assert first_result["state"] == "done"
    np.testing.assert_allclose(first_result["scores"], score_standalone(row))

    # 只推理一次、只分配一次、区段只归还一次（空闲表完整）
    assert gate.calls == [4]
    assert queued.allocations == 1
    snap = mgr.snapshot()
    assert snap["free_regions_elements"] == [[0, 30]]
    assert snap["total_allocations"] == 2  # holder + queued

    # DONE 后重试：同一份原宽分数，不再推理
    retry = mgr.resume(queued.id)
    assert retry.scores == first_result["scores"]
    assert gate.calls == [4]


def test_reused_region_after_guarded_release_keeps_scores_consistent(monkeypatch):
    """双重归还被防住后，接手同一物理区段的新单分数必须与原宽单算一致。"""
    mgr = make(240)
    ComputeGate(monkeypatch)

    holder = mgr.submit(np.arange(10, dtype=np.float64))
    q = mgr.submit(np.arange(4, dtype=np.float64))
    t = threading.Thread(target=mgr.resume, args=(q.id,))
    t.start()
    with pytest.raises(JobBusyError):
        mgr.resume(q.id)
    mgr.resume(holder.id)
    t.join(2)
    assert not t.is_alive()

    # 整段空闲，新单复用 [0, ...) 区段
    row2 = np.array([7.0, -3.0, 2.5, 0.0, 9.0, 1.0])
    again = mgr.submit(row2)
    assert again.state == JobState.READY and again.region_start == 0
    done = mgr.resume(again.id)
    np.testing.assert_allclose(
        np.asarray(done.scores), score_standalone(row2), rtol=1e-12, atol=1e-12
    )


def test_ready_job_duplicate_resume_is_busy_and_runs_once(monkeypatch):
    mgr = make(240)
    gate = ComputeGate(monkeypatch)
    job = mgr.submit(np.arange(4, dtype=np.float64))
    assert job.state == JobState.READY
    gate.gate(4)  # 卷积入口挂起

    t = threading.Thread(target=mgr.resume, args=(job.id,))
    t.start()
    assert job is not None
    # 等单子进入 RUNNING（卷积阻塞在 gate 上）
    deadline = threading.Event()
    deadline.wait(0.3)
    assert job.state == JobState.RUNNING
    with pytest.raises(JobBusyError):
        mgr.resume(job.id)
    gate.events[4].set()
    t.join(2)
    assert not t.is_alive()
    assert gate.calls == [4]
    assert job.state == JobState.DONE


# --------------------------------------------------------------------------- #
# 2. 占区单释放：队首两单都已点继续 → 同轮各分一块
# --------------------------------------------------------------------------- #
def test_pair_allocation_when_both_head_jobs_resumed(monkeypatch):
    """1200B 场景：占满后排入原宽 24、26 的两单，同轮各分一块。"""
    gate = ComputeGate(monkeypatch)
    gate.gate(24)
    gate.gate(26)
    # 150 元素工作区；占区单宽 50 精确占满 150 元素
    mgr = WorkspaceManager(1200)
    holder = mgr.submit(np.arange(50, dtype=np.float64))
    assert holder.state == JobState.READY
    assert mgr.snapshot()["free_regions_elements"] == []

    row24 = np.arange(24, dtype=np.float64)
    row26 = np.arange(26, dtype=np.float64) + 100
    j24 = mgr.submit(row24)  # 需 72 元素
    j26 = mgr.submit(row26)  # 需 78 元素
    assert j24.state == j26.state == JobState.QUEUED

    # 两单都点继续（在队列里等待）
    r24, r26 = {}, {}
    t24 = threading.Thread(target=lambda: r24.update(mgr.resume(j24.id).to_dict()))
    t26 = threading.Thread(target=lambda: r26.update(mgr.resume(j26.id).to_dict()))
    t24.start()
    t26.start()
    t24.join(0.3)
    t26.join(0.3)
    assert t24.is_alive() and t26.is_alive()  # 都在等区

    # 放行占区单：整段 150 元素，72+78=150 恰好同放 → 本轮各分一块
    mgr.resume(holder.id)
    wait_running = threading.Event()
    wait_running.wait(0.3)
    assert j24.state == j26.state == JobState.RUNNING
    # 卷积被 gate 挂起，实算宽与区段稳定可查（DONE 后字段会按设计清空）
    observed = {
        "w24": (j24.compute_width, j24.region_start, j24.region_end),
        "w26": (j26.compute_width, j26.region_start, j26.region_end),
    }
    gate.events[24].set()
    gate.events[26].set()
    t24.join(2)
    t26.join(2)
    assert not t24.is_alive() and not t26.is_alive()

    assert j24.state == j26.state == JobState.DONE
    # 先单借宽需要 75 元素，只剩 75 < 后单原宽需求 78 → 先单退回精确 24
    assert observed["w24"] == (24, 0, 72)
    # 后单拿到剩余整段 78 元素，恰好精确 26（无多余列可借）
    assert observed["w26"] == (26, 72, 150)
    assert j24.allocations == j26.allocations == 1
    np.testing.assert_allclose(r24["scores"], score_standalone(row24))
    np.testing.assert_allclose(r26["scores"], score_standalone(row26))
    assert mgr.snapshot()["free_regions_elements"] == [[0, 150]]


def test_pair_allocation_first_job_borrows_when_room_remains(monkeypatch):
    """有富余空间时先单照常借宽，但必须给后单留够原宽空间。"""
    gate = ComputeGate(monkeypatch)
    gate.gate(24)
    gate.gate(25)
    mgr = WorkspaceManager(1200)
    holder = mgr.submit(np.arange(50, dtype=np.float64))
    j24 = mgr.submit(np.arange(24, dtype=np.float64))      # 需 72
    j25 = mgr.submit(np.arange(25, dtype=np.float64))      # 需 75
    t1 = threading.Thread(target=mgr.resume, args=(j24.id,))
    t2 = threading.Thread(target=mgr.resume, args=(j25.id,))
    t1.start(); t2.start()
    t1.join(0.3); t2.join(0.3)

    mgr.resume(holder.id)  # 释放 150；72+75=147，余 3
    threading.Event().wait(0.3)
    # 先单借一列需 75，75+75=150 恰好 → 借宽 W=25 仍给后单留够 75
    assert (j24.compute_width, j24.region_start, j24.region_end) == (25, 0, 75)
    assert (j25.compute_width, j25.region_start, j25.region_end) == (25, 75, 150)
    gate.events[24].set(); gate.events[25].set()
    t1.join(2); t2.join(2)
    assert j24.state == j25.state == JobState.DONE


def test_pair_allocation_skipped_when_second_job_not_resumed(monkeypatch):
    """后单未点继续：不触发成对分配，先单按原规则借宽、后单继续排队。"""
    gate = ComputeGate(monkeypatch)
    gate.gate(24)
    mgr = WorkspaceManager(1200)
    holder = mgr.submit(np.arange(50, dtype=np.float64))
    j24 = mgr.submit(np.arange(24, dtype=np.float64))
    j26 = mgr.submit(np.arange(26, dtype=np.float64))

    t1 = threading.Thread(target=mgr.resume, args=(j24.id,))
    t1.start()
    t1.join(0.3)
    assert t1.is_alive() and j26.resume_requested is False

    mgr.resume(holder.id)  # 普通 first-fit：整段 150，先单借宽 W=25（75 元素）
    threading.Event().wait(0.3)
    assert j24.compute_width == 25 and j24.region_end == 75
    assert j26.state == JobState.QUEUED  # 剩 75 元素 < 78，后单仍排队
    assert j26.allocations == 0
    gate.events[24].set()
    t1.join(2)
    assert not t1.is_alive()

    # 先单算完释放后，后单才能安置
    done26 = mgr.resume(j26.id)
    assert done26.state == JobState.DONE
    assert len(done26.scores) == 26


def test_other_ready_job_returns_before_delayed_head_job():
    """有独占区段的其他单，能在先单卷积结束前先回分。"""
    import time as _time

    mgr = WorkspaceManager(1200)
    holder = mgr.submit(np.arange(50, dtype=np.float64))   # 占满 150 元素
    j24 = mgr.submit(np.arange(24, dtype=np.float64))
    j26 = mgr.submit(np.arange(26, dtype=np.float64))
    # 另一个小工作区里的单，自始就有独占区段，随时可算
    side_mgr = WorkspaceManager(240)
    side_row = np.array([5.0, 1.0, 3.0])
    side_job = side_mgr.submit(side_row)
    assert side_job.state == JobState.READY

    # 两单都点继续，在队列里等区；先单的首次继续带 1 秒卷积延迟
    t24 = threading.Thread(
        target=mgr.resume, args=(j24.id,), kwargs={"pre_compute_delay": 1.0}
    )
    t26 = threading.Thread(target=mgr.resume, args=(j26.id,))
    t24.start(); t26.start()
    t24.join(0.3); t26.join(0.3)
    mgr.resume(holder.id)  # 成对分配：两单拿区，先单卷积暂缓、后单正常算

    finish_order = []

    def slow_head():
        t24.join(3)
        finish_order.append("head")

    def fast_side():
        side_mgr.resume(side_job.id)
        finish_order.append("side")

    th = threading.Thread(target=slow_head)
    ts = threading.Thread(target=fast_side)
    t0 = _time.perf_counter()
    th.start(); ts.start()
    ts.join(2)
    assert "side" in finish_order and "head" not in finish_order  # 侧单先回分
    assert _time.perf_counter() - t0 < 0.8
    th.join(3)
    assert finish_order == ["side", "head"]
    np.testing.assert_allclose(
        np.asarray(side_job.scores), score_standalone(side_row)
    )
    t26.join(2)
    assert j24.state == j26.state == JobState.DONE
