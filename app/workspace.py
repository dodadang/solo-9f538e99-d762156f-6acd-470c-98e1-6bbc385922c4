"""固定字节上限的工作区分配器与推理作业状态机。

工作区模型
----------
底层是一块固定字节上限的 float64 工作区（``WS_TOTAL_BYTES``），所有
输入 / 中间 / 输出缓冲都从这块区里切，不另申请内存。

分配规则（按需切分、first-fit）
------------------------------
* 一张单子需要 3 段等长缓冲（输入、中间、输出），每段宽度为行宽 n，
  需求字节 = 3 * n * 8；
* 取第一个能容下需求的空闲区段，**按需切出 3n 个元素**给该单独占，
  区段余量留在空闲池，其他单照常用——所以一个单暂停期间，放得下的
  其他单可以并行分到别处；
* 工作区是固定字节上限的裸缓冲，短行借用的"更宽工作区"指被分到的
  物理区段：切给它的 3W 个元素全部独占（W 即实算宽度，W >= n）。
  当分配粒度/上游切分使 W > n 时，右侧 [n, W) 为闲置区；闲置区在
  占用期间其他单不能用，字节照样记在该单头上；
* 放不下分两种：
  - 需求本身超过工作区总上限（单独也放不下）→ 直接退回 REJECTED；
  - 总量够但当前被占满（暂时放不下）→ 进队列 QUEUED 等待；
* 单子释放后相邻空闲区段合并，宽区可被后续短行/长行复用。

状态机
------
QUEUED（等区）→ READY（已拿区，可暂停）→ RUNNING（推理中）→ DONE
另含终态 REJECTED（退回）。已拿到区的单子在 READY 暂停期间持续独占。

并发「继续」语义
----------------
* 首次「继续」（含 QUEUED 等区）必须等拿区并算完才回分；
* 每张单只推理一次：``resume_requested`` 标记在途的继续请求，排队/推理
  期间的重复请求立即抛 :class:`JobBusyError`（HTTP 409）；
* DONE 单重试幂等返回同一份原宽分数；区段归还（``_release_locked``）
  自带幂等防护，同一物理区段不会被重复切给两个单；
* 占区单释放触发调度时，队首两张都请求过继续的排队单若按原宽能同放
  进一个空闲区段，则同轮各分一块（``_try_allocate_pair_locked``）。
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from . import model

_DTYPE = np.dtype(np.float64)
_ITEM_BYTES = _DTYPE.itemsize  # 8


class JobState(str, Enum):
    QUEUED = "queued"
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    REJECTED = "rejected"


@dataclass
class Job:
    id: str
    width: int                     # 灰度行原宽 n
    required_bytes: int            # 实占需求 3*n*8
    row: np.ndarray                # 排队期间暂存的灰度行拷贝
    state: JobState = JobState.QUEUED
    region_start: Optional[int] = None   # 区段起点（元素下标）
    region_end: Optional[int] = None     # 区段终点（元素下标，不含）
    compute_width: Optional[int] = None  # 实算宽度 W（区段全宽，W >= n）
    held_bytes: int = 0            # 独占字节数（含闲置区）
    allocations: int = 0           # 该单累计分配次数
    resume_requested: bool = False # 是否已收到过「继续」请求（含排队期间）
    resume_owner: Optional[int] = None  # 在途继续归属线程标识；None 表示无在途
    scores: Optional[list[float]] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def idle_bytes(self) -> int:
        """闲置区字节：独占区段里超出本单实占需求的部分。"""
        return max(0, self.held_bytes - self.required_bytes)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "state": self.state.value,
            "width": self.width,
            "compute_width": self.compute_width,
            "required_bytes": self.required_bytes,
            "held_bytes": self.held_bytes,
            "idle_bytes": self.idle_bytes,
            "allocations": self.allocations,
            "resume_requested": self.resume_requested,
            "scores": self.scores,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class WorkspaceFullError(ValueError):
    """单子需求超过工作区总上限，单独也放不下。"""


class JobBusyError(RuntimeError):
    """该单已有一次「继续」在途（排队等区或推理中），重复请求立即被拒。"""


class WorkspaceManager:
    """整块 float64 工作区上的独占式区段分配器。

    分配粒度为"每段缓冲若干列、三段等长"。短行所在空闲区段若还容得下
    额外一列，就按 n+1 列（W=n+1）切给它——即短行借更宽的工作区按全宽
    W 计算，多出的一列为闲置区；放不下额外列时退回精确 n 列。
    """

    def __init__(self, total_bytes: int):
        if total_bytes < 3 * _ITEM_BYTES:
            raise ValueError("工作区连宽度 1 的单子都放不下")
        self.total_bytes = total_bytes
        self.capacity_elements = total_bytes // _ITEM_BYTES
        self.base = np.zeros(self.capacity_elements, dtype=np.float64)
        # 空闲区段表，按起点升序、互不相邻（释放时合并）
        self._free: list[tuple[int, int]] = [(0, self.capacity_elements)]
        self._jobs: dict[str, Job] = {}
        self._cond = threading.Condition()
        self.total_allocations = 0

    # ------------------------------------------------------------------ #
    # 只读视图（加锁取快照）
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._cond:
            used = sum(
                j.held_bytes for j in self._jobs.values()
                if j.state in (JobState.READY, JobState.RUNNING)
            )
            return {
                "total_bytes": self.total_bytes,
                "capacity_elements": self.capacity_elements,
                "used_bytes": used,
                "free_bytes": self.total_bytes - used,
                "free_regions_elements": [list(r) for r in self._free],
                "total_allocations": self.total_allocations,
                "jobs": [j.to_dict() for j in self._jobs.values()],
            }

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._cond:
            return self._jobs.get(job_id)

    # ------------------------------------------------------------------ #
    # 分配 / 释放（调用方须持锁）
    # ------------------------------------------------------------------ #
    def _assign_region_locked(
        self, job: Job, idx: int, start: int, compute_width: int
    ) -> None:
        """把空闲表第 idx 段从 start 起切 3*compute_width 个元素给 job。"""
        end = self._free[idx][1]
        take = 3 * compute_width
        alloc_end = start + take
        if alloc_end < end:
            self._free[idx] = (alloc_end, end)
        else:
            self._free.pop(idx)
        job.region_start, job.region_end = start, alloc_end
        job.held_bytes = take * _ITEM_BYTES
        job.compute_width = compute_width
        job.allocations += 1
        self.total_allocations += 1
        # 把灰度行搬进工作区输入缓冲的前 n 列
        in_buf, _, _ = self._buffers_for(job)
        in_buf[: job.width] = job.row

    def _try_allocate_locked(self, job: Job) -> bool:
        need = 3 * job.width
        for idx, (start, end) in enumerate(self._free):
            region_len = end - start
            if region_len < need:
                continue
            # 借宽区：容得下额外一列就按 n+1 列独占，余量留空闲池
            compute_width = job.width + 1 if region_len >= need + 3 else job.width
            self._assign_region_locked(job, idx, start, compute_width)
            return True
        return False

    def _try_allocate_pair_locked(self, first: Job, second: Job) -> bool:
        """队首两单同轮各分一块（两单都已点过「继续」时启用）。

        仅当按原宽两单能同放进一个空闲区段时成立；先单借宽须给后单
        留够 3*n2 的空间，借不下就退回精确原宽，其余照原规则分区。
        """
        need_first, need_second = 3 * first.width, 3 * second.width
        for idx, (start, end) in enumerate(self._free):
            region_len = end - start
            if region_len < need_first + need_second:
                continue
            # 先单：还容得下后单原宽时才借一列，否则精确原宽
            w_first = (
                first.width + 1
                if region_len >= need_first + 3 + need_second
                else first.width
            )
            self._assign_region_locked(first, idx, start, w_first)
            # 后单紧跟在先单之后，剩余空间按原规则（容得下就借一列）
            rest_start = start + 3 * w_first
            rest_len = end - rest_start
            w_second = (
                second.width + 1 if rest_len >= need_second + 3 else second.width
            )
            # 先单切分后空闲表下标可能变化，重新定位包含 rest_start 的区段
            new_idx = next(i for i, (s, _) in enumerate(self._free) if s == rest_start)
            self._assign_region_locked(second, new_idx, rest_start, w_second)
            return True
        return False

    def _release_locked(self, job: Job) -> None:
        # 幂等防护：区段已归还过就不再重复入空闲池（重复归还会把同一段
        # 物理区切给两个单，是"排队单算两遍、接手单算错"的根源之一）
        if job.region_start is None or job.region_end is None:
            return
        region = (job.region_start, job.region_end)
        self._free.append(region)
        self._free.sort()
        # 合并相邻区段
        merged: list[tuple[int, int]] = []
        for start, end in self._free:
            if merged and merged[-1][1] == start:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        self._free = merged
        job.region_start = job.region_end = None
        job.compute_width = None
        job.held_bytes = 0

    def _dispatch_locked(self) -> None:
        """按提交顺序扫一遍队列，能放的立刻放，不做队头阻塞。

        额外规则：占区单释放、队首两单都已点过「继续」时，若按原宽
        两单能同放进一个空闲区段，本轮就给两单各分一块（先单借宽须
        给后单留够空间）；不满足条件则回退普通 first-fit。
        """
        queued = [j for j in self._jobs.values() if j.state == JobState.QUEUED]
        if len(queued) >= 2:
            first, second = queued[0], queued[1]
            if first.resume_requested and second.resume_requested:
                if self._try_allocate_pair_locked(first, second):
                    first.state = second.state = JobState.READY
                    first.updated_at = second.updated_at = time.time()
        for job in self._jobs.values():
            if job.state != JobState.QUEUED:
                continue
            if self._try_allocate_locked(job):
                job.state = JobState.READY
                job.updated_at = time.time()
        self._cond.notify_all()

    def _buffers_for(self, job: Job) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """取单子独占区段内的输入 / 中间 / 输出三段视图，宽度均为 W。"""
        assert job.region_start is not None and job.compute_width is not None
        start, w = job.region_start, job.compute_width
        in_buf = self.base[start : start + w]
        hid_buf = self.base[start + w : start + 2 * w]
        out_buf = self.base[start + 2 * w : start + 3 * w]
        return in_buf, hid_buf, out_buf

    # ------------------------------------------------------------------ #
    # 对外动作
    # ------------------------------------------------------------------ #
    def submit(self, row: np.ndarray) -> Job:
        """提交一张灰度行单；立即返回，状态为 READY 或 QUEUED/REJECTED。"""
        arr = np.asarray(row, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("灰度行必须是非空一维数组")
        if not np.isfinite(arr).all():
            raise ValueError("灰度行含非有限值")
        width = int(arr.size)
        required = 3 * width * _ITEM_BYTES

        job = Job(
            id=uuid.uuid4().hex[:12],
            width=width,
            required_bytes=required,
            row=arr.copy(),
        )
        with self._cond:
            # 单独也放不下 → 直接退回
            if required > self.total_bytes:
                job.state = JobState.REJECTED
                job.updated_at = time.time()
                self._jobs[job.id] = job
                raise WorkspaceFullError(
                    f"需求 {required} 字节超过工作区上限 {self.total_bytes} 字节"
                )
            self._jobs[job.id] = job
            self._dispatch_locked()
            return job

    def resume(self, job_id: str, pre_compute_delay: float = 0.0) -> Job:
        """继续单子。

        语义保证
        --------
        * QUEUED 单的首次「继续」要等该单拿到区段并算完才回分；
        * 每张单只推理一次：已有「继续」在途（排队等区或卷积中）时，
          重复请求立即抛 :class:`JobBusyError`，由调用方提示忙；
        * DONE 单重试为幂等操作，直接返回同一份原宽分数，不再推理；
        * 卷积在锁外执行，区段本单独占；异常时回退到 READY 并交还
          「继续」名额，区段保持独占，可再次继续。

        ``pre_compute_delay`` 仅用于页面演示/自测：卷积开始前睡眠若干秒，
          便于观察排队分配与"其他单先回分"的时序。
        """
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.state == JobState.DONE:
                # 幂等：完成后重试返回同一份原宽分数，绝不二次推理
                return job
            if job.state == JobState.REJECTED:
                raise WorkspaceFullError("该单已被退回")
            # 原子抢占「在途继续」令牌：持锁判断+置位一步完成，
            # 排队/推理期间的任何重复请求都只能拿到 JobBusyError
            if job.resume_owner is not None:
                raise JobBusyError("该单已有一次继续在途，请等待本次推理结果")
            owner = threading.get_ident()
            job.resume_owner = owner
            job.resume_requested = True
            # QUEUED：暂停点之前还要等区，区到手为止。wait() 会释放锁，
            # 唤醒后校验令牌仍属于本线程，且只接受 READY→RUNNING 的迁移。
            while job.state == JobState.QUEUED:
                self._cond.wait()
            if job.resume_owner != owner or job.state != JobState.READY:
                raise JobBusyError("该单已有一次继续在途，请等待本次推理结果")
            job.state = JobState.RUNNING
            job.updated_at = time.time()
            in_buf, hid_buf, out_buf = self._buffers_for(job)
            width, compute_width = job.width, job.compute_width

        # 推理在锁外跑：区段为本单独占，视图与其他单互不相交
        try:
            if pre_compute_delay > 0:
                time.sleep(min(pre_compute_delay, 60.0))
            scores = model.score_in_workspace(
                in_buf, hid_buf, out_buf, width
            )
        except BaseException:
            with self._cond:
                if job.state == JobState.RUNNING and job.resume_owner == owner:
                    job.state = JobState.READY
                    job.resume_requested = False
                    job.resume_owner = None
                    job.updated_at = time.time()
                    self._cond.notify_all()
            raise
        assert compute_width is not None and scores.shape == (width,)

        with self._cond:
            job.scores = [float(v) for v in scores]
            job.state = JobState.DONE
            job.resume_owner = None
            job.updated_at = time.time()
            self._release_locked(job)  # 卷积读写结束，区段只归还这一次
            self._dispatch_locked()  # 唤醒/安置排队单
            self._cond.notify_all()
            return job

    def clear_history(self) -> None:
        """清理已结束（DONE/REJECTED）的记录，活跃单不动。"""
        with self._cond:
            dead = [
                jid
                for jid, job in self._jobs.items()
                if job.state in (JobState.DONE, JobState.REJECTED)
            ]
            for jid in dead:
                del self._jobs[jid]
            self._cond.notify_all()
