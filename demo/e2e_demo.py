#!/usr/bin/env python3
"""端到端 HTTP 演示（仅用标准库 urllib，对应值班页的 fetch 调用）。

演示序列
--------
A. 占满 1200B 工作区，排入原宽 24、26 两单；
B. 两单都点「继续」（排队中），再放行占区单；先单卷积暂缓，观察：
   - 本轮两单各分一块的实算宽（先单 24 精确、后单 26 精确）；
   - 排队期间/推理期间重复继续立即 409 忙；
   - 有独占区段的其他单先于先单回分；
C. DONE 后重试返回同一份分数；
D. 再演示「后单未点继续」时，先单照原规则借宽 W=25、后单继续排队。
"""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:5000"
SIDE = "http://127.0.0.1:5001"  # 240B 小工作区上的侧单服务


def call(method, path, payload=None, headers=None, base=BASE):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def show(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def job_line(j):
    return (f"  {j['id']} state={j['state']:<7} n={j['width']:<2} "
            f"W={str(j['compute_width']):<4} 独占={j['held_bytes']:<4}B "
            f"分配={j['allocations']} 已请求继续={j['resume_requested']}")


show("0. 初始工作区状态")
_, st = call("GET", "/api/status")
print(f"  总上限 {st['total_bytes']}B = {st['capacity_elements']} 个 float64")

# ---- A. 占区单占满，再排 24/26 两单 ---------------------------------------
show("A. 提交宽 50 占区单（3*50*8=1200B，精确占满），再排原宽 24、26 两单")
_, holder = call("POST", "/api/jobs", {"row": list(range(50))})
_, j24 = call("POST", "/api/jobs", {"row": list(range(24))})
_, j26 = call("POST", "/api/jobs", {"row": list(range(26))})
for j in (holder, j24, j26):
    print(job_line(j))
_, st = call("GET", "/api/status")
print("  空闲区段:", st["free_regions_elements"], "（整区被占，两单排队）")

# ---- B. 两单都点继续，排队中重复请求立即忙 --------------------------------
show("B1. 两单都点「继续」（先单带 2 秒卷积延迟，模拟暂缓先单卷积）")
import threading

results = {}


def resume_async(key, jid, headers=None):
    results[key] = call("POST", f"/api/jobs/{jid}/resume", headers=headers)


t24 = threading.Thread(
    target=resume_async, args=("j24", j24["id"]),
    kwargs={"headers": {"X-Compute-Delay": "2"}},
)
t26 = threading.Thread(target=resume_async, args=("j26", j26["id"]))
t24.start(); time.sleep(0.3); t26.start(); time.sleep(0.5)
print("  排队期间对先单重复点继续 →", call("POST", f"/api/jobs/{j24['id']}/resume"))

show("B2. 放行占区单 → 触发成对分配")
code, done_holder = call("POST", f"/api/jobs/{holder['id']}/resume")
print(f"  占区单完成: HTTP {code}, state={done_holder['state']}")
time.sleep(0.2)
_, st = call("GET", "/api/status")
for j in st["jobs"]:
    if j["id"] in (j24["id"], j26["id"]):
        print(job_line(j))
print("  先单卷积被暂缓仍在 running（W=24）；后单已秒完（done，其拿区时 W=26）")
print("  → 72+78=150 恰好同放：先单借宽需 75 元素，只剩 75 < 后单原宽 78，")
print("    故先单退回精确 W=24（占 [0,72)），后单 W=26（占 [72,150)）")
print("  推理期间再点先单继续 →", call("POST", f"/api/jobs/{j24['id']}/resume"))

# 侧单：自始就有独占区段，先单卷积暂缓期间应能先回分
show("B2b. 侧单（240B 独立工作区）有独占区段 → 在先单算完前先回分")
_, side_job = call("POST", "/api/jobs", {"row": [5, 1, 3, 7, 2]}, base=SIDE)
t0 = time.perf_counter()
side_code, side_done = call("POST", f"/api/jobs/{side_job['id']}/resume", base=SIDE)
side_elapsed = time.perf_counter() - t0
print(f"  侧单 HTTP {side_code} state={side_done['state']} "
      f"耗时 {side_elapsed:.3f}s（先单卷积被暂缓 2s，侧单不受影响）")

t24.join(5); t26.join(5)
show("B3. 两单回分结果（先单卷积暂缓，后单先算完先回分）")
print("  回包到达顺序:", list(results.keys()))
for key, (code, body) in results.items():
    print(f"  {key}: HTTP {code} state={body['state']} "
          f"分数列数={len(body['scores'])} 前3列={[round(v,4) for v in body['scores'][:3]]}")

# 校验分数与原宽单算一致（提交的是 0..n-1）
import numpy as np
from app.model import score_standalone
for key, width in (("j24", 24), ("j26", 26)):
    ref = score_standalone(np.arange(width, dtype=np.float64))
    got = np.asarray(results[key][1]["scores"])
    print(f"  {key} 分数与原宽单算一致: {np.allclose(got, ref, atol=1e-12)}")

# ---- C. DONE 后重试幂等 ---------------------------------------------------
show("C. 完成后重试「继续」：返回同一份分数，不再推理")
code, retry = call("POST", f"/api/jobs/{j24['id']}/resume")
same = retry["scores"] == results["j24"][1]["scores"]
print(f"  HTTP {code}, state={retry['state']}, 同一份分数={same}, "
      f"分配次数仍={retry['allocations']}")
call("POST", "/api/clear")

# ---- D. 后单未点继续 ------------------------------------------------------
show("D. 后单未点继续：先单照原规则借宽 W=25，后单继续排队")
_, holder2 = call("POST", "/api/jobs", {"row": list(range(50))})
_, k24 = call("POST", "/api/jobs", {"row": list(range(24))})
_, k26 = call("POST", "/api/jobs", {"row": list(range(26))})
t = threading.Thread(target=resume_async, args=("k24", k24["id"]),
                     kwargs={"headers": {"X-Compute-Delay": "1"}})
t.start(); time.sleep(0.3)
call("POST", f"/api/jobs/{holder2['id']}/resume")
time.sleep(0.4)
_, st = call("GET", "/api/status")
by_id = {j["id"]: j for j in st["jobs"]}
print(job_line(by_id[k24["id"]]))
print(job_line(by_id[k26["id"]]))
print("  → 后单未点继续，不触发成对分配：先单照原规则借宽 W=25（75 元素），")
print("    剩余 75 < 后单原宽需求 78，后单保持 queued、分配次数 0")
t.join(3)
code, done26 = call("POST", f"/api/jobs/{k26['id']}/resume")
print(f"  先单释放后后单才安置: HTTP {code}, state={done26['state']}, "
      f"分数列数={len(done26['scores'])}（DONE 后 W 随区段归还清空，属预期）")
call("POST", "/api/clear")
print("\n演示结束。")
