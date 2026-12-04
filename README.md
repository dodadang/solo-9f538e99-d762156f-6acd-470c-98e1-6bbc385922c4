# 线扫灰度行缺陷推理服务

线扫产线换料后灰度行宽度可能变窄。本服务让值班员提交灰度行，由 NumPy
跑内置的两层一维卷积（核宽均为 3、左右系数非零、每层两侧补零保宽），
在固定字节上限的共享工作区上完成推理，并通过 Flask 页面展示各单状态、
实算宽度、工作区占用与分配次数。

## 关键语义

- **宽区复用与分数一致性**：短行被分到宽度 W ≥ n 的工作区段，按全宽 W
  计算；每层卷积前屏蔽该层缓冲的闲置区（清零），使原宽 n 列的计算邻域
  与"按原宽 n 单算"逐元素相同，返回的 n 列分数严格一致。
  屏蔽若缺失，第一层会在行尾带出非零中间值并污染第二层末列
  （`tests/test_model.py::test_without_idle_masking_result_diverges` 反证）。
- **字节记账**：底层只有一块 `WS_TOTAL_BYTES` 字节的 float64 缓冲，
  输入/中间/输出三段都从其中切。按需切分、first-fit；单子独占的字节
  （含闲置列）全额计入占用，释放后相邻区段合并。
- **暂停/继续**：提交只完成分配，单子停在 `READY`，即"拿到工作区后暂停"，
  期间持续独占该区；`POST /api/jobs/<id>/resume` 继续推理。
- **放不下的两种处理**：
  - 需求超过工作区总上限（单独也放不下）→ 立即 `REJECTED`（HTTP 422）；
  - 总量够但当前被占满（暂时放不下）→ `QUEUED` 排队，其他单释放后自动安置，
    暂停期间放得下的其他单照常并行分配。

## 启动（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:5000
```

工作区上限通过环境变量 `WS_TOTAL_BYTES` 调整（默认 1200 字节）。

## 本地开发 / 自测

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 值班页面（各单状态、原宽/实算宽、占用、分配次数） |
| POST | `/api/jobs` | 提交灰度行，body：`{"row": [..]}` 或 `{"row": "1, 2 3"}`；返回 201 且单子停在 READY/QUEUED，超限 422 |
| POST | `/api/jobs/<id>/resume` | 继续单子，跑完返回 n 列分数并释放区段 |
| GET | `/api/status` | 工作区与全部单据快照 |
| POST | `/api/clear` | 清理已结束（DONE/REJECTED）记录 |

## 目录

```
app/model.py       两层卷积与宽区屏蔽
app/workspace.py   字节工作区、first-fit 分配、状态机
app/server.py      Flask API
app/templates/     值班页面
tests/             模型、分配器、API 与端到端场景自测
```
