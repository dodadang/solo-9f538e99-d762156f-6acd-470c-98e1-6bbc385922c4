"""模型一致性：宽区全宽计算的原宽各列分数 == 原宽单算。"""

import numpy as np

from app.model import (
    KERNEL_1,
    KERNEL_2,
    _conv3_padded,
    score_in_workspace,
    score_standalone,
)


def test_kernels_have_nonzero_side_coefficients():
    for k in (KERNEL_1, KERNEL_2):
        assert k.shape == (3,)
        assert k[0] != 0.0 and k[2] != 0.0  # 左右系数非零


def test_standalone_matches_reference_convolution():
    rng = np.random.default_rng(7)
    row = rng.normal(size=23) * 10
    ref = np.convolve(np.convolve(row, KERNEL_1[::-1], mode="same"),
                      KERNEL_2[::-1], mode="same")
    np.testing.assert_allclose(score_standalone(row), ref)


def test_wide_workspace_matches_narrow_standalone():
    rng = np.random.default_rng(11)
    for n in (1, 2, 3, 7, 16, 40):
        row = rng.integers(0, 100, size=n).astype(np.float64)
        for w in (n, n + 1, n + 5, 64):  # 各种更宽的工作区
            inp = np.zeros(w)
            hid = np.zeros(w)
            out = np.zeros(w)
            inp[:n] = row
            wide_scores = score_in_workspace(inp, hid, out, n)
            assert wide_scores.shape == (n,)
            np.testing.assert_allclose(
                wide_scores, score_standalone(row), rtol=1e-12, atol=1e-12,
                err_msg=f"n={n} W={w} 宽区分数与原宽单算不一致",
            )


def test_without_idle_masking_result_diverges():
    """反证：若不屏蔽闲置区，末列分数会被第一层带出的 h[n] 污染。"""
    rng = np.random.default_rng(3)
    n, w = 8, 16
    row = rng.integers(0, 100, size=n).astype(np.float64)

    # 朴素做法：只在输入补零，中间缓冲的闲置区不屏蔽
    inp = np.zeros(w)
    inp[:n] = row
    hidden = _conv3_padded(inp, KERNEL_1)       # 闲置区含非零 h[n..]
    naive = _conv3_padded(hidden, KERNEL_2)[:n]

    correct = score_standalone(row)
    assert not np.allclose(naive, correct), "屏蔽前居然一致，反证前提失效"
    # 正确实现必须与基准一致
    inp2 = np.zeros(w)
    inp2[:n] = row
    good = score_in_workspace(inp2, np.zeros(w), np.zeros(w), n)
    np.testing.assert_allclose(good, correct)


def test_leftmost_and_rightmost_columns_use_zero_padding():
    # 首列只依赖 x0,x1（左补零）；末列只依赖 x[n-2],x[n-1]（右补零）
    row = np.array([3.0, -2.0, 5.0])
    h = _conv3_padded(row, KERNEL_1)
    assert h[0] == row[0] * KERNEL_1[1] + row[1] * KERNEL_1[2]
    assert h[-1] == row[-2] * KERNEL_1[0] + row[-1] * KERNEL_1[1]
