"""为 evaluation 按固定源配对精确计算 BSS 指标，显式处理 NumPy 2 的 batched-vector 求解语义。"""

# Adapted from fast_bss_eval 0.1.3, numpy/metrics.py.
# Copyright 2021 Robin Scheibler
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np
from fast_bss_eval.numpy.helpers import _coherence_to_neg_sdr, _normalize, _remove_mean
from fast_bss_eval.numpy.linalg import block_toeplitz, toeplitz
from fast_bss_eval.numpy.metrics import compute_stats_2


def fixed_bss_metrics(reference, prediction, filter_length=512, zero_mean=True, load_diag=1e-8, compute_permutation=False):
    """保留 BSS 512点滤波投影定义，用明确的矩阵 RHS 精确求解而不重新排列。"""
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if reference.ndim != 2 or reference.shape != prediction.shape or reference.shape[0] < 2:
        raise ValueError("固定配对 BSS 需要形状相同的多源 [S,T] 参考和预测")
    if compute_permutation:
        raise ValueError("评估已确定源排列，BSS 不允许重新排列")
    if zero_mean:
        reference, prediction = _remove_mean(reference), _remove_mean(prediction)
    reference = _normalize(reference, axis=-1)
    prediction = _normalize(prediction, axis=-1)
    correlation, cross = compute_stats_2(reference, prediction, length=filter_length)
    indices = list(range(reference.shape[0]))
    if load_diag is not None:
        correlation[0, indices, indices] += load_diag
    target_auto = correlation[:, indices, indices].swapaxes(-2, -1)[..., :filter_length]
    target_cross = cross[:, indices, indices].swapaxes(-2, -1)
    # 显式增加 RHS 的列维度，同时兼容 NumPy 1 与 NumPy 2 的 solve 语义。
    target_filter = np.linalg.solve(toeplitz(target_auto), target_cross[..., None])[..., 0]
    target_coherence = np.einsum("...l,...l->...", target_cross, target_filter)
    all_cross = cross.reshape(-1, cross.shape[-1])
    all_filter = np.linalg.solve(block_toeplitz(correlation), all_cross)
    all_coherence = np.einsum("...lc,...lc->...c", all_cross, all_filter)
    with np.errstate(divide="ignore", invalid="ignore"):
        sdr = -_coherence_to_neg_sdr(target_coherence, clamp_db=None)
        sir = -_coherence_to_neg_sdr(target_coherence / all_coherence, clamp_db=None)
        sar = -_coherence_to_neg_sdr(all_coherence, clamp_db=None)
    return sdr, sir, sar
