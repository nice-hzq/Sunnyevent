import numpy as np
from typing import Any, cast

def _moving_average(arr, window_size=5, pad_mode='edge'):
    """
    对二维数组做逐列滑动平均，保持与输入相同的行数。
    arr: shape (N, C)
    window_size: 窗口大小(>=1)，支持奇/偶数
    pad_mode: np.pad 的模式，常用 'edge'/'reflect'
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    N, C = arr.shape

    if window_size <= 1 or N == 0:
        return arr.copy()

    k = int(window_size)
    if k > N:
        # 窗口太大时，退化为整段平均（也可改为 k=N）
        return np.tile(np.mean(arr, axis=0, keepdims=True), (N, 1))

    # 关键：偶数窗口时左右不等分，确保 pad_left + pad_right = k - 1
    pad_left  = k // 2
    pad_right = k - 1 - pad_left
    
    # 对时间维（行）做 pad，不动列
    arr_pad = np.pad(arr, ((pad_left, pad_right), (0, 0)), mode=cast(Any, pad_mode))
    
    kernel = np.ones(k, dtype=float) / k
    # 各列卷积，使用 valid，输出保持 N 行
    out = np.empty_like(arr)
    for c in range(C):
        out[:, c] = np.convolve(arr_pad[:, c], kernel, mode='valid')
    return out



