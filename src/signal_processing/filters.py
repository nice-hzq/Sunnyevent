import numpy as np
from typing import Any, cast

import numpy as np

def _nanfill_forward(x: np.ndarray) -> np.ndarray:
    """把 NaN 用前值填充（filtfilt 不接受 NaN）"""
    x = x.copy()
    if np.isnan(x).any():
        # 前向填充
        for c in range(x.shape[1]):
            col = x[:, c]
            isn = np.isnan(col)
            if isn.all():
                col[:] = 0.0
            else:
                # 首个非nan
                first = np.where(~isn)[0][0]
                col[:first] = col[first]
                for i in range(first + 1, len(col)):
                    if np.isnan(col[i]):
                        col[i] = col[i - 1]
            x[:, c] = col
    return x

def _butter_filtfilt(x: np.ndarray, fs: float, cutoff_hz, btype: str, order: int = 4) -> np.ndarray:
    """
    x: (N, C)
    cutoff_hz: float or (low, high)
    btype: 'lowpass'|'highpass'|'bandpass'
    """
    from scipy.signal import butter, filtfilt

    nyq = 0.5 * fs
    if isinstance(cutoff_hz, (tuple, list)):
        wn = [c / nyq for c in cutoff_hz]
    else:
        wn = cutoff_hz / nyq

    b, a = butter(order, wn, btype=btype, analog=False)
    # filtfilt: 沿 axis=0（时间轴）
    return filtfilt(b, a, x, axis=0)

def _moving_average(x: np.ndarray, window_size: int) -> np.ndarray:
    """简单滑动平均（零相位用对称padding，避免明显延迟）"""
    if window_size <= 1:
        return x
    x = x.copy()
    pad = window_size // 2
    out = np.empty_like(x, dtype=float)
    for c in range(x.shape[1]):
        col = x[:, c].astype(float)
        colp = np.pad(col, (pad, pad), mode="edge")
        kernel = np.ones(window_size, dtype=float) / window_size
        out[:, c] = np.convolve(colp, kernel, mode="valid")
    return out

def _mag_outlier_suppress(mag_xyz: np.ndarray, z_thresh: float = 4.0) -> np.ndarray:
    """
    磁力计幅值异常抑制：对 ||m|| 的 robust z-score 过大点进行“前值保持”
    mag_xyz: (N, 3)
    """
    m = mag_xyz.copy().astype(float)
    norm = np.linalg.norm(m, axis=1)

    med = np.median(norm)
    mad = np.median(np.abs(norm - med)) + 1e-9  # robust
    rz = 0.6745 * (norm - med) / mad  # 近似 robust z-score

    bad = np.abs(rz) > z_thresh
    if bad.any():
        for i in range(1, len(norm)):
            if bad[i]:
                m[i] = m[i - 1]
    return m

def filter_imu_9d(
    data: np.ndarray,
    fs: float,
    mode: str = "gait",
    use_butter: bool = True,
) -> np.ndarray:
    """
    对 9 轴 IMU 数据滤波（你的列顺序固定）:
      [Acc_x,Acc_y,Acc_z, Gyr_x,Gyr_y,Gyr_z, Geo_x,Geo_y,Geo_z]

    mode:
      - 'gait' : 面向步态事件检测（保留冲击/步频动态）
      - 'ahrs' : 面向姿态解算（强调稳定的重力与磁场方向）
    use_butter:
      - True  : Butterworth + filtfilt（推荐）
      - False : moving average（兜底，不推荐用于严肃事件时序）

    return: filtered_data (N, 9)
    """
    if data.ndim != 2 or data.shape[1] != 9:
        raise ValueError(f"data must be (N, 9), got {data.shape}")

    x = data.astype(float)
    x = _nanfill_forward(x)

    acc = x[:, 0:3]
    gyr = x[:, 3:6]
    mag = x[:, 6:9]

    # --- 1) 先做磁力计异常抑制（避免强干扰拖尾进滤波器） ---
    mag = _mag_outlier_suppress(mag, z_thresh=4.0)

    if use_butter:
        # --- 2) Butterworth + filtfilt（零相位，不引入延迟） ---
        if mode.lower() == "gait":
            # 步态：gyro 低通 8Hz；acc 低通 15Hz；mag 低通 3Hz
            gyr_f = _butter_filtfilt(gyr, fs, cutoff_hz=8.0,  btype="lowpass", order=4)
            acc_f = _butter_filtfilt(acc, fs, cutoff_hz=15.0, btype="lowpass", order=4)
            mag_f = _butter_filtfilt(mag, fs, cutoff_hz=3.0,  btype="lowpass", order=2)
        elif mode.lower() == "ahrs":
            # 姿态：gyro 低通 15Hz；acc 低通 5Hz（更偏重力方向）；mag 低通 3Hz
            gyr_f = _butter_filtfilt(gyr, fs, cutoff_hz=15.0, btype="lowpass", order=4)
            acc_f = _butter_filtfilt(acc, fs, cutoff_hz=5.0,  btype="lowpass", order=4)
            mag_f = _butter_filtfilt(mag, fs, cutoff_hz=3.0,  btype="lowpass", order=2)
        else:
            raise ValueError("mode must be 'gait' or 'ahrs'")
    else:
        # --- moving average 兜底版本（会有一定“抹平”效应，慎用） ---
        if mode.lower() == "gait":
            gyr_f = _moving_average(gyr, window_size=max(3, int(round(fs * 0.08)) | 1))  # ~0.08s
            acc_f = _moving_average(acc, window_size=max(3, int(round(fs * 0.03)) | 1))  # ~0.03s
            mag_f = _moving_average(mag, window_size=max(5, int(round(fs * 0.12)) | 1))  # ~0.12s
        elif mode.lower() == "ahrs":
            gyr_f = _moving_average(gyr, window_size=max(3, int(round(fs * 0.06)) | 1))  # ~0.06s
            acc_f = _moving_average(acc, window_size=max(5, int(round(fs * 0.20)) | 1))  # ~0.20s
            mag_f = _moving_average(mag, window_size=max(5, int(round(fs * 0.25)) | 1))  # ~0.25s
        else:
            raise ValueError("mode must be 'gait' or 'ahrs'")

    out = np.concatenate([acc_f, gyr_f, mag_f], axis=1)
    return out



