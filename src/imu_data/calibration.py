
import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, Optional, List

# —— 可按需调整：静止数据截取窗口（与您原函数保持一致）
DEFAULT_SLICE = (500, 4500)

# 常见列名候选（大小写兼容）
GYRO_CANDIDATES = [
    ("Gyr_x", "Gyr_y", "Gyr_z"),
    ("gyro_x", "gyro_y", "gyro_z"),
    ("GyroX", "GyroY", "GyroZ"),
    ("gx", "gy", "gz"),
]

ACC_CANDIDATES = [
    ("Acc_x", "Acc_y", "Acc_z"),
    ("acc_x", "acc_y", "acc_z"),
    ("Ax", "Ay", "Az"),
    ("ax", "ay", "az"),
]

def _find_triplet(df: pd.DataFrame, candidates: List[Tuple[str, str, str]]) -> Optional[Tuple[str, str, str]]:
    for triplet in candidates:
        if all(c in df.columns for c in triplet):
            return triplet
    return None

def _slice_data(arr: np.ndarray, start: int, end: int) -> np.ndarray:
    n = arr.shape[0]
    s = max(0, start)
    e = min(n, end)
    if e <= s:
        # 兜底：不足以切片时，使用全段
        return arr
    return arr[s:e]

def save_gyro_bias_to_json(csv_path: str,
                           json_path: str,
                           unit: str = "deg/s",
                           data_slice: Tuple[int, int] = DEFAULT_SLICE) -> dict:
    """
    从静止段陀螺仪数据估计零偏并保存 JSON：
    结果：gyro_cal = gyro_raw - bias
    """
    df = pd.read_csv(csv_path)
    gyro_cols = _find_triplet(df, GYRO_CANDIDATES)
    if gyro_cols is None:
        raise ValueError(f"[GYRO] 未找到陀螺仪列，CSV列名：{df.columns.tolist()}  (文件: {csv_path})")

    gyro = df[list(gyro_cols)].to_numpy(dtype=float)
    gyro_use = _slice_data(gyro, data_slice[0], data_slice[1])
    bias = np.mean(gyro_use, axis=0)

    params = {
        "columns_used": list(gyro_cols),
        "unit": unit,                         # 'deg/s' 或 'rad/s'
        "bias": bias.tolist(),
        "slice": list(data_slice),
        "note": "Use: gyro_cal = gyro_raw - bias"
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"[GYRO] 已保存零偏 → {json_path}")
    return params

def save_acc_bias_to_json(csv_path: str,
                          json_path: str,
                          unit: str = "m/s^2",
                          g0: float = 9.80665,
                          data_slice: Tuple[int, int] = DEFAULT_SLICE) -> dict:
    """
    从静止段加速度计数据估计零偏并保存 JSON：
    原理：静止时 acc_mean ≈ bias + g_vec
         估计 g_vec = normalize(acc_mean) * g0
         bias = acc_mean - g_vec
    结果：acc_cal = acc_raw - bias
    """
    df = pd.read_csv(csv_path)
    acc_cols = _find_triplet(df, ACC_CANDIDATES)
    if acc_cols is None:
        raise ValueError(f"[ACC] 未找到加速度计列，CSV列名：{df.columns.tolist()}  (文件: {csv_path})")

    acc = df[list(acc_cols)].to_numpy(dtype=float)
    acc_use = _slice_data(acc, data_slice[0], data_slice[1])
    acc_mean = np.mean(acc_use, axis=0)

    # 单位处理：如果用户选择 'g'，把 g0 变成 1.0
    if unit.lower() in ["g", "gee"]:
        g0_eff = 1.0
    else:
        g0_eff = float(g0)

    norm = np.linalg.norm(acc_mean)
    if norm > 1e-6:
        g_est = (acc_mean / norm) * g0_eff
    else:
        # 静止段异常（全零或噪声极大），退化为零重力估计
        g_est = np.zeros_like(acc_mean)

    bias = acc_mean - g_est

    params = {
        "columns_used": list(acc_cols),
        "unit": unit,                         # 'm/s^2' 或 'g'
        "bias": bias.tolist(),
        "g_estimate": g_est.tolist(),
        "g0": g0_eff,
        "slice": list(data_slice),
        "note": "Use: acc_cal = acc_raw - bias; g estimated from static mean"
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"[ACC ] 已保存零偏 → {json_path}")
    return params

def batch_save_imu_biases(dir_path: str,
                          out_dir: Optional[str] = None,
                          unit_gyr: str = "deg/s",
                          unit_acc: str = "m/s^2",
                          g0: float = 9.80665,
                          data_slice: Tuple[int, int] = DEFAULT_SLICE) -> None:
    """
    批量处理目录下的 CSV：
      - 为每个 CSV 生成 <stem>_gyro_bias.json 与 <stem>_acc_bias.json
      - 默认输出到 <dir_path>/calib_json 下
    """
    if out_dir is None:
        out_dir = os.path.join(dir_path, "calib_json")
    os.makedirs(out_dir, exist_ok=True)

    csv_files = [f for f in os.listdir(dir_path) if f.lower().endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"目录中未找到 CSV：{dir_path}")

    # 字母序确保可预期
    csv_files.sort()

    print(f"开始批量计算零偏：共 {len(csv_files)} 个文件")
    for fname in csv_files:
        csv_path = os.path.join(dir_path, fname)
        stem = os.path.splitext(fname)[0]  # 例如 F6

        # 提取文件名中的标识（最后一个下划线后的两位）
        suffix = stem.split("_")[-1]  # 例如 stem = "2025_10_22_11_44_20_ROM_EVA_ED14DB798F6_L6"
        suffix = suffix.strip()  # 去空格
        if len(suffix) > 2:
            suffix = suffix[-2:]  # 只保留最后两位（防止如“ROM_EVA_R06”这类情况）

        gyro_json = os.path.join(out_dir, f"{suffix}_gyro_bias.json")
        acc_json = os.path.join(out_dir, f"{suffix}_acc_bias.json")

        try:
            save_gyro_bias_to_json(csv_path, gyro_json, unit=unit_gyr, data_slice=data_slice)
        except Exception as e:
            print(f"[GYRO] 跳过 {fname}：{e}")

        try:
            save_acc_bias_to_json(csv_path, acc_json, unit=unit_acc, g0=g0, data_slice=data_slice)
        except Exception as e:
            print(f"[ACC ] 跳过 {fname}：{e}")

    print(f"完成。JSON 输出目录：{out_dir}")

# ========================
# 使用示例
# ========================
if __name__ == "__main__":
    data_dir = r"D:\sunnyou_event\Sensor_calib\data_calib\Lowe_calib_data"
    batch_save_imu_biases(
        dir_path=data_dir,
        out_dir=None,                 # 默认 data_dir\calib_json
        unit_gyr="deg/s",             # 或 "rad/s"
        unit_acc="m/s^2",             # 或 "g"
        g0=9.80665,                   # 单位为 m/s^2 时的重力常数
        data_slice=(500, 4500)        # 静止窗口，与你之前保持一致
    )
