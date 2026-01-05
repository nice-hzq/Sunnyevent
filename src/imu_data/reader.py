import os
import pandas as pd
import numpy as np
import json
import warnings
import matplotlib
from matplotlib import pyplot as plt
from config import config
matplotlib.use('TkAgg')  # 见第2部分说明：务必放在导入 pyplot 之前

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
    arr_pad = np.pad(arr, ((pad_left, pad_right), (0, 0)), mode=pad_mode)

    kernel = np.ones(k, dtype=float) / k
    # 各列卷积，使用 valid，输出保持 N 行
    out = np.empty_like(arr)
    for c in range(C):
        out[:, c] = np.convolve(arr_pad[:, c], kernel, mode='valid')
    return out

def fix_path(path):
    return path.replace("\\", "/")


# ===== 全局工作模式：'upper_body' / 'lower_body' / 'full_body' =====
# WORK_MODE = "lower_body"   # 默认你可以按需要改成 "full_body" 或 "upper_body"


def Load_rawdata_csv(root_dir, columns):
    """
    从给定目录读取“时间最新”的 CSV 文件，并根据全局 WORK_MODE
    (upper_body / lower_body / full_body) 决定返回哪些传感器的数据。

    传感器别名约定：
        上肢(9个)：H, T1, T12, L1, L2, L3, R1, R2, R3
        下肢(7个)：S1, L4, L5, L6, R4, R5, R6

    参数:
        root_dir (str): 存放 CSV 文件的目录路径
        columns (list): 要读取的列名

    返回:
        - WORK_MODE == "upper_body" 时:
            (H, T1, T12, L1, L2, L3, R1, R2, R3)
        - WORK_MODE == "lower_body" 时:
            (S1, L4, L5, L6, R4, R5, R6)
        - WORK_MODE == "full_body" 时:
            (H, T1, T12, L1, L2, L3, R1, R2, R3,
             S1, L4, L5, L6, R4, R5, R6)

        若某标签没读到，对应位置为 None。
    """

    # 定义三种模式各自需要的别名顺序
    UPPER_ALIASES = ["H", "T1", "T12", "L1", "L2", "L3", "R1", "R2", "R3"]
    LOWER_ALIASES = ["S1", "L4", "L5", "L6", "R4", "R5", "R6"]
    FULL_ALIASES  = UPPER_ALIASES + LOWER_ALIASES

    # 根据工作模式选择当前需要的别名列表
    mode = (config.WORK_MODE or "").lower()
    if mode == "upper_body":
        alias_list = UPPER_ALIASES
    elif mode == "lower_body":
        alias_list = LOWER_ALIASES
    elif mode == "full_body":
        alias_list = FULL_ALIASES
    else:
        warnings.warn(
            f"未知 WORK_MODE='{config.WORK_MODE}'，已回退为 'full_body'。",
            UserWarning
        )
        alias_list = FULL_ALIASES
        mode = "full_body"

    # —— 找出所有 CSV 文件，并按“文件修改时间”从新到旧排序 ——
    # csv_files = [f for f in os.listdir(root_dir) if f.lower().endswith(".csv")]
    # 只保留带有指定传感器别名的文件
    VALID_SUFFIXES = {"H", "T1", "T12",
                      "L1", "L2", "L3", "L4", "L5", "L6",
                      "R1", "R2", "R3", "R4", "R5", "R6",
                      "S1"}

    valid_csv_files = []
    for f in os.listdir(root_dir):
        if not f.lower().endswith(".csv"):
            continue

        # 从文件名末尾获取传感器标记
        base = os.path.splitext(f)[0]
        suffix = base.split("_")[-1].strip()

        # 只保留合法 IMU 文件
        if suffix in VALID_SUFFIXES:
            valid_csv_files.append(f)

    # 后面的流程只操作过滤后的文件
    csv_files = sorted(
        valid_csv_files,
        key=lambda f: os.path.getmtime(os.path.join(root_dir, f)),
        reverse=True,
    )
    if len(csv_files) < len(alias_list):
        warnings.warn(
            f"目录下的 CSV 文件数量({len(csv_files)})少于当前模式 "
            f"'{mode}' 所需的传感器数量({len(alias_list)})，可能有缺失。",
            UserWarning
        )

    csv_files = sorted(
        csv_files,
        key=lambda f: os.path.getmtime(os.path.join(root_dir, f)),
        reverse=True,  # 新 → 旧
    )

    arrays = {}
    # 理论最多会用到 16 个传感器，这里最多读最新的 16 个文件即可
    for file in csv_files[:16]:
        file_path = os.path.join(root_dir, file)
        df = pd.read_csv(file_path, usecols=columns)
        data = df.to_numpy()

        # 从文件名中提取末尾标识（例如 "2025_10_22_ROM_EVA_XXXX_L6.csv" → "L6"）
        base_name = os.path.splitext(file)[0]
        suffix = base_name.split("_")[-1].strip()

        arrays[suffix] = data
        # 调试信息
        # print(f"[READ] {file} -> {suffix}, shape={data.shape}")

    # 按当前模式 alias_list 的既定顺序返回，对应标签不存在则为 None
    result = tuple(arrays.get(alias) for alias in alias_list)
    return result

def load_calib_params(root_dir):
    """
    读取陀螺仪和磁力计的校准参数

    参数:
        root_dir (str): 存放 JSON 文件的目录

    返回:
        gyro_biases (dict): {sensor_name: np.array([bx,by,bz])}
        mag_params (dict): {sensor_name: {"bias": np.array([bx,by,bz]), "scale": np.array(3x3)}}
    """
    gyro_biases = {}
    mag_biases = {}
    mag_scales = {}

    for file in os.listdir(root_dir):
        if not file.endswith(".json"):
            continue
        file_path = os.path.join(root_dir, file)

        with open(file_path, "r") as f:
            data = json.load(f)

        # 陀螺仪零偏
        if "gyro_bias" in file:
            name = file.split("_")[0]  # 比如 C1, D7, D8, F6
            gyro_biases[name] = np.array(data["bias"], dtype=float)

        # 磁力计椭球拟合
        elif "mag_calib_params" in file:
            name = file.split("_")[0]
            mag_biases[name] = np.array(data["bias"], dtype=float)
            mag_scales[name] = np.array(data["A"], dtype=float)

    return gyro_biases, mag_biases, mag_scales

def _infer_sensor_name_from_filename(filename: str):
    """
    从文件名推断传感器名称（取最后一个下划线后的部分）。
    例如:
        '2025_10_22_ROM_EVA_ED14DB798F6_L6.csv' → 'L6'
        'test_S1.csv' → 'S1'
        'R5.csv' → 'R5'
    """
    base = os.path.basename(filename)
    stem = os.path.splitext(base)[0]
    if "_" in stem:
        return stem.split("_")[-1]   #  取最后一个下划线后的部分
    return stem


def load_calibrated_filtered_arrays(window_size: int = 5,
                                    columns: list = None,aliases=None,):
    """
    调用 Load_rawdata_csv() 读取原始 CSV → 校准 → 滤波
    默认目录:
      raw_root   = <项目根>/Data/7
      calib_root = <项目根>/Data/calibrate_data/calib_json
    返回:
      arr_S1, arr_R6, arr_L6
    """
    # === 自动定位到项目根目录 ===
    cur_dir = os.path.dirname(os.path.abspath(__file__))   # 当前 data_read.py 所在目录
    project_root = os.path.dirname(cur_dir)                # 上一级目录，即 <项目根>
    # third_level_dir = os.path.dirname(os.path.dirname(os.path.dirname(cur_dir)))
    second_level_dir = os.path.dirname(os.path.dirname(cur_dir))

    # data_root = os.path.join(project_root,"python", "Data","11-18-2")

    data_root = config.originalDir
    # data_root = fix_path(config.originalDir)
    # data_root = "C:\翔宇医疗文件\new_gitee\WinFormsAppNET8\bin\Debug\net8.0-windows\data"
    # --- 数据和标定目录 ---
    # data_root = os.path.join(project_root, "data")
    # print(data_root)


    # raw_root = os.path.join(third_level_dir, "全身关节项目调试工具", "bin", "Debug", "data")
    # calib_root = os.path.join(project_root,"calib_json")
    calib_root = "D:\exercise\Sunny_Event\Data\Calib_data"
    # print(calib_root)


    # --- 默认列 ---
    if columns is None:
        columns = [
            "Acc_x", "Acc_y", "Acc_z",
            "Gyr_x", "Gyr_y", "Gyr_z",
            "Geo_x", "Geo_y", "Geo_z"
        ]

    mode =  config.WORK_MODE


    # === 根据 WORK_MODE 读取原始 CSV ===
    if mode == "upper_body":
        (
            arr_H_raw,
            arr_T1_raw,
            arr_T12_raw,
            arr_L1_raw,
            arr_L2_raw,
            arr_L3_raw,
            arr_R1_raw,
            arr_R2_raw,
            arr_R3_raw,
        ) = Load_rawdata_csv(data_root, columns)

        raw_arrays = {
            "H": arr_H_raw,
            "T1": arr_T1_raw,
            "T12": arr_T12_raw,
            "L1": arr_L1_raw,
            "L2": arr_L2_raw,
            "L3": arr_L3_raw,
            "R1": arr_R1_raw,
            "R2": arr_R2_raw,
            "R3": arr_R3_raw,
        }

    elif mode == "lower_body":
        (
            arr_S1_raw,
            arr_L4_raw,
            arr_L5_raw,
            arr_L6_raw,
            arr_R4_raw,
            arr_R5_raw,
            arr_R6_raw,
        ) = Load_rawdata_csv(data_root, columns)

        raw_arrays = {
            "S1": arr_S1_raw,
            "L4": arr_L4_raw,
            "L5": arr_L5_raw,
            "L6": arr_L6_raw,
            "R4": arr_R4_raw,
            "R5": arr_R5_raw,
            "R6": arr_R6_raw,
        }

    else:
        # 其他情况一律按 full_body 处理
        (
            arr_H_raw,
            arr_T1_raw,
            arr_T12_raw,
            arr_L1_raw,
            arr_L2_raw,
            arr_L3_raw,
            arr_R1_raw,
            arr_R2_raw,
            arr_R3_raw,
            arr_S1_raw,
            arr_L4_raw,
            arr_L5_raw,
            arr_L6_raw,
            arr_R4_raw,
            arr_R5_raw,
            arr_R6_raw,
        ) = Load_rawdata_csv(data_root, columns)

        raw_arrays = {
            "H": arr_H_raw,
            "T1": arr_T1_raw,
            "T12": arr_T12_raw,
            "L1": arr_L1_raw,
            "L2": arr_L2_raw,
            "L3": arr_L3_raw,
            "R1": arr_R1_raw,
            "R2": arr_R2_raw,
            "R3": arr_R3_raw,
            "S1": arr_S1_raw,
            "L4": arr_L4_raw,
            "L5": arr_L5_raw,
            "L6": arr_L6_raw,
            "R4": arr_R4_raw,
            "R5": arr_R5_raw,
            "R6": arr_R6_raw,
        }

    # === 把全部需要的节点都纳入待处理字典（自动过滤 None） ===
    raw_data_dict = {
        alias: arr
        for alias, arr in raw_arrays.items()
        if arr is not None
    }

    # === 读取标定参数（兼容旧接口） ===
    calib = load_calib_params(calib_root)
    # 允许旧版本只返回3项：gyro_biases, mag_biases, mag_scales
    if isinstance(calib, (list, tuple)) and len(calib) == 3:
        gyro_biases, mag_biases, mag_scales = calib
        acc_biases = {}  # 没有acc标定就走在线估计
    else:
        # 新版返回4项：gyro_biases, mag_biases, mag_scales, acc_biases
        gyro_biases, mag_biases, mag_scales, acc_biases = calib

    calibrated_data = {}

    # === 列名与常量（支持两套命名） ===
    col_idx = {c: i for i, c in enumerate(columns)}
    gyr_cols = ["Gyr_x", "Gyr_y", "Gyr_z"]
    acc_cols = ["Acc_x", "Acc_y", "Acc_z"]
    mag_cols = ["Geo_x", "Geo_y", "Geo_z"] if all(c in col_idx for c in ["Geo_x", "Geo_y", "Geo_z"]) else ["Mag_x",
                                                                                                           "Mag_y",
                                                                                                           "Mag_z"]

    # 加速度单位与重力常数（按你的数据改：'g' 或 'm/s^2'）
    ACC_UNIT = config.ACC_UNIT
    G_CONST = config.G_CONST

    # 在线零偏估计的静止窗口（如果缺离线标定）
    # DEFAULT_STATIC_SLICE = slice(0, 1500)

    # === 校准 + 滤波（对七个节点统一处理）===
    for sensor_name, data in raw_data_dict.items():
        if data is None:
            raise ValueError(f"未读取到 {sensor_name} 对应的数据，请检查 {data_root}")
        data = data.astype(float, copy=False)

        # 1) Gyro 零偏
        if all(c in col_idx for c in gyr_cols):
            if sensor_name in gyro_biases:
                gidx = [col_idx[c] for c in gyr_cols]
                bias = np.asarray(gyro_biases[sensor_name], float).reshape(1, 3)
                data[:, gidx] -= bias
            else:
                None
                # print(f"[warn] gyro bias 缺失: {sensor_name}")

        else:
            None
            # print(f"[warn] 列缺失：{gyr_cols}（跳过陀螺仪校准）")

        # # 2) Acc 零偏（Z轴保留重力）
        # if all(c in col_idx for c in acc_cols):
        #     aidx = [col_idx[c] for c in acc_cols]
        #     if sensor_name in acc_biases:
        #         bias = np.asarray(acc_biases[sensor_name], float).reshape(1, 3)
        #         # X/Y 直接减零偏
        #         data[:, aidx[0]] -= bias[:, 0]
        #         data[:, aidx[1]] -= bias[:, 1]
        #         # Z仅减零偏，保留1g或9.80665
        #         z_zero = bias[0, 2] - (1.0 if ACC_UNIT.lower().startswith("g") else G_CONST)
        #         data[:, aidx[2]] -= z_zero
        #     else:
        #         # 在线估计静止均值
        #         # static_slice = DEFAULT_STATIC_SLICE
        #         static_slice = 0
        #         acc_mean = np.nanmean(data[static_slice][:, aidx], axis=0)
        #         data[:, aidx[0]] -= acc_mean[0]
        #         data[:, aidx[1]] -= acc_mean[1]
        #         z_zero = acc_mean[2] - (1.0 if ACC_UNIT.lower().startswith("g") else G_CONST)
        #         data[:, aidx[2]] -= z_zero
        #         print(f"[warn] acc bias 缺失: {sensor_name}，已用静止片段估计零偏")
        # else:
        #     print(f"[warn] 列缺失：{acc_cols}（跳过加速度计校准）")

        # 2) Acc 零偏（Z轴保留重力；无离线标定就跳过）
        if data.ndim == 2 and all(c in col_idx for c in acc_cols):
            aidx = [col_idx[c] for c in acc_cols]
            if sensor_name in acc_biases:
                bias = np.asarray(acc_biases[sensor_name], float).reshape(1, 3)
                # X/Y 直接减零偏
                data[:, aidx[0]] -= bias[:, 0]
                data[:, aidx[1]] -= bias[:, 1]
                # Z 仅减零偏，保留 1g 或 9.80665
                z_zero = bias[0, 2] - (1.0 if ACC_UNIT.lower().startswith("g") else G_CONST)
                data[:, aidx[2]] -= z_zero
            else:
                None
                # 现场佩戴：不要在线估零偏，直接跳过
                # print(f"[warn] acc bias 缺失: {sensor_name}（现场佩戴，已跳过加速度计校准）")
        else:
            if data.ndim != 2:
                None
                # print(f"[warn] 数据维度为 {data.ndim}，非2D，跳过 {sensor_name} 加速度校准")
            else:
                None
                # print(f"[warn] 列缺失：{acc_cols}，跳过 {sensor_name} 加速度校准")

        # 3) Mag 软/硬铁
        if all(c in col_idx for c in mag_cols):
            if sensor_name in mag_biases and sensor_name in mag_scales:
                midx = [col_idx[c] for c in mag_cols]
                m_raw = data[:, midx]
                m_corr = m_raw - np.asarray(mag_biases[sensor_name], float).reshape(1, 3)
                A = np.asarray(mag_scales[sensor_name], float)  # 3x3
                data[:, midx] = (A @ m_corr.T).T
            else:
                None
                # print(f"[warn] mag calib 缺失: {sensor_name}")

        else:
            None
            # print(f"[warn] 列缺失：{mag_cols}（跳过磁力计校准）")

        # 4) 平滑滤波
        data = _moving_average(data, window_size)

        calibrated_data[sensor_name] = data
        # print(f"{tag} done, shape={data.shape}")

    # === 自动对齐长度（只考虑真正要用的节点） ===
    if aliases is None:
        # 按 WORK_MODE 决定默认返回哪些节点
        UPPER_ALIASES = ["H", "T1", "T12", "L1", "L2", "L3", "R1", "R2", "R3"]
        LOWER_ALIASES = ["S1", "L4", "L5", "L6", "R4", "R5", "R6"]
        FULL_ALIASES = UPPER_ALIASES + LOWER_ALIASES

        mode = config.WORK_MODE
        if mode == "upper_body":
            alias_list = UPPER_ALIASES
        elif mode == "lower_body":
            alias_list = LOWER_ALIASES
        else:
            alias_list = FULL_ALIASES
    else:
        # ★ 用户显式指定想要的节点顺序
        alias_list = list(aliases)

    # 只用 alias_list 中且确实存在的节点来算最小长度
    valid_arrays = [
        calibrated_data[a]
        for a in alias_list
        if a in calibrated_data and calibrated_data[a] is not None and calibrated_data[a].shape[0] > 0
    ]
    if not valid_arrays:
        raise ValueError("在 calibrated_data 中没有找到任何有效的节点数据，用于对齐长度。")

    Nmin = min(arr.shape[0] for arr in valid_arrays)

    # === 按 alias_list 顺序从 calibrated_data 中取出并截断 ===
    result = []
    for alias in alias_list:
        arr = calibrated_data.get(alias)
        if arr is not None:
            result.append(arr[:Nmin])
        else:
            # 如果某个 alias 不存在，就返回 None（也可以改成抛异常，看你需要）
            result.append(None)

    return tuple(result)
    # 返回顺序要与调用处解包一致：
    #   upper_body: (H, T1, T12, L1, L2, L3, R1, R2, R3)
    #   lower_body: (S1, L4, L5, L6, R4, R5, R6)
    #   full_body : (H, T1, T12, L1, L2, L3, R1, R2, R3, S1, L4, L5, L6, R4, R5, R6)
    return tuple(result)

# a = load_calibrated_filtered_arrays()
# print(a)
# D:\sunnyou_event\gitee_project\全身关节项目调试工具\bin\Debug\data
#
# H, T1, T12, L1, L2, L3, R1, R2, R3, S1, L4, L5, L6, R4, R5, R6 = load_calibrated_filtered_arrays()
# # arr_S1, arr_R6, arr_L4, arr_L5, arr_R5, arr_L6, arr_R4 = Load_rawdata_csv()
# # print(arr_R6)
# #
# fig, axes = plt.subplots(nrows=9, ncols=1, sharex=True, figsize=(10, 12))
#
# labels = [
#     "Acc_x", "Acc_y", "Acc_z",
#     "Gyr_x", "Gyr_y", "Gyr_z",
#     "Geo_x", "Geo_y", "Geo_z"
# ]
# for i in range(9):
#     axes[i].plot(R6[:, i], label=labels[i])
#     axes[i].legend(loc="upper right")
#     axes[i].grid(True)
# fig.suptitle("Right", fontsize=16)
# plt.tight_layout()
# plt.show()