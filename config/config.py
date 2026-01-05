# # -*- coding: utf-8 -*-
# ========================
# 算法参数全局变量（由 C# 传入）
# ========================
# 采样率
fs = 100

# 算法临时目录，例如 C# 传入的 tempDir
tempDir = ""

# 上位机原始 CSV 保存目录 originalDir
originalDir = "D:\exercise\Sunny_Event\Data\Raw_data"

# 算法报告曲线输出目录 curveDir
curveDir = ""

# 坐标系类型（1=人体，2=火柴人）
coordinateType = 1
# 工作模式
WORK_MODE = "full_body"  # 默认你可以按需要改成 "full_body" 或 "upper_body"或"lower_body"

ACC_UNIT = "g"
G_CONST = 9.80665

from queue import Queue
# 队列大小定义
_sensor_queue = Queue(maxsize=2000)
frame_counter =0
# ==== 校准总体状态 ====
_calibration_in_progress = False
# 0: 无校准, 1: 传感器零偏校准, 2: T-pose 人体姿态校准
_calibration_type = 0

# 结果状态
_sensor_bias_ready = False    # 传感器零偏是否已就绪（离线/在线均可）
_tpose_calib_done = False     # T-pose 是否已就绪
_is_calibrated = False        # 两者都 OK 时为 True

# ==== 传感器零偏校准 ====
_calib_buffer = {}            # 静止数据缓存（按 alias 存 acc/gyro）
_calib_start_time = 0.0
_calib_timeout_s = 10.0
_calib_current_samples = 0    # 当前进度
_calib_total_samples = 300   # 目标进度（= _calib_target_samples）

# ==== T-pose 校准 ====
_tpose_ref = {}         # T-pose 参考四元数（每个节点一个）
_tpose_sample_buffer = []     # T-pose 采样缓存（用于平均）
_tpose_target_samples = 500   # 需要的 T-pose 样本帧数
_tpose_use_last_n = 200


_mahony_filters = {}
_current_quat = {}
_last_ts_ms = {}
_calib_count = 0
_calib_quat_sum = {}
_ref_quat = {}


USE_MAG = False

# ============================================================
# ☆ 1. 零偏校准相关（type = 1）
# ============================================================

# 用于接收静止阶段的原始传感器数据（key = alias）
# 结构：
#   _calib_buffer[alias] = {
#       "acc": [ [ax, ay, az], ... ],
#       "gyro": [ [gx, gy, gz], ... ],
#   }
_calib_buffer = {}

# 校准完后是否已完成零偏校准（陀螺/加速）
_sensor_bias_ready = False

# 保存陀螺零偏（deg/s）
#   _gyro_bias_degps[alias] = (bx, by, bz)
_gyro_bias_degps = {}

# 保存加速度零偏（m/s^2）
#   _acc_bias_mps2[alias] = (ax, ay, az)
_acc_bias_mps2 = {}

# 零偏 JSON 的默认保存目录
_calib_output_dir = "./calib_json"

import numpy as np

def euler_to_quat(roll, pitch, yaw):
    """
    欧拉角(弧度)转四元数，旋转顺序为：X(roll) → Y(pitch) → Z(yaw)
    返回格式: [w, x, y, z]
    """
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return np.array([w, x, y, z], dtype=float)

# 你的欧拉->四元数函数（自己已有的话直接 import 用）

# 每个 IMU 的“安装姿态”——这里约定存的是：
#   身体段坐标系 -> 传感器坐标系 的旋转（欧拉角，单位：度）
INSTALL_POSE_DEG = {
    # 躯干这几个假设与身体坐标一致，不需要旋转
    "S1":  (0.0,   0.0,   .0),
    "T12": (0.0,   0.0,   0.0),
    "T1":  (0.0,   0.0,   0.0),
    "H":   (0.0,   0.0,   0.0),

    "L1": (90.0, 90.0, 0.0),
    "L2": (90.0, 90.0, 0.0),
    "L3": (90.0, 90.0, 0.0),

    "R1": (90.0, -90.0, 0.0),
    "R2": (90.0, -90.0, 0.0),
    "R3": (90.0, -90.0, 0.0),

    # ===== 关键：腿部全部绕 y 轴 180° =====
    "L4":  (0.0, 180.0, 0.0),
    "L5":  (0.0, 180.0, 0.0),
    "L6":  (0.0, 180.0, 0.0),
    "R4":  (0.0, 180.0, 0.0),
    "R5":  (0.0, 180.0, 0.0),
    "R6":  (0.0, 180.0, 0.0),
}

# 启动时把上面的欧拉角全部转成四元数
INSTALL_POSE_Q = {}
for alias, (rx_deg, ry_deg, rz_deg) in INSTALL_POSE_DEG.items():
    rx = np.radians(rx_deg)
    ry = np.radians(ry_deg)
    rz = np.radians(rz_deg)
    INSTALL_POSE_Q[alias] = euler_to_quat(rx, ry, rz)  # ndarray 或 list 都可以


_last_joint_euler = {}

# 模块级全局：每个关节在 T-pose 时的零位（单位：度）
_joint_zero_euler = {}   # {joint_name: (roll_deg, pitch_deg, yaw_deg)}

