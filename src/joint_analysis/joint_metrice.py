import numpy as np

from src.imu_data.reader import load_calibrated_filtered_arrays
from src.joint_analysis.joint_configure import JointAngleCalculator, MOUNT_Q
from src.orientation.quaternions import QuaternionManager

import numpy as np


def _safe_float(x):
    if x is None:
        return None
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    return float(np.nanmean(x))


def _safe_max(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    return float(np.nanmax(x))


def _safe_min(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None
    return float(np.nanmin(x))


def _sample_at_indices(signal, indices):
    signal = np.asarray(signal, dtype=float)
    indices = np.asarray(indices, dtype=int)

    if signal.size == 0 or indices.size == 0:
        return np.array([], dtype=float)

    indices = indices[(indices >= 0) & (indices < len(signal))]
    if indices.size == 0:
        return np.array([], dtype=float)

    return signal[indices]


def _mean_at_indices(signal, indices):
    vals = _sample_at_indices(signal, indices)
    if vals.size == 0:
        return None
    return float(np.mean(vals))


def build_angle_metrics(
    *,
    # 下肢关节角，单位建议统一为 rad
    left_hip_rad: np.ndarray,
    right_hip_rad: np.ndarray,
    left_knee_rad: np.ndarray,
    right_knee_rad: np.ndarray,
    left_ankle_rad: np.ndarray,
    right_ankle_rad: np.ndarray,

    # 足前进角，单位 rad
    left_progression_rad: np.ndarray | None = None,
    right_progression_rad: np.ndarray | None = None,

    # 步态事件索引
    left_hs_idx: np.ndarray | None = None,
    right_hs_idx: np.ndarray | None = None,
    left_to_idx: np.ndarray | None = None,
    right_to_idx: np.ndarray | None = None,

    # 是否输出成 deg
    output_in_degrees: bool = True,
):
    """
    当前版本：
    - 下肢相关：正常计算
    - 躯干相关：返回 0
    - 上肢相关：返回 0
    """

    scale = 180.0 / np.pi if output_in_degrees else 1.0

    def conv(x):
        return None if x is None else float(x * scale)

    # -------- 事件角度 --------
    initial_contact_left = None
    initial_contact_right = None
    toe_off_left = None
    toe_off_right = None

    if left_progression_rad is not None and left_hs_idx is not None:
        initial_contact_left = _mean_at_indices(left_progression_rad, left_hs_idx)

    if right_progression_rad is not None and right_hs_idx is not None:
        initial_contact_right = _mean_at_indices(right_progression_rad, right_hs_idx)

    if left_progression_rad is not None and left_to_idx is not None:
        toe_off_left = _mean_at_indices(left_progression_rad, left_to_idx)

    if right_progression_rad is not None and right_to_idx is not None:
        toe_off_right = _mean_at_indices(right_progression_rad, right_to_idx)

    # -------- 足部前进角 --------
    progression_left = _safe_float(left_progression_rad) if left_progression_rad is not None else None
    progression_right = _safe_float(right_progression_rad) if right_progression_rad is not None else None

    metrics = {
        "initialContact": {
            "left": conv(initial_contact_left),
            "right": conv(initial_contact_right),
        },
        "toeOff": {
            "left": conv(toe_off_left),
            "right": conv(toe_off_right),
        },

        # 躯干先置 0
        "lateralBending": {
            "left": 0.0,
            "right": 0.0,
        },
        "anteriorPosteriorTilt": {
            "left": 0.0,
            "right": 0.0,
        },
        "rotation": {
            "left": 0.0,
            "right": 0.0,
        },
        "trunkPelvisAngle": 0.0,

        # 上肢先置 0
        "rangeOfMotion": {
            "left": 0.0,
            "right": 0.0,
        },
        "armHipAngle": 0.0,

        "progressionAngle": {
            "left": conv(progression_left),
            "right": conv(progression_right),
        },

        "jointExtremes": {
            "hipFlexionMax": {
                "left": conv(_safe_max(left_hip_rad)),
                "right": conv(_safe_max(right_hip_rad)),
            },
            "hipExtensionMax": {
                "left": conv(_safe_min(left_hip_rad)),
                "right": conv(_safe_min(right_hip_rad)),
            },
            "kneeFlexionMax": {
                "left": conv(_safe_max(left_knee_rad)),
                "right": conv(_safe_max(right_knee_rad)),
            },
            "kneeExtensionMax": {
                "left": conv(_safe_min(left_knee_rad)),
                "right": conv(_safe_min(right_knee_rad)),
            },
            "ankleFlexionMax": {
                "left": conv(_safe_max(left_ankle_rad)),
                "right": conv(_safe_max(right_ankle_rad)),
            },
            "ankleExtensionMax": {
                "left": conv(_safe_min(left_ankle_rad)),
                "right": conv(_safe_min(right_ankle_rad)),
            },
        }
    }

    return metrics


manager = QuaternionManager(fs=100)

# 注册节点
manager.add_node("S1")
manager.add_node("L4")
manager.add_node("L5")
manager.add_node("L6")
manager.add_node("R4")
manager.add_node("R5")
manager.add_node("R6")

print("当前已注册节点:", list(manager.nodes.keys()))

arr_S1, arr_L4, arr_L5, arr_L6, arr_R4, arr_R5, arr_R6 = load_calibrated_filtered_arrays(
        window_size=5,
        columns=["Acc_x","Acc_y","Acc_z","Gyr_x","Gyr_y","Gyr_z","Geo_x","Geo_y","Geo_z"],
        aliases=["S1", "L4", "L5", "L6", "R4", "R5", "R6"])
# print(arr_L4.shape)
data_by_node = {
    "S1": arr_S1,
    "L4": arr_L4,
    "L5": arr_L5,
    "L6": arr_L6,
    "R4": arr_R4,
    "R5": arr_R5,
    "R6": arr_R6,
}

# =========================
# 4. 批量运行，得到四元数
# =========================
quat_dict = manager.run_batch(data_by_node)

for name, q in quat_dict.items():
    print(name, q.shape)


jac = JointAngleCalculator(manager, mount_q_dict=MOUNT_Q)
left_angles = jac.compute_left_leg_angles(
    pelvis_name="S1",
    thigh_name="L4",
    shank_name="L5",
    foot_name="L6",
    hip_axis=0,
    knee_axis=0,
    ankle_axis=0,
    remove_offset=True,
    calib_frames=50
)

right_angles = jac.compute_right_leg_angles(
    pelvis_name="S1",
    thigh_name="R4",
    shank_name="R5",
    foot_name="R6",
    hip_axis=2,
    knee_axis=0,
    ankle_axis=0,
    remove_offset=True,
    calib_frames=50
)

pelvis_angles = jac.compute_pelvis_angles(
    pelvis_name="S1",
    calib_frames=50,
    remove_offset=True
)
metrics = build_angle_metrics(
    left_hip_rad=left_angles["hip_flexion_rad"],
    right_hip_rad=right_angles["hip_flexion_rad"],
    left_knee_rad=left_angles["knee_flexion_rad"],
    right_knee_rad=right_angles["knee_flexion_rad"],
    left_ankle_rad=left_angles["ankle_flexion_rad"],
    right_ankle_rad=right_angles["ankle_flexion_rad"],

    # left_progression_rad=left_progression_rad,
    # right_progression_rad=right_progression_rad,
    #
    # left_hs_idx=left_hs_idx,
    # right_hs_idx=right_hs_idx,
    # left_to_idx=left_to_idx,
    # right_to_idx=right_to_idx,

    output_in_degrees=True
)

print(metrics)