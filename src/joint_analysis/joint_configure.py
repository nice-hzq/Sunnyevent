from matplotlib import pyplot as plt

from src.gait_analysis.event_detection import gait_to_hs_from_filtered_gyro_x
from src.imu_data.reader import load_calibrated_filtered_arrays
from src.orientation.euler_angles import quat_wxyz_to_euler_zyx, extract_flexion_angle_from_quat, wrap_to_pi
from src.orientation.quaternions import quat_to_rotmat, QuaternionManager, quat_relative, quat_normalize, quat_mul, \
    average_quaternions
from src.utils.math_utils import summarize_angle
from tests.plot_debug import plot_angle_curve
import numpy as np
# ==================================================
# 1.安装姿态补偿，暂时使用单位四元数在代替
# ==================================================
# 单位四元数
Q_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

# 足部安装补偿：绕 x 轴旋转 -90°
# Q_MOUNT_FOOT = np.array([
#     np.cos(-np.pi / 4.0),
#     np.sin(-np.pi / 4.0),
#     0.0,
#     0.0
# ], dtype=float)

MOUNT_Q = {
    "S1": Q_IDENTITY,   # 如果你的 S1 也是按 x右 y下 z前 装的，就先这样
    "L4": Q_IDENTITY,   # 左大腿
    "L5": Q_IDENTITY,   # 左小腿
    "L6": Q_IDENTITY, # 左脚
    "R4": Q_IDENTITY,   # 右大腿
    "R5": Q_IDENTITY,   # 右小腿
    "R6": Q_IDENTITY, # 右脚
}
# ==================================================
def get_corrected_segment_quat(q_sensor: np.ndarray, q_mount: np.ndarray) -> np.ndarray:
    """
    q_sensor: (N,4) 传感器姿态四元数
    q_mount : (4,)  安装补偿四元数

    返回:
        q_segment: (N,4) 体段姿态四元数
    """
    q_sensor = quat_normalize(q_sensor)
    q_mount = quat_normalize(q_mount)

    q_mount_all = np.tile(q_mount, (q_sensor.shape[0], 1))
    q_segment = quat_mul(q_sensor, q_mount_all)
    return quat_normalize(q_segment)

def remove_angle_offset(angle_rad: np.ndarray, n_calib: int = 50) -> np.ndarray:
    """
    用前 n_calib 帧数据做静态校准，但不直接取前 n_calib 帧均值，
    而是在其中寻找最稳定的一段来估计零偏。

    参数
    ----
    angle_rad : np.ndarray
        角度序列，单位 rad
    n_calib : int
        用于校准的前 n_calib 帧范围

    返回
    ----
    np.ndarray
        去除零偏后的角度序列，单位 rad
    """
    angle_rad = np.asarray(angle_rad, dtype=float).reshape(-1)
    n = len(angle_rad)

    if n == 0:
        raise ValueError("angle_rad 为空")

    n_calib = min(max(int(n_calib), 1), n)
    calib_data = angle_rad[:n_calib]

    # 内部参数：前几帧可能不稳定，先跳过一部分
    skip_ratio = 0.2          # 跳过前 20%
    window_ratio = 0.4        # 用 n_calib 的 40% 作为稳定窗口长度

    start = int(n_calib * skip_ratio)
    window_size = max(5, int(n_calib * window_ratio))

    # 如果可搜索区太短，退化成对后半段取中位数
    if n_calib - start < window_size:
        stable_seg = calib_data[start:] if start < n_calib else calib_data
        offset = np.median(stable_seg)
        return angle_rad - offset

    best_std = np.inf
    best_seg = None

    for i in range(start, n_calib - window_size + 1):
        seg = angle_rad[i:i + window_size]
        s = np.std(seg)
        if s < best_std:
            best_std = s
            best_seg = seg

    if best_seg is None:
        best_seg = calib_data[start:] if start < n_calib else calib_data

    # 用中位数比均值更稳
    offset = np.median(best_seg)

    return angle_rad - offset
# ==================================================
# 3. 关节管理类
# ==================================================
#
class JointAngleCalculator:
    def __init__(self, quat_manager, mount_q_dict=None):
        self.qm = quat_manager
        self.mount_q_dict = mount_q_dict if mount_q_dict is not None else {}

    def get_segment_quat(self, name: str) -> np.ndarray:
        """
        获取安装补偿后的体段四元数
        """
        q_sensor = self.qm.get_quat(name)
        q_mount = self.mount_q_dict.get(name, np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
        return get_corrected_segment_quat(q_sensor, q_mount)

    def get_relative_quat(self, parent_name: str, child_name: str) -> np.ndarray:
        q_parent = self.get_segment_quat(parent_name)
        q_child = self.get_segment_quat(child_name)
        return quat_relative(q_parent, q_child)

    def compute_joint_flexion(
        self,
        parent_name: str,
        child_name: str,
        *,
        flexion_axis: int = 0,
        remove_offset: bool = True,
        calib_frames: int = 50
    ) -> np.ndarray:
        q_rel = self.get_relative_quat(parent_name, child_name)
        ang = extract_flexion_angle_from_quat(
            q_rel,
            flexion_axis=flexion_axis
        )

        if remove_offset:
            ang = remove_angle_offset(ang, n_calib=calib_frames)

        return ang

    def compute_left_leg_angles(
        self,
        pelvis_name: str = "S1",
        thigh_name: str = "L4",
        shank_name: str = "L5",
        foot_name: str = "L6",
        *,
        hip_axis: int = 0,
        knee_axis: int = 0,
        ankle_axis: int = 0,
        remove_offset: bool = True,
        calib_frames: int = 50
    ) -> dict:
        hip = self.compute_joint_flexion(
            pelvis_name, thigh_name,
            flexion_axis=hip_axis,
            remove_offset=remove_offset,
            calib_frames=calib_frames
        )
        knee = self.compute_joint_flexion(
            thigh_name, shank_name,
            flexion_axis=knee_axis,
            remove_offset=remove_offset,
            calib_frames=calib_frames
        )
        ankle = self.compute_joint_flexion(
            shank_name, foot_name,
            flexion_axis=ankle_axis,
            remove_offset=remove_offset,
            calib_frames=calib_frames
        )

        return {
            "hip_flexion_rad": hip,
            "knee_flexion_rad": knee,
            "ankle_flexion_rad": ankle,
        }

    def compute_right_leg_angles(
        self,
        pelvis_name: str = "S1",
        thigh_name: str = "R4",
        shank_name: str = "R5",
        foot_name: str = "R6",
        *,
        hip_axis: int = 0,
        knee_axis: int = 0,
        ankle_axis: int = 0,
        remove_offset: bool = True,
        calib_frames: int = 50
    ) -> dict:
        hip = self.compute_joint_flexion(
            pelvis_name, thigh_name,
            flexion_axis=hip_axis,
            remove_offset=remove_offset,
            calib_frames=calib_frames
        )
        knee = self.compute_joint_flexion(
            thigh_name, shank_name,
            flexion_axis=knee_axis,
            remove_offset=remove_offset,
            calib_frames=calib_frames
        )
        ankle = self.compute_joint_flexion(
            shank_name, foot_name,
            flexion_axis=ankle_axis,
            remove_offset=remove_offset,
            calib_frames=calib_frames
        )

        return {
            "hip_flexion_rad": hip,
            "knee_flexion_rad": knee,
            "ankle_flexion_rad": ankle,
        }
    def compute_pelvis_angles(
        self,
        pelvis_name: str = "S1",
        *,
        calib_frames: int = 50,
        remove_offset: bool = True
    ) -> dict:
        """
        计算躯干角度（单位: rad）
        使用补偿后的体段四元数，相对初始静态姿态计算：
        - 左右倾斜角  -> roll_x
        - 前后倾斜角  -> pitch_y
        - 旋转角      -> yaw_z
        """

        # 这里用补偿后的体段四元数，不是原始传感器四元数
        q_seg = self.get_segment_quat(pelvis_name)   # (N, 4)

        if q_seg is None or len(q_seg) == 0:
            raise ValueError(f"节点 {pelvis_name} 没有可用四元数结果")

        n = len(q_seg)
        calib_frames = min(max(int(calib_frames), 1), n)

        # 用前 calib_frames 帧求静态参考姿态
        q_ref = average_quaternions(q_seg[:calib_frames])

        q_ref_all = np.tile(q_ref, (n, 1))

        # 当前姿态相对参考姿态
        q_rel = quat_relative(q_ref_all, q_seg)

        # 明确要求返回 rad
        euler_rad = quat_wxyz_to_euler_zyx(q_rel, degrees=False)  # [roll, pitch, yaw]

        lateral_tilt = euler_rad[:, 0]   # 左右倾斜
        forward_tilt = euler_rad[:, 1]   # 前后倾斜
        rotation     = euler_rad[:, 2]   # 旋转

        if remove_offset:
            lateral_tilt = remove_angle_offset(lateral_tilt, n_calib=calib_frames)
            forward_tilt = remove_angle_offset(forward_tilt, n_calib=calib_frames)
            rotation     = remove_angle_offset(rotation, n_calib=calib_frames)

        return {
            "pelvis_lateral_tilt_rad": lateral_tilt,
            "pelvis_forward_backward_tilt_rad": forward_tilt,
            "pelvis_rotation_rad": rotation,
        }

    def compute_trunk_angles(
            self,
            trunk_name: str = "T12",
            *,
            calib_frames: int = 50,
            remove_offset: bool = True
    ) -> dict:
        """
        计算躯干绝对角度（单位: rad）

        参数
        ----
        trunk_name : str
            躯干传感器名称，默认 "T12"
        calib_frames : int
            前多少帧用于静态参考姿态估计
        remove_offset : bool
            是否做零偏去除

        返回
        ----
        dict
            {
                "trunk_lateral_tilt_rad": ...,
                "trunk_forward_backward_tilt_rad": ...,
                "trunk_rotation_rad": ...
            }

        说明
        ----
        - 使用补偿后的体段四元数，而不是原始传感器四元数
        - 相对前 calib_frames 帧的平均静态姿态计算
        - roll  -> 左右倾斜
        - pitch -> 前后倾斜
        - yaw   -> 水平旋转
        """

        # 1) 取安装补偿后的躯干体段四元数
        q_seg = self.get_segment_quat(trunk_name)  # shape: (N, 4)

        if q_seg is None or len(q_seg) == 0:
            raise ValueError(f"节点 {trunk_name} 没有可用四元数结果")

        n = len(q_seg)
        calib_frames = min(max(int(calib_frames), 1), n)

        # 2) 用前 calib_frames 帧计算静态参考姿态
        q_ref = average_quaternions(q_seg[:calib_frames])  # shape: (4,)
        q_ref_all = np.tile(q_ref, (n, 1))  # shape: (N, 4)

        # 3) 当前姿态相对参考姿态
        q_rel = quat_relative(q_ref_all, q_seg)  # shape: (N, 4)

        # 4) 转欧拉角，单位明确用 rad
        euler_rad = quat_wxyz_to_euler_zyx(q_rel, degrees=False)  # [roll, pitch, yaw]

        lateral_tilt = euler_rad[:, 0]  # 左右倾斜
        forward_tilt = euler_rad[:, 1]  # 前后倾斜
        rotation = euler_rad[:, 2]  # 旋转

        # 5) 可选：去除零偏
        if remove_offset:
            lateral_tilt = remove_angle_offset(lateral_tilt, n_calib=calib_frames)
            forward_tilt = remove_angle_offset(forward_tilt, n_calib=calib_frames)
            rotation = remove_angle_offset(rotation, n_calib=calib_frames)

        return {
            "trunk_lateral_tilt_rad": lateral_tilt,
            "trunk_forward_backward_tilt_rad": forward_tilt,
            "trunk_rotation_rad": rotation,
        }


    def sample_angle_at_events(
            self,
            angle_array: np.ndarray,
            event_idx: np.ndarray
    ) -> np.ndarray:
        """
        在事件索引处采样角度序列
        """
        ang = np.asarray(angle_array, dtype=float)
        idx = np.asarray(event_idx, dtype=int)

        idx = idx[(idx >= 0) & (idx < len(ang))]
        if len(idx) == 0:
            return np.array([], dtype=float)

        return ang[idx]

    def compute_ankle_phase_start_angles(
            self,
            side: str,
            HS_idx: np.ndarray,
            TO_idx: np.ndarray,
            *,
            calib_frames: int = 50,
            remove_offset: bool = True,
            ankle_axis: int = 0
    ) -> dict:
        """
        计算踝关节：
        - 支撑开始角（HS）
        - 摆动开始角（TO）
        """

        side = side.lower()
        if side == "left":
            ang_dict = self.compute_left_leg_angles(
                ankle_axis=ankle_axis,
                calib_frames=calib_frames,
                remove_offset=remove_offset
            )
        elif side == "right":
            ang_dict = self.compute_right_leg_angles(
                ankle_axis=ankle_axis,
                calib_frames=calib_frames,
                remove_offset=remove_offset
            )
        else:
            raise ValueError("side must be 'left' or 'right'")

        ankle_ang = ang_dict["ankle_flexion_rad"]

        out = self.compute_phase_start_angles(
            angle_array=ankle_ang,
            HS_idx=HS_idx,
            TO_idx=TO_idx
        )

        return {
            "ankle_stance_start_angles_rad": out["stance_start_angles"],
            "ankle_swing_start_angles_rad": out["swing_start_angles"],
            "ankle_stance_start_mean_rad": out["stance_start_mean"],
            "ankle_swing_start_mean_rad": out["swing_start_mean"],
        }

    def compute_phase_start_angles(
            self,
            angle_array: np.ndarray,
            HS_idx: np.ndarray,
            TO_idx: np.ndarray
    ) -> dict:
        """
        计算：
        - 支撑开始角：HS时刻角度
        - 摆动开始角：TO时刻角度

        返回单位与输入 angle_array 一致（通常 rad）
        """
        stance_start_angles = self.sample_angle_at_events(angle_array, HS_idx)
        swing_start_angles = self.sample_angle_at_events(angle_array, TO_idx)

        return {
            "stance_start_angles": stance_start_angles,
            "swing_start_angles": swing_start_angles,
            "stance_start_mean": float(np.mean(stance_start_angles)) if len(stance_start_angles) > 0 else 0.0,
            "swing_start_mean": float(np.mean(swing_start_angles)) if len(swing_start_angles) > 0 else 0.0,
        }

    def compute_left_foot_progression_angle(
            self,
            foot_name: str = "L6",
            *,
            calib_frames: int = 50,
            remove_offset: bool = True
    ) -> dict:
        return self.compute_foot_progression_angle_simple(
            foot_name=foot_name,
            calib_frames=calib_frames,
            remove_offset=remove_offset
        )
    def compute_right_foot_progression_angle(
            self,
            foot_name: str = "R6",
            *,
            calib_frames: int = 50,
            remove_offset: bool = True
    ) -> dict:
        return self.compute_foot_progression_angle_simple(
            foot_name=foot_name,
            calib_frames=calib_frames,
            remove_offset=remove_offset
        )

    def compute_foot_progression_angle_simple(
            self,
            foot_name: str,
            *,
            calib_frames: int = 50,
            remove_offset: bool = True
    ) -> dict:
        """
        简单版足偏角：
        使用足段四元数相对初始参考姿态的 yaw 作为足偏角近似。
        单位 rad
        """
        q_seg = self.get_segment_quat(foot_name)

        if q_seg is None or len(q_seg) == 0:
            raise ValueError(f"节点 {foot_name} 没有可用四元数结果")

        n = len(q_seg)
        calib_frames = min(max(int(calib_frames), 1), n)

        q_ref = average_quaternions(q_seg[:calib_frames])
        q_ref_all = np.tile(q_ref, (n, 1))

        q_rel = quat_relative(q_ref_all, q_seg)

        euler_rad = quat_wxyz_to_euler_zyx(q_rel, degrees=False)
        yaw = euler_rad[:, 2]

        if remove_offset:
            yaw = remove_angle_offset(yaw, n_calib=calib_frames)

        return {
            "foot_progression_angle_rad": yaw,
            "foot_progression_angle_mean_rad": float(np.mean(yaw)) if len(yaw) > 0 else 0.0
        }

    import numpy as np
    import matplotlib.pyplot as plt




# ==================================================



#
# manager = QuaternionManager(fs=100)
# # 2. 注册节点
# manager.add_node("S1")
# manager.add_node("L4")
# manager.add_node("L5")
# manager.add_node("L6")
#
# print("当前已注册节点:", list(manager.nodes.keys()))
#
# # 3. 准备每个节点的数据
# # 这里只是示例，实际换成你自己的 IMU 数据
# N = 1000
# imu_S1 = np.random.randn(N, 9)
# imu_L4 = np.random.randn(N, 9)
# imu_L5 = np.random.randn(N, 9)
# imu_L6 = np.random.randn(N, 9)
#
# data_by_node = {
#     "S1": imu_S1,
#     "L4": imu_L4,
#     "L5": imu_L5,
#     "L6": imu_L6,
# }
#
# # 4. 批量运行，得到四元数
# quat_dict = manager.run_batch(data_by_node)
#
# for name, q in quat_dict.items():
#     print(name, q.shape)
#
# # 5. 计算左腿髋膝踝角度
# jac = JointAngleCalculator(manager)
#
# left_angles = jac.compute_left_leg_angles(
#     pelvis_name="S1",
#     thigh_name="L4",
#     shank_name="L5",
#     foot_name="L6",
#     hip_axis=0,
#     knee_axis=0,
#     ankle_axis=0,
# )
#
# print("髋角前5帧:", left_angles["hip_flexion_deg"][:5])
# print("膝角前5帧:", left_angles["knee_flexion_deg"][:5])
# print("踝角前5帧:", left_angles["ankle_flexion_deg"][:5])


import numpy as np

# ==================================================
# 1. 创建 QuaternionManager
# ==================================================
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

# ==================================================
# 3. 准备每个节点的数据
# ==================================================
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

# ===========================================================================
# 5. 计算左腿髋膝踝角度
# ===========================================================================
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

# ===========================================================================
# 5. 开始支撑，足偏角
# ===========================================================================

res_gyro =  gait_to_hs_from_filtered_gyro_x(

    left_gyr_x   = arr_L6[:, 3],   # 左脚 Gyr_x
    right_gyr_x  = arr_R6[:, 3],   # 右脚 Gyr_x
    fs=100,
    input_unit='deg',
    return_debug=True
)
left_HS = res_gyro["left"]["HS_idx"]
left_TO = res_gyro["left"]["TO_idx"]
right_HS = res_gyro["right"]["HS_idx"]
right_TO = res_gyro["right"]["TO_idx"]

# 3. 左右踝：支撑开始角、摆动开始角
left_ankle_phase = jac.compute_ankle_phase_start_angles(
    side="left",
    HS_idx=left_HS,
    TO_idx=left_TO,
    calib_frames=50,
    remove_offset=True,
    ankle_axis=0
)

right_ankle_phase = jac.compute_ankle_phase_start_angles(
    side="right",
    HS_idx=right_HS,
    TO_idx=right_TO,
    calib_frames=50,
    remove_offset=True,
    ankle_axis=0
)

# 4. 左右足偏角
left_fpa = jac.compute_left_foot_progression_angle(
    foot_name="L6",
    calib_frames=50,
    remove_offset=True
)

right_fpa = jac.compute_right_foot_progression_angle(
    foot_name="R6",
    calib_frames=50,
    remove_offset=True
)

# ===========================================================================
# 6. 输出髋膝踝角度以及骨盆角度
# ===========================================================================
#
#
# print("左髋 raw:", np.min(left_angles["hip_flexion_rad"]), np.max(left_angles["hip_flexion_rad"]))
# print("左膝 raw:", np.min(left_angles["knee_flexion_rad"]), np.max(left_angles["knee_flexion_rad"]))
# print("左踝 raw:", np.min(left_angles["ankle_flexion_rad"]), np.max(left_angles["ankle_flexion_rad"]))
# #
# print("骨盆左右 raw:", np.min(pelvis_angles["pelvis_lateral_tilt_rad"]), np.max(pelvis_angles["pelvis_lateral_tilt_rad"]))
# print("骨盆前后 raw:", np.min(pelvis_angles["pelvis_forward_backward_tilt_rad"]), np.max(pelvis_angles["pelvis_forward_backward_tilt_rad"]))
# print("骨盆旋转 raw:", np.min(pelvis_angles["pelvis_rotation_rad"]), np.max(pelvis_angles["pelvis_rotation_rad"]))
#
# q_rel_knee = jac.get_relative_quat("L4", "L5")
# euler_knee = quat_wxyz_to_euler_zyx(q_rel_knee)
#
# print("knee euler axis0:", np.min(euler_knee[:, 0]), np.max(euler_knee[:, 0]))
# print("knee euler axis1:", np.min(euler_knee[:, 1]), np.max(euler_knee[:, 1]))
# print("knee euler axis2:", np.min(euler_knee[:, 2]), np.max(euler_knee[:, 2]))

#
# =========================
# 7.绘制髋膝踝角度
# # =========================
# plot_angle_curve(left_angles["hip_flexion_rad"], fs=100, title="Left Hip",unit="rad", ylim=None)
# plot_angle_curve(left_angles["knee_flexion_rad"], fs=100, title="Left Knee",unit="rad", ylim=None)
# plot_angle_curve(left_angles["ankle_flexion_rad"], fs=100, title="Left Ankle",unit="rad", ylim=None)
#
# #
# plot_angle_curve(right_angles["hip_flexion_rad"], fs=100, title="Left Hip",unit="rad", ylim=None)
# plot_angle_curve(right_angles["knee_flexion_rad"], fs=100, title="Left Knee",unit="rad", ylim=None)
# plot_angle_curve(right_angles["ankle_flexion_rad"], fs=100, title="Left Ankle",unit="rad", ylim=None)
# # # #
# plot_angle_curve(pelvis_angles["pelvis_lateral_tilt_rad"], fs=100, title="pelvis Lateral Tilt",unit="rad", ylim=None)
# plot_angle_curve(pelvis_angles["pelvis_forward_backward_tilt_rad"], fs=100, title="pelvis Forward/Backward Tilt",unit="rad", ylim=None)
# plot_angle_curve(pelvis_angles["pelvis_rotation_rad"], fs=100, title="pelvis Rotation",unit="rad", ylim=None)
# =========================
# 7. 只输出最大值最小值
# =========================
# import numpy as np
#
# summary_results = [
#     summarize_angle(left_angles["hip_flexion_rad"], "左髋屈伸角"),
#     summarize_angle(left_angles["knee_flexion_rad"], "左膝屈伸角"),
#     summarize_angle(left_angles["ankle_flexion_rad"], "左踝屈伸角"),
#
#     summarize_angle(right_angles["hip_flexion_rad"], "右髋屈伸角"),
#     summarize_angle(right_angles["knee_flexion_rad"], "右膝屈伸角"),
#     summarize_angle(right_angles["ankle_flexion_rad"], "右踝屈伸角"),
#
#     summarize_angle(pelvis_angles["pelvis_lateral_tilt_rad"], "骨盆左右倾斜角"),
#     summarize_angle(pelvis_angles["pelvis_forward_backward_tilt_rad"], "骨盆前后倾斜角"),
#     summarize_angle(pelvis_angles["pelvis_rotation_rad"], "骨盆旋转角"),
# ]
#
# print("\n===== 角度统计结果 =====")
# for item in summary_results:
#     min_rad = item["min_rad"]
#     max_rad = item["max_rad"]
#     min_deg = np.rad2deg(min_rad)
#     max_deg = np.rad2deg(max_rad)
#
#     print(
#         f"{item['name']}: "
#         f"最小值 = {min_rad:.4f} rad ({min_deg:.2f} deg), "
#         f"最大值 = {max_rad:.4f} rad ({max_deg:.2f} deg)"
#     )


# import numpy as np
# ====================================================================================================
# 5. 输出支撑开始角均值以及绘图
# ====================================================================================================
# 5. 输出
print("========== 左脚 ==========")
print("左踝 支撑开始角均值(rad):", left_ankle_phase["ankle_stance_start_mean_rad"])
print("左踝 摆动开始角均值(rad):", left_ankle_phase["ankle_swing_start_mean_rad"])
print("左足偏角均值(rad):", left_fpa["foot_progression_angle_mean_rad"])

print("========== 右脚 ==========")
print("右踝 支撑开始角均值(rad):", right_ankle_phase["ankle_stance_start_mean_rad"])
print("右踝 摆动开始角均值(rad):", right_ankle_phase["ankle_swing_start_mean_rad"])
print("右足偏角均值(rad):", right_fpa["foot_progression_angle_mean_rad"])

print("========== 转成角度 ==========")
print("左踝 支撑开始角均值(deg):", np.degrees(left_ankle_phase["ankle_stance_start_mean_rad"]))
print("左踝 摆动开始角均值(deg):", np.degrees(left_ankle_phase["ankle_swing_start_mean_rad"]))
print("左足偏角均值(deg):", np.degrees(left_fpa["foot_progression_angle_mean_rad"]))

print("右踝 支撑开始角均值(deg):", np.degrees(right_ankle_phase["ankle_stance_start_mean_rad"]))
print("右踝 摆动开始角均值(deg):", np.degrees(right_ankle_phase["ankle_swing_start_mean_rad"]))
print("右足偏角均值(deg):", np.degrees(right_fpa["foot_progression_angle_mean_rad"]))

import numpy as np
import matplotlib.pyplot as plt

def plot_ankle_and_fpa_with_events(
    jac,
    res_gyro,
    fs=100,
    ankle_axis=0,
    calib_frames=50,
    remove_offset=True
):
    """
    绘制：
    1) 左踝角 + HS/TO事件
    2) 右踝角 + HS/TO事件
    3) 左足偏角
    4) 右足偏角
    """

    # =========================
    # 1. 取事件
    # =========================
    left_HS = np.asarray(res_gyro["left"]["HS_idx"], dtype=int)
    left_TO = np.asarray(res_gyro["left"]["TO_idx"], dtype=int)
    right_HS = np.asarray(res_gyro["right"]["HS_idx"], dtype=int)
    right_TO = np.asarray(res_gyro["right"]["TO_idx"], dtype=int)

    # =========================
    # 2. 取左右踝角曲线
    # =========================
    left_leg = jac.compute_left_leg_angles(
        ankle_axis=ankle_axis,
        calib_frames=calib_frames,
        remove_offset=remove_offset
    )
    right_leg = jac.compute_right_leg_angles(
        ankle_axis=ankle_axis,
        calib_frames=calib_frames,
        remove_offset=remove_offset
    )

    left_ankle_rad = np.asarray(left_leg["ankle_flexion_rad"], dtype=float)
    right_ankle_rad = np.asarray(right_leg["ankle_flexion_rad"], dtype=float)

    left_ankle_deg = np.degrees(left_ankle_rad)
    right_ankle_deg = np.degrees(right_ankle_rad)

    # =========================
    # 3. 取左右足偏角曲线
    # =========================
    left_fpa = jac.compute_left_foot_progression_angle(
        foot_name="L6",
        calib_frames=calib_frames,
        remove_offset=remove_offset
    )
    right_fpa = jac.compute_right_foot_progression_angle(
        foot_name="R6",
        calib_frames=calib_frames,
        remove_offset=remove_offset
    )

    left_fpa_deg = np.degrees(np.asarray(left_fpa["foot_progression_angle_rad"], dtype=float))
    right_fpa_deg = np.degrees(np.asarray(right_fpa["foot_progression_angle_rad"], dtype=float))

    # =========================
    # 4. 支撑开始角 / 摆动开始角均值
    # =========================
    left_ankle_phase = jac.compute_ankle_phase_start_angles(
        side="left",
        HS_idx=left_HS,
        TO_idx=left_TO,
        calib_frames=calib_frames,
        remove_offset=remove_offset,
        ankle_axis=ankle_axis
    )
    right_ankle_phase = jac.compute_ankle_phase_start_angles(
        side="right",
        HS_idx=right_HS,
        TO_idx=right_TO,
        calib_frames=calib_frames,
        remove_offset=remove_offset,
        ankle_axis=ankle_axis
    )

    left_stance_mean = np.degrees(left_ankle_phase["ankle_stance_start_mean_rad"])
    left_swing_mean = np.degrees(left_ankle_phase["ankle_swing_start_mean_rad"])
    right_stance_mean = np.degrees(right_ankle_phase["ankle_stance_start_mean_rad"])
    right_swing_mean = np.degrees(right_ankle_phase["ankle_swing_start_mean_rad"])

    left_fpa_mean = np.degrees(left_fpa["foot_progression_angle_mean_rad"])
    right_fpa_mean = np.degrees(right_fpa["foot_progression_angle_mean_rad"])

    # =========================
    # 5. 时间轴
    # =========================
    t_left = np.arange(len(left_ankle_deg)) / fs
    t_right = np.arange(len(right_ankle_deg)) / fs
    t_fpa_left = np.arange(len(left_fpa_deg)) / fs
    t_fpa_right = np.arange(len(right_fpa_deg)) / fs

    # =========================
    # 6. 画图
    # =========================
    plt.figure(figsize=(14, 10))

    # ---- 左踝角 ----
    plt.subplot(4, 1, 1)
    plt.plot(t_left, left_ankle_deg, label="Left ankle angle (deg)")
    if len(left_HS) > 0:
        valid_hs = left_HS[left_HS < len(left_ankle_deg)]
        plt.scatter(valid_hs / fs, left_ankle_deg[valid_hs], marker='o', label="Left HS")
    if len(left_TO) > 0:
        valid_to = left_TO[left_TO < len(left_ankle_deg)]
        plt.scatter(valid_to / fs, left_ankle_deg[valid_to], marker='x', label="Left TO")
    plt.title(f"Left ankle angle | stance start mean={left_stance_mean:.2f} deg, swing start mean={left_swing_mean:.2f} deg")
    plt.ylabel("Angle (deg)")
    plt.legend()
    plt.grid(True)

    # ---- 右踝角 ----
    plt.subplot(4, 1, 2)
    plt.plot(t_right, right_ankle_deg, label="Right ankle angle (deg)")
    if len(right_HS) > 0:
        valid_hs = right_HS[right_HS < len(right_ankle_deg)]
        plt.scatter(valid_hs / fs, right_ankle_deg[valid_hs], marker='o', label="Right HS")
    if len(right_TO) > 0:
        valid_to = right_TO[right_TO < len(right_ankle_deg)]
        plt.scatter(valid_to / fs, right_ankle_deg[valid_to], marker='x', label="Right TO")
    plt.title(f"Right ankle angle | stance start mean={right_stance_mean:.2f} deg, swing start mean={right_swing_mean:.2f} deg")
    plt.ylabel("Angle (deg)")
    plt.legend()
    plt.grid(True)

    # ---- 左足偏角 ----
    plt.subplot(4, 1, 3)
    plt.plot(t_fpa_left, left_fpa_deg, label="Left foot progression angle (deg)")
    plt.title(f"Left foot progression angle | mean={left_fpa_mean:.2f} deg")
    plt.ylabel("Angle (deg)")
    plt.legend()
    plt.grid(True)

    # ---- 右足偏角 ----
    plt.subplot(4, 1, 4)
    plt.plot(t_fpa_right, right_fpa_deg, label="Right foot progression angle (deg)")
    plt.title(f"Right foot progression angle | mean={right_fpa_mean:.2f} deg")
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (deg)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


plot_ankle_and_fpa_with_events(
    jac=jac,
    res_gyro=res_gyro,
    fs=100,
    ankle_axis=0,
    calib_frames=50,
    remove_offset=True
)


