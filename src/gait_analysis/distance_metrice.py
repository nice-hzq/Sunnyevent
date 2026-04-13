
import numpy as np

from src.gait_analysis.event_detection import gait_to_hs_from_filtered_gyro_x_for_distance, \
    gait_to_hs_from_filtered_gyro_x
from src.gait_analysis.gait_distance_new import zupt_mask_from_hs_to, zupt_integrate_position
from src.imu_data.reader import load_calibrated_filtered_arrays
from src.orientation.quaternions import QuaternionManager, MahonyOrientationNode, rotate_acc_to_world, \
    remove_gravity_and_static_bias


# =========================================================
# 一些小工具函数
# =========================================================
def _safe_mean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if x.size > 0 else None

def _safe_sum(x):
    x = np.asarray(x, dtype=float)
    return float(np.nansum(x)) if x.size > 0 else 0.0

def _next_event_pairs(start_idx, end_idx, fs, min_s=0.2, max_s=2.0):
    """
    对每个 start_idx 找后面最近的一个 end_idx，返回时长数组和索引对
    """
    start_idx = np.asarray(start_idx, dtype=int)
    end_idx = np.asarray(end_idx, dtype=int)

    vals = []
    pairs = []
    for s in start_idx:
        future = end_idx[end_idx > s]
        if len(future) == 0:
            continue
        e = int(future[0])
        dt = (e - s) / fs
        if min_s <= dt <= max_s:
            vals.append(dt)
            pairs.append((int(s), e))
    return np.asarray(vals, dtype=float), pairs


def stride_lengths_from_HS(pos_world, HS_idx, fs, plane_axes=(0, 1), min_step_s=0.50, max_step_s=2.00):
    HS = np.sort(np.asarray(HS_idx, int))
    pos = np.asarray(pos_world, float)

    out = []
    pairs = []
    for k in range(len(HS) - 1):
        i0, i1 = int(HS[k]), int(HS[k + 1])
        cyc = (i1 - i0) / fs
        if not (min_step_s <= cyc <= max_step_s):
            continue
        p0 = pos[i0, list(plane_axes)]
        p1 = pos[i1, list(plane_axes)]
        out.append(float(np.linalg.norm(p1 - p0)))
        pairs.append((i0, i1))
    return np.asarray(out, float), pairs


def step_lengths_TO_to_next_HS(pos_world, TO_idx, HS_idx, fs, plane_axes=(0, 1), min_step_s=0.20, max_step_s=2.00):
    TO = np.asarray(TO_idx, int)
    HS = np.asarray(HS_idx, int)
    pos = np.asarray(pos_world, float)

    out = []
    pairs = []
    for to in TO:
        future_hs = HS[HS > to]
        if len(future_hs) == 0:
            continue
        hs = int(future_hs[0])
        dt = (hs - to) / fs
        if not (min_step_s <= dt <= max_step_s):
            continue

        p0 = pos[to, list(plane_axes)]
        p1 = pos[hs, list(plane_axes)]
        out.append(float(np.linalg.norm(p1 - p0)))
        pairs.append((int(to), hs))
    return np.asarray(out, float), pairs


def foot_lift_heights_from_TO_HS(pos_world, TO_idx, HS_idx, v_axis=2, fs=100, min_s=0.20, max_s=2.00):
    """
    每个摆动期 TO -> next HS 内，求竖直方向最大抬升高度
    高度定义：max(pos[to:hs, v_axis] - pos[to, v_axis])
    """
    TO = np.asarray(TO_idx, int)
    HS = np.asarray(HS_idx, int)
    pos = np.asarray(pos_world, float)

    heights = []
    pairs = []
    for to in TO:
        future_hs = HS[HS > to]
        if len(future_hs) == 0:
            continue
        hs = int(future_hs[0])
        dt = (hs - to) / fs
        if not (min_s <= dt <= max_s):
            continue

        seg = pos[to:hs + 1, v_axis]
        if len(seg) < 2:
            continue
        h = float(np.max(seg - seg[0]))
        heights.append(h)
        pairs.append((int(to), hs))

    return np.asarray(heights, dtype=float), pairs


def step_width_from_alternating_HS(pos_L, hs_L, pos_R, hs_R, ml_axis=0, fs=100, min_s=0.20, max_s=2.00):
    """
    用相邻异侧 HS 的横向距离估计 step width
    做法：
    - 把左右 HS 合并排序
    - 只保留 L-R 或 R-L 的相邻足跟着地事件
    - 在各自 HS 时刻取对应足的位置
    - step width = |x_L - x_R| (ML方向绝对差)
    """
    hs_L = np.asarray(hs_L, dtype=int)
    hs_R = np.asarray(hs_R, dtype=int)

    events = []
    for i in hs_L:
        events.append(("L", int(i)))
    for i in hs_R:
        events.append(("R", int(i)))
    events = sorted(events, key=lambda x: x[1])

    widths = []
    pairs = []

    for k in range(len(events) - 1):
        side0, t0 = events[k]
        side1, t1 = events[k + 1]

        if side0 == side1:
            continue

        dt = (t1 - t0) / fs
        if not (min_s <= dt <= max_s):
            continue

        if side0 == "L":
            xL = float(pos_L[t0, ml_axis])
            xR = float(pos_R[t1, ml_axis])
            w = abs(xL - xR)
        else:
            xR = float(pos_R[t0, ml_axis])
            xL = float(pos_L[t1, ml_axis])
            w = abs(xL - xR)

        widths.append(w)
        pairs.append(((side0, t0), (side1, t1)))

    return np.asarray(widths, dtype=float), pairs

import numpy as np
import copy

def _avg_scalar(v1, v2):
    if v1 is None and v2 is None:
        return None
    if v1 is None:
        return float(v2)
    if v2 is None:
        return float(v1)
    return (float(v1) + float(v2)) / 2.0


def _avg_list(lst1, lst2):
    """
    两个列表逐元素平均。
    如果长度不同，取较短长度部分平均。
    """
    if lst1 is None and lst2 is None:
        return []
    if lst1 is None:
        return copy.deepcopy(lst2)
    if lst2 is None:
        return copy.deepcopy(lst1)

    n = min(len(lst1), len(lst2))
    out = []
    for i in range(n):
        out.append(_avg_scalar(lst1[i], lst2[i]))
    return out


def average_metrics_same_format(metrics_big, metrics_small):
    """
    保持和原始 metrics 完全一致的输出格式：
    {
        'stepWidth': ...,
        'walkingSpeed': {'left': ..., 'right': ...},
        'walkingDistance': ...,
        'stepLength': {'left': ..., 'right': ...},
        'stepLengthDeviation': ...,
        'strideLength': ...,
        'footLiftHeight': {'left': ..., 'right': ...},
        '_debug': {...}
    }
    """

    avg_metrics = {
        "stepWidth": _avg_scalar(
            metrics_big.get("stepWidth"),
            metrics_small.get("stepWidth")
        ),

        "walkingSpeed": {
            "left": _avg_scalar(
                metrics_big.get("walkingSpeed", {}).get("left"),
                metrics_small.get("walkingSpeed", {}).get("left")
            ),
            "right": _avg_scalar(
                metrics_big.get("walkingSpeed", {}).get("right"),
                metrics_small.get("walkingSpeed", {}).get("right")
            ),
        },

        "walkingDistance": _avg_scalar(
            metrics_big.get("walkingDistance"),
            metrics_small.get("walkingDistance")
        ),

        "stepLength": {
            "left": _avg_scalar(
                metrics_big.get("stepLength", {}).get("left"),
                metrics_small.get("stepLength", {}).get("left")
            ),
            "right": _avg_scalar(
                metrics_big.get("stepLength", {}).get("right"),
                metrics_small.get("stepLength", {}).get("right")
            ),
        },

        "stepLengthDeviation": _avg_scalar(
            metrics_big.get("stepLengthDeviation"),
            metrics_small.get("stepLengthDeviation")
        ),

        "strideLength": _avg_scalar(
            metrics_big.get("strideLength"),
            metrics_small.get("strideLength")
        ),

        "footLiftHeight": {
            "left": _avg_scalar(
                metrics_big.get("footLiftHeight", {}).get("left"),
                metrics_small.get("footLiftHeight", {}).get("left")
            ),
            "right": _avg_scalar(
                metrics_big.get("footLiftHeight", {}).get("right"),
                metrics_small.get("footLiftHeight", {}).get("right")
            ),
        },

        "_debug": {
            "stride_L_all": _avg_list(
                metrics_big.get("_debug", {}).get("stride_L_all"),
                metrics_small.get("_debug", {}).get("stride_L_all")
            ),
            "stride_R_all": _avg_list(
                metrics_big.get("_debug", {}).get("stride_R_all"),
                metrics_small.get("_debug", {}).get("stride_R_all")
            ),
            "step_L_all": _avg_list(
                metrics_big.get("_debug", {}).get("step_L_all"),
                metrics_small.get("_debug", {}).get("step_L_all")
            ),
            "step_R_all": _avg_list(
                metrics_big.get("_debug", {}).get("step_R_all"),
                metrics_small.get("_debug", {}).get("step_R_all")
            ),
            "step_widths_all": _avg_list(
                metrics_big.get("_debug", {}).get("step_widths_all"),
                metrics_small.get("_debug", {}).get("step_widths_all")
            ),
            "lift_L_all": _avg_list(
                metrics_big.get("_debug", {}).get("lift_L_all"),
                metrics_small.get("_debug", {}).get("lift_L_all")
            ),
            "lift_R_all": _avg_list(
                metrics_big.get("_debug", {}).get("lift_R_all"),
                metrics_small.get("_debug", {}).get("lift_R_all")
            ),
            "walk_dist_L": _avg_scalar(
                metrics_big.get("_debug", {}).get("walk_dist_L"),
                metrics_small.get("_debug", {}).get("walk_dist_L")
            ),
            "walk_dist_R": _avg_scalar(
                metrics_big.get("_debug", {}).get("walk_dist_R"),
                metrics_small.get("_debug", {}).get("walk_dist_R")
            ),
        }
    }

    return avg_metrics
# =========================================================
# 主函数：直接基于 pos_L / pos_R + res_gyro 计算空间参数
# =========================================================
def compute_spatial_gait_metrics(
    pos_L,
    pos_R,
    res_gyro,
    fs=100,
    plane_axes=(0, 1),   # 水平面，默认 x-y
    ml_axis=0,           # 左右方向
    v_axis=2             # 竖直方向
):
    left = res_gyro["left"]
    right = res_gyro["right"]

    # -----------------------------
    # 1) stride length
    # -----------------------------
    stride_L, stride_pairs_L = stride_lengths_from_HS(
        pos_L, left["HS_idx"], fs=fs, plane_axes=plane_axes
    )
    stride_R, stride_pairs_R = stride_lengths_from_HS(
        pos_R, right["HS_idx"], fs=fs, plane_axes=plane_axes
    )

    stride_length_left = _safe_mean(stride_L)
    stride_length_right = _safe_mean(stride_R)
    stride_length = _safe_mean([x for x in [stride_length_left, stride_length_right] if x is not None])

    # -----------------------------
    # 2) step length
    # -----------------------------
    step_L, step_pairs_L = step_lengths_TO_to_next_HS(
        pos_L, left["TO_idx"], left["HS_idx"], fs=fs, plane_axes=plane_axes
    )
    step_R, step_pairs_R = step_lengths_TO_to_next_HS(
        pos_R, right["TO_idx"], right["HS_idx"], fs=fs, plane_axes=plane_axes
    )

    step_length_left = _safe_mean(step_L)
    step_length_right = _safe_mean(step_R)
    step_length_deviation = (
        abs(step_length_left - step_length_right)
        if (step_length_left is not None and step_length_right is not None)
        else None
    )

    # -----------------------------
    # 3) walking distance
    # -----------------------------
    walk_dist_L = _safe_sum(step_L)
    walk_dist_R = _safe_sum(step_R)
    walking_distance = (walk_dist_L + walk_dist_R) / 2.0

    # -----------------------------
    # 4) walking speed
    # -----------------------------
    # 这里用总步长 / 总步时间
    step_time_left_arr, _ = _next_event_pairs(
        left["TO_idx"], left["HS_idx"], fs=fs, min_s=0.20, max_s=2.00
    )
    step_time_right_arr, _ = _next_event_pairs(
        right["TO_idx"], right["HS_idx"], fs=fs, min_s=0.20, max_s=2.00
    )

    total_time_left = _safe_sum(step_time_left_arr)
    total_time_right = _safe_sum(step_time_right_arr)

    walking_speed_left = (walk_dist_L / total_time_left) if total_time_left > 0 else None
    walking_speed_right = (walk_dist_R / total_time_right) if total_time_right > 0 else None

    # -----------------------------
    # 5) step width
    # -----------------------------
    step_widths, step_width_pairs = step_width_from_alternating_HS(
        pos_L, left["HS_idx"],
        pos_R, right["HS_idx"],
        ml_axis=ml_axis,
        fs=fs
    )
    step_width = _safe_mean(step_widths)

    # -----------------------------
    # 6) foot lift height
    # -----------------------------
    lift_L, lift_pairs_L = foot_lift_heights_from_TO_HS(
        pos_L, left["TO_idx"], left["HS_idx"], v_axis=v_axis, fs=fs
    )
    lift_R, lift_pairs_R = foot_lift_heights_from_TO_HS(
        pos_R, right["TO_idx"], right["HS_idx"], v_axis=v_axis, fs=fs
    )

    foot_lift_height_left = _safe_mean(lift_L)
    foot_lift_height_right = _safe_mean(lift_R)

    # -----------------------------
    # 7) 输出
    # -----------------------------
    metrics = {
        "stepWidth": step_width,
        "walkingSpeed": {
            "left": walking_speed_left,
            "right": walking_speed_right,
        },
        "walkingDistance": walking_distance,
        "stepLength": {
            "left": step_length_left,
            "right": step_length_right,
        },
        "stepLengthDeviation": step_length_deviation,
        "strideLength": stride_length,
        "footLiftHeight": {
            "left": foot_lift_height_left,
            "right": foot_lift_height_right,
        },

        # 可选调试输出
        "_debug": {
            "stride_L_all": stride_L.tolist(),
            "stride_R_all": stride_R.tolist(),
            "step_L_all": step_L.tolist(),
            "step_R_all": step_R.tolist(),
            "step_widths_all": step_widths.tolist(),
            "lift_L_all": lift_L.tolist(),
            "lift_R_all": lift_R.tolist(),
            "walk_dist_L": walk_dist_L,
            "walk_dist_R": walk_dist_R,
        }
    }
    return metrics
def run_spatial_pipeline_from_arrays(arr2, arr3, res_gyro, fs=100):
    """
    arr2: 右脚 IMU 9轴
    arr3: 左脚 IMU 9轴
    res_gyro: 事件检测结果，包含 left/right 的 HS_idx, TO_idx 等
    """

    # =====================================================
    # 1) 左右脚四元数
    # =====================================================
    mgr = QuaternionManager(fs=fs)

    node_R = MahonyOrientationNode(
        name="R_foot",
        fs=fs,
        use_mag=False,
        acc_unit="g",
        gyr_unit="deg",
        kp=0.8,
        ki=1e-5,
    )
    node_R.init_from_static(
        imu9=arr2,
        n_first=200,
        n_init=400,
        estimate_gyro_bias=False,
    )
    mgr.add_existing_node(node_R)
    Q_R = mgr.run_batch({"R_foot": arr2})
    quat_R_wxyz = Q_R["R_foot"]

    node_L = MahonyOrientationNode(
        name="L_foot",
        fs=fs,
        use_mag=False,
        acc_unit="g",
        gyr_unit="deg",
        kp=0.8,
        ki=1e-5,
    )
    node_L.init_from_static(
        imu9=arr3,
        n_first=100,
        n_init=400,
        estimate_gyro_bias=False,
    )
    mgr.add_existing_node(node_L)
    Q_L = mgr.run_batch({"L_foot": arr3})
    quat_L_wxyz = Q_L["L_foot"]

    # =====================================================
    # 2) 转世界系并去重力
    # =====================================================
    acc_world_L = rotate_acc_to_world(
        acc_s=arr3[:, 0:3],
        quat_wxyz=quat_L_wxyz,
        direction="world<-sensor",
        acc_unit="g",
    )
    acc_lin_L, g_vec_L, bias_L = remove_gravity_and_static_bias(
        acc_world_L,
        fs=fs,
        n_init=200,
    )

    acc_world_R = rotate_acc_to_world(
        acc_s=arr2[:, 0:3],
        quat_wxyz=quat_R_wxyz,
        direction="world<-sensor",
        acc_unit="g",
    )
    acc_lin_R, g_vec_R, bias_R = remove_gravity_and_static_bias(
        acc_world_R,
        fs=fs,
        n_init=200,
    )

    # =====================================================
    # 3) ZUPT 积分得到速度、位置
    # =====================================================
    left = res_gyro["left"]
    right = res_gyro["right"]

    zupt_L = zupt_mask_from_hs_to(
        n=len(acc_lin_L),
        HS_idx=left["HS_idx"],
        TO_idx=left["TO_idx"],
        fs=fs,
        min_stance_s=0.25,
        max_stance_s=1.8,
        pad_s=0.02,
    )
    vel_L, pos_L = zupt_integrate_position(
        acc_lin_L,
        fs=fs,
        zupt_mask=zupt_L,
    )

    zupt_R = zupt_mask_from_hs_to(
        n=len(acc_lin_R),
        HS_idx=right["HS_idx"],
        TO_idx=right["TO_idx"],
        fs=fs,
        min_stance_s=0.25,
        max_stance_s=1.8,
        pad_s=0.02,
    )
    vel_R, pos_R = zupt_integrate_position(
        acc_lin_R,
        fs=fs,
        zupt_mask=zupt_R,
    )

    # =====================================================
    # 4) 计算空间参数
    # =====================================================
    metrics = compute_spatial_gait_metrics(
        pos_L=pos_L,
        pos_R=pos_R,
        res_gyro=res_gyro,
        fs=fs,
        plane_axes=(0, 1),  # 默认水平面
        ml_axis=0,
        v_axis=2
    )

    return {
        "metrics": metrics,
        "pos_L": pos_L,
        "pos_R": pos_R,
        "vel_L": vel_L,
        "vel_R": vel_R,
        "quat_L_wxyz": quat_L_wxyz,
        "quat_R_wxyz": quat_R_wxyz,
    }


#
#
# arr1, arr2, arr3 = load_calibrated_filtered_arrays(
#     window_size=5,
#     columns=["Acc_x","Acc_y","Acc_z","Gyr_x","Gyr_y","Gyr_z","Geo_x","Geo_y","Geo_z"],
#     aliases=["S1", "R6", "L6"]
# )
# res_gyro =  gait_to_hs_from_filtered_gyro_x_for_distance(
#
#     left_gyr_x   = arr3[:, 3],   # 左脚 Gyr_x
#     right_gyr_x  = arr2[:, 3],   # 右脚 Gyr_x
#     fs=100,
#     input_unit='deg',
#     return_debug=True
# )
#
# result = run_spatial_pipeline_from_arrays(arr2, arr3, res_gyro, fs=100)
# print(result["metrics"])


def run_dual_detector_spatial_average_pipeline(arr2, arr3, fs=100):
    # ==============================
    # 1) 偏大版本
    # ==============================
    res_gyro_big = gait_to_hs_from_filtered_gyro_x_for_distance(
        left_gyr_x=arr3[:, 3],
        right_gyr_x=arr2[:, 3],
        fs=fs,
        input_unit='deg',
        return_debug=True
    )

    result_big = run_spatial_pipeline_from_arrays(
        arr2=arr2,
        arr3=arr3,
        res_gyro=res_gyro_big,
        fs=fs
    )

    # ==============================
    # 2) 偏小版本
    # ==============================
    res_gyro_small = gait_to_hs_from_filtered_gyro_x(
        left_gyr_x=arr3[:, 3],
        right_gyr_x=arr2[:, 3],
        fs=fs,
        input_unit='deg',
        return_debug=True
    )

    result_small = run_spatial_pipeline_from_arrays(
        arr2=arr2,
        arr3=arr3,
        res_gyro=res_gyro_small,
        fs=fs
    )

    # ==============================
    # 3) 平均后版本（结构完全对应）
    # ==============================
    metrics_avg = average_metrics_same_format(
        result_big["metrics"],
        result_small["metrics"]
    )

    return {
        "metrics_big": result_big["metrics"],
        "metrics_small": result_small["metrics"],
        "metrics_avg": metrics_avg,
        "res_gyro_big": res_gyro_big,
        "res_gyro_small": res_gyro_small,
        "result_big": result_big,
        "result_small": result_small,
    }



arr1, arr2, arr3 = load_calibrated_filtered_arrays(
    window_size=5,
    columns=["Acc_x","Acc_y","Acc_z","Gyr_x","Gyr_y","Gyr_z","Geo_x","Geo_y","Geo_z"],
    aliases=["S1", "R6", "L6"]
)

fusion_result = run_dual_detector_spatial_average_pipeline(arr2, arr3, fs=100)

print("=== 偏大版本 ===")
print(fusion_result["metrics_big"])

print("\n=== 偏小版本 ===")
print(fusion_result["metrics_small"])

print("\n=== 平均后版本 ===")
print(fusion_result["metrics_avg"])
import json
print(json.dumps(fusion_result["metrics_avg"], ensure_ascii=False, indent=2))