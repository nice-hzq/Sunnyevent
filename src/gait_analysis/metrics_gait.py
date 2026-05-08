import time

from showUI.showUi import show_gait_ui
from src.gait_analysis.distance_metrice import run_dual_detector_spatial_average_pipeline
from src.gait_analysis.event_detection import gait_to_hs_from_filtered_gyro_x
from src.gait_analysis.gait_phase import compute_gait_metrics_json
from src.imu_data.reader import load_calibrated_filtered_arrays
from src.models.giat_model import GaitAnalysisResult


# 先确保你已经:
# from gait_models import GaitAnalysisResult
def build_gait_analysis_result(fusion_result, metrics, timestamp=None, session_duration=0.0):
    """
    将
      1) fusion_result["metrics_avg"] 里的空间/距离参数
      2) metrics 里的时间/相位参数
    填入 gait_models.py 定义的大 JSON 结构中。
    没有的字段保持默认 0。

    参数
    ----
    fusion_result : dict
        run_dual_detector_spatial_average_pipeline(...) 的返回结果
    metrics : dict
        compute_gait_metrics_json(...) 的返回结果
    timestamp : int or None
        时间戳，毫秒。None 时自动用当前时间
    session_duration : float
        本次会话持续时间，单位秒
    """

    if timestamp is None:
        timestamp = int(time.time() * 1000)

    # 取平均后的空间参数
    spatial = fusion_result.get("metrics_avg", {})

    # 创建总结果对象
    result = GaitAnalysisResult()
    result.timestamp = int(timestamp)
    result.sessionDuration = float(session_duration)

    # =====================================================
    # 1) basicParameters
    # =====================================================
    result.basicParameters.stepWidth = float(spatial.get("stepWidth", 0.0) or 0.0)

    result.basicParameters.cadence.left = float(
        metrics.get("cadence", {}).get("left", 0.0) or 0.0
    )
    result.basicParameters.cadence.right = float(
        metrics.get("cadence", {}).get("right", 0.0) or 0.0
    )

    result.basicParameters.gaitCycle = float(metrics.get("gaitCycle", 0.0) or 0.0)

    result.basicParameters.walkingSpeed.left = float(
        spatial.get("walkingSpeed", {}).get("left", 0.0) or 0.0
    )
    result.basicParameters.walkingSpeed.right = float(
        spatial.get("walkingSpeed", {}).get("right", 0.0) or 0.0
    )

    result.basicParameters.walkingDistance = float(
        spatial.get("walkingDistance", 0.0) or 0.0
    )

    # totalSteps：用 validSteps 左右之和，或直接按 HS 数量估计
    left_valid_steps = len(spatial.get("_debug", {}).get("step_L_all", []))
    right_valid_steps = len(spatial.get("_debug", {}).get("step_R_all", []))
    result.basicParameters.totalSteps = int(left_valid_steps + right_valid_steps)

    result.basicParameters.strideTime.left = float(
        metrics.get("strideTime", {}).get("left", 0.0) or 0.0
    )
    result.basicParameters.strideTime.right = float(
        metrics.get("strideTime", {}).get("right", 0.0) or 0.0
    )

    # turnSteps, turnDuration 当前没有，保持默认 0

    # =====================================================
    # 2) stepParameters
    # =====================================================
    result.stepParameters.stepLength.left = float(
        spatial.get("stepLength", {}).get("left", 0.0) or 0.0
    )
    result.stepParameters.stepLength.right = float(
        spatial.get("stepLength", {}).get("right", 0.0) or 0.0
    )

    result.stepParameters.stepLengthDeviation = float(
        spatial.get("stepLengthDeviation", 0.0) or 0.0
    )

    result.stepParameters.strideLength = float(
        spatial.get("strideLength", 0.0) or 0.0
    )

    result.stepParameters.stepTime.left = float(
        metrics.get("stepTime", {}).get("left", 0.0) or 0.0
    )
    result.stepParameters.stepTime.right = float(
        metrics.get("stepTime", {}).get("right", 0.0) or 0.0
    )

    # validSteps
    result.stepParameters.validSteps.left = int(left_valid_steps)
    result.stepParameters.validSteps.right = int(right_valid_steps)

    result.stepParameters.footLiftHeight.left = float(
        spatial.get("footLiftHeight", {}).get("left", 0.0) or 0.0
    )
    result.stepParameters.footLiftHeight.right = float(
        spatial.get("footLiftHeight", {}).get("right", 0.0) or 0.0
    )

    # =====================================================
    # 3) phaseParameters
    # =====================================================
    result.phaseParameters.doubleSupportPhase = float(
        metrics.get("doubleSupportPhase", 0.0) or 0.0
    )

    result.phaseParameters.supportPhase.left = float(
        metrics.get("supportPhase", {}).get("left", 0.0) or 0.0
    )
    result.phaseParameters.supportPhase.right = float(
        metrics.get("supportPhase", {}).get("right", 0.0) or 0.0
    )

    result.phaseParameters.swingPhase.left = float(
        metrics.get("swingPhase", {}).get("left", 0.0) or 0.0
    )
    result.phaseParameters.swingPhase.right = float(
        metrics.get("swingPhase", {}).get("right", 0.0) or 0.0
    )

    # initialContact / toeOff 你当前还没有对应输出，先保留 0
    # trunk / arm / impact / foot / jointExtremes 当前没有，默认 0

    return result


arr1, arr2, arr3 = load_calibrated_filtered_arrays(
    window_size=5,
    columns=["Acc_x","Acc_y","Acc_z","Gyr_x","Gyr_y","Gyr_z","Geo_x","Geo_y","Geo_z"],
    aliases=["S1", "R6", "L6"]
)

# 事件检测（你时间参数目前还是用这个 res_gyro）
res_gyro = gait_to_hs_from_filtered_gyro_x(
    left_gyr_x=arr3[:, 3],
    right_gyr_x=arr2[:, 3],
    fs=100,
    input_unit='deg',
    return_debug=True
)
# 平均后的空间参数
fusion_result = run_dual_detector_spatial_average_pipeline(arr2, arr3, fs=100)

# 时间 / 相位参数
metrics = compute_gait_metrics_json(res_gyro, fs=100)

# 组装成大 JSON
gait_result = build_gait_analysis_result(
    fusion_result=fusion_result,
    metrics=metrics,
    session_duration=0.0
)
# print(gait_result)
# print(gait_result.to_json())

show_gait_ui(gait_result.to_json())