# # -*- coding: utf-8 -*-
# ========================
# 算法参数全局变量（由 C# 传入）
# ========================
# 采样率
fs = 100

# 算法临时目录，例如 C# 传入的 tempDir
tempDir = ""

# 上位机原始 CSV 保存目录 originalDir
originalDir = ""

# 算法报告曲线输出目录 curveDir
curveDir = ""

# 坐标系类型（1=人体，2=火柴人）
coordinateType = 1
# 工作模式
WORK_MODE = "lower_body"  # 默认你可以按需要改成 "full_body" 或 "upper_body"或"lower_body"

ACC_UNIT = "g"
G_CONST = 9.8
# ================================================================================================

# ================================================================================================
SENSOR_TO_BODY_PART = {
    "H": "Head",                 # 头
    "T12": "Back",               # 背
    "T1": "Waist",               # 腰
    "S1": "Pelvis",              # 盆骨

    "L1": "Left Upper Arm",      # 左上臂
    "L2": "Left Forearm",        # 左小臂
    "L3": "Left Palm",           # 左手掌
    "L4": "Left Thigh",          # 左大腿
    "L5": "Left Shank",          # 左小腿
    "L6": "Left Foot",           # 左脚掌

    "R1": "Right Upper Arm",     # 右上臂
    "R2": "Right Forearm",       # 右小臂
    "R3": "Right Palm",          # 右手掌
    "R4": "Right Thigh",         # 右大腿
    "R5": "Right Shank",         # 右小腿
    "R6": "Right Foot",          # 右脚掌
}
# ================================================================================================