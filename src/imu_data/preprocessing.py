# import os
#
# import matplotlib
# from matplotlib import pyplot as plt
# matplotlib.use("TkAgg")  # 或 "Qt5Agg"，看你本机环境，TkAgg 一般都有
# from src.imu_data.reader import Load_lower_rawdata_csv, load_calib_params
# from src.signal_processing.filters import _moving_average
#
#
#
# def load_calibrated_filtered_arrays(window_size: int = 5,
#                                     columns: list = None): # pyright: ignore[reportArgumentType]
#     """
#     调用 Load_rawdata_csv() 读取原始 CSV → 校准 → 滤波
#     默认目录:
#       raw_root   = <项目根>/Data/7
#       calib_root = <项目根>/Data/calibrate_data/calib_json
#     返回:
#       arr_S1, arr_R6, arr_L6
#     """
#     # === 自动定位到项目根目录 ===
#     cur_dir = os.path.dirname(os.path.abspath(__file__))   # 当前 data_read.py 所在目录
#     project_root = os.path.dirname(cur_dir)                # 上一级目录，即 <项目根>
#     # third_level_dir = os.path.dirname(os.path.dirname(os.path.dirname(cur_dir)))
#     second_level_dir = os.path.dirname(os.path.dirname(cur_dir))
#
#     data_root = os.path.join(second_level_dir, "Data","Lower_Raw_data")
#
#     # --- 数据和标定目录 ---
#     # data_root = os.path.join(second_level_dir, "data")
#
#     # raw_root = os.path.join(third_level_dir, "全身关节项目调试工具", "bin", "Debug", "data")
#     calib_root = os.path.join(second_level_dir, "Data","Calib_data")
#
#     # --- 默认列 ---
#     if columns is None:
#         columns = ["Acc_x", "Acc_y", "Acc_z",
#                    "Gyr_x", "Gyr_y", "Gyr_z",
#                    "Geo_x", "Geo_y", "Geo_z"]
#
#     # === 读取七个原始 CSV ===
#     arr_S1_raw, arr_R6_raw, arr_L4_raw, arr_L5_raw, arr_R5_raw, arr_L6_raw, arr_R4_raw = Load_lower_rawdata_csv(data_root, columns)
#
#     # 我们只关心 S1、R6、L6
#     raw_data_dict = {"S1": arr_S1_raw, "R6": arr_R6_raw, "L6": arr_L6_raw}
#
#     # === 读取标定参数 ===
#     gyro_biases, mag_biases, mag_scales = load_calib_params(calib_root)
#
#     calibrated_data = {}
#
#     # === 校准 + 滤波 ===
#     for tag, data in raw_data_dict.items():
#         if data is None:
#             raise ValueError(f"未读取到 {tag} 对应的数据，请检查 {data_root}")
#
#         # --- 列索引 ---
#         col_idx = {c: i for i, c in enumerate(columns)}
#
#         # --- 陀螺仪校准 ---
#         gyr_cols = ["Gyr_x", "Gyr_y", "Gyr_z"]
#         if all(c in col_idx for c in gyr_cols) and tag in gyro_biases:
#             gidx = [col_idx[c] for c in gyr_cols]
#             bias = gyro_biases[tag].reshape(1, 3)
#             data[:, gidx] -= bias
#
#         # --- 磁力计校准 ---
#         mag_cols = ["Geo_x", "Geo_y", "Geo_z"]
#         if all(c in col_idx for c in mag_cols) and \
#            tag in mag_biases and tag in mag_scales:
#             midx = [col_idx[c] for c in mag_cols]
#             m_raw = data[:, midx]
#             m_corr = m_raw - mag_biases[tag].reshape(1, 3)
#             A = mag_scales[tag]
#             data[:, midx] = (A @ m_corr.T).T
#
#         # --- 滤波 ---
#         data = _moving_average(data, window_size)
#
#         calibrated_data[tag] = data
#         # print(f"{tag} 校准+滤波完成, shape={data.shape}")
#
#     # === 自动对齐长度 ===
#     Nmin = min(calibrated_data[k].shape[0] for k in ["S1", "R6", "L6"])
#     arr_S1 = calibrated_data["S1"][:Nmin]
#     arr_R6 = calibrated_data["R6"][:Nmin]
#     arr_L6 = calibrated_data["L6"][:Nmin]
#
#     # return: (waist, right_thigh, left_foot)
#     return arr_S1, arr_R6, arr_L6
# #
# # arr_S1, arr_R6, arr_L6 = load_calibrated_filtered_arrays()
# #
# # fig, axes = plt.subplots(nrows=9, ncols=1, sharex=True, figsize=(10, 12))
# #
# # labels = [
# #     "Acc_x", "Acc_y", "Acc_z",
# #     "Gyr_x", "Gyr_y", "Gyr_z",
# #     "Geo_x", "Geo_y", "Geo_z"
# # ]
# #
# # for i in range(9):
# #     axes[i].plot(arr_R6[:, i], label=labels[i])
# #     axes[i].legend(loc="upper right")
# #     axes[i].grid(True)
# # fig.suptitle("Right", fontsize=16)
# # plt.tight_layout()
# # plt.show()
