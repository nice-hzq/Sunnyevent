import numpy as np
from scipy.signal import find_peaks, peak_widths, butter, filtfilt

from src.imu_data.reader import load_calibrated_filtered_arrays


def gait_from_feet_gyro_x(
    left_gyr_x, right_gyr_x, fs,
    hp_cut=0.5, lp_cut=12.0,
    min_step_s=0.50, max_step_s=2.0,
    ms_height_abs_rad=1.5,
    ms_min_dist_s=0.6,
    to_search=(0.08, 0.60),
    hs_search=(0.05, 0.60),
    smooth_win_s=0.5,
    input_unit='rad',
    return_debug=False,
):
    """
    仅使用脚部 Gyr_x（角速度X）进行步态事件检测：
      - 以 Gyr_x 作为主信号，带通+平滑后检测 MS（正峰）、TO（MS左侧负峰）、HS（MS右侧过零）
      - 额外提供“正向峰值计步”（POS_idx）

    输出:
      {
        'left':  {'HS_idx','TO_idx','MS_idx','cycle_s','stance_s','swing_s','ranges',
                  'POS_idx','POS_step_count'[,'sig','pos_dbg']},
        'right': {...}
      }
    """

    # ---------- 小工具 ----------
    def _bandpass(x):
        b, a = butter(2, [hp_cut/(0.5*fs), lp_cut/(0.5*fs)], btype='band')
        return filtfilt(b, a, x)

    def _smooth_ma(x, win_s):
        w = max(1, int(round(win_s*fs)))
        if w <= 1: return x
        return np.convolve(x, np.ones(w)/w, mode='same')

    def _activity_mask(gx, fs, win_s=0.5, k_g=2.0, min_active_s=1.0):
        """仅用陀螺自适应强度估计得到活动掩码"""
        gx_abs = np.abs(gx)
        w = max(3, int(round(win_s * fs)))
        gyro_rms = np.sqrt(np.convolve(gx_abs ** 2, np.ones(w)/w, mode='same'))
        noise = np.median(gyro_rms[:max(1, int(1.0 * fs))])  # 前1秒估噪
        thr = max(1e-6, k_g * noise)
        mask = gyro_rms > thr

        # 最小连续时长清理
        min_len = int(round(min_active_s * fs))
        if min_len > 1:
            run = 0
            for i in range(len(mask)):
                run = run + 1 if mask[i] else 0
                if not mask[i] and run < min_len:
                    mask[i - run:i] = False
            run = 0
            for i in range(len(mask)-1, -1, -1):
                run = run + 1 if mask[i] else 0
                if not mask[i] and run < min_len:
                    mask[i + 1:i + 1 + run] = False
        return mask

    # ===== 仅陀螺的正向峰值计步 =====
    def _count_pos_peaks(sig, act_mask, fs,
                         win_rms_s=0.60,
                         min_height_abs_rad=None,
                         k_height=1.00,
                         k_prom=1.60,
                         width_min_s=0.05,
                         width_max_s=0.60,
                         fill_gap_factor=1.6):
        env_pos = np.maximum(sig, 0.0)
        w = max(5, int(round(win_rms_s * fs)))
        loc_rms = np.sqrt(np.convolve(env_pos ** 2, np.ones(w) / w, mode='same'))

        _min_h = (0.6 * ms_height_abs_rad) if (min_height_abs_rad is None) else float(min_height_abs_rad)
        thr_vec = np.maximum(_min_h, k_height * loc_rms)

        sig_use = sig.copy()
        sig_use[~act_mask] = -1e9
        sig_norm = sig_use - thr_vec

        mad = np.median(np.abs(sig_norm - np.median(sig_norm))) + 1e-6
        P = max(0.2 * np.median(thr_vec[act_mask]) if np.any(act_mask) else 0.0, k_prom * mad)
        distance = max(1, int(np.ceil(ms_min_dist_s * fs)))

        peaks, _ = find_peaks(sig_norm, height=0.0, prominence=P, distance=distance)

        if peaks.size:
            # widths, _, _, _ = peak_widths(sig_use, peaks, rel_height=0.5)
            peaks, props = find_peaks(sig_use, height=0.1, prominence=0.05, distance=5)
            widths, _, _, _ = peak_widths(sig_use, peaks, rel_height=0.5)
            wmin = max(1, int(round(width_min_s * fs)))
            wmax = max(wmin + 1, int(round(width_max_s * fs)))
            keep = (widths >= wmin) & (widths <= wmax)
            peaks = peaks[keep]

        if peaks.size >= 2:
            gap = np.diff(peaks)
            med_gap = np.median(gap)
            fill_idx = []
            for a, b, g in zip(peaks[:-1], peaks[1:], gap):
                if g > fill_gap_factor * med_gap:
                    L = a + int(0.2 * g)
                    R = b - int(0.2 * g)
                    if R > L:
                        sub = sig_norm[L:R + 1]
                        p2, _ = find_peaks(sub,
                                           height=-0.1 * mad,
                                           prominence=max(0.5 * P, 0.1 * mad),
                                           distance=max(1, int(0.5 * distance)))
                        if p2.size:
                            fill_idx.extend(L + p2)
            if fill_idx:
                peaks = np.sort(np.unique(np.r_[peaks, fill_idx]))

        return peaks, {"thr_vec": thr_vec, "sig_norm": sig_norm, "loc_rms": loc_rms, "mad": mad}

    # ---------- 单侧检测（纯陀螺） ----------
    def _detect_one(gx):
        gx = np.asarray(gx, float)
        if input_unit.lower().startswith('deg'):
            gx = np.deg2rad(gx)

        # 1) 预处理（带通 + 平滑）
        sig = _smooth_ma(_bandpass(gx), smooth_win_s)

        # 1.1) 活动掩码（仅陀螺）
        act_mask = _activity_mask(sig, fs, win_s=0.5, k_g=2.0, min_active_s=1.0)

        # 2) MS：自适应高度 + 突出度（仅用陀螺）
        w_rms = max(5, int(round(0.6 * fs)))
        loc_rms = np.sqrt(np.convolve(np.maximum(sig, 0.0) ** 2, np.ones(w_rms) / w_rms, mode='same'))

        ms_height_min = 0.4 * ms_height_abs_rad
        ms_height_loc = 0.9 * np.quantile(loc_rms[act_mask], 0.75) if np.any(act_mask) else 0.0
        ms_height = max(ms_height_min, ms_height_loc)

        mad = np.median(np.abs(sig - np.median(sig)))
        prom_thr = max(0.3 * ms_height, 2.5 * mad)

        distance = max(1, int(np.ceil(ms_min_dist_s * fs)))
        sig_for_peaks = sig.copy()
        sig_for_peaks[~act_mask] = -1e9
        ms_idx, _ = find_peaks(sig_for_peaks, height=float(ms_height), distance=distance, prominence=prom_thr)

        TO_idx, HS_idx = [], []

        # 3) 围绕 MS 搜索候选（无加速度微调）
        for p in ms_idx:
            # ---- TO 候选（MS 左侧负峰）----
            L1 = max(0, p - int(round(to_search[1] * fs)))
            L2 = max(0, min(p - 1, p - int(round(to_search[0] * fs))))
            if L2 > L1:
                t0 = L1 + int(np.argmin(sig[L1:L2 + 1]))
                if sig[t0] < 0 and act_mask[t0]:
                    TO_idx.append(int(t0))

            # ---- HS 候选（MS 右侧过零）----
            R1 = min(len(sig) - 2, p + int(round(hs_search[0] * fs)))
            R2 = min(len(sig) - 2, p + int(round(hs_search[1] * fs)))
            hs_cand = None
            for i in range(R1, R2):
                if sig[i] >= 0 and sig[i + 1] < 0 and act_mask[i + 1]:
                    hs_cand = i + 1
                    break
            if hs_cand is not None:
                HS_idx.append(int(hs_cand))

        # 4) 去重/排序 + 组周期
        HS_idx = np.array(sorted(set(HS_idx)), dtype=int)
        TO_idx = np.array(sorted(set(TO_idx)), dtype=int)

        cycles, stance, swing, ranges = [], [], [], []
        if len(HS_idx) >= 2:
            for k in range(len(HS_idx)-1):
                hs1, hs2 = HS_idx[k], HS_idx[k+1]
                tos = TO_idx[(TO_idx > hs1) & (TO_idx < hs2)]
                if len(tos) == 0:
                    continue
                t0 = int(tos[0])

                cyc = (hs2 - hs1)/fs
                if not (min_step_s <= cyc <= max_step_s):
                    continue
                sta = (t0 - hs1)/fs
                swi = (hs2 - t0)/fs
                if sta <= 0 or swi <= 0:
                    continue
                cycles.append(cyc); stance.append(sta); swing.append(swi)
                ranges.append((hs1, t0, hs2))

        # 5) 正向峰值计步（纯陀螺）
        POS_idx, pos_dbg = _count_pos_peaks(sig, act_mask, fs)
        POS_step_count = int(len(POS_idx))

        out = {
            'HS_idx': np.array(HS_idx, dtype=int),
            'TO_idx': np.array(TO_idx, dtype=int),
            'MS_idx': np.array(ms_idx, dtype=int),
            'cycle_s': np.array(cycles, dtype=float),
            'stance_s': np.array(stance, dtype=float),
            'swing_s': np.array(swing, dtype=float),
            'ranges': ranges,
            'POS_idx': POS_idx,
            'POS_step_count': POS_step_count,
        }
        if return_debug:
            out['sig'] = sig
            out['pos_dbg'] = pos_dbg  # thr_vec / sig_norm / loc_rms / mad
        return out

    return {
        'left':  _detect_one(left_gyr_x),
        'right': _detect_one(right_gyr_x),
    }
def compute_gait_params_from_events(left, right):
    """
    输入:
        left, right: 来自 gait_from_feet_gyro_x 的单侧结果字典
            需要字段: 'HS_idx', 'TO_idx', 'ranges' (每个元素是 (hs1, to, hs2))
            若有 'cycle_s', 'stance_s', 'swing_s' 会直接使用；否则本函数会用推断的 fs 计算。
    返回:
        一个包含各项指标的 dict（中文键名），同时给出均值/列表。
    """
    # --------- 工具函数 ---------
    def _infer_fs(side):
        """通过 HS_idx 与 cycle_s 推断 fs；若无 cycle_s，则回退为 None（后续再推断）"""
        HS = np.asarray(side.get('HS_idx', []), dtype=int)
        cyc = np.asarray(side.get('cycle_s', []), dtype=float)
        if len(HS) >= 2 and len(cyc) >= 1:
            dHS = np.diff(HS[:len(cyc)+1])  # 与cycle_s配对
            pos = dHS > 0
            if np.any(pos):
                fs_est = np.median(dHS[pos] / cyc[pos])
                if np.isfinite(fs_est) and fs_est > 0:
                    return float(fs_est)
        return None

    def _ensure_times(side, fs=100):
        """
        返回 per-stride 的 cycle/stance/swing（秒），
        优先使用 side 内已有的 cycle_s/stance_s/swing_s（且长度>0），
        否则根据 HS_idx / TO_idx 自动构造。
        """
        cyc = side.get('cycle_s', None)
        sta = side.get('stance_s', None)
        swi = side.get('swing_s', None)

        # 1) 若已有非空数组，直接使用
        if cyc is not None and sta is not None and swi is not None:
            cyc_arr = np.asarray(cyc, float)
            sta_arr = np.asarray(sta, float)
            swi_arr = np.asarray(swi, float)
            if len(cyc_arr) > 0 and len(sta_arr) > 0 and len(swi_arr) > 0:
                return cyc_arr, sta_arr, swi_arr

        # 2) 否则：根据 HS/TO 自动构造
        HS = np.asarray(side.get('HS_idx', []), dtype=int)
        TO = np.asarray(side.get('TO_idx', []), dtype=int)

        if fs is None or len(HS) < 2 or len(TO) == 0:
            # 兜底：只能用 HS 近似 stride 时间，stance/swing 暂空
            if fs is not None and len(HS) >= 2:
                cyc = np.diff(HS) / fs
                return np.asarray(cyc, float), None, None
            else:
                return np.array([], float), None, None

        # 根据 HS 与 TO 构造 ranges: (hs1, to, hs2)
        ranges = []
        j = 0
        for i in range(len(HS) - 1):
            hs1 = HS[i]
            hs2 = HS[i + 1]
            # 找到 hs1 和 hs2 之间的第一个 TO
            while j < len(TO) and TO[j] <= hs1:
                j += 1
            if j < len(TO) and hs1 < TO[j] < hs2:
                ranges.append((hs1, TO[j], hs2))

        cyc_list, sta_list, swi_list = [], [], []
        for (hs1, to, hs2) in ranges:
            cyc_list.append((hs2 - hs1) / fs)
            sta_list.append((to - hs1) / fs)
            swi_list.append((hs2 - to) / fs)

        cyc_arr = np.asarray(cyc_list, float)
        sta_arr = np.asarray(sta_list, float)
        swi_arr = np.asarray(swi_list, float)

        # 顺便把 ranges 写回 side，供后面的双支撑计算使用
        side['ranges'] = ranges

        return cyc_arr, sta_arr, swi_arr

    def _build_stance_intervals(side, fs):
        """
        生成该脚每个 stride 内的支撑区间(秒)与 stride 窗口(秒)：
            stance: [hs1, to) ; stride_win: [hs1, hs2)
        """
        ranges = side.get('ranges', [])
        if fs is None or len(ranges) == 0:
            return [], []
        stances, strides = [], []
        for (hs1, to, hs2) in ranges:
            stances.append((hs1 / fs, to / fs))
            strides.append((hs1 / fs, hs2 / fs))
        return stances, strides

    def _overlap_len(a, b):
        """两个闭开区间 [a0,a1) 与 [b0,b1) 的重叠时长"""
        L = max(a[0], b[0]); R = min(a[1], b[1])
        return max(0.0, R - L)

    # # # --------- 1) 估计采样率 fs ---------
    # fsL = _infer_fs(left)
    # fsR = _infer_fs(right)
    fs  = 100
    # if fsL and fsR:
    #     fs = float(np.median([fsL, fsR]))
    # else:
    #     fs = fsL or fsR  # 其一可用
    # 若仍然 None，后续基于 cycle_s 的地方会自动避开

    # --------- 2) 单侧时间参数（秒）---------
    cycL, staL, swiL = _ensure_times(left,  fs)

    cycR, staR, swiR = _ensure_times(right, fs)

    # --------- 3) 总步数 & 有效步数 ----------
    HS_L = np.asarray(left.get('HS_idx', []), dtype=int)
    print(HS_L)
    HS_R = np.asarray(right.get('HS_idx', []), dtype=int)
    print(HS_R)


    total_steps = int(len(HS_L) + len(HS_R))

    # 有效步数 = 能够形成“跨脚HS→对侧HS”的 step 的数量
    # 需要时间戳，若 fs 缺失则无法精确计算
    step_times_L = []  # 左单步: L_HS -> 下一次 R_HS

    step_times_R = []  # 右单步: R_HS -> 下一次 L_HS

    if fs is not None and len(HS_L) > 0 and len(HS_R) > 0:
        tL = HS_L / fs
        tR = HS_R / fs
        i = j = 0
        # 合并两序列，计算相邻跨脚间隔
        while i < len(tL) and j < len(tR):
            if tL[i] < tR[j]:
                # L -> R
                step_times_L.append(tR[j] - tL[i])
                i += 1
            else:
                # R -> L
                step_times_R.append(tL[i] - tR[j])
                j += 1
    effective_steps = int(len(step_times_L) + len(step_times_R))

    # --------- 4) 双支撑相位（每个 stride 的双支撑时长与占比）---------
    ds_time = []     # 每个 stride 的双支撑时长（秒）
    ds_ratio = []    # 占比（相对于该 stride 时长）
    if fs is not None:
        L_stances, L_strides = _build_stance_intervals(left,  fs)
        R_stances, R_strides = _build_stance_intervals(right, fs)
        # 建索引方便查找相邻重叠
        kR = 0
        for (stride_win, l_st) in zip(L_strides, L_stances):
            # 该 stride 窗口内，与右脚所有 stance 的重叠总和
            total_olap = 0.0
            # 遍历可能重叠的右脚 stance（线性前进）
            while kR < len(R_stances) and R_stances[kR][1] <= stride_win[0]:
                kR += 1
            k = kR
            while k < len(R_stances) and R_stances[k][0] < stride_win[1]:
                total_olap += _overlap_len(l_st, R_stances[k])
                k += 1
            # stride 时长
            stride_len = max(1e-9, stride_win[1] - stride_win[0])
            ds_time.append(total_olap)
            ds_ratio.append(np.clip(total_olap / stride_len, 0.0, 1.0))
        # 也可以对右脚 stride 再算一遍并合并，这里用左脚 stride 代表全局统计即可

    # --------- 5) 组织输出 ----------
    out = {
        # 计数
        "总步数": total_steps,
        "有效步数": effective_steps,

        # 支撑相/摆动相（秒 与 占比）
        "支撑相左_秒列表": staL.tolist() if staL is not None else [],
        "支撑相右_秒列表": staR.tolist() if staR is not None else [],
        "摆动相左_秒列表": swiL.tolist() if swiL is not None else [],
        "摆动相右_秒列表": swiR.tolist() if swiR is not None else [],
        "支撑相左_占比列表": (staL/cycL).tolist() if staL is not None and len(cycL)>0 else [],
        "支撑相右_占比列表": (staR/cycR).tolist() if staR is not None and len(cycR)>0 else [],
        "摆动相左_占比列表": (swiL/cycL).tolist() if swiL is not None and len(cycL)>0 else [],
        "摆动相右_占比列表": (swiR/cycR).tolist() if swiR is not None and len(cycR)>0 else [],

        # 双支撑
        "双支撑_秒列表": ds_time,
        "双支撑_占比列表": ds_ratio,

        # 单步时间（秒）
        "单步时间左_秒列表": step_times_L,
        "单步时间右_秒列表": step_times_R,

        # 跨步时间（= stride time，同脚 HS→HS）
        "跨步时间左_秒列表": cycL.tolist(),
        "跨步时间右_秒列表": cycR.tolist(),
    }

    # 汇总均值（若有数据）
    def _m(x):
        return float(np.mean(x)) if (x is not None and len(x)>0) else None

    out.update({
        "支撑相左_秒均值": _m(staL),
        "支撑相右_秒均值": _m(staR),
        "摆动相左_秒均值": _m(swiL),
        "摆动相右_秒均值": _m(swiR),

        "支撑相左_占比均值": _m(out["支撑相左_占比列表"]),
        "支撑相右_占比均值": _m(out["支撑相右_占比列表"]),
        "摆动相左_占比均值": _m(out["摆动相左_占比列表"]),
        "摆动相右_占比均值": _m(out["摆动相右_占比列表"]),

        "双支撑_秒均值": _m(ds_time),
        "双支撑_占比均值": _m(ds_ratio),

        "单步时间左_秒均值": _m(step_times_L),
        "单步时间右_秒均值": _m(step_times_R),

        "跨步时间左_秒均值": _m(cycL),
        "跨步时间右_秒均值": _m(cycR),
        "推断采样率_Hz": float(fs) if fs is not None else None,
    })


    # --------- 打印所有结果 ----------
    # print("======= 步态分析结果 =======")
    # for k, v in out.items():
    #     print(f"{k}: {v}")
    # print("======= 结束 =======")
    return out






arr1, arr2, arr3 = load_calibrated_filtered_arrays(
        window_size=5,
        columns=["Acc_x","Acc_y","Acc_z","Gyr_x","Gyr_y","Gyr_z","Geo_x","Geo_y","Geo_z"],
        aliases=["S1", "R6", "L6"]
    )
res = gait_from_feet_gyro_x(
    left_gyr_x   = arr3[:, 3],   # 左脚 Gyr_x
    right_gyr_x  = arr2[:, 3],   # 右脚 Gyr_x
    # left_acc_xyz = arr3[:, 0:3], # 左脚 Acc_x,y,z
    # right_acc_xyz= arr2[:, 0:3], # 右脚 Acc_x,y,z
    fs=100,
    input_unit='deg',
    return_debug=True
)

left = res['left']
right = res['right']

metrics = compute_gait_params_from_events(left, right)
print(metrics)
# 例：查看
print("总步数:", metrics["总步数"])
print("有效步数:", metrics["有效步数"])

print("支撑相左_占比均值:", metrics["支撑相左_占比均值"])
print("支撑相右_占比均值:", metrics["支撑相右_占比均值"])
print("摆动相左_占比均值:", metrics["摆动相左_占比均值"])
print("摆动相右_占比均值:", metrics["摆动相左_占比均值"])

print("单步时间左(均值):", metrics["单步时间左_秒均值"])
print("跨步时间右(均值):", metrics["跨步时间右_秒均值"])
print("双支撑占比(均值):", metrics["双支撑_占比均值"])

print("左脚 正向峰值步数:",  res['left']['POS_step_count'])
print("右脚 正向峰值步数:",  res['right']['POS_step_count'])
print("总步数(正向峰计):",   res['left']['POS_step_count'] + res['right']['POS_step_count'])
