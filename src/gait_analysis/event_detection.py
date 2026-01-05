import numpy as np
from scipy.signal import find_peaks, peak_widths, butter, filtfilt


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

    def _mov_mean(x, win_s):
        w = max(1, int(round(win_s*fs)))
        return np.convolve(x, np.ones(w)/w, mode='same')

    def _rolling_rms(x, win_s, eps=1e-6):
        w = max(3, int(round(win_s*fs)))
        if w <= 1: return np.abs(x)
        k = np.ones(w)/w
        x2 = np.convolve(x**2, k, mode='same')
        return np.sqrt(np.maximum(x2, eps))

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
