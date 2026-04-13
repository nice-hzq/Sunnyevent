import numpy as np
from scipy.signal import butter, filtfilt

G = 9.80665

def quat_to_R_wxyz(q):
    q = np.asarray(q, float)
    w, x, y, z = q[:,0], q[:,1], q[:,2], q[:,3]
    ww, xx, yy, zz = w*w, x*x, y*y, z*z

    R = np.empty((len(q),3,3), float)
    R[:,0,0] = ww + xx - yy - zz
    R[:,0,1] = 2*(x*y - w*z)
    R[:,0,2] = 2*(x*z + w*y)

    R[:,1,0] = 2*(x*y + w*z)
    R[:,1,1] = ww - xx + yy - zz
    R[:,1,2] = 2*(y*z - w*x)

    R[:,2,0] = 2*(x*z - w*y)
    R[:,2,1] = 2*(y*z + w*x)
    R[:,2,2] = ww - xx - yy + zz
    return R

def zupt_integrate_pos(
    acc_body_g: np.ndarray,
    quat_wxyz: np.ndarray,
    fs: float,
    zupt_mask: np.ndarray,
    *,
    gravity_axis_world: int = 2,  # world z up
):
    """
    acc_body_g: (N,3) in g
    quat_wxyz : (N,4) body->world
    zupt_mask : (N,) True where foot is stationary
    return: pos_world (N,3), vel_world (N,3), acc_lin_world (N,3)
    """
    acc_body_g = np.asarray(acc_body_g, float)
    q = np.asarray(quat_wxyz, float)
    zupt = np.asarray(zupt_mask, bool)
    n = len(acc_body_g)
    dt = 1.0 / fs

    # g -> m/s^2
    acc_body = acc_body_g * G

    # rotate to world
    R = quat_to_R_wxyz(q)
    acc_world = np.einsum("nij,nj->ni", R, acc_body)

    # subtract gravity
    gvec = np.zeros(3, float); gvec[gravity_axis_world] = G
    acc_lin = acc_world - gvec

    # integrate to velocity (trapezoid)
    vel = np.zeros((n,3), float)
    for i in range(1, n):
        vel[i] = vel[i-1] + 0.5*(acc_lin[i-1] + acc_lin[i])*dt

    # force zero velocity on ZUPT
    vel[zupt] = 0.0

    # drift correction: for each non-zupt segment, make segment end velocity 0
    non = ~zupt
    i = 0
    while i < n:
        if not non[i]:
            i += 1
            continue
        s = i
        while i < n and non[i]:
            i += 1
        e = i - 1
        vend = vel[e].copy()
        L = e - s + 1
        if L >= 2:
            for k in range(L):
                alpha = k/(L-1)
                vel[s+k] = vel[s+k] - alpha*vend
        else:
            vel[s] = 0.0

    # integrate to position
    pos = np.zeros((n,3), float)
    for i in range(1, n):
        pos[i] = pos[i-1] + 0.5*(vel[i-1] + vel[i])*dt

    return pos, vel, acc_lin
def summarize_angle(angle_rad: np.ndarray, name: str) -> dict:
    """
    输出一个角度序列的最大值最小值，单位：rad
    """
    angle_rad = np.asarray(angle_rad, dtype=float)
    return {
        "name": name,
        "min_rad": float(np.min(angle_rad)),
        "max_rad": float(np.max(angle_rad)),
    }