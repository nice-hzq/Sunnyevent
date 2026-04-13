import matplotlib.pyplot as plt
import numpy as np


import matplotlib.pyplot as plt
import numpy as np

def plot_angle_curve(angle, fs=100, title="Angle Curve", unit="rad", ylim=None):
    angle = np.asarray(angle, dtype=float)
    t = np.arange(len(angle)) / fs

    if unit == "deg":
        y = np.rad2deg(angle)
        ylabel = "Angle (deg)"
    else:
        y = angle
        ylabel = "Angle (rad)"

    plt.figure(figsize=(12, 4))
    plt.plot(t, y)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.title(title)

    if ylim is not None:
        plt.ylim(-180,180)   # 例如 (-1, 1) 或 (-50, 50)

    plt.grid(True)
    plt.tight_layout()
    plt.show()