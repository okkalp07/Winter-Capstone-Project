from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
if __package__:
    from .kalman_filter import KalmanFilter
    from .sim import generate_imu_gps_data
else:
    from kalman_filter import KalmanFilter
    from sim import generate_imu_gps_data

# 1. Generate 2D figure-8 GPS data (seed=42)
dt = 0.1
gps_noise_std = 1.2
true_pos, gps_meas, _ = generate_imu_gps_data(
    steps=200, dt=dt, gps_noise_std=gps_noise_std, imu_noise_std=0.15, seed=42
)

# 6D Constant Acceleration: [x, y, vx, vy, ax, ay]^T
half_dt2 = 0.5 * (dt ** 2)
F = np.array([
    [1, 0, dt, 0, half_dt2, 0],
    [0, 1, 0, dt, 0, half_dt2],
    [0, 0, 1,  0, dt, 0],
    [0, 0, 0,  1, 0, dt],
    [0, 0, 0,  0, 1, 0],
    [0, 0, 0,  0, 0, 1],
])
H = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
])
R = np.eye(2) * (gps_noise_std ** 2)
x0 = np.array([[gps_meas[0, 0]], [gps_meas[0, 1]], [0.0], [0.0], [0.0], [0.0]])
P0 = np.eye(6) * 10.0

configs = [
    ("qx = qy = 0.0005", 0.0005, 0.0005, "#dc2626"),
    ("qx = 0.02, qy = 0.06", 0.02, 0.06, "#167450"),
    ("qx = qy = 1", 1.0, 1.0, "#2563eb"),
]

trajectories = []
for _, qx, qy, _ in configs:
    Q = np.diag([qx, qy, qx, qy, qx, qy])
    kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x0=x0.copy(), P0=P0.copy())
    est = [gps_meas[0]]
    for z in gps_meas[1:]:
        state = kf.step(None if np.any(np.isnan(z)) else z)
        est.append([state[0, 0], state[1, 0]])
    trajectories.append(np.array(est))

# 2. Side-by-side 1x3 Animation
fig, axes = plt.subplots(1, 3, figsize=(13, 6), dpi=90, sharex=True, sharey=True)
fig.suptitle("GPS only | Six-state tracking with three process noise settings", fontsize=13, fontweight="bold")

# Use common limits so all estimates stay visible during outages.
points = np.vstack([true_pos, gps_meas, *trajectories])
low = np.nanmin(points, axis=0) - 1
high = np.nanmax(points, axis=0) + 1
lines, dots, scatters = [], [], []
for ax, (title, _, _, color) in zip(axes, configs):
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("X (m)")
    ax.plot(true_pos[:, 0], true_pos[:, 1], "k--", lw=1.2, alpha=0.45, label="True")
    sc = ax.scatter([], [], color="#94a3b8", s=10, alpha=0.5, label="GPS")
    ln, = ax.plot([], [], color=color, lw=2.0, label="Kalman")
    dt_pt, = ax.plot([], [], "o", color=color, ms=6)
    scatters.append(sc)
    lines.append(ln)
    dots.append(dt_pt)

fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, fontsize=9)
axes[0].set_ylabel("Y (m)")
step_text = fig.text(0.5, 0.035, "", ha="center", fontsize=10, fontweight="bold")


def update(frame):
    valid = ~np.isnan(gps_meas[:frame + 1, 0])
    pts = gps_meas[:frame + 1][valid]
    for i in range(3):
        scatters[i].set_offsets(pts if len(pts) > 0 else np.empty((0, 2)))
        lines[i].set_data(trajectories[i][:frame + 1, 0], trajectories[i][:frame + 1, 1])
        dots[i].set_data([trajectories[i][frame, 0]], [trajectories[i][frame, 1]])
    status = "GPS: BLACKOUT" if np.isnan(gps_meas[frame, 0]) else "GPS: ON"
    step_text.set_text(f"{frame * 0.1:.1f} s | {status}")
    return scatters + lines + dots + [step_text]


ani = FuncAnimation(fig, update, frames=len(gps_meas), interval=100, blit=False, repeat=False)
plt.tight_layout(rect=[0, 0.10, 1, 0.87])
output = Path(__file__).with_name("q_comparison_simulation.gif")
ani.save(output, writer="pillow", fps=10)
print("Saved", output.name)
plt.close(fig)
