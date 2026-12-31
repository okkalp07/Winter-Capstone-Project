from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
if __package__:
    from .fusion import simulate
else:
    from fusion import simulate

run = simulate()
true_pos, gps_meas, est_pos = run.truth, run.gps, run.estimate

fig, ax = plt.subplots(figsize=(9, 6), dpi=90)
ax.set_xlim(-19, 19)
ax.set_ylim(-14, 14)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("Simulated IMU and GPS tracking", fontweight="bold")

ax.plot(true_pos[:, 0], true_pos[:, 1], "g--", lw=1.5, alpha=0.5, label="True Path")
gps_scatter = ax.scatter([], [], color="#dc2626", s=18, alpha=0.55, label="Noisy GPS")
kf_line, = ax.plot([], [], color="#2563eb", lw=2.2, label="IMU + GPS Kalman")
kf_dot, = ax.plot([], [], "o", color="#1d4ed8", ms=8)
status_text = fig.text(0.5, 0.035, "", ha="center", fontsize=10.5, fontweight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9)


def update(frame):
    valid = ~np.isnan(gps_meas[:frame + 1, 0])
    pts = gps_meas[:frame + 1][valid]
    gps_scatter.set_offsets(pts if len(pts) > 0 else np.empty((0, 2)))

    kf_line.set_data(est_pos[:frame + 1, 0], est_pos[:frame + 1, 1])
    kf_dot.set_data([est_pos[frame, 0]], [est_pos[frame, 1]])

    is_blackout = np.isnan(gps_meas[frame, 0])
    if is_blackout:
        status_text.set_text(f"{frame * 0.1:.1f} s | GPS unavailable | IMU prediction only")
        status_text.set_color("#ea580c")
    else:
        status_text.set_text(f"{frame * 0.1:.1f} s | GPS available")
        status_text.set_color("#16a34a")
    return gps_scatter, kf_line, kf_dot, status_text


ani = FuncAnimation(fig, update, frames=len(est_pos), interval=100, blit=False, repeat=False)
plt.tight_layout(rect=[0, 0.10, 1, 1])
output = Path(__file__).with_name("imu_gps_simulation.gif")
ani.save(output, writer="pillow", fps=10)
print("Saved", output.name)
plt.close(fig)
