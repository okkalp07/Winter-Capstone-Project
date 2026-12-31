import numpy as np
import matplotlib.pyplot as plt
from kalman_filter import KalmanFilter
from simulator import generate_tracking_data


def main():
    # 1. Generate simulated data (Seed 42)
    seed = 42
    dt = 0.1
    steps = 200
    sensor_noise_std = 1.2
    true_pos, measurements = generate_tracking_data(
        steps=steps, dt=dt, noise_std=sensor_noise_std, seed=seed
    )
    time_s = np.arange(steps) * dt

    # 2. Define 6D Constant Acceleration matrices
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

    # Standard CWJ (Continuous White-Noise Jerk) block Q matrix
    dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
    c_pp = dt5 / 20.0
    c_pv = dt4 / 8.0
    c_pa = dt3 / 6.0
    c_vv = dt3 / 3.0
    c_va = dt2 / 2.0
    c_aa = dt

    q_x = 0.07
    q_y = 0.7

    Q = np.array([
        [q_x * c_pp, 0.0,        q_x * c_pv, 0.0,        q_x * c_pa, 0.0       ],
        [0.0,        q_y * c_pp, 0.0,        q_y * c_pv, 0.0,        q_y * c_pa],
        [q_x * c_pv, 0.0,        q_x * c_vv, 0.0,        q_x * c_va, 0.0       ],
        [0.0,        q_y * c_pv, 0.0,        q_y * c_vv, 0.0,        q_y * c_va],
        [q_x * c_pa, 0.0,        q_x * c_va, 0.0,        q_x * c_aa, 0.0       ],
        [0.0,        q_y * c_pa, 0.0,        q_y * c_va, 0.0,        q_y * c_aa],
    ])

    R = np.eye(2) * (sensor_noise_std ** 2)
    x0 = np.array([[measurements[0, 0]], [measurements[0, 1]], [0.0], [0.0], [0.0], [0.0]])
    P0 = np.eye(6) * 10.0

    # 3. Run 6D Kalman Filter
    kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x0=x0, P0=P0)
    est_pos = []
    for z in measurements:
        state = kf.step(None if np.any(np.isnan(z)) else z)
        est_pos.append([state[0, 0], state[1, 0]])
    est_pos = np.array(est_pos)

    # 4. Compute instantaneous 2D position error (m)
    pos_error = np.sqrt(np.sum((est_pos - true_pos) ** 2, axis=1))

    # 5. Plot side-by-side slide graphics
    teal = "#126167"
    gray_dots = "#97a6ad"
    shade_color = "#e6d8c3"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.35]}
    )
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "GPS Tracking Without IMU",
        x=0.5, y=0.985, fontsize=13, fontweight="bold"
    )
    fig.text(
        0.5, 0.945,
        f"Seed: {seed}     qx: {q_x}     qy: {q_y}",
        ha="center", va="top", fontsize=9.5, color="#444444"
    )

    # --- Left Plot: Figure-8 Trajectory ---
    valid = ~np.isnan(measurements[:, 0])
    ax1.scatter(
        measurements[valid, 0], measurements[valid, 1],
        color=gray_dots, s=16, alpha=0.8, label="GPS"
    )
    ax1.plot(
        est_pos[:, 0], est_pos[:, 1],
        color=teal, linewidth=2.0, label="Six-state estimate"
    )
    ax1.plot(
        true_pos[:, 0], true_pos[:, 1],
        color="#222222", linestyle="--", linewidth=1.3, label="True path"
    )
    ax1.set_xlabel("x (m)", fontsize=11)
    ax1.set_ylabel("y (m)", fontsize=11)
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.15),
        ncol=3, frameon=False, fontsize=9, handletextpad=0.4, columnspacing=1.0
    )

    # --- Right Plot: Position Error vs. Time ---
    # Shade GPS blackout intervals (60:78 -> 6.0-7.8 s, 130:145 -> 13.0-14.5 s)
    ax2.axvspan(6.0, 7.8, color=shade_color, alpha=0.85, zorder=0, label="GPS Blackout")
    ax2.axvspan(13.0, 14.5, color=shade_color, alpha=0.85, zorder=0)

    ax2.plot(time_s, pos_error, color=teal, linewidth=1.8, zorder=2)
    ax2.set_xlabel("Time (s)", fontsize=11)
    ax2.set_ylabel("Position error (m)", fontsize=11)
    ax2.set_xlim(0, 20)
    ax2.set_ylim(0, max(15.5, np.max(pos_error) + 1.0))
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_yticks([0, 5, 10, 15])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(6.9, ax2.get_ylim()[1] * 0.94, "Blackout", ha="center", va="top",
             fontsize=8.5, color="#5a4b35")
    ax2.text(13.75, ax2.get_ylim()[1] * 0.94, "Blackout", ha="center", va="top",
             fontsize=8.5, color="#5a4b35")

    plt.tight_layout(w_pad=3.0)
    plt.savefig("6d_slide_graphs.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()


if __name__ == "__main__":
    main()