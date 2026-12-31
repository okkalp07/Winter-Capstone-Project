import ast
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from kalman_filter import KalmanFilter


def load_main_6d_config(filepath="main_6d.py"):
    """Load matrices, seed, data, and q values directly from main_6d.py without popping up its plot."""
    with open(filepath, "r", encoding="utf-8") as f:
        source = f.read()

    # Strip plt.show() calls so importing main_6d doesn't block execution
    tree = ast.parse(source)
    tree.body = [
        node for node in tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "show"
        )
    ]

    # Try to detect seed=... inside generate_tracking_data(...) call
    detected_seed = 42
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "seed" and isinstance(kw.value, ast.Constant):
                    detected_seed = kw.value.value

    namespace = {"__name__": "main_6d_synced"}
    exec(compile(tree, filename=filepath, mode="exec"), namespace)

    # Close the static figure created by main_6d.py
    plt.close("all")

    return {
        "dt": namespace["dt"],
        "sensor_noise_std": namespace["sensor_noise_std"],
        "seed": namespace.get("seed", detected_seed),
        "true_pos": namespace["true_pos"],
        "measurements": namespace["measurements"],
        "F": namespace["F"],
        "H": namespace["H"],
        "R": namespace["R"],
        "P0": namespace["P0"],
        "x0": namespace["x0"],
        "q_x": namespace["q_x"],
        "q_y": namespace["q_y"],
        "c_pp": namespace["c_pp"],
        "c_pv": namespace["c_pv"],
        "c_pa": namespace["c_pa"],
        "c_vv": namespace["c_vv"],
        "c_va": namespace["c_va"],
        "c_aa": namespace["c_aa"],
    }


def build_cwj_Q(cfg, q_x, q_y):
    """Build the CWJ block Q matrix using main_6d.py's exact coupling coefficients."""
    c_pp, c_pv, c_pa = cfg["c_pp"], cfg["c_pv"], cfg["c_pa"]
    c_vv, c_va, c_aa = cfg["c_vv"], cfg["c_va"], cfg["c_aa"]
    return np.array([
        [q_x * c_pp, 0.0,        q_x * c_pv, 0.0,        q_x * c_pa, 0.0       ],
        [0.0,        q_y * c_pp, 0.0,        q_y * c_pv, 0.0,        q_y * c_pa],
        [q_x * c_pv, 0.0,        q_x * c_vv, 0.0,        q_x * c_va, 0.0       ],
        [0.0,        q_y * c_pv, 0.0,        q_y * c_vv, 0.0,        q_y * c_va],
        [q_x * c_pa, 0.0,        q_x * c_va, 0.0,        q_x * c_aa, 0.0       ],
        [0.0,        q_y * c_pa, 0.0,        q_y * c_va, 0.0,        q_y * c_aa],
    ])


def run_6d_filter(cfg, q_x, q_y):
    """Run the 6D Kalman Filter using the exact matrices and data from main_6d.py."""
    Q = build_cwj_Q(cfg, q_x, q_y)
    kf = KalmanFilter(
        F=cfg["F"],
        H=cfg["H"],
        Q=Q,
        R=cfg["R"],
        x0=cfg["x0"].copy(),
        P0=cfg["P0"].copy(),
    )
    est_pos = []
    for z in cfg["measurements"]:
        state = kf.step(None if np.any(np.isnan(z)) else z)
        est_pos.append([state[0, 0], state[1, 0]])
    return np.array(est_pos)


def main():
    # 1. Load everything directly from main_6d.py
    cfg = load_main_6d_config("main_6d.py")
    dt = cfg["dt"]
    seed = cfg["seed"]
    true_pos = cfg["true_pos"]
    measurements = cfg["measurements"]
    steps = len(measurements)

    # 2. Three process-noise settings: middle panel is synced & tagged 
    configs = [
        {
            "title": "qx = qy = 0.0005",
            "qx": 0.0005,
            "qy": 0.0005,
            "color": "#d62728",
        },
        {
            "title": f"qx = {cfg['q_x']}, qy = {cfg['q_y']}  [our tuned values]",
            "qx": cfg["q_x"],
            "qy": cfg["q_y"],
            "color": "#1a7a4c",
        },
        {
            "title": "qx = qy = 1",
            "qx": 1.0,
            "qy": 1.0,
            "color": "#2563eb",
        },
    ]

    estimates = [run_6d_filter(cfg, c["qx"], c["qy"]) for c in configs]

    # 3. Build 3-panel figure matching the exact style
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"GPS only | Six-state tracking with three process noise settings  (seed = {seed})",
        fontsize=12, fontweight="bold", y=0.98
    )

    gps_scatters, kf_lines, kf_dots = [], [], []

    for i, (ax, c) in enumerate(zip(axes, configs)):
        ax.plot(
            true_pos[:, 0], true_pos[:, 1],
            linestyle="--", color="#8c8c8c", linewidth=1.2, label="True", zorder=1
        )
        scat = ax.scatter([], [], color="#aeb9cc", s=14, alpha=0.85, label="GPS", zorder=2)
        line, = ax.plot([], [], color=c["color"], linewidth=2.0, label="Kalman", zorder=3)
        dot, = ax.plot([], [], "o", color=c["color"], markersize=6.5, zorder=4)

        ax.set_title(c["title"], fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("X (m)", fontsize=10)
        if i == 0:
            ax.set_ylabel("Y (m)", fontsize=10)
        ax.set_xlim(-23, 19)
        ax.set_ylim(-32, 27)
        ax.grid(True, alpha=0.25)

        gps_scatters.append(scat)
        kf_lines.append(line)
        kf_dots.append(dot)

    # Single shared legend centered at top
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.92),
        ncol=3, frameon=True, fontsize=9
    )

    # Live timestamp + GPS status + seed at the bottom
    status_text = fig.text(
        0.5, 0.03, f"0.0 s | GPS: ON | seed = {seed}",
        ha="center", va="center", fontsize=10, fontweight="bold", color="#111111"
    )

    plt.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.14, wspace=0.18)

    # 4. Animation update function
    def update(frame):
        t = frame * dt
        gps_on = not np.any(np.isnan(measurements[frame]))
        status = "ON" if gps_on else "OFF"
        status_text.set_text(f"{t:.1f} s | GPS: {status} | seed = {seed}")
        status_text.set_color("#111111" if gps_on else "#b91c1c")

        valid_so_far = ~np.isnan(measurements[:frame + 1, 0])
        gps_pts = measurements[:frame + 1][valid_so_far]

        for i in range(3):
            if len(gps_pts) > 0:
                gps_scatters[i].set_offsets(gps_pts)
            else:
                gps_scatters[i].set_offsets(np.empty((0, 2)))
            kf_lines[i].set_data(estimates[i][:frame + 1, 0], estimates[i][:frame + 1, 1])
            kf_dots[i].set_data([estimates[i][frame, 0]], [estimates[i][frame, 1]])

        return (*gps_scatters, *kf_lines, *kf_dots, status_text)

    anim = FuncAnimation(fig, update, frames=steps, interval=50, blit=False)

    # Save MP4 (requires ffmpeg to be installed and available on PATH)
    try:
        anim.save("q_comparison_6d.mp4", writer="ffmpeg", fps=20)
        print("Saved q_comparison_6d.mp4")
    except Exception:
        print("Could not save MP4. Install ffmpeg and ensure it is available on PATH.")

    plt.show()


if __name__ == "__main__":
    main()