# `gps6var_figure8` — 6D Constant-Acceleration Kalman Filter (GPS Only)

This folder implements the **6-state (`[x, y, vx, vy, ax, ay]`) Constant-Acceleration Kalman Filter** for tracking a 2D figure-8 trajectory using noisy GPS position measurements with simulated signal blackouts[cite: 31, 33]. It uses a **Continuous White-Noise Jerk (CWJ)** block `Q` matrix to physically couple position, velocity, and acceleration.

> **Shared Core Class:** `kalman_filter.py` is designed as a **generic N-state, M-measurement linear Kalman Filter** built from scratch (no prebuilt filter or `linalg.inv` calls). It stays the **common core class reused across all three subparts** of this project:
> 1. **4D (GPS Only)** — Constant Velocity (`[x, y, vx, vy]`)
> 2. **6D (GPS Only)** — Constant Acceleration (`[x, y, vx, vy, ax, ay]`) *(this folder)*
> 3. **IMU + GPS Sensor Fusion** — Accelerometer-driven prediction with GPS correction

---

## Folder Structure

```text
gps6var_figure8/
├── kalman_filter.py           # Generic N-state, M-measurement Kalman Filter class (common to 4D, 6D, and IMU+GPS)
├── simulator.py               # Generates the 2D figure-8 true path, noisy GPS points, and two blackout windows
├── main_6d.py                 # Runs a single 6D simulation (seed=42), prints RMSE/innovation stats, and plots results
├── eval_6d_50seeds.py         # Runs a 50-seed Monte Carlo evaluation to validate/tune CWJ q_x and q_y
├── errorgraphs.py             # Generates side-by-side slide graphics (figure-8 trajectory + shaded blackout error plot)
├── animate_6d_q_comparison.py # Animates 3 process-noise settings side by side (synced from main_6d.py)
├── q_comparison_6d.gif        # Saved GIF animation of the 3-panel q comparison
└── q_comparison_6d.mp4        # Saved MP4 animation of the 3-panel q comparison
