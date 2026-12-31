# `gps4var_figure8` — 4D Constant-Velocity Kalman Filter (GPS Only)

This folder implements the **4-state (`[x, y, vx, vy]`) Constant-Velocity Kalman Filter** baseline for tracking a 2D figure-8 trajectory using noisy GPS position measurements with simulated signal blackouts[cite: 23, 25].

> **Shared Core Class:** `kalman_filter.py` is designed as a **generic N-state, M-measurement linear Kalman Filter** built from scratch (no prebuilt filter or `linalg.inv` calls)[cite: 22]. It stays the **common core class reused across all three subparts** of this project:
> 1. **4D (GPS Only)** — Constant Velocity (`[x, y, vx, vy]`) *(this folder)*
> 2. **6D (GPS Only)** — Constant Acceleration (`[x, y, vx, vy, ax, ay]`)
> 3. **IMU + GPS Sensor Fusion** — Accelerometer-driven prediction with GPS correction

---

## Folder Structure

```text
gps4var_figure8/
├── kalman_filter.py     # Generic N-state, M-measurement Kalman Filter class (common to 4D, 6D, and IMU+GPS)
├── simulator.py         # Generates the 2D figure-8 true path, noisy GPS points, and two blackout windows
├── main.py              # Runs a single simulation (seed=42), prints RMSE/innovation stats, and plots results
└── seed_50_eval.py      # Runs a 50-seed Monte Carlo evaluation to tune q_x, q_y without overfitting
```[cite: 22, 23, 24, 25, 26]

---

## What Each File Does

### 1. `kalman_filter.py`
Reusable linear Kalman Filter implementation shared across the 4D, 6D, and IMU+GPS modules[cite: 22].
* Accepts arbitrary state/measurement dimensions via matrices `F`, `H`, `Q`, `R`, `x0`, `P0`, and optional control matrix `B`[cite: 22].
* Validates matrix shapes, finiteness (`NaN`/`Inf`), symmetry, and non-negative diagonal variances on initialization[cite: 22].
* Implements matrix inversion from scratch using **Gauss-Jordan elimination with partial pivoting** and relative singularity tolerance[cite: 22].
* Uses the **Joseph form** covariance update to preserve symmetry and numerical stability[cite: 22].
* Supports signal dropouts natively: calling `kf.step(None)` runs `predict()` only, clears stale diagnostics (`last_y`, `last_S`), and lets uncertainty `P` grow until GPS returns[cite: 22].

### 2. `simulator.py`
Generates synthetic 2D tracking data for the figure-8 (Lissajous) benchmark[cite: 25].
* **True Path:** $x(t) = 15\sin(\omega t)$, $y(t) = 10\sin(2\omega t)$ over 200 steps at `dt = 0.1 s` (20 s total)[cite: 25].
* **GPS Noise:** Adds zero-mean Gaussian noise (`noise_std = 1.2 m`)[cite: 25].
* **Signal Dropouts:** Inserts two GPS blackout intervals by setting measurements to `NaN`:
  * **Dropout 1:** steps `60:78` (`6.0 s – 7.8 s`, 1.8 s duration)[cite: 25]
  * **Dropout 2:** steps `130:145` (`13.0 s – 14.5 s`, 1.5 s duration)[cite: 25]

### 3. `main.py`
Single-seed demo and diagnostic visualization script (default `seed=42`)[cite: 23, 25].
* Configures the 4D constant-velocity model (`F`, `H`, diagonal `Q` with `q_x = 0.038, q_y = 0.115`, and fixed `R = 1.44 * I`)[cite: 23].
* Runs the filter over all 200 steps, automatically switching to predict-only mode during `NaN` blackouts[cite: 23, 25].
* Prints **Raw Sensor RMSE**, **Kalman Filter RMSE** (GPS ON, blackout, and overall), and **$\pm 2\sqrt{S}$ innovation containment percentages** (target ~95%)[cite: 23].
* Displays a 3-panel plot: **2D trajectory**, **X innovation check**, and **Y innovation check**[cite: 23].

### 4. `seed_50_eval.py`
Multi-seed validation and tuning script[cite: 24].
* Evaluates the 4D filter across **50 seeds** (`1` to `246`, step `5`) with `q_x = 0.07, q_y = 0.15`[cite: 24].
* Prints **Avg / Min / Max** tables for Raw RMSE, Kalman RMSE (GPS ON, Blackout, Overall), and $\pm 2\sqrt{S}$ band containment on both axes[cite: 24].

---

## How to Run

Make sure `numpy` and `matplotlib` are installed:

```bash
pip install numpy matplotlib
