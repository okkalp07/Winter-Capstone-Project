import numpy as np
import matplotlib.pyplot as plt
from kalman_filter import KalmanFilter
from simulator import generate_tracking_data

# 1. Generate simulated data
dt = 0.1
sensor_noise_std = 1.2
true_pos, measurements = generate_tracking_data(
    steps=200, dt=dt, noise_std=sensor_noise_std, seed=42
)

# 2. Define the n=6 (Constant Acceleration), m=2 system matrices
# State: [x, y, vx, vy, ax, ay]^T
half_dt2 = 0.5 * (dt ** 2)
F = np.array([
    [1, 0, dt, 0, half_dt2, 0],
    [0, 1, 0, dt, 0, half_dt2],
    [0, 0, 1,  0, dt, 0],
    [0, 0, 0,  1, 0, dt],
    [0, 0, 0,  0, 1, 0],
    [0, 0, 0,  0, 0, 1],
])

# GPS only observes x and y
H = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
])

# Standard CWJ (Continuous White-Noise Jerk) block Q matrix
dt2 = dt ** 2
dt3 = dt ** 3
dt4 = dt ** 4
dt5 = dt ** 5

c_pp = dt5 / 20.0   # position variance
c_pv = dt4 / 8.0    # position-velocity coupling
c_pa = dt3 / 6.0    # position-acceleration coupling
c_vv = dt3 / 3.0    # velocity variance
c_va = dt2 / 2.0    # velocity-acceleration coupling
c_aa = dt           # acceleration variance

# Axis-specific jerk intensities (m^2 / s^5)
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

x0 = np.array([
    [measurements[0, 0]],
    [measurements[0, 1]],
    [0.0],
    [0.0],
    [0.0],
    [0.0],
])
P0 = np.eye(6) * 10.0

# 3. Initialize 6D Kalman Filter
kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x0=x0, P0=P0)

# 4. Run filter loop
est_pos, innov_x, bound_x, innov_y, bound_y = [], [], [], [], []
for z in measurements:
    if np.any(np.isnan(z)):
        state = kf.step(None)
        innov_x.append(np.nan)
        bound_x.append(np.nan)
        innov_y.append(np.nan)
        bound_y.append(np.nan)
    else:
        state = kf.step(z)
        innov_x.append(kf.last_y[0, 0])
        bound_x.append(2.0 * np.sqrt(kf.last_S[0, 0]))
        innov_y.append(kf.last_y[1, 0])
        bound_y.append(2.0 * np.sqrt(kf.last_S[1, 1]))
    est_pos.append([state[0, 0], state[1, 0]])

est_pos = np.array(est_pos)
innov_x, bound_x = np.array(innov_x), np.array(bound_x)
innov_y, bound_y = np.array(innov_y), np.array(bound_y)

# 5. Compute RMSE & Innovation diagnostics
valid_mask = ~np.isnan(measurements[:, 0])
dropout_mask = np.isnan(measurements[:, 0])

raw_rmse = np.sqrt(np.mean(np.sum((measurements[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
kf_valid_rmse = np.sqrt(np.mean(np.sum((est_pos[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
kf_dropout_rmse = np.sqrt(np.mean(np.sum((est_pos[dropout_mask] - true_pos[dropout_mask]) ** 2, axis=1)))
kf_overall_rmse = np.sqrt(np.mean(np.sum((est_pos - true_pos) ** 2, axis=1)))

within_2sigma_x = np.mean(np.abs(innov_x[valid_mask]) <= bound_x[valid_mask]) * 100
within_2sigma_y = np.mean(np.abs(innov_y[valid_mask]) <= bound_y[valid_mask]) * 100

print(f"Raw Sensor RMSE (GPS ON):        {raw_rmse:.3f} m")
print(f"Kalman Filter RMSE (GPS ON):     {kf_valid_rmse:.3f} m")
print(f"Kalman Filter RMSE (DROPOUT):    {kf_dropout_rmse:.3f} m")
print(f"Kalman Filter RMSE (OVERALL):    {kf_overall_rmse:.3f} m")
print(f"Innovations within ±2√S x:       {within_2sigma_x:.1f}% (target ~95%)")
print(f"Innovations within ±2√S y:       {within_2sigma_y:.1f}% (target ~95%)")

# 6. Plots
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
steps = np.arange(len(measurements))

ax1.plot(true_pos[:, 0], true_pos[:, 1], 'g--', linewidth=2, label='True Path')
ax1.scatter(measurements[:, 0], measurements[:, 1], color='red', s=12, alpha=0.45,
            label='Noisy Sensor (with dropouts)')
ax1.plot(est_pos[:, 0], est_pos[:, 1], 'b-', linewidth=2,
         label=f'6D Kalman (q_x={q_x}, q_y={q_y})')
ax1.set_title(f'6D Tracking (Raw: {raw_rmse:.2f} m -> KF ON: {kf_valid_rmse:.2f} m)')
ax1.set_xlabel('X Position (m)')
ax1.set_ylabel('Y Position (m)')
ax1.legend()
ax1.grid(True)
ax1.axis('equal')

ax2.plot(steps, innov_x, 'b.', markersize=4, label='Innovation y_x')
ax2.plot(steps, bound_x, 'r--', linewidth=1.2, label='+2√S / -2√S')
ax2.plot(steps, -bound_x, 'r--', linewidth=1.2)
ax2.axhline(0, color='black', linewidth=0.8, alpha=0.6)
ax2.set_title(f'Innovation Check X (q_x={q_x} | ±2√S: {within_2sigma_x:.1f}%)')
ax2.set_xlabel('Time Step')
ax2.set_ylabel('Innovation (m)')
ax2.legend()
ax2.grid(True)

ax3.plot(steps, innov_y, 'b.', markersize=4, label='Innovation y_y')
ax3.plot(steps, bound_y, 'r--', linewidth=1.2, label='+2√S / -2√S')
ax3.plot(steps, -bound_y, 'r--', linewidth=1.2)
ax3.axhline(0, color='black', linewidth=0.8, alpha=0.6)
ax3.set_title(f'Innovation Check Y (q_y={q_y} | ±2√S: {within_2sigma_y:.1f}%)')
ax3.set_xlabel('Time Step')
ax3.set_ylabel('Innovation (m)')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.show()