import numpy as np
import matplotlib.pyplot as plt
from fourvariables_2tracked_infinity_pathshaped.kalman_filter import KalmanFilter
from fourvariables_2tracked_infinity_pathshaped.simulator import generate_tracking_data

# 1. Generate simulated data
dt = 0.1
sensor_noise_std = 1.2
true_pos, measurements = generate_tracking_data(steps=200, dt=dt, noise_std=sensor_noise_std)

# 2. Define the n=4, m=2 system matrices
F = np.array([
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1,  0],
    [0, 0, 0,  1]
])

H = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
])

# # tune Q here (for single q value)
# q_val = 0.0369
# Q = np.eye(4) * q_val

#tune your q here for different values
q_x = 0.038
q_y = 0.115
Q = np.diag([q_x, q_y, q_x, q_y])

#Tune r is you want (not necessary depends on the sensor's datasheet)
r_val = sensor_noise_std ** 2
R = np.eye(2) * r_val

# ----------------------------------------------

x0 = np.array([
    [measurements[0, 0]],
    [measurements[0, 1]],
    [0.0],
    [0.0]
])
P0 = np.eye(4) * 10.0

# 3. Initialize Kalman Filter
kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x0=x0, P0=P0)

# 4. Run the filter loop using step(z)
est_pos = [] #rn a empty list to collect the filters estimates values
#est_pos stores the Kalman Filter's estimated [x, y] coordinates for every single time step (all 200 of them)—including the dropouts.
#for the x coordinate
innov_x = [] #the innovation or the suprise which the filter will give
bound_x = [] #the variance which is the +-root of S (std)

#for y coourdinate
innov_y = []
bound_y = []


for z in measurements:
    if np.any(np.isnan(z)):  #if missing (gps lost) CHKS for X or Y is missing both shld be there
        # Signal dropout: predict only no update <P grows> <NO DATA FROM SENSOR PREDICTION OLY>
        state = kf.step(None)  #see the step func in our kalman class so z = none so will call  only predict n not update
        innov_x.append(np.nan)
        bound_x.append(np.nan)
        innov_y.append(np.nan)
        bound_y.append(np.nan)
    else:
        state = kf.step(z)  #normal functioning when gps is there <both predict n update ran>
        innov_x.append(kf.last_y[0, 0])
        bound_x.append(2.0 * np.sqrt(kf.last_S[0, 0]))
        innov_y.append(kf.last_y[1, 0])                    
        bound_y.append(2.0 * np.sqrt(kf.last_S[1, 1]))

    est_pos.append([state[0, 0], state[1, 0]])

est_pos = np.array(est_pos) 
innov_x = np.array(innov_x)
bound_x = np.array(bound_x)
innov_y = np.array(innov_y) 
bound_y = np.array(bound_y)

# 5. Compute RMSE (only where GPS was available) (AS considering blackout regions wont be an accurate) (rmse = root means sqr error) (sensor/filter vs true)
valid_mask = ~np.isnan(measurements[:, 0])
blackout_mask = ~valid_mask
raw_rmse = np.sqrt(np.mean(np.sum((measurements[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
kf_rmse = np.sqrt(np.mean(np.sum((est_pos[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
kf_rmse_blackout = np.sqrt(np.mean(np.sum((est_pos[blackout_mask] - true_pos[blackout_mask]) ** 2, axis=1)))
kf_rmse_overall = np.sqrt(np.mean(np.sum((est_pos - true_pos) ** 2, axis=1)))

within_2sigma_x = np.mean(np.abs(innov_x[valid_mask]) <= bound_x[valid_mask]) * 100
within_2sigma_y = np.mean(np.abs(innov_y[valid_mask]) <= bound_y[valid_mask]) * 100

print(f"Raw Sensor RMSE:           {raw_rmse:.3f} m")
print(f"Kalman Filter RMSE (GPS available): {kf_rmse:.3f} m")
print(f"Kalman Filter RMSE (blackout):      {kf_rmse_blackout:.3f} m")
print(f"Kalman Filter RMSE (overall):       {kf_rmse_overall:.3f} m")
print(f"Innovations within ±2√S x: {within_2sigma_x:.1f}% (target ~95%)")
print(f"Innovations within ±2√S y: {within_2sigma_y:.1f}% (target ~95%)")

# # 6. Plots: trajectory + x diagnostic + y diagnostic  (FOR SINGLE Q VALUES) (UNCOMMENT THIS AND COMMENT SECTION 7)
# fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
# steps = np.arange(len(measurements))

# # Left: 2D trajectory
# ax1.plot(true_pos[:, 0], true_pos[:, 1], 'g--', linewidth=2, label='True Path')
# ax1.scatter(measurements[:, 0], measurements[:, 1], color='red', s=12, alpha=0.45,
#             label='Noisy Sensor (with dropouts)')
# ax1.plot(est_pos[:, 0], est_pos[:, 1], 'b-', linewidth=2, label=f'Kalman Estimate (q={q_val})')
# ax1.set_title(f'2D Object Tracking (Raw RMSE: {raw_rmse:.2f} m → KF RMSE: {kf_rmse:.2f} m)')
# ax1.set_xlabel('X Position (m)')
# ax1.set_ylabel('Y Position (m)')
# ax1.legend()
# ax1.grid(True)
# ax1.axis('equal')

# # Middle: x innovation check
# ax2.plot(steps, innov_x, 'b.', markersize=4, label='Innovation y_x')
# ax2.plot(steps, bound_x, 'r--', linewidth=1.2, label='+2√S / -2√S')
# ax2.plot(steps, -bound_x, 'r--', linewidth=1.2)
# ax2.axhline(0, color='black', linewidth=0.8, alpha=0.6)
# ax2.set_title(f'Innovation Check X (±2√S: {within_2sigma_x:.1f}% inside)')
# ax2.set_xlabel('Time Step')
# ax2.set_ylabel('Innovation (m)')
# ax2.legend()
# ax2.grid(True)

# # Right: y innovation check (new)
# ax3.plot(steps, innov_y, 'b.', markersize=4, label='Innovation y_y')
# ax3.plot(steps, bound_y, 'r--', linewidth=1.2, label='+2√S / -2√S')
# ax3.plot(steps, -bound_y, 'r--', linewidth=1.2)
# ax3.axhline(0, color='black', linewidth=0.8, alpha=0.6)
# ax3.set_title(f'Innovation Check Y (±2√S: {within_2sigma_y:.1f}% inside)')
# ax3.set_xlabel('Time Step')
# ax3.set_ylabel('Innovation (m)')
# ax3.legend()
# ax3.grid(True)

# plt.tight_layout()
# plt.show()   # or plt.savefig("tracking_result.png", dpi=150) if you're not in an interactive window


# 7. Plots: trajectory + x diagnostic + y diagnostic  (FOR MULTIPLE Q VALUES) (UNCOMMENT THIS AND COMMENT SECTION 6)
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
steps = np.arange(len(measurements))

# Left: 2D trajectory
ax1.plot(true_pos[:, 0], true_pos[:, 1], 'g--', linewidth=2, label='True Path')
ax1.scatter(measurements[:, 0], measurements[:, 1], color='red', s=12, alpha=0.45,
            label='Noisy Sensor (with dropouts)')
ax1.plot(est_pos[:, 0], est_pos[:, 1], 'b-', linewidth=2,
         label=f'Kalman Estimate (q_x={q_x}, q_y={q_y})')
ax1.set_title(f'2D Object Tracking (Raw RMSE: {raw_rmse:.2f} m → KF RMSE: {kf_rmse:.2f} m)')
ax1.set_xlabel('X Position (m)')
ax1.set_ylabel('Y Position (m)')
ax1.legend()
ax1.grid(True)
ax1.axis('equal')

# Middle: x innovation check
ax2.plot(steps, innov_x, 'b.', markersize=4, label='Innovation y_x')
ax2.plot(steps, bound_x, 'r--', linewidth=1.2, label='+2√S / -2√S')
ax2.plot(steps, -bound_x, 'r--', linewidth=1.2)
ax2.axhline(0, color='black', linewidth=0.8, alpha=0.6)
ax2.set_title(f'Innovation Check X (q_x={q_x} | ±2√S: {within_2sigma_x:.1f}% inside)')
ax2.set_xlabel('Time Step')
ax2.set_ylabel('Innovation (m)')
ax2.legend()
ax2.grid(True)

# Right: y innovation check
ax3.plot(steps, innov_y, 'b.', markersize=4, label='Innovation y_y')
ax3.plot(steps, bound_y, 'r--', linewidth=1.2, label='+2√S / -2√S')
ax3.plot(steps, -bound_y, 'r--', linewidth=1.2)
ax3.axhline(0, color='black', linewidth=0.8, alpha=0.6)
ax3.set_title(f'Innovation Check Y (q_y={q_y} | ±2√S: {within_2sigma_y:.1f}% inside)')
ax3.set_xlabel('Time Step')
ax3.set_ylabel('Innovation (m)')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.show()   # or plt.savefig("tracking_result.png", dpi=150) if you're not in an interactive window