import numpy as np
from fourvariables_2tracked_infinity_pathshaped.kalman_filter import KalmanFilter
from fourvariables_2tracked_infinity_pathshaped.simulator import generate_tracking_data


def run_4d_single_seed(seed=42, q_x=0.038, q_y=0.115, dt=0.1, sensor_noise_std=1.2):
    # 1. Generate simulated data for this seed
    true_pos, measurements = generate_tracking_data(
        steps=200, dt=dt, noise_std=sensor_noise_std, seed=seed
    )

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

    Q = np.diag([q_x, q_y, q_x, q_y])
    R = np.eye(2) * (sensor_noise_std ** 2)

    x0 = np.array([
        [measurements[0, 0]],
        [measurements[0, 1]],
        [0.0],
        [0.0]
    ])
    P0 = np.eye(4) * 10.0

    # 3. Initialize and run Kalman Filter
    kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x0=x0, P0=P0)

    est_pos = []
    innov_x, bound_x = [], []
    innov_y, bound_y = [], []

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

    # 4. Compute RMSE & ±2√S containment (GPS ON steps)
    valid_mask = ~np.isnan(measurements[:, 0])
    raw_rmse = np.sqrt(np.mean(np.sum((measurements[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
    kf_rmse = np.sqrt(np.mean(np.sum((est_pos[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
    dropout_mask = np.isnan(measurements[:, 0])
    kf_dropout_rmse = np.sqrt(np.mean(np.sum((est_pos[dropout_mask] - true_pos[dropout_mask]) ** 2, axis=1)))
    kf_overall_rmse = np.sqrt(np.mean(np.sum((est_pos - true_pos) ** 2, axis=1)))

    within_2sigma_x = np.mean(np.abs(innov_x[valid_mask]) <= bound_x[valid_mask]) * 100.0
    within_2sigma_y = np.mean(np.abs(innov_y[valid_mask]) <= bound_y[valid_mask]) * 100.0

    return raw_rmse, kf_rmse, kf_dropout_rmse, kf_overall_rmse, within_2sigma_x, within_2sigma_y


if __name__ == "__main__":
    # --- Tune your q_x and q_y here ---
    q_x = 0.07
    q_y = 0.15
    seeds = list(range(1, 250, 5))  # 50 seeds: 1, 6, 11, ..., 246

    results = np.array([run_4d_single_seed(seed=s, q_x=q_x, q_y=q_y) for s in seeds])
    raw_rmses = results[:, 0]
    kf_rmses = results[:, 1]
    kf_dropout_rmses = results[:, 2]
    kf_overall_rmses = results[:, 3]
    in_2s_x = results[:, 4]
    in_2s_y = results[:, 5]

    print(f"4D CONSTANT VELOCITY (50 SEEDS | q_x={q_x}, q_y={q_y})")
    print(f"Seeds: {seeds[0]} to {seeds[-1]} (step=5, count={len(seeds)})")
    print("Metric                     |   Avg   |   Min   |   Max   |")
    print(f"Raw Sensor RMSE (GPS ON)   | {np.mean(raw_rmses):6.3f}m | {np.min(raw_rmses):6.3f}m | {np.max(raw_rmses):6.3f}m |")
    print(f"Kalman RMSE (GPS ON)       | {np.mean(kf_rmses):6.3f}m | {np.min(kf_rmses):6.3f}m | {np.max(kf_rmses):6.3f}m |")
    print(f"Kalman RMSE (Blackout)     | {np.mean(kf_dropout_rmses):6.3f}m | {np.min(kf_dropout_rmses):6.3f}m | {np.max(kf_dropout_rmses):6.3f}m |")
    print(f"Kalman RMSE (Overall)      | {np.mean(kf_overall_rmses):6.3f}m | {np.min(kf_overall_rmses):6.3f}m | {np.max(kf_overall_rmses):6.3f}m |")
    print(f"±2√S Inside Band X         | {np.mean(in_2s_x):6.1f}% | {np.min(in_2s_x):6.1f}% | {np.max(in_2s_x):6.1f}% | (target ~95%)")
    print(f"±2√S Inside Band Y         | {np.mean(in_2s_y):6.1f}% | {np.min(in_2s_y):6.1f}% | {np.max(in_2s_y):6.1f}% | (target ~95%)")
