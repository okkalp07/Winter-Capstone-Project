import numpy as np
from kalman_filter import KalmanFilter
from simulator import generate_tracking_data


def run_6d_single_seed(seed=42, q_x=0.02, q_y=0.46, dt=0.1, sensor_noise_std=1.2):
    true_pos, measurements = generate_tracking_data(
        steps=200, dt=dt, noise_std=sensor_noise_std, seed=seed
    )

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
    dt2 = dt ** 2
    dt3 = dt ** 3
    dt4 = dt ** 4
    dt5 = dt ** 5

    c_pp = dt5 / 20.0
    c_pv = dt4 / 8.0
    c_pa = dt3 / 6.0
    c_vv = dt3 / 3.0
    c_va = dt2 / 2.0
    c_aa = dt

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

    kf = KalmanFilter(F=F, H=H, Q=Q, R=R, x0=x0, P0=P0)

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

    valid_mask = ~np.isnan(measurements[:, 0])
    dropout_mask = np.isnan(measurements[:, 0])

    raw_rmse = np.sqrt(np.mean(np.sum((measurements[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
    kf_valid_rmse = np.sqrt(np.mean(np.sum((est_pos[valid_mask] - true_pos[valid_mask]) ** 2, axis=1)))
    kf_dropout_rmse = np.sqrt(np.mean(np.sum((est_pos[dropout_mask] - true_pos[dropout_mask]) ** 2, axis=1)))
    kf_overall_rmse = np.sqrt(np.mean(np.sum((est_pos - true_pos) ** 2, axis=1)))

    in_2s_x = np.mean(np.abs(innov_x[valid_mask]) <= bound_x[valid_mask]) * 100
    in_2s_y = np.mean(np.abs(innov_y[valid_mask]) <= bound_y[valid_mask]) * 100

    return raw_rmse, kf_valid_rmse, kf_dropout_rmse, kf_overall_rmse, in_2s_x, in_2s_y


if __name__ == "__main__":
    q_values = [(0.3163, 10)]
    seeds = list(range(1, 247, 5))  # 50 seeds: 1, 6, 11, ..., 246

    for q_x, q_y in q_values:
        results = np.array([
            run_6d_single_seed(seed=seed, q_x=q_x, q_y=q_y)
            for seed in seeds
        ])

        raw_rmses, kf_on_rmses, kf_blk_rmses, kf_all_rmses = results[:, 0], results[:, 1], results[:, 2], results[:, 3]
        in_2s_x, in_2s_y = results[:, 4], results[:, 5]

        print(f"\n6D CONSTANT ACCELERATION (50 SEEDS | q_x={q_x}, q_y={q_y})")
        print(f"Seeds: {seeds[0]} to {seeds[-1]} (step=5, count={len(seeds)})")
        print("Metric                     |   Avg   |   Min   |   Max   |")
        print(f"Raw Sensor RMSE (GPS ON)   | {np.mean(raw_rmses):6.3f}m | {np.min(raw_rmses):6.3f}m | {np.max(raw_rmses):6.3f}m |")
        print(f"Kalman RMSE (GPS ON)       | {np.mean(kf_on_rmses):6.3f}m | {np.min(kf_on_rmses):6.3f}m | {np.max(kf_on_rmses):6.3f}m |")
        print(f"Kalman RMSE (Blackout)     | {np.mean(kf_blk_rmses):6.3f}m | {np.min(kf_blk_rmses):6.3f}m | {np.max(kf_blk_rmses):6.3f}m |")
        print(f"Kalman RMSE (Overall)      | {np.mean(kf_all_rmses):6.3f}m | {np.min(kf_all_rmses):6.3f}m | {np.max(kf_all_rmses):6.3f}m |")
        print(f"±2√S Inside Band X         | {np.mean(in_2s_x):6.1f}% | {np.min(in_2s_x):6.1f}% | {np.max(in_2s_x):6.1f}% | (target ~95%)")
        print(f"±2√S Inside Band Y         | {np.mean(in_2s_y):6.1f}% | {np.min(in_2s_y):6.1f}% | {np.max(in_2s_y):6.1f}% | (target ~95%)")