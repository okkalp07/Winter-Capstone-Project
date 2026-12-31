"""Average the tracking errors over 50 independent sensor noise sequences."""

import numpy as np

if __package__:
    from .fusion import print_metrics, simulate
else:
    from fusion import print_metrics, simulate


def run_imu_gps_single_seed(seed=42, q_val=None, dt=0.1, gps_noise_std=1.2, imu_noise_std=0.15):
    # Older callers passed q_val. Q is determined by the acceleration noise and dt.
    return simulate(seed, dt, gps_noise_std, imu_noise_std).metrics()


if __name__ == "__main__":
    seeds = range(1, 250, 5)
    results = [run_imu_gps_single_seed(seed) for seed in seeds]
    print(f"Mean of {len(results)} runs")
    print_metrics(np.mean(results, axis=0))
