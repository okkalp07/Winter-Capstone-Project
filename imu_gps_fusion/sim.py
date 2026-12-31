import numpy as np


def generate_imu_gps_data(steps=200, dt=0.1, gps_noise_std=1.2, imu_noise_std=0.15, seed=42):
    """
    Generates a 2D figure-8 path with:
      - true_positions: (steps, 2) exact [x, y]
      - gps_meas:       (steps, 2) noisy [x, y] (NaN during 2 dropouts)
      - imu_acc:        (steps, 2) noisy [ax, ay] (always ON, even in dropouts)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(steps) * dt
    omega = 2.0 * np.pi / (steps * dt)

    # Exact position
    true_x = 15.0 * np.sin(omega * t)
    true_y = 10.0 * np.sin(2.0 * omega * t)
    true_positions = np.column_stack((true_x, true_y))

    # Exact acceleration (2nd derivative of position)
    true_ax = -15.0 * (omega ** 2) * np.sin(omega * t)
    true_ay = -10.0 * ((2.0 * omega) ** 2) * np.sin(2.0 * omega * t)
    true_acc = np.column_stack((true_ax, true_ay))

    # Noisy GPS + 2 dropouts
    gps_meas = true_positions + rng.normal(0.0, gps_noise_std, size=true_positions.shape)
    gps_meas[60:78] = np.nan
    gps_meas[130:145] = np.nan

    # Noisy IMU (always available)
    imu_acc = true_acc + rng.normal(0.0, imu_noise_std, size=true_acc.shape)

    return true_positions, gps_meas, imu_acc
