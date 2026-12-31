import numpy as np


def generate_tracking_data(steps=200, dt=0.1, noise_std=1.2, seed=42):
    """
    Generates a 2D target path with noisy position readings and two signal dropouts.
    Returns:
      - true_positions: (steps, 2) exact [x, y] coordinates
      - measurements:   (steps, 2) noisy [x, y] readings (NaN during dropouts)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(steps) * dt
    omega = 2.0 * np.pi / (steps * dt)  # completes one full loop over total duration

    # Smooth looping 2D path
    true_x = 15.0 * np.sin(omega * t)
    true_y = 10.0 * np.sin(2.0 * omega * t)
    true_positions = np.column_stack((true_x, true_y))

    # Add Gaussian GPS noise
    noise = rng.normal(0.0, noise_std, size=true_positions.shape)
    measurements = true_positions + noise

    # Simulate two signal dropouts
    measurements[60:78] = np.nan    # Dropout 1 (18 steps = 1.8 s at dt=0.1)
    measurements[130:145] = np.nan  # Dropout 2 (15 steps = 1.5 s at dt=0.1)

    return true_positions, measurements