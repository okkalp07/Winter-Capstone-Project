import numpy as np

seed = 42
def generate_tracking_data(steps=200, dt=0.1, noise_std=1.2, seed=seed):
    """
    Generates a 2D figure-8 target path with noisy position readings and two signal dropouts.
    Returns:
      - true_positions: (steps, 2) exact [x, y] coordinates
      - measurements:   (steps, 2) noisy [x, y] readings (NaN during dropouts)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(steps) * dt
    omega = 2.0 * np.pi / (steps * dt)

    true_x = 15.0 * np.sin(omega * t)
    true_y = 10.0 * np.sin(2.0 * omega * t)
    true_positions = np.column_stack((true_x, true_y))

    noise = rng.normal(0.0, noise_std, size=true_positions.shape)
    measurements = true_positions + noise

    measurements[60:78] = np.nan
    measurements[130:145] = np.nan

    return true_positions, measurements

#to plot the path along with the sensor readings 
def plot_tracking_data(steps=200, dt=0.1, noise_std=1.2, seed=seed):
    """Show the true path, GPS readings, and path sections with GPS blackouts."""
    import matplotlib.pyplot as plt

    true_positions, measurements = generate_tracking_data(
      steps=steps, dt=dt, noise_std=noise_std, seed=seed
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(
      true_positions[:, 0], true_positions[:, 1],
      color="navy", linewidth=2, label="True path"
    )
    valid = np.isfinite(measurements).all(axis=1)
    ax.scatter(
      measurements[valid, 0], measurements[valid, 1],
      color="darkorange", s=22, alpha=0.75, label="GPS sensor points"
    )

    blackout_ranges = ((60, 78), (130, 145))
    for number, (start, end) in enumerate(blackout_ranges, start=1):
      # Highlight the true path traversed while GPS measurements are missing.
      ax.plot(
        true_positions[start:end, 0], true_positions[start:end, 1],
        color="crimson", linewidth=5, alpha=0.65,
        label="GPS blackout area" if number == 1 else None
      )
      middle = (start + end - 1) // 2
      ax.annotate(
        f"Blackout {number}",
        xy=true_positions[middle], xytext=(8, 8),
        textcoords="offset points", color="crimson"
      )

    ax.set_title(f"Figure-8 Path and GPS Measurements (seed={seed})")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_tracking_data()
