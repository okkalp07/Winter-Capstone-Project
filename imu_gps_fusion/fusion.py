"""Track a simulated object using accelerometer and GPS readings."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .kalman_filter import KalmanFilter
    from .sim import generate_imu_gps_data
else:
    from kalman_filter import KalmanFilter
    from sim import generate_imu_gps_data


@dataclass
class TrackingRun:
    time: np.ndarray
    truth: np.ndarray
    gps: np.ndarray
    estimate: np.ndarray
    innovation: np.ndarray
    bounds: np.ndarray

    @property
    def error(self):
        return np.sqrt(np.sum((self.estimate - self.truth) ** 2, axis=1))

    def metrics(self):
        available = np.isfinite(self.gps).all(axis=1)
        updated = np.isfinite(self.innovation).all(axis=1)
        gps_error = self.gps[available] - self.truth[available]
        error = self.error
        coverage = np.mean(np.abs(self.innovation[updated]) <= self.bounds[updated], axis=0)
        return (
            np.sqrt(np.mean(np.sum(gps_error**2, axis=1))),
            np.sqrt(np.mean(error[available]**2)),
            np.sqrt(np.mean(error[~available]**2)),
            np.sqrt(np.mean(error**2)),
            100 * coverage[0],
            100 * coverage[1],
        )


def simulate(seed=42, dt=0.1, gps_noise_std=1.2, imu_noise_std=0.15):
    truth, gps, acceleration = generate_imu_gps_data(
        steps=200, dt=dt, gps_noise_std=gps_noise_std, imu_noise_std=imu_noise_std, seed=seed
    )

    return track_readings(truth, gps, acceleration, dt, gps_noise_std, imu_noise_std)


def track_readings(truth, gps, acceleration, dt, gps_noise_std, imu_noise_std):
    """Run the same tracker on a supplied sensor stream. Truth is for display only."""
    # State order: x, y, vx, vy. GPS measures only the first two components.
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    B = np.vstack((0.5 * dt**2 * np.eye(2), dt * np.eye(2)))
    H = np.eye(2, 4)
    R = gps_noise_std**2 * np.eye(2)
    # The same acceleration error affects position and velocity.
    Q = 1e-4 * np.eye(4) + B @ (imu_noise_std**2 * np.eye(2)) @ B.T

    # The first fix sets the initial position and its variance.
    x0 = np.array([*gps[0], 0.0, 0.0])
    P0 = np.diag([gps_noise_std**2, gps_noise_std**2, 10.0, 10.0])
    kf = KalmanFilter(F, H, Q, R, x0, P0, B)
    estimate = np.empty_like(gps)
    estimate[0] = gps[0]
    innovation = np.full_like(gps, np.nan)
    bounds = np.full_like(gps, np.nan)

    for k in range(1, len(gps)):
        # Hold the acceleration at the start of the interval until the next sample.
        fix = gps[k] if np.isfinite(gps[k]).all() else None
        state = kf.step(fix, u=acceleration[k - 1])
        estimate[k] = state[:2, 0]
        if fix is not None:
            innovation[k] = kf.last_y[:, 0]
            bounds[k] = 2 * np.sqrt(np.diag(kf.last_S))

    return TrackingRun(np.arange(len(gps)) * dt, truth, gps, estimate, innovation, bounds)


def print_metrics(metrics):
    raw, available, missing, overall, inside_x, inside_y = metrics
    print(f"Raw GPS error when available: {raw:.3f} m RMSE")
    print(f"Fused error with GPS:         {available:.3f} m RMSE")
    print(f"Fused error during outages:   {missing:.3f} m RMSE")
    print(f"Fused error over the run:     {overall:.3f} m RMSE")
    print(f"Innovations within two standard deviations: x {inside_x:.1f}%, y {inside_y:.1f}%")


def plot_run(run):
    fig, (path, x_axis, y_axis) = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    path.scatter(*run.gps.T, color="#a1acba", s=12, label="GPS")
    path.plot(*run.estimate.T, color="#08796f", lw=2, label="Estimate")
    path.plot(*run.truth.T, "k--", lw=1, label="True path")
    path.set(title="IMU and GPS tracking", xlabel="x (m)", ylabel="y (m)", aspect="equal")
    path.legend(fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    for i, ax in enumerate((x_axis, y_axis)):
        ax.scatter(run.time, run.innovation[:, i], color="#08796f", s=9)
        ax.plot(run.time, run.bounds[:, i], "--", color="#a04525", label="Two standard deviations")
        ax.plot(run.time, -run.bounds[:, i], "--", color="#a04525")
        ax.axhline(0, color="grey", lw=0.7)
        ax.set(title="XY"[i] + " innovation", xlabel="Time (s)", ylabel="Innovation (m)")
        ax.legend(fontsize=8)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    run = simulate()
    print_metrics(run.metrics())
    plot_run(run)
