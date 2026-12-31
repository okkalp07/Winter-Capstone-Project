from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .kalman_filter import KalmanFilter
    from .data_loader import load_pair_data
else:
    from kalman_filter import KalmanFilter
    from data_loader import load_pair_data


TRAIN_LEN = 252
WARMUP = 30
CANDIDATES = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)


def engle_granger_train_check(y_train, x_train_centered):
    """Fit the training line and test its residuals with a lag-zero regression."""
    x_mean = float(np.mean(x_train_centered))
    y_mean = float(np.mean(y_train))
    dx = x_train_centered - x_mean
    dy = y_train - y_mean
    if np.sum(dx**2) == 0:
        raise ValueError("CVX prices must vary over the training period.")
    beta_ols = float(np.sum(dx * dy) / np.sum(dx ** 2))
    alpha_ols = y_mean - beta_ols * x_mean

    resid = y_train - (alpha_ols + beta_ols * x_train_centered)
    r_lag = resid[:-1]
    dr = np.diff(resid)
    if not np.any(r_lag):
        raise ValueError("Cannot fit a residual model to a zero spread.")
    gamma = float(np.dot(r_lag, dr) / np.dot(r_lag, r_lag))
    err = dr - gamma * r_lag
    se_gamma = float(np.sqrt(np.sum(err ** 2) / (len(dr) - 1) / np.dot(r_lag, r_lag)))
    if se_gamma <= 0 or not np.isfinite(se_gamma):
        raise ValueError("Cannot estimate the residual standard error.")
    df_tstat = gamma / se_gamma
    return alpha_ols, beta_ols, df_tstat, float(np.var(err, ddof=1))


def filter_prices(log_a, log_b_centered, alpha_ols, beta_ols, resid_var, q_scale, *, innovations=None):
    """Estimate the daily slope and save each innovation before correcting the line."""
    n_days = len(log_a)
    F = np.eye(2)
    H_init = np.array([[1.0, log_b_centered[0]]])
    Q = np.eye(2) * q_scale
    R = np.array([[max(resid_var, 1e-6)]])
    x0 = np.array([[alpha_ols], [beta_ols]])
    P0 = np.diag([max(resid_var, 1e-3), 0.1])

    kf = KalmanFilter(F=F, H=H_init, Q=Q, R=R, x0=x0, P0=P0)

    betas = np.zeros(n_days)
    z_scores = np.zeros(n_days)
    for t in range(n_days):
        kf.H = np.array([[1.0, log_b_centered[t]]])
        state = kf.step(np.array([[log_a[t]]]))
        betas[t] = state[1, 0]

        z_score = kf.last_y[0, 0] / np.sqrt(kf.last_S[0, 0])
        z_scores[t] = z_score
        if innovations is not None:
            innovations[t] = kf.last_y[0, 0]

    return betas, z_scores


def calibrate_q_on_train(log_a_train, log_b_c_train, alpha_ols, beta_ols, resid_var):
    """Allow the filter to settle before measuring training coverage."""
    if len(log_a_train) <= WARMUP:
        raise ValueError("Training history must extend past the warm-up period.")
    coverage = {}
    for q in CANDIDATES:
        _, scores = filter_prices(log_a_train, log_b_c_train, alpha_ols, beta_ols, resid_var, q)
        coverage[q] = 100 * np.mean(np.abs(scores[WARMUP:]) <= 2)
    selected = min(coverage, key=lambda q: abs(coverage[q] - 95))
    return selected, coverage[selected]


def run_backtest_for_q(log_a, log_b_centered, price_a, price_b, train_len, alpha_ols, beta_ols, resid_var, q_scale):
    """Execute closing signals one session later."""
    n_days = len(log_a)
    if n_days < train_len + 3:
        raise ValueError("Next-close execution requires at least three test sessions.")
    innovations = np.empty(n_days)
    betas, z_scores = filter_prices(
        log_a, log_b_centered, alpha_ols, beta_ols, resid_var, q_scale, innovations=innovations
    )
    signals = np.zeros(n_days)  # 1 for long spread, -1 for short spread

    ENTRY_Z = 2.0
    EXIT_Z = 0.2
    TX_FEE_RATE = 0.0005  # 5 bps per leg on traded notional
    current_sig = 0

    for t in range(train_len, n_days):
        z_score = z_scores[t]
        if t >= n_days - 2:
            current_sig = 0  # Close at the final session.
        elif current_sig == 0:
            if z_score > ENTRY_Z:
                current_sig = -1
            elif z_score < -ENTRY_Z:
                current_sig = 1
        elif current_sig == 1 and z_score >= -EXIT_Z:
            current_sig = 0
        elif current_sig == -1 and z_score <= EXIT_Z:
            current_sig = 0

        signals[t] = current_sig

    # Next-close execution: signal decided at close t is executed at close t+1,
    # so it earns the close-to-close return from t+1 to t+2.
    sig_oos = signals[train_len:-1]
    beta_exec = betas[train_len:-1]
    ret_a_next = np.diff(price_a[train_len:]) / price_a[train_len:-1]
    ret_b_next = np.diff(price_b[train_len:]) / price_b[train_len:-1]

    # Use the slope for relative sizing and normalise gross exposure to one.
    gross_norm = 1.0 + np.abs(beta_exec)
    w_a = sig_oos / gross_norm
    w_b = -sig_oos * beta_exec / gross_norm

    gross_ret = w_a[:-1] * ret_a_next[1:] + w_b[:-1] * ret_b_next[1:]

    # The absolute weights sum to one on entry and exit. Rebalancing is uncosted.
    pos_changes = np.diff(sig_oos, prepend=0.0)
    exec_cost = TX_FEE_RATE * np.abs(pos_changes)
    aligned_costs = exec_cost[:-1].copy()
    aligned_costs[-1] += exec_cost[-1]  # Liquidation at the last close.

    net_ret = gross_ret - aligned_costs
    equity_curve = np.cumprod(1.0 + net_ret)
    total_return_pct = (equity_curve[-1] - 1.0) * 100.0
    sharpe = (np.mean(net_ret) / np.std(net_ret)) * np.sqrt(252) if np.std(net_ret) > 0 else 0.0
    num_trades = int(np.sum((pos_changes != 0) & (sig_oos != 0)))
    oos_z = z_scores[train_len:]
    within_2s = float(np.mean(np.abs(oos_z) <= 2.0) * 100.0)

    return {
        "q_scale": q_scale,
        "betas": betas,
        "innovations": innovations,
        "z_scores": z_scores,
        "signals": signals,
        "equity_curve": equity_curve,
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "num_trades": num_trades,
        "within_2s": within_2s,
    }



def run_experiment():
    dates, price_a, price_b, source = load_pair_data()
    if len(dates) < TRAIN_LEN + 3:
        raise ValueError("Expected at least 255 common trading sessions.")
    log_a = np.log(price_a)
    log_b = np.log(price_b)
    centered = log_b - np.mean(log_b[:TRAIN_LEN])
    train = log_a[:TRAIN_LEN], centered[:TRAIN_LEN]
    alpha, beta, stat, variance = engle_granger_train_check(*train)
    print(source)
    print(f"Training residual statistic: {stat:.2f} (cutoff -3.34)")
    if stat >= -3.34:
        raise RuntimeError("The training residuals did not pass the mean reversion check.")

    q, pct = calibrate_q_on_train(*train, alpha, beta, variance)
    print(f"Selected q = {q:.0e}, training coverage after warm-up = {pct:.1f}%")
    results = {}
    for candidate in sorted({q, 1e-5, 1e-4, 1e-3}):
        result = run_backtest_for_q(
            log_a, centered, price_a, price_b, TRAIN_LEN, alpha, beta, variance, candidate
        )
        results[candidate] = result
        print(f"q = {candidate:.0e}   Trades {result['num_trades']:2d}   "
              f"Return {result['total_return_pct']:+.2f}%   Sharpe {result['sharpe']:.2f}   "
              f"Test coverage {result['within_2s']:.1f}%")
    return dates, results[q]


def plot_results(dates, result):
    fig, (slope, score, returns) = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True, layout="constrained"
    )
    fig.suptitle(f"XOM and CVX pairs trading    |    q = {result['q_scale']:.0e}")
    slope.plot(dates, result["betas"], color="#186e72")
    slope.axvline(dates[TRAIN_LEN], color="grey", ls="--", label="Start of test period")
    slope.set_ylabel("Fitted slope")
    slope.legend()
    scores = result["z_scores"]
    score.plot(dates, scores, color="#445166", lw=0.9)
    score.axvline(dates[TRAIN_LEN], color="grey", ls="--")
    for limit in [-2, 2]:
        score.axhline(limit, color="#aa5622", ls="--", lw=1)
    signals = result["signals"]
    previous = np.r_[0, signals[:-1]]
    for side, label, color in [(1, "Long spread", "#08796f"), (-1, "Short spread", "#bd4632")]:
        entry = (previous == 0) & (signals == side)
        score.scatter(dates[entry], scores[entry], color=color, label=label, s=22, zorder=3)
    score.set_ylabel("Innovation score")
    score.legend(ncol=2, loc="upper left")
    returns.plot(dates[TRAIN_LEN + 2:], 100 * (result["equity_curve"] - 1), color="#186e72")
    returns.axhline(0, color="grey", lw=0.8)
    returns.set_ylabel("Net return (%)")
    returns.set_xlabel("Entry markers show signal dates. Trades execute at the next close.")
    for ax in (slope, score, returns):
        ax.grid(alpha=0.2)
    path = Path(__file__).parent / "output" / "pairs_trading_result.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    plot_results(*run_experiment())
