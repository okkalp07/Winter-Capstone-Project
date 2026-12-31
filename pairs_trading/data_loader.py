from pathlib import Path
import numpy as np
import pandas as pd


def load_pair_data(
    ticker_a="XOM",
    ticker_b="CVX",
    start="2023-01-01",
    end="2026-12-01",
    data_dir=None,
):
    cache_dir = Path(data_dir) if data_dir is not None else Path(__file__).parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / f"{ticker_a}_{ticker_b}_{start}_{end}.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        source_label = f"Cached CSV ({csv_path.name})"
    else:
        import yfinance as yf

        raw = yf.download([ticker_a, ticker_b], start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty or "Close" not in raw:
            raise RuntimeError(f"Failed to download data for {ticker_a}, {ticker_b} ({start} to {end}).")
        df = raw["Close"][[ticker_a, ticker_b]].dropna()
        source_label = f"Yahoo Finance -> Saved CSV ({csv_path.name})"

    if not isinstance(df.index, pd.DatetimeIndex) or df.index.hasnans:
        raise ValueError("Each price row needs a valid date.")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and in chronological order.")
    prices = df[[ticker_a, ticker_b]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Both price series must contain finite positive values.")
    if len(df) < 100:
        raise ValueError("Insufficient overlapping price history.")
    if not csv_path.exists():
        df.to_csv(csv_path)
    return df.index, prices[:, 0], prices[:, 1], source_label
