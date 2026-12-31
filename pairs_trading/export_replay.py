"""Export existing backtest observations for the offline browser replay."""

import json
from pathlib import Path

import numpy as np

from .data_loader import load_pair_data
from .pairs_trading import TRAIN_LEN, run_experiment


def export():
    dates, result = run_experiment()
    price_dates, xom, cvx, _ = load_pair_data()
    if not dates.equals(price_dates):
        raise ValueError("The price history changed during export.")

    # Innovation = observed log price minus the pre-update fitted log price.
    fitted = xom * np.exp(-result["innovations"])
    equity = result["equity_curve"]
    history = 59  # Earlier closes provide chart context on the first replay day.
    rows = []
    for i in range(TRAIN_LEN - history, len(dates)):
        day = i - TRAIN_LEN
        rows.append({
            "date": dates[i].date().isoformat(),
            "xom": round(float(xom[i]), 6),
            "cvx": round(float(cvx[i]), 6),
            "expected": round(float(fitted[i]), 6),
            "beta": round(float(result["betas"][i]), 6),
            "score": round(float(result["z_scores"][i]), 7),
            "target": int(result["signals"][i]),
            # A close-t signal first earns a return from close t+1 to close t+2.
            "equity": float(equity[day - 2]) if day >= 2 else 1.0,
        })

    lines = [json.dumps(row, allow_nan=False) for row in rows]
    script = f"const firstSession = {history};\nconst sessions = [\n  "
    script += ",\n  ".join(lines) + "\n];\n"
    path = Path(__file__).parent / "replay" / "sessions.js"
    temp = path.with_suffix(".tmp")
    temp.write_text(script, encoding="utf-8")
    temp.replace(path)
    print(f"Saved {len(rows) - history} replay sessions to {path.name}")


if __name__ == "__main__":
    export()
