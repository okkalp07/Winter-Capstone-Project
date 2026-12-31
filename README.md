# Kalman filter project

This project applies a hand-coded Kalman filter to two examples: simulated IMU–GPS position tracking and a historical pairs-trading backtest for Exxon Mobil (XOM) and Chevron (CVX). The filter uses NumPy for matrix operations.

## Watch the simulations

- [IMU and GPS tracking](imu_gps_fusion/imu_gps_simulation.gif) follows a simulated figure eight. The blue estimate continues through two GPS outages using accelerometer readings. The dashed path is the reference used to check accuracy.
- [Effect of process noise](imu_gps_fusion/q_comparison_simulation.gif) compares three choices of Q using the same noisy GPS readings. This separate experiment estimates position, velocity and acceleration along both axes from GPS alone. The panels illustrate how the estimates change as Q changes.
- For the [market replay](pairs_trading/replay/index.html), download and extract the repository, then open the HTML file in a browser. The included files work offline. Click **Next signal** to see the first decision, then advance one trading day to see the order take effect.

## Run

From the project folder, install the requirements:

```sh
python -m pip install -r requirements.txt
```

Run the IMU–GPS simulation and its 50-run evaluation:

```sh
python imu_gps_fusion/fusion.py
python imu_gps_fusion/eval_50seeds.py
```

Run the pairs-trading backtest and regenerate its replay data:

```sh
python pairs_trading/pairs_trading.py
python -m pairs_trading.export_replay
```

To regenerate the two GIFs, run the following commands. Each script saves the animation alongside the script.

```sh
python imu_gps_fusion/animate_fusion.py
python imu_gps_fusion/animate_q_comparison.py
```

## Results and limits

The tracking plot and GIF show one run with seed 42. The table gives the mean position RMSE across 50 runs for the four-state filter. It estimates position and velocity using acceleration as an input.

| GPS status | Raw GPS | IMU and GPS filter |
| --- | ---: | ---: |
| Available | 1.673 m | 0.603 m |
| Unavailable | No reading | 0.696 m |

The simulated accelerometer has no fixed bias. A real sensor can accumulate additional error during outages.

The pairs strategy tracks the slope and intercept relating the two log prices. It uses 252 trading days for calibration. An earlier backtest influenced the calibration rule, so the later results are exploratory.

In the pairs-trading test period, the backtest opened 27 trades and returned 4.92% after the included entry and exit fees. It covers one pair and does not include slippage, borrowing costs or hedge rebalancing costs. The trading result is historical and does not predict future performance.

![Pairs-trading slope, innovation scores and simulated return](pairs_trading/output/pairs_trading_result.png)

## Authors
- [Kalp Jethani](https://github.com/okkalp07)
- [Alisha Vartak](https://github.com/AlishaVartak)

Winter Capstone Project
Indian Institute of Technology Gandhinagar
