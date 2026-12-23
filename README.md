# time-series-forecasting-lab

Classical time-series forecasting implemented from first principles
in Go — standard library only, no ML/statistics packages. Built as a
learning lab: every method is small enough to read, and every claim
is checked against seeded synthetic data with known ground truth.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## What's inside

| Concept | Implementation |
|---|---|
| Classical decomposition | Additive trend (centered MA, 2×m for even period) + seasonal indices + remainder |
| Exponential smoothing | SES, Holt's linear trend, additive Holt-Winters, fit by grid search on one-step SSE |
| Autoregression | AR(p) by Yule-Walker (Toeplitz autocovariance solve) and by OLS, both from scratch |
| Differencing | Lag-1 and seasonal differencing |
| Stationarity | Simplified ADF-style unit-root check (see limitations) |
| Evaluation | Rolling-origin backtest (refit per origin, no look-ahead) |
| Metrics | MAE, RMSE, MAPE, sMAPE, MASE |
| Prediction intervals | Gaussian (σ·√step) and residual bootstrap |
| Baselines | Naive and seasonal-naive — the bars every method must clear |

## Demo results (actual run)

Seeded synthetic daily electricity demand: 420 days, base 100 MW +
0.08 MW/day trend + weekly pattern + annual sine + Gaussian noise
(σ = 2.5 MW). Rolling-origin backtest, initial train 280 days,
14-day horizon, step 14, 10 origins:

| Method | MAE | RMSE | MAPE % | sMAPE % | MASE |
|---|---|---|---|---|---|
| naive | 7.049 | 8.409 | 5.458 | 5.670 | 2.590 |
| seasonal-naive | 2.877 | 3.497 | 2.241 | 2.263 | 1.057 |
| SES | 4.664 | 5.353 | 3.632 | 3.683 | 1.714 |
| Holt | 4.125 | 4.937 | 3.263 | 3.256 | 1.516 |
| **Holt-Winters** | **2.032** | **2.537** | **1.590** | **1.592** | **0.747** |
| AR(2) on differences | 6.071 | 7.345 | 4.695 | 4.846 | 2.231 |

Reading the table: Holt-Winters wins because the series is exactly
what it models — trend plus weekly seasonality — cutting RMSE ~27%
below seasonal-naive (MASE 0.747 < 1). SES/Holt lose to
seasonal-naive because they have no seasonal component. AR(2) on
first differences loses badly for the same reason: lag-1
differencing removes the trend but not the weekly pattern, and two
AR lags cannot represent a 7-day cycle. That failure is the point of
including it — method choice has to match series structure.

Decomposition recovers the planted weekly indices
(−6, +2, +4, +5, +3, −2, −6) as
(−5.25, +1.88, +3.93, +4.49, +2.82, −1.89, −5.97); the blur comes
from the annual sine and noise. The full Holt-Winters fit
(α=0.05, β=0.05, γ=0.10) has one-step residual σ = 2.529 MW, close
to the planted noise σ = 2.5 MW.

## Theory in brief

- **SES**: `level_t = α·y_t + (1−α)·level_{t−1}`, flat forecast.
  Optimal for a random-walk-plus-noise (local level) series.
- **Holt**: adds a trend state; forecast `level + h·trend`.
- **Holt-Winters (additive)**: adds a seasonal state per phase;
  forecast `level + h·trend + s_phase`.
- **AR(p)**: `y_t = c + φ₁y_{t−1} + … + φ_p y_{t−p} + e_t`.
  Yule-Walker solves the autocovariance system Γφ = γ; OLS
  regresses y_t on its lags. On synthetic AR(1) data (c=1, φ=0.7)
  both recover φ ≈ 0.696, c ≈ 1.033.
- **MASE** scales MAE by the in-sample seasonal-naive MAE, so it is
  comparable across series and < 1 means "beats seasonal naive".
- **Rolling-origin backtest**: repeatedly fit on the past only and
  forecast forward — the honest way to estimate forecast skill.

## Run it

```bash
go run ./cmd/forecast      # full demo: decomposition, ADF, backtest, intervals
go run ./examples/basic    # tiny SES/Holt/AR example
go test ./...              # hand-calculation + recovery + backtest tests
go vet ./...
```

Requires Go 1.22+. No external dependencies.

## Skills demonstrated

Go (stdlib-only), time-series analysis, exponential smoothing
(SES/Holt/Holt-Winters), autoregressive models, Yule-Walker and OLS
estimation, classical decomposition, stationarity testing,
rolling-origin backtesting, forecast accuracy metrics, prediction
intervals (Gaussian + bootstrap), linear algebra from scratch
(Gaussian elimination, matrix inversion), test design with
hand-calculated and ground-truth-recovery cases.

## Limitations

- The ADF-style check is a teaching implementation: one asymptotic
  5% critical value (−2.86, constant-only), caller-fixed lag order,
  no trend term, no MacKinnon finite-sample correction. Borderline
  results are inconclusive; use a real stats package for decisions.
- Smoothing parameters come from a coarse grid search on one-step
  SSE, not likelihood optimization — fitted values can land on grid
  edges (the demo's α = 0.05 does).
- Prediction intervals widen like √step (random-walk error
  accumulation), an approximation rather than exact state-space
  forecast variance.
- Additive seasonality only; no multiplicative Holt-Winters, no MA
  terms / full ARIMA, no exogenous regressors.
- All results are on synthetic data with planted structure. They
  verify the implementations, not real-world forecast skill.

## References

See [docs/RESEARCH.md](docs/RESEARCH.md) — Hyndman &
Athanasopoulos, *Forecasting: Principles and Practice* (otexts.com/fpp3);
Holt (1957/2004); Winters (1960); Box & Jenkins (1970);
Dickey & Fuller (1979). Design notes in
[docs/DESIGN.md](docs/DESIGN.md).

## License

MIT — see [LICENSE](LICENSE).
