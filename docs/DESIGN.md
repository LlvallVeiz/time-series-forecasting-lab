# Design

## Layout

```
cmd/forecast/        end-to-end CLI demo
examples/basic/      minimal SES/Holt/AR example
internal/ts/         the library, one file per concept
  series.go          mean/variance, differencing, ACF
  decompose.go       classical additive decomposition
  smoothing.go       SES, Holt, Holt-Winters (+ grid-search fitting)
  ar.go              linear algebra, OLS, AR(p) Yule-Walker + OLS
  stationarity.go    simplified ADF-style unit-root check
  metrics.go         MAE, RMSE, MAPE, sMAPE, MASE
  backtest.go        naive baselines + rolling-origin backtest
  interval.go        Gaussian + residual-bootstrap intervals
  dataset.go         seeded synthetic series with known ground truth
  *_test.go          hand-calculation and recovery tests
docs/                RESEARCH.md, DESIGN.md
```

## Decisions

- **Standard library only.** Every number the demo prints comes
  from code in this repo: Gaussian elimination for linear systems,
  normal equations for OLS, `math.Erfinv` for normal quantiles.
  Nothing is delegated to an ML/statistics library.
- **Synthetic data with planted structure.** The demand series
  (base + trend + weekly pattern + annual sine + seeded noise)
  gives a ground truth: decomposition should recover the weekly
  indices, AR fits should recover planted coefficients, and the
  backtest ranking is interpretable. Real data would make every
  claim unfalsifiable in a lab this size.
- **Grid search instead of an optimizer.** Smoothing parameters are
  chosen by minimizing one-step SSE over a coarse grid. It is
  transparent and deterministic; the cost is parameter resolution
  (e.g. the demo's Holt-Winters alpha lands on the 0.05 grid edge).
- **Normal equations for OLS.** Fine for the small, well-scaled
  design matrices here (AR lags, ADF regression). Noted in code
  that production work would use QR decomposition.
- **Honest approximations, labelled.** The ADF check uses one
  asymptotic critical value and fixed lags; prediction intervals
  widen like sqrt(step) (random-walk error accumulation) rather
  than exact state-space variances. Both say so in their doc
  comments and in the README limitations.

## Verification strategy

- Hand-calculated unit tests for SES, Holt, and every metric.
- Exact-reconstruction test for decomposition on a noiseless
  trend + seasonal series.
- Coefficient-recovery tests for AR(1)/AR(2) under both
  Yule-Walker and OLS on seeded synthetic data.
- Backtest test asserting Holt-Winters beats seasonal-naive by a
  margin measured from real runs (RMSE ratio < 0.85; observed
  2.537 / 3.497 ≈ 0.73), not an aspirational threshold.
- Stationarity test: stationary AR(1) rejects the unit root, a
  seeded random walk does not, its difference does.
