# Research notes

Sources this lab is built from. Only references I am confident about
are listed; equations in the code follow the notation of the first
source.

## Primary reference

- **Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles
  and Practice* (3rd ed.)**, OTexts, freely available at
  <https://otexts.com/fpp3/>. Used for: classical decomposition
  (ch. 3), forecast accuracy metrics MAE/RMSE/MAPE/sMAPE/MASE and
  time-series cross-validation / rolling-origin evaluation (§5.8,
  §5.10), exponential smoothing including Holt's method and
  Holt-Winters (§8.1–8.3), AR models and differencing (ch. 9), and
  prediction intervals (ch. 5).

## Original method papers

- **Holt, C. C. (1957).** "Forecasting Seasonals and Trends by
  Exponentially Weighted Moving Averages." ONR memorandum; reprinted
  in *International Journal of Forecasting* 20(1), 2004, pp. 5–10.
  The level + trend recursions implemented in `smoothing.go`.
- **Winters, P. R. (1960).** "Forecasting Sales by Exponentially
  Weighted Moving Averages." *Management Science* 6(3), pp. 324–342.
  Adds the seasonal component — the additive form is implemented
  here.
- **Box, G. E. P., & Jenkins, G. M. (1970).** *Time Series
  Analysis: Forecasting and Control.* Holden-Day. The ARIMA
  framework: differencing to stationarity, then ARMA modelling of
  the result. This lab implements the AR(p) and differencing parts;
  MA terms and full ARIMA estimation (MLE) are out of scope.
- **Dickey, D. A., & Fuller, W. A. (1979).** "Distribution of the
  Estimators for Autoregressive Time Series with a Unit Root."
  *Journal of the American Statistical Association* 74(366),
  pp. 427–431. Basis of the ADF-style check in `stationarity.go`;
  see that file for why this implementation is a teaching version,
  not a full ADF test.

## Design choices informed by the sources

- **MASE scaling by seasonal-naive in-sample MAE** follows FPP3
  §5.8, so MASE < 1 reads as "beats seasonal naive".
- **Rolling-origin evaluation** (refit at each origin, forecast
  forward, never peek) follows FPP3's time-series cross-validation
  instead of a single train/test split.
- **Grid search on one-step SSE** stands in for likelihood-based
  estimation of smoothing parameters; FPP3 §8.4 describes the full
  state-space / likelihood approach this lab deliberately skips.
- **Yule-Walker vs OLS** for AR(p): both are standard textbook
  estimators (Box-Jenkins tradition); the lab implements both so
  their agreement on synthetic data can be checked directly.
