// Package ts implements classical time-series forecasting from first
// principles using only the Go standard library: decomposition,
// exponential smoothing, autoregression, stationarity checks,
// rolling-origin backtesting, error metrics, and prediction intervals.
package ts

import "math"

// Mean returns the arithmetic mean of y.
func Mean(y []float64) float64 {
	if len(y) == 0 {
		return math.NaN()
	}
	s := 0.0
	for _, v := range y {
		s += v
	}
	return s / float64(len(y))
}

// Variance returns the population variance of y.
func Variance(y []float64) float64 {
	if len(y) == 0 {
		return math.NaN()
	}
	m := Mean(y)
	s := 0.0
	for _, v := range y {
		d := v - m
		s += d * d
	}
	return s / float64(len(y))
}

// StdDev returns the population standard deviation of y.
func StdDev(y []float64) float64 { return math.Sqrt(Variance(y)) }

// Difference returns the lag-`lag` differences y[t] - y[t-lag].
// lag=1 is ordinary first differencing; lag=m is seasonal differencing
// for a seasonal period m. Differencing removes a (seasonal) unit-root
// style trend and is the "I" in ARIMA.
func Difference(y []float64, lag int) []float64 {
	if lag <= 0 || len(y) <= lag {
		return nil
	}
	out := make([]float64, len(y)-lag)
	for i := lag; i < len(y); i++ {
		out[i-lag] = y[i] - y[i-lag]
	}
	return out
}

// Autocovariance returns the sample autocovariance at the given lag,
// using the full-sample mean and dividing by n (the biased but
// positive-definite estimator used by Yule-Walker).
func Autocovariance(y []float64, lag int) float64 {
	n := len(y)
	if lag < 0 || lag >= n {
		return math.NaN()
	}
	m := Mean(y)
	s := 0.0
	for t := lag; t < n; t++ {
		s += (y[t] - m) * (y[t-lag] - m)
	}
	return s / float64(n)
}

// ACF returns sample autocorrelations for lags 0..maxLag.
func ACF(y []float64, maxLag int) []float64 {
	c0 := Autocovariance(y, 0)
	out := make([]float64, maxLag+1)
	for k := 0; k <= maxLag; k++ {
		out[k] = Autocovariance(y, k) / c0
	}
	return out
}

// Residuals returns actual - fitted element-wise.
func Residuals(actual, fitted []float64) []float64 {
	n := len(actual)
	if len(fitted) < n {
		n = len(fitted)
	}
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = actual[i] - fitted[i]
	}
	return out
}
