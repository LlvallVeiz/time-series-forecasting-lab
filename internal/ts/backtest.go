package ts

// Forecaster fits on train and returns an h-step forecast.
type Forecaster func(train []float64, h int) []float64

// Naive forecasts every horizon as the last observed value.
func Naive(train []float64, h int) []float64 {
	out := make([]float64, h)
	for i := range out {
		out[i] = train[len(train)-1]
	}
	return out
}

// SeasonalNaive forecasts each horizon as the value from the same
// phase of the last observed season.
func SeasonalNaive(m int) Forecaster {
	return func(train []float64, h int) []float64 {
		out := make([]float64, h)
		n := len(train)
		for i := 0; i < h; i++ {
			out[i] = train[n-m+(i%m)]
		}
		return out
	}
}

// SESForecaster adapts FitSES to the Forecaster signature.
func SESForecaster(train []float64, h int) []float64 {
	return FitSES(train).Forecast(h)
}

// HoltForecaster adapts FitHolt to the Forecaster signature.
func HoltForecaster(train []float64, h int) []float64 {
	return FitHolt(train).Forecast(h)
}

// HoltWintersForecaster adapts FitHoltWinters (period m).
func HoltWintersForecaster(m int) Forecaster {
	return func(train []float64, h int) []float64 {
		return FitHoltWinters(train, m).Forecast(h)
	}
}

// ARDiffForecaster fits AR(p) by OLS on first differences and
// integrates the forecast back to levels. Differencing first is
// what lets a plain AR model cope with a trending series.
func ARDiffForecaster(p int) Forecaster {
	return func(train []float64, h int) []float64 {
		d := Difference(train, 1)
		steps := FitAROLS(d, p).Forecast(h)
		out := make([]float64, h)
		level := train[len(train)-1]
		for i, s := range steps {
			level += s
			out[i] = level
		}
		return out
	}
}

// BacktestResult aggregates errors over all rolling origins.
type BacktestResult struct {
	Method  string
	Origins int
	Horizon int
	MAE     float64
	RMSE    float64
	MAPE    float64
	SMAPE   float64
	MASE    float64
}

// RollingOriginBacktest evaluates a forecaster honestly: starting
// with `initial` training points, forecast `horizon` steps, then
// roll the origin forward by `step` and refit. Every forecast is
// made only from data available at its origin — no look-ahead.
// Errors are pooled across origins and horizons; MASE uses the
// seasonal-naive scale of each origin's training window.
func RollingOriginBacktest(name string, y []float64, initial, horizon, step, season int, f Forecaster) BacktestResult {
	var actualAll, forecastAll []float64
	maseSum := 0.0
	origins := 0
	for origin := initial; origin+horizon <= len(y); origin += step {
		train := y[:origin]
		actual := y[origin : origin+horizon]
		forecast := f(train, horizon)
		actualAll = append(actualAll, actual...)
		forecastAll = append(forecastAll, forecast...)
		maseSum += MASE(actual, forecast, train, season)
		origins++
	}
	return BacktestResult{
		Method:  name,
		Origins: origins,
		Horizon: horizon,
		MAE:     MAE(actualAll, forecastAll),
		RMSE:    RMSE(actualAll, forecastAll),
		MAPE:    MAPE(actualAll, forecastAll),
		SMAPE:   SMAPE(actualAll, forecastAll),
		MASE:    maseSum / float64(origins),
	}
}
