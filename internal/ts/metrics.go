package ts

import "math"

// Forecast accuracy metrics (Hyndman & Athanasopoulos, FPP3 §5.8).
// All take aligned actual/forecast slices.

// MAE is the mean absolute error.
func MAE(actual, forecast []float64) float64 {
	s := 0.0
	for i := range actual {
		s += math.Abs(actual[i] - forecast[i])
	}
	return s / float64(len(actual))
}

// RMSE is the root mean squared error; it penalizes large errors
// more heavily than MAE.
func RMSE(actual, forecast []float64) float64 {
	s := 0.0
	for i := range actual {
		d := actual[i] - forecast[i]
		s += d * d
	}
	return math.Sqrt(s / float64(len(actual)))
}

// MAPE is the mean absolute percentage error (in percent).
// Undefined/unstable when actuals approach zero.
func MAPE(actual, forecast []float64) float64 {
	s := 0.0
	for i := range actual {
		s += math.Abs((actual[i] - forecast[i]) / actual[i])
	}
	return 100 * s / float64(len(actual))
}

// SMAPE is the symmetric MAPE (in percent), bounded in [0, 200].
func SMAPE(actual, forecast []float64) float64 {
	s := 0.0
	for i := range actual {
		denom := (math.Abs(actual[i]) + math.Abs(forecast[i])) / 2
		if denom > 0 {
			s += math.Abs(actual[i]-forecast[i]) / denom
		}
	}
	return 100 * s / float64(len(actual))
}

// MASE is the mean absolute scaled error: MAE divided by the MAE of
// the in-sample (seasonal) naive forecast on the training series.
// MASE < 1 means the method beats naive on average. Pass season=1
// for non-seasonal data or season=m for seasonal data.
func MASE(actual, forecast, train []float64, season int) float64 {
	if season < 1 {
		season = 1
	}
	scale := 0.0
	count := 0
	for t := season; t < len(train); t++ {
		scale += math.Abs(train[t] - train[t-season])
		count++
	}
	scale /= float64(count)
	return MAE(actual, forecast) / scale
}
