package ts

import "math"

// Exponential smoothing family (Hyndman & Athanasopoulos, FPP3 ch. 8).
// Each model is fit by grid search minimizing one-step-ahead SSE on the
// training series — a transparent stand-in for likelihood optimization.

// SES is simple exponential smoothing: a single level, flat forecast.
// level_t = alpha*y_t + (1-alpha)*level_{t-1}
type SES struct {
	Alpha     float64
	Level     float64
	Fitted    []float64 // one-step fitted values, Fitted[0] = y[0]
	Residuals []float64
	SSE       float64
}

// FitSESWithAlpha fits SES with a fixed smoothing parameter.
func FitSESWithAlpha(y []float64, alpha float64) SES {
	n := len(y)
	fitted := make([]float64, n)
	resid := make([]float64, n)
	level := y[0]
	fitted[0] = y[0]
	sse := 0.0
	for t := 1; t < n; t++ {
		fitted[t] = level
		resid[t] = y[t] - fitted[t]
		sse += resid[t] * resid[t]
		level = alpha*y[t] + (1-alpha)*level
	}
	return SES{Alpha: alpha, Level: level, Fitted: fitted, Residuals: resid, SSE: sse}
}

// FitSES grid-searches alpha in [0.01, 0.99] minimizing one-step SSE.
func FitSES(y []float64) SES {
	best := FitSESWithAlpha(y, 0.1)
	for a := 0.01; a <= 0.991; a += 0.01 {
		if m := FitSESWithAlpha(y, a); m.SSE < best.SSE {
			best = m
		}
	}
	return best
}

// Forecast returns a flat h-step forecast at the final level.
func (m SES) Forecast(h int) []float64 {
	out := make([]float64, h)
	for i := range out {
		out[i] = m.Level
	}
	return out
}

// Holt is Holt's linear trend method: level + trend, no seasonality.
//
//	level_t = alpha*y_t + (1-alpha)*(level_{t-1} + trend_{t-1})
//	trend_t = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}
//	forecast(h) = level + h*trend
type Holt struct {
	Alpha, Beta  float64
	Level, Trend float64
	Fitted       []float64
	Residuals    []float64
	SSE          float64
}

// FitHoltWithParams fits Holt with fixed parameters. The initial trend
// is the average slope over the first min(10, n) points.
func FitHoltWithParams(y []float64, alpha, beta float64) Holt {
	n := len(y)
	fitted := make([]float64, n)
	resid := make([]float64, n)
	level := y[0]
	k := 10
	if n < k {
		k = n
	}
	trend := (y[k-1] - y[0]) / float64(k-1)
	fitted[0] = y[0]
	sse := 0.0
	for t := 1; t < n; t++ {
		fitted[t] = level + trend
		resid[t] = y[t] - fitted[t]
		sse += resid[t] * resid[t]
		prevLevel := level
		level = alpha*y[t] + (1-alpha)*(level+trend)
		trend = beta*(level-prevLevel) + (1-beta)*trend
	}
	return Holt{Alpha: alpha, Beta: beta, Level: level, Trend: trend,
		Fitted: fitted, Residuals: resid, SSE: sse}
}

// FitHolt grid-searches alpha and beta minimizing one-step SSE.
func FitHolt(y []float64) Holt {
	grid := []float64{0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}
	best := FitHoltWithParams(y, 0.1, 0.1)
	for _, a := range grid {
		for _, b := range grid {
			if m := FitHoltWithParams(y, a, b); m.SSE < best.SSE {
				best = m
			}
		}
	}
	return best
}

// Forecast extrapolates level + h*trend.
func (m Holt) Forecast(h int) []float64 {
	out := make([]float64, h)
	for i := range out {
		out[i] = m.Level + float64(i+1)*m.Trend
	}
	return out
}

// HoltWinters is the additive Holt-Winters method (trend + seasonality):
//
//	level_t    = alpha*(y_t - s_{t-m}) + (1-alpha)*(level_{t-1} + trend_{t-1})
//	trend_t    = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}
//	s_t        = gamma*(y_t - level_{t-1} - trend_{t-1}) + (1-gamma)*s_{t-m}
//	forecast(h)= level + h*trend + s_{(n+h-1) mod m}
type HoltWinters struct {
	Alpha, Beta, Gamma float64
	Period             int
	Level, Trend       float64
	Seasonal           []float64 // latest seasonal index per phase
	N                  int       // training length, for phase alignment
	Fitted             []float64
	Residuals          []float64
	SSE                float64
}

// FitHoltWintersWithParams fits additive Holt-Winters with fixed
// parameters. Initialization: level = mean of first season,
// trend = (mean of second season - mean of first season) / m,
// seasonal indices = first-season deviations from the level.
func FitHoltWintersWithParams(y []float64, m int, alpha, beta, gamma float64) HoltWinters {
	n := len(y)
	level := Mean(y[:m])
	trend := 0.0
	if n >= 2*m {
		trend = (Mean(y[m:2*m]) - level) / float64(m)
	}
	seasonal := make([]float64, m)
	for i := 0; i < m; i++ {
		seasonal[i] = y[i] - level
	}
	fitted := make([]float64, n)
	resid := make([]float64, n)
	sse := 0.0
	for t := 0; t < n; t++ {
		phase := t % m
		fitted[t] = level + trend + seasonal[phase]
		if t >= m { // score only after the initialization season
			resid[t] = y[t] - fitted[t]
			sse += resid[t] * resid[t]
		}
		prevLevel, prevTrend := level, trend
		level = alpha*(y[t]-seasonal[phase]) + (1-alpha)*(level+trend)
		trend = beta*(level-prevLevel) + (1-beta)*trend
		seasonal[phase] = gamma*(y[t]-prevLevel-prevTrend) + (1-gamma)*seasonal[phase]
	}
	return HoltWinters{Alpha: alpha, Beta: beta, Gamma: gamma, Period: m,
		Level: level, Trend: trend, Seasonal: seasonal, N: n,
		Fitted: fitted, Residuals: resid, SSE: sse}
}

// FitHoltWinters grid-searches alpha, beta, gamma minimizing SSE.
func FitHoltWinters(y []float64, m int) HoltWinters {
	grid := []float64{0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}
	best := FitHoltWintersWithParams(y, m, 0.1, 0.1, 0.1)
	for _, a := range grid {
		for _, b := range grid {
			for _, g := range grid {
				if model := FitHoltWintersWithParams(y, m, a, b, g); model.SSE < best.SSE {
					best = model
				}
			}
		}
	}
	return best
}

// Forecast returns h steps of level + step*trend + seasonal phase.
func (m HoltWinters) Forecast(h int) []float64 {
	out := make([]float64, h)
	for i := 0; i < h; i++ {
		phase := (m.N + i) % m.Period
		out[i] = m.Level + float64(i+1)*m.Trend + m.Seasonal[phase]
	}
	return out
}

// ResidualSigma is the RMS of one-step residuals from index `from`.
func ResidualSigma(resid []float64, from int) float64 {
	if from >= len(resid) {
		return math.NaN()
	}
	s := 0.0
	for _, r := range resid[from:] {
		s += r * r
	}
	return math.Sqrt(s / float64(len(resid)-from))
}
