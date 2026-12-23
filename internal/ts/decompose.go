package ts

import "math"

// Decomposition is an additive classical decomposition:
// y[t] = Trend[t] + Seasonal[t] + Remainder[t].
// Trend and Remainder are NaN near the edges where the centered
// moving average is undefined.
type Decomposition struct {
	Period    int
	Trend     []float64
	Seasonal  []float64 // full length, repeating seasonal indices
	Indices   []float64 // one index per phase, normalized to sum to 0
	Remainder []float64
}

// Decompose performs classical additive decomposition for seasonal
// period m. The trend is a centered moving average: a plain m-MA for
// odd m, and a 2×m-MA (average of two adjacent m-MAs, giving half
// weight to the endpoints) for even m, so the trend stays centered
// on an observation. Seasonal indices are phase means of the
// detrended series, re-centered to sum to zero.
func Decompose(y []float64, m int) Decomposition {
	n := len(y)
	trend := make([]float64, n)
	for i := range trend {
		trend[i] = math.NaN()
	}
	if m >= 2 && n >= 2*m {
		if m%2 == 1 {
			half := m / 2
			for t := half; t < n-half; t++ {
				s := 0.0
				for k := -half; k <= half; k++ {
					s += y[t+k]
				}
				trend[t] = s / float64(m)
			}
		} else {
			half := m / 2
			for t := half; t < n-half; t++ {
				s := 0.5*y[t-half] + 0.5*y[t+half]
				for k := -half + 1; k <= half-1; k++ {
					s += y[t+k]
				}
				trend[t] = s / float64(m)
			}
		}
	}

	// Seasonal indices from detrended values.
	sums := make([]float64, m)
	counts := make([]int, m)
	for t := 0; t < n; t++ {
		if !math.IsNaN(trend[t]) {
			sums[t%m] += y[t] - trend[t]
			counts[t%m]++
		}
	}
	indices := make([]float64, m)
	for i := 0; i < m; i++ {
		if counts[i] > 0 {
			indices[i] = sums[i] / float64(counts[i])
		}
	}
	// Normalize so indices sum to zero (level stays in the trend).
	meanIdx := Mean(indices)
	for i := range indices {
		indices[i] -= meanIdx
	}

	seasonal := make([]float64, n)
	remainder := make([]float64, n)
	for t := 0; t < n; t++ {
		seasonal[t] = indices[t%m]
		if math.IsNaN(trend[t]) {
			remainder[t] = math.NaN()
		} else {
			remainder[t] = y[t] - trend[t] - seasonal[t]
		}
	}
	return Decomposition{
		Period:    m,
		Trend:     trend,
		Seasonal:  seasonal,
		Indices:   indices,
		Remainder: remainder,
	}
}

// SeasonallyAdjusted returns y with the seasonal component removed.
func (d Decomposition) SeasonallyAdjusted(y []float64) []float64 {
	out := make([]float64, len(y))
	for t := range y {
		out[t] = y[t] - d.Seasonal[t]
	}
	return out
}
