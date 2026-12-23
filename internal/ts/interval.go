package ts

import (
	"math"
	"math/rand"
	"sort"
)

// Interval is a two-sided prediction interval for one horizon step.
type Interval struct {
	Point float64
	Lower float64
	Upper float64
}

// NormalQuantile is the inverse standard normal CDF, via the
// identity Phi^-1(p) = sqrt(2) * erfinv(2p - 1).
func NormalQuantile(p float64) float64 {
	return math.Sqrt2 * math.Erfinv(2*p-1)
}

// GaussianIntervals builds intervals point ± z*sigma*sqrt(step).
// The sqrt(step) widening assumes forecast errors accumulate like a
// random walk; it is an approximation, exact only for specific
// models (e.g. SES/ARIMA(0,1,1) style error growth).
func GaussianIntervals(point []float64, sigma, level float64) []Interval {
	z := NormalQuantile(0.5 + level/2)
	out := make([]Interval, len(point))
	for i, p := range point {
		half := z * sigma * math.Sqrt(float64(i+1))
		out[i] = Interval{Point: p, Lower: p - half, Upper: p + half}
	}
	return out
}

// BootstrapIntervals resamples one-step residuals with replacement,
// accumulating them along simulated paths (again a random-walk style
// error accumulation), and takes empirical percentiles per horizon.
// Seeded, so results are reproducible.
func BootstrapIntervals(point, residuals []float64, level float64, paths int, seed int64) []Interval {
	rng := rand.New(rand.NewSource(seed))
	h := len(point)
	sims := make([][]float64, h)
	for i := range sims {
		sims[i] = make([]float64, paths)
	}
	for path := 0; path < paths; path++ {
		acc := 0.0
		for i := 0; i < h; i++ {
			acc += residuals[rng.Intn(len(residuals))]
			sims[i][path] = point[i] + acc
		}
	}
	lo := (1 - level) / 2
	hi := 1 - lo
	out := make([]Interval, h)
	for i := 0; i < h; i++ {
		sort.Float64s(sims[i])
		out[i] = Interval{
			Point: point[i],
			Lower: sims[i][int(lo*float64(paths))],
			Upper: sims[i][int(hi*float64(paths))-1],
		}
	}
	return out
}
