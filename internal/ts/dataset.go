package ts

import (
	"math"
	"math/rand"
)

// SyntheticDemand generates a seeded synthetic daily electricity
// demand series (MW): base level + linear trend + weekly seasonal
// pattern + a slow annual sine + Gaussian noise. It is deliberately
// synthetic — a known ground truth for checking that decomposition,
// smoothing, and backtesting recover the planted structure.
func SyntheticDemand(n int, seed int64) []float64 {
	rng := rand.New(rand.NewSource(seed))
	weekly := []float64{-6, 2, 4, 5, 3, -2, -6} // Mon..Sun, sums to 0
	y := make([]float64, n)
	for t := 0; t < n; t++ {
		trend := 100 + 0.08*float64(t)
		annual := 5 * math.Sin(2*math.Pi*float64(t)/365.0)
		noise := rng.NormFloat64() * 2.5
		y[t] = trend + weekly[t%7] + annual + noise
	}
	return y
}

// SyntheticAR generates a seeded AR(1) series y_t = c + phi*y_{t-1}
// + sigma*e_t after a burn-in, for coefficient-recovery tests.
func SyntheticAR(n int, c, phi, sigma float64, seed int64) []float64 {
	rng := rand.New(rand.NewSource(seed))
	y := make([]float64, n)
	v := c / (1 - phi) // start at the unconditional mean
	for t := 0; t < n+200; t++ {
		v = c + phi*v + sigma*rng.NormFloat64()
		if t >= 200 {
			y[t-200] = v
		}
	}
	return y
}
