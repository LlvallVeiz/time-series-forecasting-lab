package ts

import (
	"math"
	"testing"
)

// Exact reconstruction: y[t] = 50 + 2t + idx[t mod 4] with
// idx = [-3, 1, 4, -2] (sums to 0). The 2x4 centered MA recovers
// the linear trend exactly, so indices and remainder are exact.
func TestDecompositionExactReconstruction(t *testing.T) {
	idx := []float64{-3, 1, 4, -2}
	n := 40
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		y[i] = 50 + 2*float64(i) + idx[i%4]
	}
	d := Decompose(y, 4)
	for i := 0; i < 4; i++ {
		approx(t, "index", d.Indices[i], idx[i], 1e-9)
	}
	sum := 0.0
	for _, v := range d.Indices {
		sum += v
	}
	approx(t, "indices sum to zero", sum, 0, 1e-9)
	for i := 0; i < n; i++ {
		if math.IsNaN(d.Trend[i]) {
			continue
		}
		recon := d.Trend[i] + d.Seasonal[i] + d.Remainder[i]
		approx(t, "reconstruction", recon, y[i], 1e-9)
		approx(t, "remainder ~0", d.Remainder[i], 0, 1e-9)
		approx(t, "trend", d.Trend[i], 50+2*float64(i), 1e-9)
	}
	// Edges have no centered trend.
	if !math.IsNaN(d.Trend[0]) || !math.IsNaN(d.Trend[n-1]) {
		t.Error("edge trend should be NaN")
	}
}

func TestDecompositionRecoversPlantedWeeklyPattern(t *testing.T) {
	y := SyntheticDemand(420, 42)
	d := Decompose(y, 7)
	planted := []float64{-6, 2, 4, 5, 3, -2, -6}
	for i := 0; i < 7; i++ {
		// Annual sine + noise blur the estimate a little.
		approx(t, "weekly index", d.Indices[i], planted[i], 1.5)
	}
	adj := d.SeasonallyAdjusted(y)
	if StdDev(adj) >= StdDev(y) {
		t.Error("seasonally adjusted series should vary less than raw")
	}
}
