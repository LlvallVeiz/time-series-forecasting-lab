package ts

import (
	"math/rand"
	"testing"
)

// Rolling-origin backtest on the seeded seasonal demand series.
// Holt-Winters must clearly beat seasonal-naive; thresholds are set
// from measured runs with headroom, not wishful thinking.
func TestBacktestHoltWintersBeatsSeasonalNaive(t *testing.T) {
	y := SyntheticDemand(420, 42)
	sn := RollingOriginBacktest("seasonal-naive", y, 280, 14, 14, 7, SeasonalNaive(7))
	hw := RollingOriginBacktest("Holt-Winters", y, 280, 14, 14, 7, HoltWintersForecaster(7))
	naive := RollingOriginBacktest("naive", y, 280, 14, 14, 7, Naive)
	t.Logf("seasonal-naive RMSE=%.3f MAE=%.3f MASE=%.3f", sn.RMSE, sn.MAE, sn.MASE)
	t.Logf("Holt-Winters   RMSE=%.3f MAE=%.3f MASE=%.3f", hw.RMSE, hw.MAE, hw.MASE)
	t.Logf("naive          RMSE=%.3f", naive.RMSE)
	if hw.Origins != 10 {
		t.Errorf("origins=%d, want 10", hw.Origins)
	}
	if hw.RMSE >= 0.85*sn.RMSE {
		t.Errorf("HW RMSE %.3f not < 0.85 * seasonal-naive %.3f", hw.RMSE, sn.RMSE)
	}
	if hw.MASE >= 1 {
		t.Errorf("HW MASE %.3f, want < 1", hw.MASE)
	}
	if sn.RMSE >= naive.RMSE {
		t.Error("seasonal-naive should beat naive on weekly-seasonal data")
	}
}

func TestADFStyleStationaryVsRandomWalk(t *testing.T) {
	stationary := SyntheticAR(1000, 0, 0.3, 1.0, 9)
	if r := ADFStyle(stationary, 2); !r.RejectUnitRoot {
		t.Errorf("stationary AR(1) phi=0.3: stat=%.2f, want reject", r.Statistic)
	}
	// Random walk: cumulative sum of noise.
	rng := rand.New(rand.NewSource(9))
	rw := make([]float64, 1000)
	v := 0.0
	for i := range rw {
		v += rng.NormFloat64()
		rw[i] = v
	}
	if r := ADFStyle(rw, 2); r.RejectUnitRoot {
		t.Errorf("random walk: stat=%.2f, want no reject", r.Statistic)
	}
	// Differencing the random walk makes it stationary.
	if r := ADFStyle(Difference(rw, 1), 2); !r.RejectUnitRoot {
		t.Errorf("differenced RW: stat=%.2f, want reject", r.Statistic)
	}
}

func TestPredictionIntervals(t *testing.T) {
	approx(t, "z0.975", NormalQuantile(0.975), 1.959964, 1e-6)
	approx(t, "z0.5", NormalQuantile(0.5), 0, 1e-9)
	approx(t, "z0.90", NormalQuantile(0.90), 1.281552, 1e-6)

	point := []float64{100, 101, 102, 103}
	g := GaussianIntervals(point, 2.0, 0.95)
	for i, iv := range g {
		if iv.Lower >= iv.Point || iv.Upper <= iv.Point {
			t.Errorf("gaussian interval %d does not bracket point", i)
		}
		if i > 0 && (iv.Upper-iv.Lower) <= (g[i-1].Upper-g[i-1].Lower) {
			t.Errorf("gaussian interval should widen with horizon")
		}
	}
	// Day-1 half width = 1.959964 * 2 * sqrt(1).
	approx(t, "day1 half width", g[0].Upper-g[0].Point, 3.919928, 1e-5)

	resid := []float64{-2, -1, 0, 1, 2, -1.5, 1.5, 0.5, -0.5}
	b1 := BootstrapIntervals(point, resid, 0.95, 2000, 7)
	b2 := BootstrapIntervals(point, resid, 0.95, 2000, 7)
	for i := range b1 {
		if b1[i].Lower >= b1[i].Upper {
			t.Errorf("bootstrap interval %d inverted", i)
		}
		if b1[i] != b2[i] {
			t.Errorf("bootstrap not reproducible under same seed at %d", i)
		}
	}
}
