package ts

import (
	"math"
	"testing"
)

func approx(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %.6f, want %.6f (tol %g)", name, got, want, tol)
	}
}

// Hand calculation: alpha=0.5, y=[10,12,14]
// level0=10; fitted1=10, resid=2, level=0.5*12+0.5*10=11
// fitted2=11, resid=3, level=0.5*14+0.5*11=12.5; SSE=4+9=13.
func TestSESHandCalculation(t *testing.T) {
	m := FitSESWithAlpha([]float64{10, 12, 14}, 0.5)
	approx(t, "level", m.Level, 12.5, 1e-12)
	approx(t, "SSE", m.SSE, 13, 1e-12)
	approx(t, "fitted[1]", m.Fitted[1], 10, 1e-12)
	approx(t, "fitted[2]", m.Fitted[2], 11, 1e-12)
	for i, f := range m.Forecast(3) {
		approx(t, "flat forecast", f, 12.5, 1e-12)
		_ = i
	}
}

// Hand calculation: alpha=beta=0.5, y=[10,11,13]
// init level=10, trend=(13-10)/2=1.5
// t=1: fitted=11.5, level=0.5*11+0.5*11.5=11.25,
//
//	trend=0.5*(11.25-10)+0.5*1.5=1.375
//
// t=2: fitted=12.625, level=0.5*13+0.5*12.625=12.8125,
//
//	trend=0.5*(12.8125-11.25)+0.5*1.375=1.46875
//
// forecast(1)=12.8125+1.46875=14.28125
func TestHoltHandCalculation(t *testing.T) {
	m := FitHoltWithParams([]float64{10, 11, 13}, 0.5, 0.5)
	approx(t, "level", m.Level, 12.8125, 1e-12)
	approx(t, "trend", m.Trend, 1.46875, 1e-12)
	approx(t, "forecast1", m.Forecast(1)[0], 14.28125, 1e-12)
	approx(t, "forecast2", m.Forecast(2)[1], 15.75, 1e-12)
}

func TestHoltRecoversLinearTrend(t *testing.T) {
	y := make([]float64, 30)
	for i := range y {
		y[i] = 5 + 2*float64(i)
	}
	m := FitHolt(y)
	approx(t, "trend", m.Trend, 2, 0.05)
	approx(t, "next", m.Forecast(1)[0], 65, 0.5)
}

func TestHoltWintersBeatsSeasonalNaiveInSample(t *testing.T) {
	y := SyntheticDemand(350, 42)
	hw := FitHoltWinters(y, 7)
	if hw.Alpha <= 0 || hw.Alpha > 1 || hw.Gamma <= 0 || hw.Gamma > 1 {
		t.Errorf("params out of range: %+v", hw)
	}
	// One-step RMSE after the init season should be near noise sd 2.5.
	sigma := ResidualSigma(hw.Residuals, 7)
	if sigma > 3.2 {
		t.Errorf("HW one-step sigma %.3f, want <= 3.2 (noise sd 2.5)", sigma)
	}
	f := hw.Forecast(14)
	if len(f) != 14 {
		t.Fatalf("forecast len %d", len(f))
	}
	// Weekly pattern: max-min over a forecast week should reflect
	// the planted seasonal spread (~11 MW peak to trough).
	lo, hi := f[0], f[0]
	for _, v := range f[:7] {
		lo = math.Min(lo, v)
		hi = math.Max(hi, v)
	}
	if hi-lo < 6 {
		t.Errorf("forecast weekly spread %.2f too small; seasonality lost", hi-lo)
	}
}
