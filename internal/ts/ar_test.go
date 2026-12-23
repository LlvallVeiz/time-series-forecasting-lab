package ts

import (
	"math/rand"
	"testing"
)

func TestSolveLinearAndInverse(t *testing.T) {
	// 2x + y = 5; x + 3y = 10  ->  x=1, y=3.
	x := SolveLinear([][]float64{{2, 1}, {1, 3}}, []float64{5, 10})
	approx(t, "x", x[0], 1, 1e-12)
	approx(t, "y", x[1], 3, 1e-12)

	a := [][]float64{{4, 7}, {2, 6}}
	inv := InvertMatrix(a)
	// A * A^-1 = I.
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			s := a[i][0]*inv[0][j] + a[i][1]*inv[1][j]
			want := 0.0
			if i == j {
				want = 1
			}
			approx(t, "A*Ainv", s, want, 1e-9)
		}
	}
}

// Coefficient recovery: true AR(1) c=1, phi=0.7, sigma=1, n=4000.
func TestAR1CoefficientRecovery(t *testing.T) {
	y := SyntheticAR(4000, 1.0, 0.7, 1.0, 11)
	yw := FitARYuleWalker(y, 1)
	ols := FitAROLS(y, 1)
	approx(t, "YW phi", yw.Phi[0], 0.7, 0.05)
	approx(t, "OLS phi", ols.Phi[0], 0.7, 0.05)
	approx(t, "YW intercept", yw.Intercept, 1.0, 0.3)
	approx(t, "OLS intercept", ols.Intercept, 1.0, 0.3)
}

// Coefficient recovery: true AR(2) c=0.5, phi=(0.5, 0.25).
func TestAR2CoefficientRecovery(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	n := 6000
	y := make([]float64, n)
	a, b := 0.0, 0.0
	for t := 0; t < n+200; t++ {
		v := 0.5 + 0.5*a + 0.25*b + rng.NormFloat64()
		b, a = a, v
		if t >= 200 {
			y[t-200] = v
		}
	}
	for _, fit := range []AR{FitARYuleWalker(y, 2), FitAROLS(y, 2)} {
		approx(t, fit.Method+" phi1", fit.Phi[0], 0.5, 0.06)
		approx(t, fit.Method+" phi2", fit.Phi[1], 0.25, 0.06)
		approx(t, fit.Method+" intercept", fit.Intercept, 0.5, 0.25)
	}
}

func TestARForecastMeanReverts(t *testing.T) {
	y := SyntheticAR(2000, 1.0, 0.7, 1.0, 11)
	ar := FitAROLS(y, 1)
	f := ar.Forecast(60)
	// Unconditional mean c/(1-phi) = 1/0.3 = 3.333.
	approx(t, "long-horizon forecast", f[59], 3.333, 0.35)
}
