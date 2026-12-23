package ts

import "testing"

// Hand calculation: actual=[100,200], forecast=[110,190]
// errors 10,10 -> MAE=10, RMSE=10
// MAPE=(10%+5%)/2=7.5
// sMAPE=(10/105 + 10/195)/2*100 = 7.3260...
// MASE with train=[10,12,15]: naive scale=(2+3)/2=2.5 -> 10/2.5=4
func TestMetricsHandCalculation(t *testing.T) {
	actual := []float64{100, 200}
	forecast := []float64{110, 190}
	approx(t, "MAE", MAE(actual, forecast), 10, 1e-12)
	approx(t, "RMSE", RMSE(actual, forecast), 10, 1e-12)
	approx(t, "MAPE", MAPE(actual, forecast), 7.5, 1e-12)
	approx(t, "sMAPE", SMAPE(actual, forecast), 7.326007326007326, 1e-9)
	approx(t, "MASE", MASE(actual, forecast, []float64{10, 12, 15}, 1), 4, 1e-12)
}

func TestMetricsPerfectForecast(t *testing.T) {
	y := []float64{3, 5, 8, 13}
	approx(t, "MAE", MAE(y, y), 0, 1e-12)
	approx(t, "RMSE", RMSE(y, y), 0, 1e-12)
	approx(t, "MAPE", MAPE(y, y), 0, 1e-12)
	approx(t, "sMAPE", SMAPE(y, y), 0, 1e-12)
}

func TestDifferenceAndACF(t *testing.T) {
	y := []float64{10, 13, 17, 22}
	d := Difference(y, 1)
	want := []float64{3, 4, 5}
	for i := range want {
		approx(t, "diff", d[i], want[i], 1e-12)
	}
	// Seasonal differencing removes a pure period-4 pattern.
	pat := []float64{1, 5, 3, 7, 1, 5, 3, 7}
	for _, v := range Difference(pat, 4) {
		approx(t, "seasonal diff", v, 0, 1e-12)
	}
	acf := ACF(SyntheticAR(2000, 0, 0.8, 1, 3), 3)
	approx(t, "acf0", acf[0], 1, 1e-12)
	// AR(1) theory: rho_k = phi^k -> 0.8, 0.64, 0.512.
	approx(t, "acf1", acf[1], 0.8, 0.06)
	approx(t, "acf2", acf[2], 0.64, 0.08)
}
