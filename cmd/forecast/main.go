// Command forecast demos the lab end to end on seeded synthetic
// daily electricity demand: decomposition, stationarity check,
// rolling-origin backtest of six methods, and a 14-day
// Holt-Winters forecast with prediction intervals.
package main

import (
	"fmt"

	"github.com/LlvallVeiz/time-series-forecasting-lab/internal/ts"
)

func main() {
	y := ts.SyntheticDemand(420, 42)
	fmt.Printf("Synthetic daily demand: n=%d, mean=%.2f MW, sd=%.2f, last=%.2f\n\n",
		len(y), ts.Mean(y), ts.StdDev(y), y[len(y)-1])

	dec := ts.Decompose(y, 7)
	fmt.Println("Classical decomposition, weekly seasonal indices (Mon..Sun):")
	for i, v := range dec.Indices {
		fmt.Printf("  day %d: %+.2f\n", i, v)
	}
	fmt.Println()

	adf := ts.ADFStyle(y, 2)
	adfD := ts.ADFStyle(ts.Difference(y, 1), 2)
	fmt.Printf("ADF-style check (constant only, approx 5%% crit %.2f):\n", adf.Critical5Pct)
	fmt.Printf("  levels:      stat=%7.2f  reject unit root=%v\n", adf.Statistic, adf.RejectUnitRoot)
	fmt.Printf("  differenced: stat=%7.2f  reject unit root=%v\n\n", adfD.Statistic, adfD.RejectUnitRoot)

	fmt.Println("Rolling-origin backtest: initial=280, horizon=14, step=14")
	fmt.Printf("%-16s %6s %8s %8s %8s %8s %8s\n", "method", "origin", "MAE", "RMSE", "MAPE%", "sMAPE%", "MASE")
	methods := []struct {
		name string
		f    ts.Forecaster
	}{
		{"naive", ts.Naive},
		{"seasonal-naive", ts.SeasonalNaive(7)},
		{"SES", ts.SESForecaster},
		{"Holt", ts.HoltForecaster},
		{"Holt-Winters", ts.HoltWintersForecaster(7)},
		{"AR(2) on diff", ts.ARDiffForecaster(2)},
	}
	for _, m := range methods {
		r := ts.RollingOriginBacktest(m.name, y, 280, 14, 14, 7, m.f)
		fmt.Printf("%-16s %6d %8.3f %8.3f %8.3f %8.3f %8.3f\n",
			r.Method, r.Origins, r.MAE, r.RMSE, r.MAPE, r.SMAPE, r.MASE)
	}
	fmt.Println()

	hw := ts.FitHoltWinters(y, 7)
	fmt.Printf("Holt-Winters fit: alpha=%.2f beta=%.2f gamma=%.2f level=%.2f trend=%.4f/day\n",
		hw.Alpha, hw.Beta, hw.Gamma, hw.Level, hw.Trend)
	sigma := ts.ResidualSigma(hw.Residuals, 7)
	point := hw.Forecast(14)
	gauss := ts.GaussianIntervals(point, sigma, 0.95)
	boot := ts.BootstrapIntervals(point, hw.Residuals[7:], 0.95, 2000, 7)
	fmt.Printf("One-step residual sigma=%.3f MW. 14-day forecast:\n", sigma)
	fmt.Printf("%4s %9s %21s %21s\n", "day", "point", "gaussian 95%", "bootstrap 95%")
	for i := range point {
		fmt.Printf("%4d %9.2f   [%7.2f, %7.2f]   [%7.2f, %7.2f]\n",
			i+1, point[i], gauss[i].Lower, gauss[i].Upper, boot[i].Lower, boot[i].Upper)
	}
}
