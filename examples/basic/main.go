// Minimal example: SES and Holt on a tiny hand-checkable series,
// plus an AR(1) fit by both Yule-Walker and OLS.
package main

import (
	"fmt"

	"github.com/LlvallVeiz/time-series-forecasting-lab/internal/ts"
)

func main() {
	y := []float64{10, 12, 13, 12, 15, 16, 18, 17, 20, 21}
	ses := ts.FitSES(y)
	fmt.Printf("SES  alpha=%.2f level=%.3f forecast(3)=%.3f %.3f %.3f\n",
		ses.Alpha, ses.Level, ses.Forecast(3)[0], ses.Forecast(3)[1], ses.Forecast(3)[2])

	holt := ts.FitHolt(y)
	f := holt.Forecast(3)
	fmt.Printf("Holt alpha=%.2f beta=%.2f level=%.3f trend=%.3f forecast(3)=%.3f %.3f %.3f\n",
		holt.Alpha, holt.Beta, holt.Level, holt.Trend, f[0], f[1], f[2])

	ar := ts.SyntheticAR(2000, 1.0, 0.7, 1.0, 1)
	yw := ts.FitARYuleWalker(ar, 1)
	ols := ts.FitAROLS(ar, 1)
	fmt.Printf("True AR(1): c=1.000 phi=0.700\n")
	fmt.Printf("Yule-Walker: c=%.3f phi=%.3f\n", yw.Intercept, yw.Phi[0])
	fmt.Printf("OLS:         c=%.3f phi=%.3f\n", ols.Intercept, ols.Phi[0])
}
