package ts

// ADFResult is the outcome of the simplified Augmented Dickey-Fuller
// style stationarity check below.
type ADFResult struct {
	Statistic      float64 // t-statistic on y_{t-1}
	Critical5Pct   float64 // approximate 5% critical value used
	Lags           int     // lagged-difference terms included
	RejectUnitRoot bool    // Statistic < Critical5Pct
}

// ADFStyle runs a simplified Augmented Dickey-Fuller regression:
//
//	Δy_t = a + b*y_{t-1} + c_1*Δy_{t-1} + ... + c_k*Δy_{t-k} + e_t
//
// and reports the t-statistic on b. Under the unit-root null the
// statistic does NOT follow a standard t distribution, so it is
// compared with the well-known asymptotic Dickey-Fuller critical
// value for the constant-only case at 5% (about -2.86).
//
// Honest limitations: this is a teaching implementation, not a
// replacement for a full ADF test. It uses a single asymptotic
// critical value (no finite-sample MacKinnon response surface),
// a fixed lag order chosen by the caller (no AIC/BIC selection),
// and no trend term. Treat borderline results as inconclusive.
func ADFStyle(y []float64, lags int) ADFResult {
	d := Difference(y, 1) // d[i] = y[i+1] - y[i]
	var x [][]float64
	var target []float64
	// Observation for time t (in y index), t >= lags+1:
	// Δy_t = d[t-1], y_{t-1}, Δy_{t-i} = d[t-1-i].
	for t := lags + 1; t < len(y); t++ {
		row := []float64{1, y[t-1]}
		for i := 1; i <= lags; i++ {
			row = append(row, d[t-1-i])
		}
		x = append(x, row)
		target = append(target, d[t-1])
	}
	fit := OLS(x, target)
	stat := fit.Beta[1] / fit.StdErr[1]
	const crit = -2.86
	return ADFResult{
		Statistic:      stat,
		Critical5Pct:   crit,
		Lags:           lags,
		RejectUnitRoot: stat < crit,
	}
}
