package ts

import "math"

// --- small dense linear algebra (Gaussian elimination) ---

// SolveLinear solves A x = b by Gaussian elimination with partial
// pivoting. Inputs are not modified. Returns nil if A is singular.
func SolveLinear(a [][]float64, b []float64) []float64 {
	n := len(b)
	m := make([][]float64, n)
	for i := range m {
		m[i] = make([]float64, n+1)
		copy(m[i], a[i])
		m[i][n] = b[i]
	}
	for col := 0; col < n; col++ {
		piv := col
		for r := col + 1; r < n; r++ {
			if math.Abs(m[r][col]) > math.Abs(m[piv][col]) {
				piv = r
			}
		}
		if math.Abs(m[piv][col]) < 1e-12 {
			return nil
		}
		m[col], m[piv] = m[piv], m[col]
		for r := col + 1; r < n; r++ {
			f := m[r][col] / m[col][col]
			for c := col; c <= n; c++ {
				m[r][c] -= f * m[col][c]
			}
		}
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		s := m[i][n]
		for c := i + 1; c < n; c++ {
			s -= m[i][c] * x[c]
		}
		x[i] = s / m[i][i]
	}
	return x
}

// InvertMatrix inverts a square matrix by Gauss-Jordan elimination.
// Returns nil if singular.
func InvertMatrix(a [][]float64) [][]float64 {
	n := len(a)
	m := make([][]float64, n)
	for i := range m {
		m[i] = make([]float64, 2*n)
		copy(m[i], a[i])
		m[i][n+i] = 1
	}
	for col := 0; col < n; col++ {
		piv := col
		for r := col + 1; r < n; r++ {
			if math.Abs(m[r][col]) > math.Abs(m[piv][col]) {
				piv = r
			}
		}
		if math.Abs(m[piv][col]) < 1e-12 {
			return nil
		}
		m[col], m[piv] = m[piv], m[col]
		d := m[col][col]
		for c := 0; c < 2*n; c++ {
			m[col][c] /= d
		}
		for r := 0; r < n; r++ {
			if r == col {
				continue
			}
			f := m[r][col]
			for c := 0; c < 2*n; c++ {
				m[r][c] -= f * m[col][c]
			}
		}
	}
	inv := make([][]float64, n)
	for i := range inv {
		inv[i] = m[i][n:]
	}
	return inv
}

// OLSResult holds an ordinary least squares fit y = X beta.
type OLSResult struct {
	Beta      []float64
	Residuals []float64
	Sigma2    float64 // residual variance, dof-corrected
	StdErr    []float64
}

// OLS fits y = X beta via the normal equations (X'X) beta = X'y.
// Fine for the small, well-scaled design matrices in this lab;
// production code would prefer QR decomposition.
func OLS(x [][]float64, y []float64) OLSResult {
	n := len(y)
	p := len(x[0])
	xtx := make([][]float64, p)
	for i := range xtx {
		xtx[i] = make([]float64, p)
	}
	xty := make([]float64, p)
	for t := 0; t < n; t++ {
		for i := 0; i < p; i++ {
			xty[i] += x[t][i] * y[t]
			for j := 0; j < p; j++ {
				xtx[i][j] += x[t][i] * x[t][j]
			}
		}
	}
	beta := SolveLinear(xtx, xty)
	resid := make([]float64, n)
	sse := 0.0
	for t := 0; t < n; t++ {
		fit := 0.0
		for i := 0; i < p; i++ {
			fit += x[t][i] * beta[i]
		}
		resid[t] = y[t] - fit
		sse += resid[t] * resid[t]
	}
	sigma2 := sse / float64(n-p)
	inv := InvertMatrix(xtx)
	se := make([]float64, p)
	if inv != nil {
		for i := 0; i < p; i++ {
			se[i] = math.Sqrt(sigma2 * inv[i][i])
		}
	}
	return OLSResult{Beta: beta, Residuals: resid, Sigma2: sigma2, StdErr: se}
}

// AR is an autoregressive model of order p:
//
//	y_t = c + phi_1*y_{t-1} + ... + phi_p*y_{t-p} + e_t
type AR struct {
	P         int
	Intercept float64
	Phi       []float64
	History   []float64 // last p training values, oldest first
	Residuals []float64
	Method    string // "yule-walker" or "ols"
}

// FitARYuleWalker estimates AR(p) by the Yule-Walker equations:
// the Toeplitz autocovariance matrix Gamma times phi equals the
// autocovariance vector gamma, solved directly. The series is
// demeaned first; the intercept restores the mean:
// c = mu * (1 - sum(phi)).
func FitARYuleWalker(y []float64, p int) AR {
	mu := Mean(y)
	gamma := make([]float64, p+1)
	for k := 0; k <= p; k++ {
		gamma[k] = Autocovariance(y, k)
	}
	a := make([][]float64, p)
	for i := 0; i < p; i++ {
		a[i] = make([]float64, p)
		for j := 0; j < p; j++ {
			lag := i - j
			if lag < 0 {
				lag = -lag
			}
			a[i][j] = gamma[lag]
		}
	}
	phi := SolveLinear(a, gamma[1:])
	sum := 0.0
	for _, v := range phi {
		sum += v
	}
	ar := AR{P: p, Intercept: mu * (1 - sum), Phi: phi, Method: "yule-walker"}
	ar.History = append([]float64{}, y[len(y)-p:]...)
	ar.Residuals = ar.oneStepResiduals(y)
	return ar
}

// FitAROLS estimates AR(p) by ordinary least squares regression of
// y_t on a constant and its p lags.
func FitAROLS(y []float64, p int) AR {
	n := len(y)
	var x [][]float64
	var target []float64
	for t := p; t < n; t++ {
		row := []float64{1}
		for k := 1; k <= p; k++ {
			row = append(row, y[t-k])
		}
		x = append(x, row)
		target = append(target, y[t])
	}
	fit := OLS(x, target)
	ar := AR{P: p, Intercept: fit.Beta[0], Phi: fit.Beta[1:], Method: "ols"}
	ar.History = append([]float64{}, y[n-p:]...)
	ar.Residuals = fit.Residuals
	return ar
}

func (ar AR) oneStepResiduals(y []float64) []float64 {
	var out []float64
	for t := ar.P; t < len(y); t++ {
		pred := ar.Intercept
		for k := 1; k <= ar.P; k++ {
			pred += ar.Phi[k-1] * y[t-k]
		}
		out = append(out, y[t]-pred)
	}
	return out
}

// Forecast recurses the AR equation h steps ahead, feeding each
// forecast back in as a lag for the next step.
func (ar AR) Forecast(h int) []float64 {
	buf := append([]float64{}, ar.History...)
	out := make([]float64, h)
	for i := 0; i < h; i++ {
		v := ar.Intercept
		for k := 1; k <= ar.P; k++ {
			v += ar.Phi[k-1] * buf[len(buf)-k]
		}
		out[i] = v
		buf = append(buf, v)
	}
	return out
}
