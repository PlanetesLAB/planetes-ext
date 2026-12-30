//! Linear algebra helpers for small dense and tridiagonal systems.

use ndarray::Data;
use ndarray::{ArrayBase, Ix1, Ix2};

use crate::types::{RMatrix, RVector};

const MAX_JACOBI_SWEEPS: usize = 100;

/// Solves the dense linear system $A x = b$ in place by Gaussian elimination
/// with partial pivoting.
///
/// On success, returns `true` and overwrites `b` with the solution vector $x$.
/// `a` is modified in place into upper-triangular form. Returns `false` if `a`
/// is singular or the solution contains non-finite values, in which case `a`
/// and `b` are left in an unspecified state.
///
/// Allocates no heap memory.
///
/// # Panics
/// Panics if `a` is not square with dimension `(b.len(), b.len())`.
///
/// # Examples
/// ```
/// use ndarray::array;
/// use planetes_ext::linalg::solve_linear;
///
/// let mut a = array![[2.0, 1.0], [5.0, 7.0]];
/// let mut b = [11.0, 13.0];
/// assert!(solve_linear(&mut a, &mut b));
/// assert!((b[0] - 7.111_111_111_111_111).abs() < 1e-12);
/// assert!((b[1] - (-3.222_222_222_222_222_3)).abs() < 1e-12);
/// ```
#[must_use]
pub fn solve_linear(a: &mut RMatrix, b: &mut [f64]) -> bool {
    let n = b.len();
    assert_eq!(
        a.dim(),
        (n, n),
        "matrix a must have shape ({n}, {n}) matching b.len()"
    );
    if n == 0 {
        return true;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[[k, k]].abs();
        for i in (k + 1)..n {
            let cand = a[[i, k]].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = i;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs == 0.0 {
            return false;
        }
        if pivot_row != k {
            for j in k..n {
                a.swap((k, j), (pivot_row, j));
            }
            b.swap(k, pivot_row);
        }

        let pivot = a[[k, k]];
        for i in (k + 1)..n {
            let factor = a[[i, k]] / pivot;
            if factor != 0.0 {
                for j in (k + 1)..n {
                    a[[i, j]] -= factor * a[[k, j]];
                }
                b[i] -= factor * b[k];
            }
        }
    }

    for k in (0..n).rev() {
        let mut rhs = b[k];
        for j in (k + 1)..n {
            rhs -= a[[k, j]] * b[j];
        }
        b[k] = rhs / a[[k, k]];
    }

    b.iter().all(|v| v.is_finite())
}

/// Reusable Thomas-algorithm factorization for a general tridiagonal system
/// $a_{i} x_{i-1} + b_{i} x_{i} + c_{i} x_{i+1} = d_{i}$.
///
/// Factoring once with [`Self::factor`] stores the elimination multipliers so multiple
/// right-hand sides sharing the same matrix can be solved in $O(N)$ without reallocating.
/// No pivoting is performed; the matrix must be diagonally dominant or otherwise well
/// conditioned without zero pivots.
#[derive(Debug, Default, Clone)]
pub struct TridiagonalSolver {
    lower: Vec<f64>,
    upper_factor: Vec<f64>,
    inv_pivot: Vec<f64>,
}

impl TridiagonalSolver {
    /// Creates an empty tridiagonal solver.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a tridiagonal solver with preallocated storage for systems of size `n`.
    #[must_use]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            lower: Vec::with_capacity(n),
            upper_factor: Vec::with_capacity(n),
            inv_pivot: Vec::with_capacity(n),
        }
    }

    /// Factors the tridiagonal matrix with subdiagonal `lower` ($a_{i}$, `lower[0]` unused),
    /// main diagonal `diag` ($b_{i}$), and superdiagonal `upper` ($c_{i}$, `upper[n - 1]` unused).
    ///
    /// Returns `true` on success, or `false` if any pivot is zero or non-finite.
    ///
    /// # Panics
    /// Panics if `lower`, `diag`, and `upper` do not all have the same length.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::linalg::TridiagonalSolver;
    ///
    /// let lower = [0.0, -1.0, -1.0];
    /// let diag = [2.0, 2.0, 2.0];
    /// let upper = [-1.0, -1.0, 0.0];
    /// let mut solver = TridiagonalSolver::new();
    /// assert!(solver.factor(&lower, &diag, &upper));
    ///
    /// let mut rhs = [1.0, 0.0, 1.0];
    /// solver.solve_in_place(&mut rhs);
    /// for x in rhs {
    ///     assert!((x - 1.0).abs() < 1e-12);
    /// }
    /// ```
    #[must_use]
    pub fn factor(&mut self, lower: &[f64], diag: &[f64], upper: &[f64]) -> bool {
        let n = diag.len();
        assert_eq!(
            lower.len(),
            n,
            "lower diagonal length {} must match diag length {n}",
            lower.len()
        );
        assert_eq!(
            upper.len(),
            n,
            "upper diagonal length {} must match diag length {n}",
            upper.len()
        );

        self.lower.clear();
        self.upper_factor.clear();
        self.inv_pivot.clear();
        if n == 0 {
            return true;
        }

        let d0 = diag[0];
        if !d0.is_finite() || d0 == 0.0 {
            return false;
        }
        let inv0 = 1.0 / d0;
        self.lower.push(0.0);
        self.inv_pivot.push(inv0);
        self.upper_factor.push(upper[0] * inv0);

        for i in 1..n {
            let denom = diag[i] - lower[i] * self.upper_factor[i - 1];
            if !denom.is_finite() || denom == 0.0 {
                self.lower.clear();
                self.upper_factor.clear();
                self.inv_pivot.clear();
                return false;
            }
            let inv = 1.0 / denom;
            self.lower.push(lower[i]);
            self.inv_pivot.push(inv);
            self.upper_factor.push(upper[i] * inv);
        }
        true
    }

    /// Solves the factored system $A x = d$ in place, overwriting `rhs` with $x$.
    ///
    /// Allocates no heap memory.
    ///
    /// # Panics
    /// Panics if `rhs.len()` does not match the factored system size.
    pub fn solve_in_place(&self, rhs: &mut [f64]) {
        let n = self.inv_pivot.len();
        assert_eq!(
            rhs.len(),
            n,
            "rhs length {} must match factored system size {n}",
            rhs.len()
        );
        if n == 0 {
            return;
        }

        rhs[0] *= self.inv_pivot[0];
        for i in 1..n {
            rhs[i] = (rhs[i] - self.lower[i] * rhs[i - 1]) * self.inv_pivot[i];
        }
        for i in (0..n - 1).rev() {
            rhs[i] -= self.upper_factor[i] * rhs[i + 1];
        }
    }

    /// Solves the factored system $A x = d$, writing $x$ into `out` without modifying `rhs`.
    ///
    /// Allocates no heap memory.
    ///
    /// # Panics
    /// Panics if `rhs.len()` or `out.len()` does not match the factored system size.
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        out.copy_from_slice(rhs);
        self.solve_in_place(out);
    }
}

/// Reusable cancellation-free Thomas solver for conservative 1D implicit flux-form
/// diffusion systems:
///
/// $$
/// M_{j}(1 + \alpha_{j})\,\phi_{j}^{n+1} - g_{j-1}(\phi_{j-1}^{n+1} - \phi_{j}^{n+1}) - g_{j}(\phi_{j+1}^{n+1} - \phi_{j}^{n+1}) = Q_{j}^{n},
/// $$
///
/// where $M_{j} \ge 0$ is the carrier mass in cell $j$, $g_{j} \ge 0$ is the
/// time-integrated conductance $\Delta t\,G_{j}$ across the interface between cells
/// $j$ and $j + 1$, $\alpha_{j} \ge 0$ is an optional dimensionless linear sink, and
/// $Q_{j} = M_{j}\phi_{j}$ is the conserved tracer amount.
///
/// Elimination tracks $s_{j} = \mathrm{denom}_{j} - g_{j} \ge 0$ directly so no
/// catastrophic cancellation occurs for stiff conductances or sinks, preserving
/// non-negativity and total conservation to machine precision.
#[derive(Debug, Default, Clone)]
pub struct FluxTridiagonalSolver {
    upper_factor: Vec<f64>,
    inv_denom: Vec<f64>,
}

impl FluxTridiagonalSolver {
    /// Creates an empty flux-form tridiagonal solver.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a flux-form tridiagonal solver with preallocated storage for `n` cells.
    #[must_use]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            upper_factor: Vec::with_capacity(n),
            inv_denom: Vec::with_capacity(n),
        }
    }

    /// Factors the symmetric M-matrix for cell masses `mass` (length $m$), interface
    /// conductances `conductance` (length at least $m - 1$ for $m > 0$), and optional
    /// per-cell linear sinks `sink` (length $m$).
    ///
    /// # Panics
    /// Panics if `conductance.len() < mass.len().saturating_sub(1)` or if `sink` is
    /// `Some` with a length different from `mass.len()`.
    pub fn factor(&mut self, mass: &[f64], conductance: &[f64], sink: Option<&[f64]>) {
        let m = mass.len();
        assert!(
            conductance.len() >= m.saturating_sub(1),
            "conductance length {} must be at least {}",
            conductance.len(),
            m.saturating_sub(1)
        );
        if let Some(a) = sink {
            assert_eq!(
                a.len(),
                m,
                "sink length {} must match mass length {m}",
                a.len()
            );
        }

        self.upper_factor.clear();
        self.inv_denom.clear();

        let mut s_prev = 0.0;
        let mut denom_prev = 0.0;
        for j in 0..m {
            let g_lo = if j > 0 { conductance[j - 1] } else { 0.0 };
            let g_hi = if j + 1 < m { conductance[j] } else { 0.0 };
            let coupled = if j > 0 && denom_prev > 0.0 {
                g_lo * (s_prev / denom_prev)
            } else {
                0.0
            };
            let a = sink.map_or(0.0, |s| s[j]);
            let s = mass[j] * (1.0 + a) + coupled;
            let denom = s + g_hi;
            if denom <= 0.0 {
                self.inv_denom.push(0.0);
                self.upper_factor.push(0.0);
            } else {
                let inv = 1.0 / denom;
                self.inv_denom.push(inv);
                self.upper_factor.push(-g_hi * inv);
            }
            s_prev = s;
            denom_prev = denom;
        }
    }

    /// Factors the zero-sink system and solves in place for `n_rhs` tracers stored in
    /// cell-major layout `q[j * n_rhs + k]`, overwriting `q` with $Q_{j}^{n+1} = M_{j}\phi_{j}^{n+1}$.
    ///
    /// # Panics
    /// Panics if `conductance.len() < mass.len().saturating_sub(1)` or if
    /// `q.len() != mass.len() * n_rhs`.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::linalg::FluxTridiagonalSolver;
    ///
    /// let mass = [1.0, 2.0, 1.0];
    /// let conductance = [0.5, 0.5];
    /// let mut q = [1.0, 0.0, 0.0];
    /// let mut solver = FluxTridiagonalSolver::new();
    /// solver.solve_multi(&mass, &conductance, &mut q, 1);
    /// assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    /// ```
    pub fn solve_multi(&mut self, mass: &[f64], conductance: &[f64], q: &mut [f64], n_rhs: usize) {
        self.factor(mass, conductance, None);
        self.solve_factored_multi(mass, conductance, q, n_rhs);
    }

    /// Solves the previously factored zero-sink system for `n_rhs` tracers stored in
    /// cell-major layout `q[j * n_rhs + k]`, overwriting `q` with $Q_{j}^{n+1} = M_{j}\phi_{j}^{n+1}$.
    ///
    /// Allocates no heap memory.
    ///
    /// # Panics
    /// Panics if `mass.len()` does not match the factored size, if
    /// `conductance.len() < mass.len().saturating_sub(1)`, or if
    /// `q.len() != mass.len() * n_rhs`.
    pub fn solve_factored_multi(
        &self,
        mass: &[f64],
        conductance: &[f64],
        q: &mut [f64],
        n_rhs: usize,
    ) {
        let m = mass.len();
        assert_eq!(
            self.inv_denom.len(),
            m,
            "mass length {m} must match factored size {}",
            self.inv_denom.len()
        );
        assert!(
            conductance.len() >= m.saturating_sub(1),
            "conductance length {} must be at least {}",
            conductance.len(),
            m.saturating_sub(1)
        );
        assert_eq!(
            q.len(),
            m * n_rhs,
            "q length {} must equal mass.len() * n_rhs ({})",
            q.len(),
            m * n_rhs
        );
        if m == 0 || n_rhs == 0 {
            return;
        }

        let inv0 = self.inv_denom[0];
        for val in &mut q[..n_rhs] {
            *val *= inv0;
        }
        for j in 1..m {
            let g_lo = conductance[j - 1];
            let inv = self.inv_denom[j];
            let prev_base = (j - 1) * n_rhs;
            let curr_base = j * n_rhs;
            if inv == 0.0 {
                q[curr_base..curr_base + n_rhs].fill(0.0);
                continue;
            }
            for k in 0..n_rhs {
                let rhs = q[curr_base + k] + g_lo * q[prev_base + k];
                q[curr_base + k] = rhs * inv;
            }
        }

        for j in (0..m - 1).rev() {
            let cp = self.upper_factor[j];
            let m_next = mass[j + 1];
            let curr_base = j * n_rhs;
            let next_base = (j + 1) * n_rhs;
            for k in 0..n_rhs {
                q[curr_base + k] -= cp * q[next_base + k];
                q[next_base + k] *= m_next;
            }
        }
        let m0 = mass[0];
        for val in &mut q[..n_rhs] {
            *val *= m0;
        }
    }

    /// Solves the previously factored zero-sink system for a single tracer vector `q`
    /// in place, overwriting `q` with $Q_{j}^{n+1} = M_{j}\phi_{j}^{n+1}$.
    ///
    /// Allocates no heap memory.
    ///
    /// # Panics
    /// Panics if `mass.len()` or `q.len()` does not match the factored size, or if
    /// `conductance.len() < mass.len().saturating_sub(1)`.
    pub fn solve_factored_single(&self, mass: &[f64], conductance: &[f64], q: &mut [f64]) {
        let m = mass.len();
        assert_eq!(
            self.inv_denom.len(),
            m,
            "mass length {m} must match factored size {}",
            self.inv_denom.len()
        );
        assert!(
            conductance.len() >= m.saturating_sub(1),
            "conductance length {} must be at least {}",
            conductance.len(),
            m.saturating_sub(1)
        );
        assert_eq!(
            q.len(),
            m,
            "q length {} must match mass length {m}",
            q.len()
        );
        if m == 0 {
            return;
        }

        q[0] *= self.inv_denom[0];
        for j in 1..m {
            let inv = self.inv_denom[j];
            q[j] = if inv == 0.0 {
                0.0
            } else {
                (q[j] + conductance[j - 1] * q[j - 1]) * inv
            };
        }
        for j in (0..m - 1).rev() {
            q[j] -= self.upper_factor[j] * q[j + 1];
            q[j + 1] *= mass[j + 1];
        }
        q[0] *= mass[0];
    }

    /// Factors and solves the single-tracer implicit diffusion system with per-cell
    /// dimensionless linear sinks `sink` ($\alpha_{j} \ge 0$) in place.
    ///
    /// Writes retained amounts $Q_{j}^{n+1} = M_{j}\phi_{j}^{n+1}$ back into `q` and
    /// removed sink amounts $\Delta Q_{\mathrm{sink}, j} = \alpha_{j} M_{j}\phi_{j}^{n+1}$
    /// into `q_sink`, preserving $\sum_{j} (Q_{j}^{n+1} + \Delta Q_{\mathrm{sink}, j}) = \sum_{j} Q_{j}^{n}$.
    ///
    /// # Panics
    /// Panics if `sink`, `q`, or `q_sink` does not match `mass.len()`, or if
    /// `conductance.len() < mass.len().saturating_sub(1)`.
    pub fn solve_with_sink(
        &mut self,
        mass: &[f64],
        conductance: &[f64],
        sink: &[f64],
        q: &mut [f64],
        q_sink: &mut [f64],
    ) {
        let m = mass.len();
        assert_eq!(
            q.len(),
            m,
            "q length {} must match mass length {m}",
            q.len()
        );
        assert_eq!(
            q_sink.len(),
            m,
            "q_sink length {} must match mass length {m}",
            q_sink.len()
        );
        if m == 0 {
            return;
        }
        self.factor(mass, conductance, Some(sink));

        q[0] *= self.inv_denom[0];
        for j in 1..m {
            let inv = self.inv_denom[j];
            q[j] = if inv == 0.0 {
                0.0
            } else {
                (q[j] + conductance[j - 1] * q[j - 1]) * inv
            };
        }
        for j in (0..m - 1).rev() {
            q[j] -= self.upper_factor[j] * q[j + 1];
        }
        for (((q_val, sink_val), &mj), &aj) in
            q.iter_mut().zip(q_sink.iter_mut()).zip(mass).zip(sink)
        {
            let phi = q_val.max(0.0);
            let q_tot = mj * (1.0 + aj) * phi;
            if aj > 0.0 {
                let inv = 1.0 / (1.0 + aj);
                *q_val = q_tot * inv;
                *sink_val = q_tot * (aj * inv);
            } else {
                *q_val = q_tot;
                *sink_val = 0.0;
            }
        }
    }
}

/// Reusable dense $P A = L U$ factorization with partial pivoting.
///
/// Factoring a square matrix once with [`Self::factor`] or [`Self::factor_matrix`] allows
/// solving $A x = b$ for any number of right-hand sides in $O(N^{2})$ without
/// re-factoring or reallocating.
#[derive(Debug, Default, Clone)]
pub struct LuFactor {
    dim: usize,
    lu: Vec<f64>,
    pivots: Vec<usize>,
}

impl LuFactor {
    /// Creates an empty LU factorization.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an LU factorization with preallocated storage for $n \times n$ matrices.
    #[must_use]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            dim: 0,
            lu: Vec::with_capacity(n * n),
            pivots: Vec::with_capacity(n),
        }
    }

    /// Dimension $N$ of the currently factored matrix.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row permutation indices $P$ of the currently factored matrix, where row $i$ of $P A$
    /// is row `pivots()[i]` of $A$.
    #[must_use]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Factors an $n \times n$ row-major matrix $A$ into $P A = L U$ with partial pivoting.
    ///
    /// Returns `true` on success, or `false` if $A$ is singular or contains non-finite
    /// pivots.
    ///
    /// # Panics
    /// Panics if `row_major.len() != n * n`.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::linalg::LuFactor;
    ///
    /// let a = [0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0];
    /// let mut lu = LuFactor::new();
    /// assert!(lu.factor(3, &a));
    ///
    /// let mut x = [0.0; 3];
    /// lu.solve_into(&[-8.0, 0.0, 3.0], &mut x);
    /// assert!((x[0] - (-4.0)).abs() < 1e-12);
    /// assert!((x[1] - (-5.0)).abs() < 1e-12);
    /// assert!((x[2] - 2.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn factor(&mut self, n: usize, row_major: &[f64]) -> bool {
        assert_eq!(
            row_major.len(),
            n * n,
            "row_major length {} must equal n * n ({})",
            row_major.len(),
            n * n
        );
        self.lu.clear();
        self.lu.extend_from_slice(row_major);
        self.factor_loaded(n)
    }

    /// Factors a square 2D `ndarray` matrix or view $A$ into $P A = L U$ with partial
    /// pivoting.
    ///
    /// Returns `true` on success, or `false` if $A$ is singular or contains non-finite
    /// pivots.
    ///
    /// # Panics
    /// Panics if `a` is not square.
    #[must_use]
    pub fn factor_matrix<S: Data<Elem = f64>>(&mut self, a: &ArrayBase<S, Ix2>) -> bool {
        let (nrows, ncols) = a.dim();
        assert_eq!(
            nrows, ncols,
            "matrix must be square, got ({nrows}, {ncols})"
        );
        self.lu.clear();
        self.lu.reserve(nrows * nrows);
        for i in 0..nrows {
            for j in 0..nrows {
                self.lu.push(a[(i, j)]);
            }
        }
        self.factor_loaded(nrows)
    }

    fn factor_loaded(&mut self, n: usize) -> bool {
        self.pivots.clear();
        self.pivots.extend(0..n);
        if n == 0 {
            self.dim = 0;
            return true;
        }

        for k in 0..n {
            let p = (k..n)
                .max_by(|&x, &y| {
                    self.lu[x * n + k]
                        .abs()
                        .total_cmp(&self.lu[y * n + k].abs())
                })
                .unwrap();
            let pivot_abs = self.lu[p * n + k].abs();
            if !pivot_abs.is_finite() || pivot_abs == 0.0 {
                self.dim = 0;
                self.lu.clear();
                self.pivots.clear();
                return false;
            }
            if p != k {
                for col in 0..n {
                    self.lu.swap(k * n + col, p * n + col);
                }
                self.pivots.swap(k, p);
            }
            let pivot = self.lu[k * n + k];
            for row in k + 1..n {
                let factor = self.lu[row * n + k] / pivot;
                self.lu[row * n + k] = factor;
                for col in k + 1..n {
                    self.lu[row * n + col] -= factor * self.lu[k * n + col];
                }
            }
        }
        self.dim = n;
        true
    }

    /// Solves $L U x = P b$ in place when the caller has already assembled the permuted
    /// right-hand side `permuted_rhs[i] = b[self.pivots()[i]]`.
    ///
    /// Allocates no heap memory.
    ///
    /// # Panics
    /// Panics if `permuted_rhs.len()` does not match [`Self::dim`].
    pub fn solve_permuted_in_place(&self, permuted_rhs: &mut [f64]) {
        let n = self.dim;
        assert_eq!(
            permuted_rhs.len(),
            n,
            "rhs length {} must match factored dimension {n}",
            permuted_rhs.len()
        );
        if n == 0 {
            return;
        }
        for k in 0..n {
            let xk = permuted_rhs[k];
            for row in k + 1..n {
                permuted_rhs[row] -= self.lu[row * n + k] * xk;
            }
        }
        for k in (0..n).rev() {
            let mut value = permuted_rhs[k];
            for col in k + 1..n {
                value -= self.lu[k * n + col] * permuted_rhs[col];
            }
            permuted_rhs[k] = value / self.lu[k * n + k];
        }
    }

    /// Solves $A x = b$, writing $x$ into `out` without modifying `rhs`.
    ///
    /// Allocates no heap memory.
    ///
    /// # Panics
    /// Panics if `rhs.len()` or `out.len()` does not match [`Self::dim`].
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        let n = self.dim;
        assert_eq!(
            rhs.len(),
            n,
            "rhs length {} must match factored dimension {n}",
            rhs.len()
        );
        assert_eq!(
            out.len(),
            n,
            "out length {} must match factored dimension {n}",
            out.len()
        );
        for (dst, &p) in out.iter_mut().zip(&self.pivots) {
            *dst = rhs[p];
        }
        self.solve_permuted_in_place(out);
    }

    /// Solves $A x = b$ and returns $x$ as an [`RVector`].
    ///
    /// # Panics
    /// Panics if `rhs.len()` does not match [`Self::dim`].
    #[must_use]
    pub fn solve(&self, rhs: &[f64]) -> RVector {
        let mut out = RVector::zeros(self.dim);
        self.solve_into(
            rhs,
            out.as_slice_mut().expect("fresh RVector is contiguous"),
        );
        out
    }
}

/// Dense real matrix factorizations, solves, conditioning, and sample
/// covariance for 2D `ndarray` matrices and views.
pub trait DenseMatrix {
    /// Computes the lower-triangular Cholesky factor $L$ such that
    /// $A = L L^{\top}$.
    ///
    /// Only the lower triangle of `self` is read. Returns `None` if any pivot
    /// is non-positive or non-finite.
    ///
    /// # Panics
    /// Panics if `self` is not square.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::linalg::DenseMatrix;
    ///
    /// let a = array![[4.0, 2.0], [2.0, 2.0]];
    /// let l = a.cholesky().unwrap();
    /// assert!((l[(0, 0)] - 2.0).abs() < 1e-12);
    /// assert!((l[(1, 0)] - 1.0).abs() < 1e-12);
    /// assert!((l[(1, 1)] - 1.0).abs() < 1e-12);
    /// ```
    #[must_use]
    fn cholesky(&self) -> Option<RMatrix>;

    /// Solves the lower-triangular linear system $L y = b$ by forward
    /// substitution.
    ///
    /// # Panics
    /// Panics if `self` does not have shape `(rhs.len(), rhs.len())`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::linalg::DenseMatrix;
    ///
    /// let l = array![[2.0, 0.0], [1.0, 3.0]];
    /// let b = array![4.0, 5.0];
    /// let y = l.solve_lower_triangular(&b);
    /// assert!((y[0] - 2.0).abs() < 1e-12);
    /// assert!((y[1] - 1.0).abs() < 1e-12);
    /// ```
    #[must_use]
    fn solve_lower_triangular<Sr: Data<Elem = f64>>(&self, rhs: &ArrayBase<Sr, Ix1>) -> RVector;

    /// Computes the eigendecomposition $A = V \mathrm{diag}(\lambda) V^{\top}$
    /// of a real symmetric matrix using cyclic Jacobi rotations.
    ///
    /// Eigenvalues are returned in descending order with corresponding
    /// orthonormal eigenvectors stored as columns of $V$. Non-symmetric inputs
    /// are symmetrized via $\frac{1}{2}(A + A^{\top})$.
    ///
    /// # Panics
    /// Panics if `self` is not square.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::linalg::DenseMatrix;
    ///
    /// let a = array![[3.0, 1.0], [1.0, 3.0]];
    /// let (evals, _evecs) = a.symmetric_eigen();
    /// assert!((evals[0] - 4.0).abs() < 1e-12);
    /// assert!((evals[1] - 2.0).abs() < 1e-12);
    /// ```
    #[must_use]
    fn symmetric_eigen(&self) -> (RVector, RMatrix);

    /// Computes the 2-norm condition number
    /// $\kappa_{2}(A) = \sigma_{\max} / \sigma_{\min}$ using one-sided Jacobi
    /// SVD without forming $A^{\top} A$.
    ///
    /// Returns `f64::INFINITY` for empty, zero, non-finite, or rank-deficient
    /// matrices.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::linalg::DenseMatrix;
    ///
    /// let a = array![[10.0, 0.0], [0.0, 2.0]];
    /// assert!((a.condition_number_2() - 5.0).abs() < 1e-12);
    /// ```
    #[must_use]
    fn condition_number_2(&self) -> f64;

    /// Computes the unbiased ($N - 1$ denominator) sample covariance matrix for
    /// observations arranged as `(n_samples, ndim)`.
    ///
    /// Returns a `(ndim, ndim)` matrix filled with `f64::NAN` if
    /// `self.nrows() <= 1`.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::linalg::DenseMatrix;
    ///
    /// let x = array![[1.0, 2.0], [3.0, 5.0], [5.0, 11.0], [7.0, 10.0]];
    /// let cov = x.sample_cov();
    /// assert!((cov[(0, 0)] - 20.0 / 3.0).abs() < 1e-12);
    /// ```
    #[must_use]
    fn sample_cov(&self) -> RMatrix;
}

impl<S> DenseMatrix for ArrayBase<S, Ix2>
where
    S: Data<Elem = f64>,
{
    fn cholesky(&self) -> Option<RMatrix> {
        let (nrows, ncols) = self.dim();
        assert_eq!(
            nrows, ncols,
            "matrix must be square, got ({nrows}, {ncols})"
        );

        let dim = nrows;
        let mut factor = RMatrix::zeros((dim, dim));

        for i in 0..dim {
            for j in 0..i {
                let mut sum = self[(i, j)];
                for k in 0..j {
                    sum -= factor[(i, k)] * factor[(j, k)];
                }
                factor[(i, j)] = sum / factor[(j, j)];
            }

            let mut diag = self[(i, i)];
            for k in 0..i {
                let entry = factor[(i, k)];
                diag -= entry * entry;
            }
            if !(diag > 0.0 && diag.is_finite()) {
                return None;
            }
            factor[(i, i)] = diag.sqrt();
        }

        Some(factor)
    }

    fn solve_lower_triangular<Sr: Data<Elem = f64>>(&self, rhs: &ArrayBase<Sr, Ix1>) -> RVector {
        let dim = rhs.len();
        assert_eq!(
            self.dim(),
            (dim, dim),
            "lower-triangular matrix must have shape ({dim}, {dim}) matching rhs.len()"
        );

        let mut sol = RVector::zeros(dim);
        for i in 0..dim {
            let mut sum = rhs[i];
            for j in 0..i {
                sum -= self[(i, j)] * sol[j];
            }
            sol[i] = sum / self[(i, i)];
        }
        sol
    }

    fn symmetric_eigen(&self) -> (RVector, RMatrix) {
        let (dim, ncols) = self.dim();
        assert_eq!(dim, ncols, "matrix must be square, got ({dim}, {ncols})");

        if dim == 0 {
            return (RVector::zeros(0), RMatrix::zeros((0, 0)));
        }

        let mut mat = RMatrix::zeros((dim, dim));
        let mut scale = 0.0f64;
        for i in 0..dim {
            let diag = self[(i, i)];
            mat[(i, i)] = diag;
            scale = scale.max(diag.abs());
            for j in (i + 1)..dim {
                let sym = f64::midpoint(self[(i, j)], self[(j, i)]);
                mat[(i, j)] = sym;
                mat[(j, i)] = sym;
                scale = scale.max(sym.abs());
            }
        }

        let mut basis = RMatrix::eye(dim);
        if dim == 1 || scale == 0.0 {
            let evals = RVector::from_iter((0..dim).map(|i| mat[(i, i)]));
            return (evals, basis);
        }

        let tol = 1e-15 * scale;

        for _ in 0..MAX_JACOBI_SWEEPS {
            let mut max_off = 0.0f64;
            for p in 0..dim {
                for q in (p + 1)..dim {
                    max_off = max_off.max(mat[(p, q)].abs());
                }
            }
            if max_off <= tol {
                break;
            }

            for p in 0..dim {
                for q in (p + 1)..dim {
                    let apq = mat[(p, q)];
                    if apq.abs() <= tol {
                        continue;
                    }

                    let app = mat[(p, p)];
                    let aqq = mat[(q, q)];
                    let tau = (aqq - app) / (2.0 * apq);
                    let tan = if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    };
                    let cos = 1.0 / tan.hypot(1.0);
                    let sin = tan * cos;
                    let rho = sin / (1.0 + cos);

                    mat[(p, p)] = app - tan * apq;
                    mat[(q, q)] = aqq + tan * apq;
                    mat[(p, q)] = 0.0;
                    mat[(q, p)] = 0.0;

                    for row in 0..dim {
                        if row == p || row == q {
                            continue;
                        }
                        let mp = mat[(row, p)];
                        let mq = mat[(row, q)];
                        let new_p = mp - sin * (mq + rho * mp);
                        let new_q = mq + sin * (mp - rho * mq);
                        mat[(row, p)] = new_p;
                        mat[(p, row)] = new_p;
                        mat[(row, q)] = new_q;
                        mat[(q, row)] = new_q;
                    }

                    for row in 0..dim {
                        let vp = basis[(row, p)];
                        let vq = basis[(row, q)];
                        basis[(row, p)] = vp - sin * (vq + rho * vp);
                        basis[(row, q)] = vq + sin * (vp - rho * vq);
                    }
                }
            }
        }

        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&i, &j| mat[(j, j)].total_cmp(&mat[(i, i)]));

        let mut evals = RVector::zeros(dim);
        let mut evecs = RMatrix::zeros((dim, dim));
        for (dst, &src) in order.iter().enumerate() {
            evals[dst] = mat[(src, src)];
            for row in 0..dim {
                evecs[(row, dst)] = basis[(row, src)];
            }
        }

        (evals, evecs)
    }

    fn condition_number_2(&self) -> f64 {
        let (nrows, ncols) = self.dim();
        if nrows == 0 || ncols == 0 {
            return f64::INFINITY;
        }

        let mut max_abs = 0.0f64;
        for &val in self {
            if !val.is_finite() {
                return f64::INFINITY;
            }
            max_abs = max_abs.max(val.abs());
        }
        if max_abs == 0.0 {
            return f64::INFINITY;
        }

        // Store the nvecs = min(nrows, ncols) active vectors as contiguous rows
        // of length vec_len = max(nrows, ncols), rescaled by 1 / max_abs to
        // prevent overflow or underflow in inner products.
        let inv_scale = 1.0 / max_abs;
        let (nvecs, vec_len, mut rows) = if nrows >= ncols {
            let mut buf = vec![0.0f64; ncols * nrows];
            for col in 0..ncols {
                let row_start = col * nrows;
                for row in 0..nrows {
                    buf[row_start + row] = self[(row, col)] * inv_scale;
                }
            }
            (ncols, nrows, buf)
        } else {
            let mut buf = vec![0.0f64; nrows * ncols];
            for row in 0..nrows {
                let row_start = row * ncols;
                for col in 0..ncols {
                    buf[row_start + col] = self[(row, col)] * inv_scale;
                }
            }
            (nrows, ncols, buf)
        };

        let ortho_tol = 1e-14;

        for _ in 0..MAX_JACOBI_SWEEPS {
            let mut rotated = false;

            for p in 0..nvecs {
                for q in (p + 1)..nvecs {
                    let (left, right) = rows.split_at_mut(q * vec_len);
                    let wp = &mut left[p * vec_len..(p + 1) * vec_len];
                    let wq = &mut right[..vec_len];

                    let mut alpha = 0.0f64;
                    let mut beta = 0.0f64;
                    let mut gamma = 0.0f64;
                    for (&xp, &yq) in wp.iter().zip(wq.iter()) {
                        alpha += xp * xp;
                        beta += yq * yq;
                        gamma += xp * yq;
                    }

                    if alpha == 0.0 || beta == 0.0 {
                        continue;
                    }
                    if gamma.abs() <= ortho_tol * (alpha * beta).sqrt() {
                        continue;
                    }

                    rotated = true;
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let tan = if zeta >= 0.0 {
                        1.0 / (zeta + zeta.hypot(1.0))
                    } else {
                        -1.0 / (-zeta + zeta.hypot(1.0))
                    };
                    let cos = 1.0 / tan.hypot(1.0);
                    let sin = cos * tan;

                    for (x_slot, y_slot) in wp.iter_mut().zip(wq.iter_mut()) {
                        let xp = *x_slot;
                        let yq = *y_slot;
                        *x_slot = cos * xp - sin * yq;
                        *y_slot = sin * xp + cos * yq;
                    }
                }
            }

            if !rotated {
                break;
            }
        }

        let mut sigma_max = 0.0f64;
        let mut sigma_min = f64::INFINITY;
        for j in 0..nvecs {
            let vec = &rows[j * vec_len..(j + 1) * vec_len];
            let norm = vec.iter().map(|&val| val * val).sum::<f64>().sqrt();
            sigma_max = sigma_max.max(norm);
            sigma_min = sigma_min.min(norm);
        }

        if sigma_min == 0.0 || sigma_max == 0.0 {
            f64::INFINITY
        } else {
            sigma_max / sigma_min
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn sample_cov(&self) -> RMatrix {
        let (nsamples, ndim) = self.dim();
        if nsamples <= 1 {
            return RMatrix::from_elem((ndim, ndim), f64::NAN);
        }

        let inv_n = 1.0 / (nsamples as f64);
        let mut mean = RVector::zeros(ndim);
        for i in 0..nsamples {
            for j in 0..ndim {
                mean[j] += self[(i, j)];
            }
        }
        mean *= inv_n;

        let inv_dof = 1.0 / ((nsamples - 1) as f64);
        let mut cov = RMatrix::zeros((ndim, ndim));
        for i in 0..nsamples {
            for j in 0..ndim {
                let dj = self[(i, j)] - mean[j];
                for k in j..ndim {
                    cov[(j, k)] += dj * (self[(i, k)] - mean[k]);
                }
            }
        }

        for j in 0..ndim {
            cov[(j, j)] *= inv_dof;
            for k in (j + 1)..ndim {
                let val = cov[(j, k)] * inv_dof;
                cov[(j, k)] = val;
                cov[(k, j)] = val;
            }
        }

        cov
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::DenseMatrix;
    use super::solve_linear;
    use super::{FluxTridiagonalSolver, LuFactor, TridiagonalSolver};
    use crate::types::{RMatrix, RVector};

    #[test]
    fn solves_system_requiring_partial_pivoting() {
        // Zero on the initial diagonal forces row swapping.
        let mut a = array![[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]];
        let a_orig = a.clone();
        let mut b = [-8.0, 0.0, 3.0];
        let b_orig = b;

        assert!(solve_linear(&mut a, &mut b));
        for i in 0..3 {
            let lhs: f64 = (0..3).map(|j| a_orig[[i, j]] * b[j]).sum();
            assert!((lhs - b_orig[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn handles_empty_and_singular_systems() {
        let mut empty_a = RMatrix::zeros((0, 0));
        let mut empty_b: [f64; 0] = [];
        assert!(solve_linear(&mut empty_a, &mut empty_b));

        let mut singular = array![[1.0, 2.0], [2.0, 4.0]];
        let mut rhs = [3.0, 6.0];
        assert!(!solve_linear(&mut singular, &mut rhs));
    }

    #[test]
    fn solves_tiny_scale_rate_matrix() {
        // Rate matrices in statistical equilibrium can have entries around 1e-18.
        let scale = 1e-18;
        let mut a = array![[-2.0 * scale, 1.0 * scale], [1.0, 1.0]];
        let mut b = [0.0, 1.0];
        assert!(solve_linear(&mut a, &mut b));
        assert!((b[0] - 1.0 / 3.0).abs() < 1e-14);
        assert!((b[1] - 2.0 / 3.0).abs() < 1e-14);
    }

    #[test]
    fn cholesky_reconstructs_spd_matrix() {
        let a = array![
            [4.0, 12.0, -16.0],
            [12.0, 37.0, -43.0],
            [-16.0, -43.0, 98.0]
        ];
        let l = a.cholesky().expect("SPD matrix should factorize");
        let expected = array![[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [-8.0, 5.0, 3.0]];

        for ((i, j), &val) in l.indexed_iter() {
            assert!((val - expected[(i, j)]).abs() < 1e-13);
        }

        let recon = l.dot(&l.t());
        for ((i, j), &val) in recon.indexed_iter() {
            assert!((val - a[(i, j)]).abs() < 1e-12);
        }
    }

    #[test]
    fn cholesky_returns_none_for_non_spd() {
        let non_spd = array![[1.0, 2.0], [2.0, 1.0]];
        assert!(non_spd.cholesky().is_none());

        let singular = array![[1.0, 1.0], [1.0, 1.0]];
        assert!(singular.view().cholesky().is_none());
    }

    #[test]
    fn forward_substitution_solves_lower_triangular_system() {
        let l = array![[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [-8.0, 5.0, 3.0]];
        let x_true = array![1.5, -2.0, 4.25];
        let b = l.dot(&x_true);

        let x = l.solve_lower_triangular(&b);
        for (&got, &want) in x.iter().zip(x_true.iter()) {
            assert!((got - want).abs() < 1e-13);
        }

        let x_view = l.view().solve_lower_triangular(&b.view());
        assert_eq!(x, x_view);
    }

    #[test]
    fn symmetric_eigen_reconstructs_full_and_rank_deficient_psd() {
        let a = array![[5.0, 2.0, -1.0], [2.0, 4.0, 1.5], [-1.0, 1.5, 3.0]];
        let (evals, evecs) = a.symmetric_eigen();

        assert!(evals[0] >= evals[1] && evals[1] >= evals[2]);

        let vtv = evecs.t().dot(&evecs);
        for ((i, j), &val) in vtv.indexed_iter() {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((val - target).abs() < 1e-13);
        }

        let mut scaled = evecs.clone();
        for j in 0..3 {
            for i in 0..3 {
                scaled[(i, j)] *= evals[j];
            }
        }
        let recon = scaled.dot(&evecs.t());
        for ((i, j), &val) in recon.indexed_iter() {
            assert!((val - a[(i, j)]).abs() < 1e-12);
        }

        let u = array![1.0, -2.0, 2.0];
        let mut psd = RMatrix::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                psd[(i, j)] = u[i] * u[j];
            }
        }
        let (psd_evals, psd_evecs) = psd.symmetric_eigen();
        assert!((psd_evals[0] - 9.0).abs() < 1e-12);
        assert!(psd_evals[1].abs() < 1e-12);
        assert!(psd_evals[2].abs() < 1e-12);

        let mut psd_scaled = psd_evecs.clone();
        for j in 0..3 {
            for i in 0..3 {
                psd_scaled[(i, j)] *= psd_evals[j].max(0.0);
            }
        }
        let psd_recon = psd_scaled.dot(&psd_evecs.t());
        for ((i, j), &val) in psd_recon.indexed_iter() {
            assert!((val - psd[(i, j)]).abs() < 1e-12);
        }
    }

    #[test]
    fn condition_number_matches_exact_singular_values() {
        let theta = 0.7f64;
        let phi = -1.1f64;
        let u = array![
            [theta.cos(), -theta.sin(), 0.0],
            [theta.sin(), theta.cos(), 0.0],
            [0.0, 0.0, 1.0]
        ];
        let v = array![
            [1.0, 0.0, 0.0],
            [0.0, phi.cos(), -phi.sin()],
            [0.0, phi.sin(), phi.cos()]
        ];

        for &target_cond in &[1.0f64, 1e4, 1e8, 1e10] {
            let mid = target_cond.sqrt();
            let s = array![[target_cond, 0.0, 0.0], [0.0, mid, 0.0], [0.0, 0.0, 1.0]];
            let a = u.dot(&s).dot(&v.t());
            let cond = a.condition_number_2();
            let rel_err = (cond - target_cond).abs() / target_cond;
            assert!(
                rel_err < 1e-4,
                "target_cond={target_cond}, got={cond}, rel_err={rel_err}"
            );
        }
    }

    #[test]
    fn condition_number_handles_rectangular_extreme_scale_and_rank_deficient() {
        let tall = array![[10.0, 0.0], [0.0, 2.0], [0.0, 0.0], [0.0, 0.0]];
        assert!((tall.condition_number_2() - 5.0).abs() < 1e-12);
        assert!((tall.t().condition_number_2() - 5.0).abs() < 1e-12);

        let huge = &tall * 1e200;
        assert!((huge.condition_number_2() - 5.0).abs() < 1e-12);
        let tiny = &tall * 1e-200;
        assert!((tiny.condition_number_2() - 5.0).abs() < 1e-12);

        let mut centered = array![[1.0, 2.0, 3.0], [4.0, 5.0, 9.0], [7.0, 8.0, 15.0]];
        for j in 0..3 {
            let mean: f64 = centered.column(j).mean().unwrap();
            for i in 0..3 {
                centered[(i, j)] -= mean;
            }
        }
        assert!(centered.condition_number_2() > 1e14);

        let zero = RMatrix::zeros((3, 3));
        assert!(zero.condition_number_2().is_infinite());
    }

    #[test]
    fn sample_cov_matches_unbiased_formula() {
        let x = array![[1.0, 2.0], [3.0, 5.0], [5.0, 11.0], [7.0, 10.0]];
        let cov = x.sample_cov();
        assert!((cov[(0, 0)] - 20.0 / 3.0).abs() < 1e-13);
        assert!((cov[(1, 1)] - 54.0 / 3.0).abs() < 1e-13);
        assert!((cov[(0, 1)] - 30.0 / 3.0).abs() < 1e-13);
        assert!((cov[(1, 0)] - 30.0 / 3.0).abs() < 1e-13);

        let single = RVector::from_vec(vec![1.0, 2.0])
            .into_shape_with_order((1, 2))
            .unwrap();
        assert!(single.sample_cov()[(0, 0)].is_nan());
    }

    #[test]
    fn tridiagonal_solver_reuses_factorization_across_rhs() {
        let lower = [0.0, -0.4, -0.7, -0.2, -0.5];
        let diag = [2.5, 3.1, 2.8, 3.4, 2.2];
        let upper = [-0.6, -0.3, -0.5, -0.8, 0.0];

        let mut solver = TridiagonalSolver::with_capacity(diag.len());
        assert!(solver.factor(&lower, &diag, &upper));

        for x_true in [[1.0, -2.5, 0.75, 4.0, -1.25], [0.2, 0.4, 0.6, 0.8, 1.0]] {
            let mut rhs = [0.0; 5];
            for i in 0..5 {
                rhs[i] = diag[i] * x_true[i];
                if i > 0 {
                    rhs[i] += lower[i] * x_true[i - 1];
                }
                if i + 1 < 5 {
                    rhs[i] += upper[i] * x_true[i + 1];
                }
            }

            let mut out = [0.0; 5];
            solver.solve_into(&rhs, &mut out);
            for (&got, &want) in out.iter().zip(&x_true) {
                assert!((got - want).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn tridiagonal_solver_handles_empty_single_and_singular() {
        let mut solver = TridiagonalSolver::new();
        assert!(solver.factor(&[], &[], &[]));
        let mut empty: [f64; 0] = [];
        solver.solve_in_place(&mut empty);

        assert!(solver.factor(&[0.0], &[4.0], &[0.0]));
        let mut single = [10.0];
        solver.solve_in_place(&mut single);
        assert!((single[0] - 2.5).abs() < 1e-15);

        assert!(!solver.factor(&[0.0, 1.0], &[1.0, 1.0], &[1.0, 0.0]));
    }

    #[test]
    fn flux_tridiagonal_preserves_mass_uniformity_and_matches_single() {
        let mass = [1e-4, 2e-2, 5.0, 100.0, 0.3];
        let conductance = [0.2, 50.0, 1e4, 0.8];
        let n_rhs = 2;

        // Tracer 0: localized pulse; tracer 1: uniform concentration phi = 3.5.
        let mut q = [
            0.0,
            3.5 * mass[0],
            1.25,
            3.5 * mass[1],
            0.0,
            3.5 * mass[2],
            0.75,
            3.5 * mass[3],
            0.0,
            3.5 * mass[4],
        ];
        let mut q_single = [0.0, 1.25, 0.0, 0.75, 0.0];

        let mut solver = FluxTridiagonalSolver::with_capacity(mass.len());
        solver.solve_multi(&mass, &conductance, &mut q, n_rhs);
        solver.solve_factored_single(&mass, &conductance, &mut q_single);

        let sum_0: f64 = (0..mass.len()).map(|j| q[j * n_rhs]).sum();
        assert!((sum_0 - 2.0).abs() < 1e-13);

        for (j, &mj) in mass.iter().enumerate() {
            assert_eq!(q[j * n_rhs].to_bits(), q_single[j].to_bits());
            assert!((q[j * n_rhs + 1] - 3.5 * mj).abs() <= 1e-13 * 3.5 * mj);
        }
    }

    #[test]
    fn flux_tridiagonal_sink_conserves_total_across_stiff_regime() {
        let mass = [1.0, 2.0, 5.0, 3.0];
        let conductance = [10.0, 1e3, 0.5];
        let sink = [1e12, 5.0, 0.0, 0.0];
        let mut q = [0.2, 0.8, 4.0, 1.5];
        let total_in: f64 = q.iter().sum();
        let mut q_sink = [0.0; 4];

        let mut solver = FluxTridiagonalSolver::new();
        solver.solve_with_sink(&mass, &conductance, &sink, &mut q, &mut q_sink);

        let total_out: f64 = q.iter().chain(&q_sink).sum();
        assert!((total_out - total_in).abs() < 1e-13 * total_in);
        assert!(q.iter().all(|&v| v >= 0.0));
        assert!(q_sink.iter().all(|&v| v >= 0.0));
        assert!(q[0] < 1e-10);
        assert_eq!(q_sink[2], 0.0);
        assert_eq!(q_sink[3], 0.0);
    }

    #[test]
    fn flux_tridiagonal_handles_empty_single_and_zero_mass() {
        let mut solver = FluxTridiagonalSolver::new();
        let mut empty: [f64; 0] = [];
        solver.solve_multi(&[], &[], &mut empty, 2);

        let mut one = [4.2];
        solver.solve_multi(&[2.0], &[], &mut one, 1);
        assert!((one[0] - 4.2).abs() < 1e-15);

        let mass = [1.0, 0.0, 2.0];
        let conductance = [0.0, 0.0];
        let mut q = [3.0, 0.0, 5.0];
        solver.solve_multi(&mass, &conductance, &mut q, 1);
        assert!((q[0] - 3.0).abs() < 1e-15);
        assert_eq!(q[1], 0.0);
        assert!((q[2] - 5.0).abs() < 1e-15);
    }

    #[test]
    fn lu_factor_solves_multiple_rhs_with_partial_pivoting() {
        let a = array![[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]];
        let mut lu = LuFactor::with_capacity(3);
        assert!(lu.factor_matrix(&a));
        assert_eq!(lu.dim(), 3);

        for b in [[-8.0, 0.0, 3.0], [1.0, -4.0, 2.5]] {
            let x = lu.solve(&b);
            for i in 0..3 {
                let lhs: f64 = (0..3).map(|j| a[(i, j)] * x[j]).sum();
                assert!((lhs - b[i]).abs() < 1e-12);
            }

            let mut permuted: Vec<f64> = lu.pivots().iter().map(|&p| b[p]).collect();
            lu.solve_permuted_in_place(&mut permuted);
            for (&got, &want) in permuted.iter().zip(x.iter()) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }

        // Non-contiguous transposed view also factors cleanly.
        let at = a.t();
        assert!(lu.factor_matrix(&at));
        let b = [2.0, -1.0, 5.0];
        let x = lu.solve(&b);
        for i in 0..3 {
            let lhs: f64 = (0..3).map(|j| at[(i, j)] * x[j]).sum();
            assert!((lhs - b[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn lu_factor_handles_empty_single_and_singular() {
        let mut lu = LuFactor::new();
        assert!(lu.factor(0, &[]));
        let mut empty: [f64; 0] = [];
        lu.solve_into(&[], &mut empty);

        assert!(lu.factor(1, &[5.0]));
        assert!((lu.solve(&[12.5])[0] - 2.5).abs() < 1e-15);

        assert!(!lu.factor(2, &[1.0, 2.0, 2.0, 4.0]));
        assert_eq!(lu.dim(), 0);
    }
}
