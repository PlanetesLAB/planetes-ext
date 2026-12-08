//! Linear algebra helpers for small dense systems.

use crate::types::RMatrix;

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

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::solve_linear;
    use crate::types::RMatrix;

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
}
