//! Numerical quadrature rules.

// Quadrature orders are far below 2^52, so `usize` -> `f64` is exact here.
#![allow(clippy::cast_precision_loss)]

use std::f64::consts::PI;

use crate::types::RVector;

/// Evaluates the Legendre polynomial `Pₙ` and its derivative at `z`.
#[inline]
fn legendre_pair(n: usize, z: f64) -> (f64, f64) {
    let mut p1 = 1.0;
    let mut p2 = 0.0;
    for j in 0..n {
        let jf = j as f64;
        let p3 = p2;
        p2 = p1;
        p1 = ((2.0 * jf + 1.0) * z * p2 - jf * p3) / (jf + 1.0);
    }
    let dp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
    (p1, dp)
}

/// Returns the nodes and weights of the `n`-point Gauss–Legendre rule on
/// `[x1, x2]`.
///
/// The nodes are ordered from `x1` towards `x2`. An `n`-point rule integrates
/// polynomials up to degree `2n - 1` exactly. For `n == 0` both returned
/// vectors are empty.
///
/// # Examples
/// ```
/// use planetes_ext::quadrature::gauss_legendre;
///
/// // Two-point rule on [-1, 1].
/// let (x, w) = gauss_legendre(-1.0, 1.0, 2);
/// let sqrt_third = 1.0 / 3.0_f64.sqrt();
/// assert!((x[0] + sqrt_third).abs() < 1e-14);
/// assert!((x[1] - sqrt_third).abs() < 1e-14);
/// assert!((w[0] - 1.0).abs() < 1e-14);
/// assert!((w[1] - 1.0).abs() < 1e-14);
/// ```
#[must_use]
pub fn gauss_legendre(x1: f64, x2: f64, n: usize) -> (RVector, RVector) {
    const EPS: f64 = 1e-14;
    const MAX_ITER: usize = 100;

    let m = n.div_ceil(2);
    let xm = f64::midpoint(x2, x1);
    let xl = 0.5 * (x2 - x1);
    let nf = n as f64;

    let mut x = RVector::zeros(n);
    let mut w = RVector::zeros(n);

    for i in 0..m {
        // Initial guess for the i-th root, refined by Newton iteration.
        let mut z = (PI * (i as f64 + 0.75) / (nf + 0.5)).cos();

        let mut iterations = 0;
        let dp = loop {
            let (p, dp) = legendre_pair(n, z);
            let z_new = z - p / dp;
            let converged = (z_new - z).abs() <= EPS;
            z = z_new;
            iterations += 1;
            if converged || iterations >= MAX_ITER {
                break dp;
            }
        };

        x[i] = xm - xl * z;
        x[n - 1 - i] = xm + xl * z;
        w[i] = 2.0 * xl / ((1.0 - z * z) * dp * dp);
        w[n - 1 - i] = w[i];
    }

    (x, w)
}
