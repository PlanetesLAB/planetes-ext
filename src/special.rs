//! Special functions.

pub mod exponential {
    //! Exponential integrals.

    use std::f64::consts::EULER_GAMMA;

    /// Exponential integral `Eₙ(x)` for `n >= 1` and `x >= 0`.
    ///
    /// Evaluates the continued fraction for `x > 1` and the power series
    /// otherwise, after Press et al. (2007), *Numerical Recipes*, Sect. 6.3.
    /// The limiting values `E₁(0) = ∞` and `Eₙ(0) = 1 / (n - 1)` for `n > 1` are
    /// returned exactly.
    ///
    /// # Panics
    /// Panics if `n == 0`.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::special::exponential::expint;
    ///
    /// let e1 = expint(1, 1.0);
    /// assert!((e1 - 0.2193839343955205).abs() < 1e-14);
    ///
    /// assert_eq!(expint(1, 0.0), f64::INFINITY);
    /// assert_eq!(expint(2, 0.0), 1.0);
    /// assert_eq!(expint(3, 0.0), 0.5);
    /// ```
    #[must_use]
    #[inline]
    pub fn expint(n: u32, x: f64) -> f64 {
        const MAX_ITER: u32 = 200;

        assert!(n >= 1, "n must be at least 1");
        let nm1 = f64::from(n - 1);

        if x == 0.0 {
            return if n == 1 { f64::INFINITY } else { 1.0 / nm1 };
        }

        if x > 1.0 {
            // Continued fraction, evaluated with the modified Lentz method.
            let mut b = x + f64::from(n);
            let mut c = 1.0 / f64::MIN_POSITIVE;
            let mut d = 1.0 / b;
            let mut h = d;
            for i in 1..=MAX_ITER {
                let i = f64::from(i);
                let a = -i * (nm1 + i);
                b += 2.0;
                d = 1.0 / (a * d + b);
                c = b + a / c;
                let del = c * d;
                h *= del;
                if (del - 1.0).abs() <= f64::EPSILON {
                    break;
                }
            }
            h * (-x).exp()
        } else {
            // Power series.
            let mut ans = if n == 1 {
                -x.ln() - EULER_GAMMA
            } else {
                1.0 / nm1
            };
            let mut fact = 1.0;
            for i in 1..=MAX_ITER {
                fact *= -x / f64::from(i);
                let del = if i == n - 1 {
                    let psi = -EULER_GAMMA + (1..n).map(|k| 1.0 / f64::from(k)).sum::<f64>();
                    fact * (-x.ln() + psi)
                } else {
                    -fact / (f64::from(i) - nm1)
                };
                ans += del;
                if del.abs() < ans.abs() * f64::EPSILON {
                    break;
                }
            }
            ans
        }
    }

    #[cfg(test)]
    mod tests {
        use super::expint;

        fn assert_close(actual: f64, expected: f64) {
            assert!(
                (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "expected {expected}, got {actual}"
            );
        }

        #[test]
        fn test_limiting_values_at_zero() {
            assert_eq!(expint(1, 0.0), f64::INFINITY);
            assert_eq!(expint(2, 0.0), 1.0);
            assert_eq!(expint(3, 0.0), 0.5);
            assert_eq!(expint(5, 0.0), 0.25);
        }

        #[test]
        fn test_reference_values() {
            let cases = [
                (1, 0.1, 1.822_923_958_419_390_6),
                (2, 0.1, 0.722_545_022_194_020_4),
                (1, 0.5, 0.559_773_594_776_160_8),
                (2, 0.5, 0.326_643_862_324_553_2),
                (3, 0.5, 0.221_604_364_275_178_46),
                (1, 1.0, 0.219_383_934_395_520_5),
                (2, 1.0, 0.148_495_506_775_921_94),
                (3, 1.0, 0.109_691_967_197_760_2),
                (5, 1.0, 0.070_454_237_461_720_43),
                (1, 2.0, 0.048_900_510_708_061_146),
                (2, 2.0, 0.037_534_261_820_490_47),
                (5, 5.0, 0.000_705_760_693_424_585_3),
                (1, 10.0, 4.156_968_929_685_325e-6),
                (2, 10.0, 3.830_240_465_631_609_5e-6),
            ];

            for (n, x, expected) in cases {
                assert_close(expint(n, x), expected);
            }
        }

        #[test]
        fn test_recurrence() {
            // n E_{n+1}(x) = exp(-x) - x E_n(x)
            for x in [0.1, 0.5, 1.0, 2.0, 10.0] {
                for n in 1..8 {
                    let lhs = f64::from(n) * expint(n + 1, x);
                    let rhs = (-x).exp() - x * expint(n, x);
                    assert_close(lhs, rhs);
                }
            }
        }

        #[test]
        fn test_monotonic_in_x() {
            for n in 1..5 {
                let mut previous = expint(n, 0.0);
                for i in 1..100 {
                    let x = f64::from(i) * 0.1;
                    let current = expint(n, x);
                    assert!(current < previous, "E_{n}({x}) should decrease");
                    previous = current;
                }
            }
        }

        #[test]
        #[should_panic(expected = "n must be at least 1")]
        fn test_zero_order_panics() {
            let _ = expint(0, 1.0);
        }
    }
}

#[cfg(feature = "special")]
pub mod hypergeometric {
    //! Confluent hypergeometric functions.

    use std::f64::consts::PI;

    use statrs::function::gamma::gamma;

    /// Evaluates Kummer's confluent hypergeometric function
    /// $$M(a, b, x) = {}\_{1}F\_{1}(a; b; x) = \sum_{n=0}^{\infty} \frac{(a)\_{n}}{(b)\_{n}} \frac{x^{n}}{n!}$$
    /// for real parameters `a`, `b`, and argument `x` (Zhang & Jin 1996,
    /// *Computation of Special Functions*, Ch. 13).
    ///
    /// Handles exact degenerate and polynomial cases directly (returning
    /// $10^{300}$ at poles $b \in \lbrace 0, -1, -2, \dots \rbrace$), applies Kummer's
    /// transformation $M(a, b, -x) = e^{-x} M(b - a, b, x)$ for $x < 0$,
    /// switches between the ascending power series ($x \le 30 + |b|$ or
    /// $a < 0$) and the large-$x$ asymptotic expansion, and uses upward
    /// recurrence in $a$ when $a \ge 2$.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn confluent_hypergeometric(mut a: f64, b: f64, mut x: f64) -> f64 {
        let mut a0 = a;
        let x0 = x;
        let mut y0 = 0.0;
        let mut y1 = 0.0;
        let mut hg = 0.0;
        if b == 0.0 || (b < 0.0 && (b - b.trunc()).abs() < f64::EPSILON) {
            hg = 1e300;
        } else if a == 0.0 || x == 0.0 {
            hg = 1.0;
        } else if (a - -1.0).abs() < f64::EPSILON {
            hg = 1.0 - x / b;
        } else if (a - b).abs() < f64::EPSILON {
            hg = x.exp();
        } else if ((a - b) - 1.0).abs() < f64::EPSILON {
            hg = (1.0 + x / b) * x.exp();
        } else if (a - 1.0).abs() < f64::EPSILON && (b - 2.0).abs() < f64::EPSILON {
            hg = (x.exp() - 1.0) / x;
        } else if a < 0.0 && (a - a.trunc()).abs() < f64::EPSILON {
            let m = (-a.trunc()) as i32;
            let mut r = 1.0;
            hg = 1.0;
            for k in 1..=m {
                let kf = f64::from(k);
                r *= (a + kf - 1.0) / kf / (b + kf - 1.0) * x;
                hg += r;
            }
        }
        if hg != 0.0 {
            return hg;
        }

        if x < 0.0 {
            a = b - a;
            a0 = a;
            x = x.abs();
        }

        let nl = i32::from(a >= 2.0);
        let la = if a >= 2.0 { a as usize } else { 0 };
        let laf = la as f64;
        if a >= 2.0 {
            a = a - laf - 1.0;
        }

        for n in 0..=nl {
            if a0 >= 2.0 {
                a += 1.0;
            }
            if x <= 30.0 + b.abs() || a < 0.0 {
                hg = 1.0;
                let mut rg = 1.0;
                for j in 1..=500 {
                    let jf = f64::from(j);
                    rg *= (a + jf - 1.0) / (jf * (b + jf - 1.0)) * x;
                    hg += rg;
                    if (rg / hg).abs() < 1e-15 {
                        break;
                    }
                }
            } else {
                let ta = gamma(a);
                let tb = gamma(b);
                let xg = b - a;
                let tba = gamma(xg);
                let mut sum1 = 1.0;
                let mut sum2 = 1.0;
                let mut r1 = 1.0;
                let mut r2 = 1.0;
                for i in 1..=8 {
                    let ir = f64::from(i);
                    r1 = -r1 * (a + ir - 1.0) * (a - b + ir) / (x * ir);
                    r2 = -r2 * (b - a + ir - 1.0) * (a - ir) / (x * ir);
                    sum1 += r1;
                    sum2 += r2;
                }
                let hg1 = tb / tba * x.powf(-a) * (PI * a).cos() * sum1;
                let hg2 = tb / ta * x.exp() * x.powf(a - b) * sum2;
                hg = hg1 + hg2;
            }
            if n == 0 {
                y0 = hg;
            } else if n == 1 {
                y1 = hg;
            }
        }
        if a0 >= 2.0 {
            for _ in 1..la {
                hg = ((2.0 * a - b + x) * y1 + (b - a) * y0) / a;
                y0 = y1;
                y1 = hg;
                a += 1.0;
            }
        }
        if x0 < 0.0 {
            hg *= x0.exp();
        }

        hg
    }

    #[cfg(test)]
    mod tests {
        use std::f64::consts::PI;

        use super::confluent_hypergeometric;

        fn assert_abs(actual: f64, expected: f64, tol: f64) {
            assert!(
                (actual - expected).abs() <= tol,
                "expected {expected}, got {actual}"
            );
        }

        fn assert_rel(actual: f64, expected: f64, tol: f64) {
            assert!(
                (actual - expected).abs() <= tol * expected.abs(),
                "expected {expected}, got {actual}"
            );
        }

        #[test]
        fn test_identities() {
            // M(1, 2, x) = (e^x - 1) / x
            let x: f64 = 1.7;
            assert_abs(
                confluent_hypergeometric(1.0, 2.0, x),
                (x.exp() - 1.0) / x,
                1e-13,
            );
            // Negative integer a = -2 polynomial: 1 - 2x/b + x^2/(b(b+1))
            let b = 1.5;
            let expected_poly = 1.0 - 2.0 * x / b + x * x / (b * (b + 1.0));
            assert_abs(confluent_hypergeometric(-2.0, b, x), expected_poly, 1e-13);
            // Kummer transformation: M(a, b, -x) = e^{-x} M(b - a, b, x)
            let lhs = confluent_hypergeometric(0.95, 1.5, -2.5);
            let rhs = (-2.5_f64).exp() * confluent_hypergeometric(0.55, 1.5, 2.5);
            assert_rel(lhs, rhs, 1e-12);
            // a >= 2 upward recurrence: M(2.5, 1.5, x) = (1 + 2x/3) e^x
            assert_rel(
                confluent_hypergeometric(2.5, 1.5, 1.2),
                (1.0 + 2.0 * 1.2 / 3.0) * 1.2_f64.exp(),
                1e-12,
            );
            // Large argument asymptotic branch: M(0.5, 1.5, -z^2) ~ sqrt(pi)/(2 z)
            let z: f64 = 8.0;
            let asymp = PI.sqrt() / (2.0 * z);
            assert_rel(confluent_hypergeometric(0.5, 1.5, -z * z), asymp, 1e-6);
        }
    }
}

#[cfg(feature = "ndarray")]
pub mod legendre {
    //! Legendre polynomials $P_{k}(x)$ and associated Legendre functions
    //! $P_{k}^{m}(x)$ with first derivatives.
    //!
    //! Algorithms follow Zhang & Jin (1996), *Computation of Special Functions*
    //! (Wiley, Ch. 4), using the Ferrers definition without the Condon-Shortley
    //! phase factor $(-1)^{m}$.

    // Degrees and orders are far below 2^52, so `usize` -> `f64` is exact here.
    #![allow(clippy::cast_precision_loss)]

    use crate::types::RVector;

    /// Error returned by [`lpmns`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum LegendreError {
        /// The order $m$ has no closed-form limit implemented at $|x| = 1$
        /// (only $m \in \lbrace 0, 1, 2 \rbrace$).
        UnsupportedOrder(usize),
    }

    impl std::fmt::Display for LegendreError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                LegendreError::UnsupportedOrder(m) => {
                    write!(
                        f,
                        "order m = {m} is not supported at |x| = 1 (m must be 0, 1, or 2)"
                    )
                }
            }
        }
    }

    impl std::error::Error for LegendreError {}

    /// Computes associated Legendre functions $P_{k}^{m}(x)$ and their
    /// derivatives $\mathrm{d}P_{k}^{m}(x)/\mathrm{d}x$ for degrees
    /// $k = 0, \dots, n$.
    ///
    /// Uses upward recurrence in degree $k$ starting from
    /// $P_{m}^{m}(x) = (2m - 1)!! \thinspace (1 - x^{2})^{m/2}$ and
    /// $P_{m+1}^{m}(x) = (2m + 1) x P_{m}^{m}(x)$, with
    /// $$(k - m) P_{k}^{m}(x) = (2k - 1) x P_{k-1}^{m}(x) - (k + m - 1) P_{k-2}^{m}(x)$$
    /// and derivative identity
    /// $$\frac{\mathrm{d} P_{k}^{m}(x)}{\mathrm{d}x} = \frac{k x P_{k}^{m}(x) - (k + m) P_{k-1}^{m}(x)}{x^{2} - 1}.$$
    ///
    /// At the endpoints $|x| = 1$, exact closed-form limits are evaluated for
    /// $m \in \lbrace 0, 1, 2 \rbrace$; because $\mathrm{d}P_{k}^{1}/\mathrm{d}x$
    /// diverges at $|x| = 1$, it is capped at $10^{300}$. Entries with $k < m$
    /// are zero.
    ///
    /// # Arguments
    /// - `m`: Order $m \in \lbrace 0, 1, 2 \rbrace$ (orders $m > 2$ are rejected at $|x| = 1$).
    /// - `n`: Maximum degree $n$.
    /// - `x`: Evaluation point $x \in [-1, 1]$.
    ///
    /// # Returns
    /// Tuple `(pm, pd)` of length $n + 1$ holding $P_{k}^{m}(x)$ and
    /// $\mathrm{d}P_{k}^{m}(x)/\mathrm{d}x$ for $k = 0, \dots, n$.
    ///
    /// # Errors
    /// Returns [`LegendreError::UnsupportedOrder`] if $|x| = 1$ and `m > 2`.
    pub fn lpmns(m: usize, n: usize, x: f64) -> Result<(RVector, RVector), LegendreError> {
        let mut pm = RVector::zeros(n + 1);
        let mut pd = RVector::zeros(n + 1);

        let mf = m as f64;

        if (x.abs() - 1.0).abs() < f64::EPSILON {
            for k in 0..=n {
                let kf = k as f64;
                match m {
                    0 => {
                        pm[k] = 1.0;
                        pd[k] = 0.5 * kf * (kf + 1.0);
                        if x < 0.0 {
                            if k % 2 == 1 {
                                pm[k] = -pm[k];
                            } else {
                                pd[k] = -pd[k];
                            }
                        }
                    }
                    1 => {
                        pd[k] = 1.0e300;
                    }
                    2 => {
                        pd[k] = -0.25 * (kf + 2.0) * (kf + 1.0) * kf * (kf - 1.0);
                        if x < 0.0 && k % 2 == 0 {
                            pd[k] = -pd[k];
                        }
                    }
                    _ => {
                        return Err(LegendreError::UnsupportedOrder(m));
                    }
                }
            }
            return Ok((pm, pd));
        }

        let x0 = (1.0 - x * x).abs();
        let mut pm0 = 1.0;
        let mut pmk = pm0;
        for k in 1..=m {
            let kf = k as f64;
            pmk = (2.0 * kf - 1.0) * x0.sqrt() * pm0;
            pm0 = pmk;
        }
        let mut pm1 = (2.0 * mf + 1.0) * x * pm0;
        if m <= n {
            pm[m] = pmk;
        }
        if m < n {
            pm[m + 1] = pm1;
        }

        for k in (m + 2)..=n {
            let kf = k as f64;
            let pm2 = ((2.0 * kf - 1.0) * x * pm1 - (kf + mf - 1.0) * pmk) / (kf - mf);
            pm[k] = pm2;
            pmk = pm1;
            pm1 = pm2;
        }

        if n >= 1 {
            pd[0] = ((1.0 - mf) * pm[1] - x * pm[0]) / (x * x - 1.0);
        }

        for k in 1..=n {
            let kf = k as f64;
            pd[k] = (kf * x * pm[k] - (kf + mf) * pm[k - 1]) / (x * x - 1.0);
        }

        Ok((pm, pd))
    }

    /// Computes the Legendre polynomials $P_{k}(x)$ and their first
    /// derivatives $P_{k}^{\prime}(x)$ for degrees $k = 0, \dots, n$.
    ///
    /// Uses Bonnet's three-term recurrence
    /// $$k P_{k}(x) = (2k - 1) x P_{k-1}(x) - (k - 1) P_{k-2}(x)$$
    /// with $P_{0}(x) = 1$ and $P_{1}(x) = x$. For $|x| < 1$, derivatives are
    /// evaluated via $P_{k}^{\prime}(x) = k [P_{k-1}(x) - x P_{k}(x)] / (1 - x^{2})$,
    /// and at $|x| = 1$ via the exact limit
    /// $P_{k}^{\prime}(\pm 1) = \frac{1}{2} (\pm 1)^{k+1} k (k + 1)$.
    ///
    /// # Arguments
    /// - `n`: Maximum degree $n$.
    /// - `x`: Evaluation point $x \in [-1, 1]$.
    ///
    /// # Returns
    /// Tuple `(pn, pd)` of length $n + 1$ holding $P_{k}(x)$ and
    /// $P_{k}^{\prime}(x)$ for $k = 0, \dots, n$.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn lpn(n: usize, x: f64) -> (RVector, RVector) {
        let mut pn = RVector::zeros(n + 1);
        let mut pd = RVector::zeros(n + 1);

        pn[0] = 1.0;
        pd[0] = 0.0;
        if n == 0 {
            return (pn, pd);
        }

        pn[1] = x;
        pd[1] = 1.0;

        let mut p0 = 1.0;
        let mut p1 = x;

        for k in 2..=n {
            let kf = k as f64;
            let pf = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
            pn[k] = pf;
            if (x.abs() - 1.0).abs() < f64::EPSILON {
                pd[k] = 0.5 * x.powi(k as i32 + 1) * kf * (kf + 1.0);
            } else {
                pd[k] = kf * (p1 - x * pf) / (1.0 - x * x);
            }
            p0 = p1;
            p1 = pf;
        }
        (pn, pd)
    }

    #[cfg(test)]
    mod tests {
        use super::LegendreError;
        use super::{lpmns, lpn};

        fn assert_near(actual: f64, expected: f64) {
            assert!(
                (actual - expected).abs() <= 1e-14,
                "expected {expected}, got {actual}"
            );
        }

        #[test]
        fn test_lpn_interior_and_endpoints() {
            let x: f64 = 0.3;
            let (pn, pd) = lpn(4, x);
            assert_eq!(pn.len(), 5);
            assert_near(pn[0], 1.0);
            assert_near(pn[1], x);
            assert_near(pn[2], 0.5 * (3.0 * x * x - 1.0));
            assert_near(pn[3], 0.5 * (5.0 * x.powi(3) - 3.0 * x));
            assert_near(pn[4], 0.125 * (35.0 * x.powi(4) - 30.0 * x * x + 3.0));
            assert_near(pd[2], 3.0 * x);
            assert_near(pd[3], 1.5 * (5.0 * x * x - 1.0));

            let (values_neg, derivs_neg) = lpn(4, -1.0);
            for k in 0..=4 {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                assert_near(values_neg[k], sign);
                let kf = k as f64;
                assert_near(derivs_neg[k], -sign * 0.5 * kf * (kf + 1.0));
            }
        }

        #[test]
        fn test_lpmns_interior_and_endpoints() {
            let x: f64 = 0.4;
            let s = (1.0 - x * x).sqrt();
            let (pm, pd) = lpmns(1, 3, x).unwrap();
            assert_eq!(pm.len(), 4);
            assert_near(pm[0], 0.0);
            assert_near(pm[1], s);
            assert_near(pm[2], 3.0 * x * s);
            assert_near(pm[3], 1.5 * (5.0 * x * x - 1.0) * s);
            assert_near(pd[1], -x / s);

            // Endpoint |x| = 1 must return cleanly without dividing by zero
            let (pm0, pd0) = lpmns(0, 3, -1.0).unwrap();
            assert_near(pm0[0], 1.0);
            assert_near(pm0[1], -1.0);
            assert_near(pm0[2], 1.0);
            assert_near(pm0[3], -1.0);
            assert_near(pd0[1], 1.0);
            assert_near(pd0[2], -3.0);

            let (pm1, pd1) = lpmns(1, 3, 1.0).unwrap();
            assert!(pm1.iter().all(|v| v.is_finite() && *v == 0.0));
            assert!(pd1.iter().all(|v| v.is_finite()));
        }

        #[test]
        fn test_lpmns_unsupported_order_at_endpoint() {
            assert_eq!(lpmns(3, 4, 1.0), Err(LegendreError::UnsupportedOrder(3)));
            assert!(lpmns(3, 4, 0.5).is_ok());
        }
    }
}

/// Fits one pair of Ng extrapolation coefficients across the supplied
/// components.
///
/// For each component, supply four successive iterates
/// $[x_{0}, x_{1}, x_{2}, x_{3}]$ from newest to oldest together with its
/// least-squares weight. Unit weights give an unweighted fit. The returned
/// coefficients $[a, b]$ define the extrapolated estimate
/// $$(1 - a - b) x_{0} + a x_{1} + b x_{2}$$
/// for each component. Returns `None` when the $2 \times 2$ normal system is
/// rank-deficient.
///
/// Implements the four-iterate acceleration of
/// [Ng (1974)](https://scixplorer.org/abs/1974JChPh..61.2680N) in the weighted
/// form of [Olson et al. (1986), Section 5](https://scixplorer.org/abs/1986JQSRT..35..431O).
///
/// # Examples
/// ```
/// use planetes_ext::special::ng_coefficients;
///
/// // Geometric decay x_k = 5.0 + 0.5^k + 0.2^k toward fixed point 5.0.
/// let x = |k: i32| 5.0 + 0.5_f64.powi(k) + 0.2_f64.powi(k);
/// let samples = [
///     ([x(3), x(2), x(1), x(0)], 1.0),
///     ([2.0 + 0.5_f64.powi(3) - 0.2_f64.powi(3), 2.0 + 0.5_f64.powi(2) - 0.2_f64.powi(2),
///       2.0 + 0.5 - 0.2, 2.0], 1.0),
/// ];
/// let [a, b] = ng_coefficients(samples).unwrap();
/// let est = (1.0 - a - b) * x(3) + a * x(2) + b * x(1);
/// assert!((est - 5.0).abs() < 1e-12);
/// ```
#[must_use]
pub fn ng_coefficients(samples: impl IntoIterator<Item = ([f64; 4], f64)>) -> Option<[f64; 2]> {
    let mut d1_squared = 0.0;
    let mut d2_squared = 0.0;
    let mut d1_d2 = 0.0;
    let mut d0_d1 = 0.0;
    let mut d0_d2 = 0.0;
    for ([x0, x1, x2, x3], weight) in samples {
        let d0 = x0 - x1;
        let d1 = d0 - (x1 - x2);
        let d2 = d0 - (x2 - x3);
        d1_squared += d1 * d1 * weight;
        d2_squared += d2 * d2 * weight;
        d1_d2 += d1 * d2 * weight;
        d0_d1 += d0 * d1 * weight;
        d0_d2 += d0 * d2 * weight;
    }
    let diagonal_product = d1_squared * d2_squared;
    let determinant = diagonal_product - d1_d2 * d1_d2;
    if determinant <= f64::EPSILON * diagonal_product {
        return None;
    }
    let a = (d0_d1 * d2_squared - d0_d2 * d1_d2) / determinant;
    let b = (d1_squared * d0_d2 - d1_d2 * d0_d1) / determinant;
    Some([a, b])
}

#[cfg(test)]
mod tests {
    use super::ng_coefficients;

    #[test]
    fn test_ng_coefficients_recovers_two_mode_fixed_point() {
        let l1 = 0.8_f64;
        let l2 = 0.3_f64;
        let c1 = [1.5, -0.7, 0.4];
        let c2 = [-0.6, 1.2, 0.9];
        let limit = [3.0, -2.0, 5.0];

        let iter_val = |i: usize, k: i32| limit[i] + c1[i] * l1.powi(k) + c2[i] * l2.powi(k);
        let weights = [1.0, 2.0, 3.0];
        let samples = (0..3).map(|i| {
            (
                [
                    iter_val(i, 3),
                    iter_val(i, 2),
                    iter_val(i, 1),
                    iter_val(i, 0),
                ],
                weights[i],
            )
        });
        let [a, b] = ng_coefficients(samples).unwrap();
        for (i, &expected) in limit.iter().enumerate() {
            let est = (1.0 - a - b) * iter_val(i, 3) + a * iter_val(i, 2) + b * iter_val(i, 1);
            assert!((est - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_ng_coefficients_returns_none_when_rank_deficient() {
        let empty: [([f64; 4], f64); 0] = [];
        assert_eq!(ng_coefficients(empty), None);

        // Single-mode decay is rank-1 in (d1, d2) so the 2x2 fit is singular.
        let single_mode = [([0.5_f64.powi(3), 0.5_f64.powi(2), 0.5, 1.0], 1.0)];
        assert_eq!(ng_coefficients(single_mode), None);

        // Stationary sequence has zero differences.
        let constant = [([2.0, 2.0, 2.0, 2.0], 1.0)];
        assert_eq!(ng_coefficients(constant), None);
    }
}
