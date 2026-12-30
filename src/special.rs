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

pub mod voigt {
    //! Voigt profile function $H(x, y)$.

    #![allow(clippy::unreadable_literal)]

    use std::f64::consts::{FRAC_1_PI, FRAC_2_SQRT_PI};

    const W: &[f64] = &[
        0.4622436700,
        0.2866755050,
        0.1090172060,
        0.02481052090,
        0.003243773340,
        0.0002283386360,
        7.80255648e-6,
        1.08606937e-7,
        4.39934099e-10,
        2.22939365e-13,
    ];

    const T: &[f64] = &[
        0.2453407080,
        0.7374737290,
        1.234076220,
        1.738537710,
        2.254974000,
        2.788806060,
        3.347854570,
        3.944764040,
        4.603682450,
        5.387480890,
    ];

    const PARENT: &[f64] = &[
        0.1999999999972224,
        -0.1840000000029998,
        0.1558399999965025,
        -0.1216640000043988,
        0.0877081599940391,
        -0.0585141248086907,
        0.0362157301623914,
        -0.0208497654398036,
        0.0111960116346270,
        -0.56231896167109e-2,
        0.26487634172265e-2,
        -0.11732670757704e-2,
        0.4899519978088e-3,
        -0.1933630801528e-3,
        0.722877446788e-4,
        -0.256555124979e-4,
        0.86620736841e-5,
        -0.27876379719e-5,
        0.8566873627e-6,
        -0.2518433784e-6,
        0.709360221e-7,
        -0.191732257e-7,
        0.49801256e-8,
        -0.12447734e-8,
        0.2997777e-9,
        -0.696450e-10,
        0.156262e-10,
        -0.33897e-11,
        0.7116e-12,
        -0.1447e-12,
        0.285e-13,
        -0.55e-14,
        0.10e-14,
        -0.2e-15,
    ];

    fn k1(x: f64, y: f64) -> f64 {
        let tmp = (x + y) * (x - y);
        let u1 = if tmp >= 222.0 {
            0.0
        } else {
            (-tmp).exp() * (2.0 * y * x).cos()
        };

        let (mut dno1, mut dno2) = if x <= 5.0 {
            let mut bno1 = 0.0;
            let mut bno2 = 0.0;

            let x1 = x / 5.0;
            let coef = 4.0 * x1 * x1 - 2.0;
            let mut bn = 0.0;

            for &val in PARENT.iter().rev() {
                bn = coef * bno1 - bno2 + val;
                bno2 = bno1;
                bno1 = bn;
            }

            let f = x1 * (bn - bno2);
            (1.0 - 2.0 * x * f, f)
        } else {
            let xx = 1.0 / (x * x);
            let dno1 = -xx
                * (0.5
                    + xx * (0.75
                        + xx * (1.875
                            + xx * (6.5625
                                + xx * (29.53125 + xx * (162.4218 + xx * (1055.7421)))))));
            let dno2 = (1.0 - dno1) / (2.0 * x);
            (dno1, dno2)
        };

        let mut funct = y * dno1;
        if y > 1e-8 {
            let mut q = 1.0;
            let mut yn = y;
            for i in 2..100 {
                let dn = -2.0 * (x * dno1 + dno2) / f64::from(i);
                dno2 = dno1;
                dno1 = dn;
                if i % 2 == 1 {
                    q = -q;
                    yn *= y * y;
                    let g = dn * yn;
                    funct += q * g;
                    if (g / funct).abs() <= 1e-10 {
                        break;
                    }
                }
            }
        }

        u1 - FRAC_2_SQRT_PI * funct
    }

    fn k2(x: f64, y: f64) -> f64 {
        let mut g = 0.0;
        for i in 0..10 {
            let r = T[i] - x;
            let s = T[i] + x;
            g += W[i]
                * (4.0 * T[i] * T[i] - 2.0)
                * (r * (r / y).atan() + s * (s / y).atan()
                    - 0.5 * y * ((r.powi(2) + y.powi(2)).ln() + (s.powi(2) + y.powi(2)).ln()));
        }

        FRAC_1_PI * g
    }

    fn k3(x: f64, y: f64) -> f64 {
        let mut g = 0.0;
        for i in 0..10 {
            g += W[i]
                * (1.0 / ((x - T[i]).powi(2) + y.powi(2)) + 1.0 / ((x + T[i]).powi(2) + y.powi(2)));
        }

        FRAC_1_PI * g * y
    }

    /// Evaluates the Voigt function
    ///
    /// $$
    /// H(x, y) = \frac{y}{\pi} \int_{-\infty}^{\infty} \frac{e^{-t^{2}}}{(x - t)^{2} + y^{2}}\,\mathrm{d}t
    /// $$
    ///
    /// for dimensionless frequency offset $x \ge 0$ and damping parameter $y \ge 0$.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::special::voigt;
    ///
    /// assert!((voigt::scalar(0.0, 0.0) - 1.0).abs() < 1e-12);
    /// assert!((voigt::scalar(1.0, 0.0) - (-1.0_f64).exp()).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn scalar(x: f64, y: f64) -> f64 {
        if (y <= 1.0 && x <= 4.0) || (y < 1.8 / (1.0 + x) && x > 4.0) {
            k1(x, y)
        } else if y <= 2.5 && x <= 4.0 {
            k2(x, y)
        } else {
            k3(x, y)
        }
    }

    #[cfg(test)]
    mod tests {
        use std::f64::consts::PI;

        use super::scalar;

        #[test]
        fn gaussian_limit_at_zero_damping() {
            for x in [0.0_f64, 0.5, 1.0, 2.5, 4.0, 6.0] {
                let expected = (-x * x).exp();
                let got = scalar(x, 0.0);
                assert!(
                    (got - expected).abs() < 1e-12,
                    "x={x}: expected {expected}, got {got}"
                );
            }
        }

        #[test]
        fn origin_matches_scaled_erfc_across_all_regimes() {
            // Exact values of exp(y^2) * erfc(y) across k1 (y <= 1), k2 (1 < y <= 2.5), k3 (y > 2.5).
            let cases = [
                (0.01, 0.988_815_565_065_978),
                (0.5, 0.615_690_344_192_926),
                (1.0, 0.427_583_576_155_807),
                (1.5, 0.321_585_421_692_431),
                (2.0, 0.255_395_676_310_506),
                (5.0, 0.110_704_636_708_906),
            ];
            for (y, expected) in cases {
                let got = scalar(0.0, y);
                assert!(
                    (got - expected).abs() < 1e-6 * expected,
                    "y={y}: expected {expected}, got {got}"
                );
            }
        }

        #[test]
        fn regime_boundary_continuity() {
            // x = 4.0 must stay in k1 for y < 1 rather than dropping to k3.
            let left = scalar(4.0 - 1e-6, 0.01);
            let at = scalar(4.0, 0.01);
            let right = scalar(4.0 + 1e-6, 0.01);
            let mid = f64::midpoint(left, right);
            assert!(
                (at - mid).abs() < 1e-8 * mid,
                "discontinuity at (4.0, 0.01): left={left}, at={at}, right={right}"
            );

            // y = 1.0, x = 4.0 must stay in k1 rather than dropping to k3.
            let below = scalar(4.0, 1.0 - 1e-6);
            let on = scalar(4.0, 1.0);
            let above = scalar(4.0, 1.0 + 1e-6);
            let mid_y = f64::midpoint(below, above);
            assert!(
                (on - mid_y).abs() < 1e-5 * mid_y,
                "discontinuity at (4.0, 1.0): below={below}, on={on}, above={above}"
            );
        }

        #[test]
        fn lorentzian_far_wing_asymptotics() {
            let x = 100.0;
            let y = 0.1;
            let expected = y / (PI.sqrt() * x * x);
            let got = scalar(x, y);
            assert!(
                (got - expected).abs() < 1e-3 * expected,
                "expected {expected}, got {got}"
            );
        }
    }
}
