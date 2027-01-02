mod exponential {
    use planetes_ext::special::exponential::expint;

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

#[cfg(feature = "special")]
mod hypergeometric {
    use std::f64::consts::PI;

    use planetes_ext::special::hypergeometric::confluent_hypergeometric;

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

#[cfg(feature = "ndarray")]
mod legendre {
    use planetes_ext::special::legendre::LegendreError;
    use planetes_ext::special::legendre::{lpmns, lpn};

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

mod voigt {
    use std::f64::consts::PI;

    use planetes_ext::special::voigt::scalar;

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
