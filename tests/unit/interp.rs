use planetes_ext::interp::CubicSpline;
use planetes_ext::interp::Remap;
use planetes_ext::interp::{Extrapolate, InterpError, SplineError};
use planetes_ext::interp::{linear, linear_with, log_log, log_log_with};

#[test]
fn test_linear_in_range() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    assert_eq!(linear(0.0, &xp, &yp), 10.0);
    assert_eq!(linear(0.5, &xp, &yp), 15.0);
    assert_eq!(linear(1.5, &xp, &yp), 30.0);
    assert_eq!(linear(2.0, &xp, &yp), 40.0);
}

#[test]
fn test_linear_non_uniform_grid() {
    let xp = [0.0, 1.0, 4.0];
    let yp = [0.0, 1.0, 4.0];
    assert_eq!(linear(2.5, &xp, &yp), 2.5);
}

#[test]
fn test_linear_below_range_clamps() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    assert_eq!(linear(-100.0, &xp, &yp), 10.0);
}

#[test]
fn test_linear_above_range_clamps() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    assert_eq!(linear(100.0, &xp, &yp), 40.0);
}

#[test]
fn test_linear_single_point() {
    let xp = [5.0];
    let yp = [42.0];
    assert_eq!(linear(5.0, &xp, &yp), 42.0);
    assert_eq!(linear(0.0, &xp, &yp), 42.0);
    assert_eq!(linear(100.0, &xp, &yp), 42.0);
}

#[test]
fn test_linear_nan_propagates() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    assert!(linear(f64::NAN, &xp, &yp).is_nan());
}

#[test]
#[should_panic(expected = "xp and yp must have the same length")]
fn test_linear_mismatched_lengths_panics() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0];
    let _ = linear(0.5, &xp, &yp);
}

#[test]
#[should_panic(expected = "xp must not be empty")]
fn test_linear_empty_panics() {
    let xp: [f64; 0] = [];
    let yp: [f64; 0] = [];
    let _ = linear(0.5, &xp, &yp);
}

#[test]
fn test_linear_with_extrapolate_below() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    // First-segment slope is 10; y(-1) = 10 + 10 * (-1) = 0.
    assert_eq!(
        linear_with(-1.0, &xp, &yp, Extrapolate::Linear).unwrap(),
        0.0
    );
}

#[test]
fn test_linear_with_extrapolate_above() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    // Last-segment slope is 20; y(3) = 40 + 20 * 1 = 60.
    assert_eq!(
        linear_with(3.0, &xp, &yp, Extrapolate::Linear).unwrap(),
        60.0
    );
}

#[test]
fn test_linear_with_clamp_matches_linear() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    for &x in &[-1.0, 0.0, 0.5, 1.5, 2.0, 3.0] {
        assert_eq!(
            linear_with(x, &xp, &yp, Extrapolate::Clamp).unwrap(),
            linear(x, &xp, &yp)
        );
    }
}

#[test]
fn test_linear_with_value_modes() {
    let xp = [1.0, 2.0];
    let yp = [10.0, 40.0];
    // Below the grid at x = 0.5.
    assert_eq!(linear_with(0.5, &xp, &yp, Extrapolate::Zero).unwrap(), 0.0);
    assert_eq!(
        linear_with(0.5, &xp, &yp, Extrapolate::Constant(1.0)).unwrap(),
        1.0
    );
    // eps = (0.5 - 1) / (2 - 1) = -0.5 -> (1 - 0.5) * 10 = 5.
    assert_eq!(
        linear_with(0.5, &xp, &yp, Extrapolate::LinearDrop).unwrap(),
        5.0
    );
    // 10 * (40 / 10)^(ln(0.5) / ln(2)) = 10 * 4^-1 = 2.5.
    assert!((linear_with(0.5, &xp, &yp, Extrapolate::PowerLaw).unwrap() - 2.5).abs() < 1e-12);
}

#[test]
fn test_linear_with_strict_errors() {
    let xp = [0.0, 1.0, 2.0];
    let yp = [10.0, 20.0, 40.0];
    assert_eq!(
        linear_with(-1.0, &xp, &yp, Extrapolate::Strict),
        Err(InterpError::OutOfBounds(-1.0))
    );
    assert_eq!(
        linear_with(3.0, &xp, &yp, Extrapolate::Strict),
        Err(InterpError::OutOfBounds(3.0))
    );
    assert_eq!(
        linear_with(0.5, &xp, &yp, Extrapolate::Strict).unwrap(),
        15.0
    );
}

#[test]
fn test_linear_with_single_point_falls_back_to_clamp() {
    let xp = [5.0];
    let yp = [42.0];
    assert_eq!(
        linear_with(0.0, &xp, &yp, Extrapolate::Linear).unwrap(),
        42.0
    );
    assert_eq!(
        linear_with(0.0, &xp, &yp, Extrapolate::PowerLaw).unwrap(),
        42.0
    );
}

// ── bilinear ──────────────────────────────────────────────────────

#[cfg(feature = "ndarray")]
mod bilinear_tests {
    use ndarray::array;

    use planetes_ext::interp::{Extrapolate, InterpError};
    use planetes_ext::interp::{bilinear, bilinear_with};

    #[test]
    fn test_bilinear_interior() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 2.0], [1.0, 3.0]]; // f(x, y) = 2x + y
        assert_eq!(bilinear(0.5, 0.5, &xp, &yp, zp.view()), 1.5);
        assert_eq!(bilinear(0.25, 0.75, &xp, &yp, zp.view()), 1.25);
    }

    #[test]
    fn test_bilinear_cross_term() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 0.0], [0.0, 1.0]]; // f(x, y) = x * y
        assert_eq!(bilinear(0.5, 0.5, &xp, &yp, zp.view()), 0.25);
        assert_eq!(bilinear(0.5, 0.25, &xp, &yp, zp.view()), 0.125);
    }

    #[test]
    fn test_bilinear_clamps_out_of_bounds() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 2.0], [1.0, 3.0]]; // f(x, y) = 2x + y
        assert_eq!(bilinear(5.0, 5.0, &xp, &yp, zp.view()), 3.0); // (1, 1)
        assert_eq!(bilinear(-5.0, -5.0, &xp, &yp, zp.view()), 0.0); // (0, 0)
        assert_eq!(bilinear(5.0, 0.0, &xp, &yp, zp.view()), 2.0); // (1, 0)
    }

    #[test]
    fn test_bilinear_non_uniform_grid() {
        let xp = [0.0, 1.0, 3.0];
        let yp = [0.0, 2.0];
        let zp = array![[0.0, 2.0, 6.0], [2.0, 4.0, 8.0]]; // f(x, y) = 2x + y
        assert_eq!(bilinear(2.0, 1.0, &xp, &yp, zp.view()), 5.0);
    }

    #[test]
    fn test_bilinear_with_extrapolate_linear() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 0.0], [0.0, 1.0]]; // f(x, y) = x * y
        let linear = Extrapolate::Linear;
        assert_eq!(
            bilinear_with(2.0, 3.0, &xp, &yp, zp.view(), linear, linear).unwrap(),
            6.0
        );
    }

    #[test]
    fn test_bilinear_with_strict_and_zero() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 2.0], [1.0, 3.0]];
        let strict = Extrapolate::Strict;
        let zero = Extrapolate::Zero;
        let one = Extrapolate::Constant(1.0);
        assert_eq!(
            bilinear_with(2.0, 0.5, &xp, &yp, zp.view(), strict, strict),
            Err(InterpError::OutOfBounds(2.0))
        );
        assert_eq!(
            bilinear_with(0.5, -1.0, &xp, &yp, zp.view(), strict, strict),
            Err(InterpError::OutOfBounds(-1.0))
        );
        assert_eq!(
            bilinear_with(2.0, 0.5, &xp, &yp, zp.view(), zero, zero).unwrap(),
            0.0
        );
        assert_eq!(
            bilinear_with(2.0, 0.5, &xp, &yp, zp.view(), one, one).unwrap(),
            1.0
        );
    }

    #[test]
    fn test_bilinear_with_separate_bounds() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.5, 2.0], [1.0, 3.0]];
        let lower = Extrapolate::Constant(1.0);
        let upper = Extrapolate::Clamp;
        // Below the grid on either axis takes the lower mode, also when the
        // other axis is above the grid.
        assert_eq!(
            bilinear_with(-1.0, 0.5, &xp, &yp, zp.view(), lower, upper).unwrap(),
            1.0
        );
        assert_eq!(
            bilinear_with(2.0, -1.0, &xp, &yp, zp.view(), lower, upper).unwrap(),
            1.0
        );
        // Above the grid is clamped to the edge.
        assert_eq!(
            bilinear_with(2.0, 2.0, &xp, &yp, zp.view(), lower, upper).unwrap(),
            3.0
        );
        assert_eq!(
            bilinear_with(2.0, 0.5, &xp, &yp, zp.view(), lower, upper).unwrap(),
            2.5
        );
        // Inside the grid both modes are irrelevant.
        assert_eq!(
            bilinear_with(0.5, 0.5, &xp, &yp, zp.view(), lower, upper).unwrap(),
            1.625
        );
    }

    #[test]
    fn test_bilinear_nan_propagates() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 0.0], [0.0, 1.0]];
        assert!(bilinear(f64::NAN, 0.5, &xp, &yp, zp.view()).is_nan());
        assert!(bilinear(0.5, f64::NAN, &xp, &yp, zp.view()).is_nan());
    }

    #[test]
    #[should_panic(expected = "zp must have shape")]
    fn test_bilinear_shape_mismatch_panics() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0, 2.0];
        let zp = array![[0.0, 0.0], [0.0, 1.0]]; // shape (2, 2), expected (3, 2)
        let _ = bilinear(0.5, 0.5, &xp, &yp, zp.view());
    }

    #[test]
    #[should_panic(expected = "xp must have at least two points")]
    fn test_bilinear_too_few_points_panics() {
        let xp = [0.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0], [1.0]]; // shape (2, 1)
        let _ = bilinear(0.5, 0.5, &xp, &yp, zp.view());
    }

    #[test]
    fn test_bilinear_with_clamp_matches_bilinear() {
        let xp = [0.0, 1.0];
        let yp = [0.0, 1.0];
        let zp = array![[0.0, 2.0], [1.0, 3.0]];
        let clamp = Extrapolate::Clamp;
        for &x in &[-1.0, 0.0, 0.5, 1.0, 2.0] {
            for &y in &[-1.0, 0.0, 0.5, 1.0, 2.0] {
                assert_eq!(
                    bilinear_with(x, y, &xp, &yp, zp.view(), clamp, clamp).unwrap(),
                    bilinear(x, y, &xp, &yp, zp.view())
                );
            }
        }
    }
}

// ── cubic spline ──────────────────────────────────────────────────

#[test]
fn test_cubic_spline_interpolates_nodes() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    assert_eq!(spline.eval(0.0), 1.0);
    assert_eq!(spline.eval(1.0), 3.0);
    assert_eq!(spline.eval(2.0), 2.0);
}

#[test]
fn test_cubic_spline_interior_values() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    // Hand-derived natural-spline values (y2 = [0, -4.5, 0]).
    assert_eq!(spline.eval(0.5), 2.28125);
    assert_eq!(spline.eval(1.5), 2.78125);
}

#[test]
fn test_cubic_spline_linear_data_is_exact() {
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [0.0, 2.0, 4.0, 6.0]; // y = 2x
    let spline = CubicSpline::new(&x, &y).unwrap();
    assert_eq!(spline.eval(0.5), 1.0);
    assert_eq!(spline.eval(1.25), 2.5);
    assert_eq!(spline.eval(2.75), 5.5);
}

#[test]
fn test_cubic_spline_extrapolates_linear() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    // Below: slope (3 - 1) / 1 = 2 -> y(-1) = 1 - 2 = -1.
    assert_eq!(spline.eval_with(-1.0, Extrapolate::Linear).unwrap(), -1.0);
    // Above: slope (2 - 3) / 1 = -1 -> y(3) = 2 - 1 = 1.
    assert_eq!(spline.eval_with(3.0, Extrapolate::Linear).unwrap(), 1.0);
}

#[test]
fn test_cubic_spline_clamps() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    assert_eq!(spline.eval_with(-1.0, Extrapolate::Clamp).unwrap(), 1.0);
    assert_eq!(spline.eval_with(3.0, Extrapolate::Clamp).unwrap(), 2.0);
}

#[test]
fn test_cubic_spline_strict_errors() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    assert_eq!(
        spline.eval_with(-1.0, Extrapolate::Strict),
        Err(InterpError::OutOfBounds(-1.0))
    );
    assert_eq!(spline.eval_with(0.5, Extrapolate::Strict).unwrap(), 2.28125);
    assert_eq!(spline.eval_with(-1.0, Extrapolate::Zero).unwrap(), 0.0);
}

#[test]
fn test_cubic_spline_eval_defaults_to_clamp() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    // Out of bounds, `eval` clamps to the endpoint value.
    assert_eq!(spline.eval(-1.0), 1.0);
    assert_eq!(spline.eval(3.0), 2.0);
    // In bounds, `eval` matches both explicit modes.
    assert_eq!(
        spline.eval(0.5),
        spline.eval_with(0.5, Extrapolate::Clamp).unwrap()
    );
    assert_eq!(
        spline.eval(0.5),
        spline.eval_with(0.5, Extrapolate::Linear).unwrap()
    );
}

#[test]
fn test_cubic_spline_nan_propagates() {
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 3.0, 2.0];
    let spline = CubicSpline::new(&x, &y).unwrap();
    assert!(spline.eval(f64::NAN).is_nan());
}

#[test]
fn test_cubic_spline_errors() {
    assert!(matches!(
        CubicSpline::new(&[0.0, 1.0], &[1.0]),
        Err(SplineError::DifferentLengths)
    ));
    assert!(matches!(
        CubicSpline::new(&[0.0], &[1.0]),
        Err(SplineError::InsufficientPoints)
    ));
    assert!(matches!(
        CubicSpline::new(&[0.0, 2.0, 1.0], &[1.0, 2.0, 3.0]),
        Err(SplineError::UnsortedPoints)
    ));
}

// ── remap ─────────────────────────────────────────────────────────

#[test]
fn test_remap_interpolation_geometric() {
    let grid = [1.0, 2.0];
    let values = [10.0, 1000.0];
    let out = values.remap_from(&grid).onto_grid(&[1.5]).unwrap();
    // Geometric mean: sqrt(10 * 1000) = 100.
    assert!((out[0] - 100.0).abs() < 1e-9);
}

#[test]
fn test_remap_linear_fallback() {
    let grid = [0.0, 1.0];
    let values = [-1.0, 1.0];
    let out = values.remap_from(&grid).onto_grid(&[0.5]).unwrap();
    assert_eq!(out, vec![0.0]);
}

#[test]
fn test_remap_extrapolation_modes_below() {
    let grid = [1.0, 2.0, 4.0];
    let values = [10.0, 40.0, 160.0];
    let below = [0.5];

    let clamp = values
        .remap_from(&grid)
        .with_lower_bound(Extrapolate::Clamp)
        .onto_grid(&below)
        .unwrap();
    assert_eq!(clamp, vec![10.0]);

    let zero = values
        .remap_from(&grid)
        .with_lower_bound(Extrapolate::Zero)
        .onto_grid(&below)
        .unwrap();
    assert_eq!(zero, vec![0.0]);

    let drop = values
        .remap_from(&grid)
        .with_lower_bound(Extrapolate::LinearDrop)
        .onto_grid(&below)
        .unwrap();
    // eps = (0.5 - 1) / (2 - 1) = -0.5 -> (1 - 0.5) * 10 = 5.
    assert_eq!(drop, vec![5.0]);

    let power = values
        .remap_from(&grid)
        .with_lower_bound(Extrapolate::PowerLaw)
        .onto_grid(&below)
        .unwrap();
    // 10 * (40 / 10)^(ln(0.5) / ln(2)) = 10 * 4^-1 = 2.5.
    assert!((power[0] - 2.5).abs() < 1e-12);
}

#[test]
fn test_remap_upper_bound() {
    let grid = [1.0, 2.0, 4.0];
    let values = [10.0, 40.0, 160.0];
    let above = [8.0];
    let clamp = values
        .remap_from(&grid)
        .with_upper_bound(Extrapolate::Clamp)
        .onto_grid(&above)
        .unwrap();
    assert_eq!(clamp, vec![160.0]);
}

#[test]
fn test_remap_strict_errors() {
    let grid = [1.0, 2.0, 4.0];
    let values = [10.0, 40.0, 160.0];
    let result = values.remap_from(&grid).onto_grid(&[0.5]);
    assert_eq!(result, Err(InterpError::OutOfBounds(0.5)));
}

#[test]
fn test_remap_errors() {
    assert_eq!(
        [10.0, 40.0].remap_from(&[1.0, 2.0, 4.0]).onto_grid(&[1.0]),
        Err(InterpError::MismatchedLength)
    );
    let empty: [f64; 0] = [];
    assert_eq!(
        empty.remap_from(&[]).onto_grid(&[1.0]),
        Err(InterpError::EmptyGrid)
    );
}

#[test]
fn test_remap_single_point() {
    let grid = [5.0];
    let values = [42.0];
    let out = values
        .remap_from(&grid)
        .with_lower_bound(Extrapolate::Clamp)
        .with_upper_bound(Extrapolate::Zero)
        .onto_grid(&[0.0, 5.0, 10.0])
        .unwrap();
    assert_eq!(out, vec![42.0, 42.0, 0.0]);
}

#[test]
fn test_log_log_power_law_and_edges() {
    let xp = [1.0, 2.0, 8.0];
    let yp = [2.0, 2.0 * 2.0_f64.powf(1.5), 2.0 * 8.0_f64.powf(1.5)];

    // Exact at nodes.
    assert_eq!(log_log(1.0, &xp, &yp), yp[0]);
    assert_eq!(log_log(2.0, &xp, &yp), yp[1]);
    assert_eq!(log_log(8.0, &xp, &yp), yp[2]);

    // Exact for a power law in both near-lower (ln_1p) and wide intervals.
    for x in [1.000_001_f64, 1.5, 4.0, 6.0] {
        let expected = 2.0 * x.powf(1.5);
        let actual = log_log(x, &xp, &yp);
        assert!(
            (actual - expected).abs() <= 1e-12 * expected,
            "x={x}: expected {expected}, got {actual}"
        );
    }

    // Clamping, strict bounds, power-law extrapolation, and NaN.
    assert_eq!(log_log(0.5, &xp, &yp), yp[0]);
    assert_eq!(log_log(16.0, &xp, &yp), yp[2]);
    assert_eq!(
        log_log_with(0.5, &xp, &yp, Extrapolate::Strict),
        Err(InterpError::OutOfBounds(0.5))
    );
    let extrap = log_log_with(16.0, &xp, &yp, Extrapolate::PowerLaw).unwrap();
    assert!((extrap - 2.0 * 16.0_f64.powf(1.5)).abs() < 1e-11);
    assert!(log_log(f64::NAN, &xp, &yp).is_nan());

    // Zero endpoint yields zero across the open interval while preserving nodes.
    let zyp = [0.0, 10.0, 0.0];
    assert_eq!(log_log(1.0, &xp, &zyp), 0.0);
    assert_eq!(log_log(1.5, &xp, &zyp), 0.0);
    assert_eq!(log_log(2.0, &xp, &zyp), 10.0);
    assert_eq!(log_log(5.0, &xp, &zyp), 0.0);
}
