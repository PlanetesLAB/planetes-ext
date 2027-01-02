use planetes_ext::arrays::CompensatedSum;
use planetes_ext::arrays::MAD_TO_STD;
use planetes_ext::arrays::{
    find_index_ge, find_index_le, lower_bound_index, mad_std, median, median_in_place, rms,
    upper_bound_index,
};

#[cfg(feature = "ndarray")]
mod ndarray_tests {
    use ndarray::array;
    use ndarray::{Array1, Array2, Axis};
    use planetes_ext::arrays::*;

    #[test]
    fn test_maxval_minval_nonempty() {
        let a = array![1.0, 3.5, 2.2, -5.1, 7.3];
        assert_eq!(a.maxval(), Ok(7.3));
        assert_eq!(a.minval(), Ok(-5.1));
    }

    #[test]
    fn test_maxval_minval_empty() {
        let a: Array1<f64> = Array1::from_vec(vec![]);
        assert_eq!(a.maxval(), Err(ExtremaError::EmptyArray));
        assert_eq!(a.minval(), Err(ExtremaError::EmptyArray));
    }

    #[test]
    fn test_maxval_along_axis0() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.maxval_along(Axis(0)).unwrap();
        assert_eq!(result, array![3.3, 4.2, 7.7]);
    }

    #[test]
    fn test_minval_along_axis0() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.minval_along(Axis(0)).unwrap();
        assert_eq!(result, array![1.0, -1.5, 2.1]);
    }

    #[test]
    fn test_maxval_along_axis1() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.maxval_along(Axis(1)).unwrap();
        assert_eq!(result, array![4.2, 7.7]);
    }

    #[test]
    fn test_minval_along_axis1() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.minval_along(Axis(1)).unwrap();
        assert_eq!(result, array![1.0, -1.5]);
    }

    #[test]
    fn test_argmax_argmin() {
        let a = array![10.0, 3.1, 50.5, -2.2, 50.5];
        assert_eq!(a.argmax(), Ok(2)); // first 50.5
        assert_eq!(a.argmin(), Ok(3));
    }

    #[test]
    fn test_argmax_along_axis0() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.argmax_along(Axis(0)).unwrap();
        assert_eq!(result, array![1, 0, 1]);
    }

    #[test]
    fn test_argmin_along_axis0() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.argmin_along(Axis(0)).unwrap();
        assert_eq!(result, array![0, 1, 0]);
    }

    #[test]
    fn test_argmax_along_axis1() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.argmax_along(Axis(1)).unwrap();
        assert_eq!(result, array![1, 2]);
    }

    #[test]
    fn test_argmin_along_axis1() {
        let a = array![[1.0, 4.2, 2.1], [3.3, -1.5, 7.7]];
        let result = a.argmin_along(Axis(1)).unwrap();
        assert_eq!(result, array![0, 1]);
    }

    #[test]
    fn test_maxval_minval_with_nan() {
        let a = array![1.0, f64::NAN, 3.5];
        // Now should return UndefinedOrder error when NaN is present
        assert_eq!(a.maxval(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.minval(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_maxval_along_axis_with_nan() {
        let a = array![[1.0, f64::NAN, 2.0], [3.0, 4.0, 5.0]];

        // Along axis 0: column 1 has a NaN, so should return UndefinedOrder error
        assert_eq!(a.maxval_along(Axis(0)), Err(ExtremaError::UndefinedOrder));

        // Along axis 1: first row has a NaN, so should return UndefinedOrder error
        assert_eq!(a.maxval_along(Axis(1)), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_minval_along_axis_with_nan() {
        let a = array![[1.0, 4.0, 2.0], [f64::NAN, -1.5, 7.0]];

        // Both axes should return UndefinedOrder error due to NaN presence
        assert_eq!(a.minval_along(Axis(0)), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.minval_along(Axis(1)), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_argmax_argmin_with_nan() {
        let a = array![1.0, f64::NAN, 3.5];
        // Should return UndefinedOrder error when NaN is present
        assert_eq!(a.argmax(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.argmin(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_argmax_argmin_along_with_nan() {
        let a = array![[1.0, f64::NAN, 2.0], [3.0, 4.0, 5.0]];

        // Should return UndefinedOrder error due to NaN presence
        assert_eq!(a.argmax_along(Axis(0)), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.argmin_along(Axis(0)), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.argmax_along(Axis(1)), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.argmin_along(Axis(1)), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_all_methods_empty_2d() {
        let a: Array2<f64> = Array2::from_shape_vec((0, 3), vec![]).unwrap();
        assert_eq!(a.maxval(), Err(ExtremaError::EmptyArray));
        assert_eq!(a.minval(), Err(ExtremaError::EmptyArray));
        assert_eq!(a.maxval_along(Axis(0)), Err(ExtremaError::EmptyArray));
        assert_eq!(a.minval_along(Axis(1)), Err(ExtremaError::EmptyArray));
        assert_eq!(a.argmax(), Err(ExtremaError::EmptyArray));
        assert_eq!(a.argmin(), Err(ExtremaError::EmptyArray));
        assert_eq!(a.argmax_along(Axis(0)), Err(ExtremaError::EmptyArray));
        assert_eq!(a.argmin_along(Axis(1)), Err(ExtremaError::EmptyArray));
    }

    #[test]
    fn test_valid_arrays_without_nan() {
        // Test that normal arrays (without NaN) work correctly
        let a = array![1, 5, 3, 2, 4];
        assert_eq!(a.maxval(), Ok(5));
        assert_eq!(a.minval(), Ok(1));
        assert_eq!(a.argmax(), Ok(1));
        assert_eq!(a.argmin(), Ok(0));

        let b = array![[1, 2, 3], [4, 5, 6]];
        assert_eq!(b.maxval_along(Axis(0)).unwrap(), array![4, 5, 6]);
        assert_eq!(b.minval_along(Axis(0)).unwrap(), array![1, 2, 3]);
        assert_eq!(b.argmax_along(Axis(1)).unwrap(), array![2, 2]);
        assert_eq!(b.argmin_along(Axis(1)).unwrap(), array![0, 0]);
    }

    #[test]
    fn test_single_element_arrays() {
        let a = array![42.0];
        assert_eq!(a.maxval(), Ok(42.0));
        assert_eq!(a.minval(), Ok(42.0));
        assert_eq!(a.argmax(), Ok(0));
        assert_eq!(a.argmin(), Ok(0));

        let b = array![[5.0]];
        assert_eq!(b.maxval_along(Axis(0)).unwrap(), array![5.0]);
        assert_eq!(b.minval_along(Axis(1)).unwrap(), array![5.0]);
        assert_eq!(b.argmax_along(Axis(0)).unwrap(), array![0]);
        assert_eq!(b.argmin_along(Axis(1)).unwrap(), array![0]);
    }

    #[test]
    fn test_single_nan_element() {
        let a = array![f64::NAN];
        assert_eq!(a.maxval(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.minval(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.argmax(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.argmin(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_increasing_true() {
        let a = array![1.0, 2.0, 2.0, 5.0];
        assert!(a.is_monotonically_increasing().unwrap());
        assert!(!a.is_strictly_increasing().unwrap());
    }

    #[test]
    fn test_increasing_false() {
        let a = array![1.0, 3.0, 2.0];
        assert!(!a.is_monotonically_increasing().unwrap());
        assert!(!a.is_strictly_increasing().unwrap());
    }

    #[test]
    fn test_strictly_increasing_true() {
        let a = array![1.0, 2.0, 3.0];
        assert!(a.is_strictly_increasing().unwrap());
        assert!(a.is_monotonically_increasing().unwrap());
    }

    #[test]
    fn test_decreasing_true() {
        let a = array![5.0, 4.0, 4.0, 1.0];
        assert!(a.is_monotonically_decreasing().unwrap());
        assert!(!a.is_strictly_decreasing().unwrap());
    }

    #[test]
    fn test_decreasing_false() {
        let a = array![5.0, 3.0, 4.0];
        assert!(!a.is_monotonically_decreasing().unwrap());
        assert!(!a.is_strictly_decreasing().unwrap());
    }

    #[test]
    fn test_strictly_decreasing_true() {
        let a = array![5.0, 3.0, 1.0];
        assert!(a.is_strictly_decreasing().unwrap());
        assert!(a.is_monotonically_decreasing().unwrap());
    }

    #[test]
    fn test_empty_array() {
        let a = Array1::<f64>::zeros(0);
        assert!(matches!(
            a.is_monotonically_increasing(),
            Err(ExtremaError::EmptyArray)
        ));
        assert!(matches!(
            a.is_monotonically_decreasing(),
            Err(ExtremaError::EmptyArray)
        ));
        assert!(matches!(
            a.is_strictly_increasing(),
            Err(ExtremaError::EmptyArray)
        ));
        assert!(matches!(
            a.is_strictly_decreasing(),
            Err(ExtremaError::EmptyArray)
        ));
    }

    #[test]
    fn test_nan_propagates_as_undefined_order() {
        let a = array![1.0, f64::NAN, 2.0];

        assert!(matches!(
            a.is_monotonically_increasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
        assert!(matches!(
            a.is_monotonically_decreasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
        assert!(matches!(
            a.is_strictly_increasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
        assert!(matches!(
            a.is_strictly_decreasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
    }

    #[test]
    fn test_nan_as_first_element() {
        let a = array![f64::NAN, 1.0];

        assert!(matches!(
            a.is_monotonically_increasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
    }

    // ── minmax ──────────────────────────────────────────────────────

    #[test]
    fn test_minmax_basic() {
        let a = array![3.0, 1.0, 4.0, 1.5, 9.2, 2.6];
        assert_eq!(a.minmax(), Ok((1.0, 9.2)));
    }

    #[test]
    fn test_minmax_empty() {
        let a: Array1<f64> = Array1::from_vec(vec![]);
        assert_eq!(a.minmax(), Err(ExtremaError::EmptyArray));
    }

    #[test]
    fn test_minmax_single_element() {
        let a = array![42.0];
        assert_eq!(a.minmax(), Ok((42.0, 42.0)));
    }

    #[test]
    fn test_minmax_with_nan() {
        let a = array![1.0, f64::NAN, 3.0];
        assert_eq!(a.minmax(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_minmax_nan_first() {
        let a = array![f64::NAN, 1.0, 2.0];
        assert_eq!(a.minmax(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_minmax_identical_elements() {
        let a = array![5.0, 5.0, 5.0, 5.0];
        assert_eq!(a.minmax(), Ok((5.0, 5.0)));
    }

    #[test]
    fn test_minmax_two_elements() {
        let a = array![10.0, 3.0];
        assert_eq!(a.minmax(), Ok((3.0, 10.0)));
    }

    #[test]
    fn test_minmax_negative_values() {
        let a = array![-5.0, -1.0, -10.0, -3.0];
        assert_eq!(a.minmax(), Ok((-10.0, -1.0)));
    }

    #[test]
    fn test_minmax_integers() {
        let a = array![3, 1, 4, 1, 5, 9, 2, 6];
        assert_eq!(a.minmax(), Ok((1, 9)));
    }

    // ── Extrema: all-identical, all-negative, large arrays ─────────

    #[test]
    fn test_maxval_minval_identical() {
        let a = array![7.0, 7.0, 7.0];
        assert_eq!(a.maxval(), Ok(7.0));
        assert_eq!(a.minval(), Ok(7.0));
    }

    #[test]
    fn test_maxval_minval_all_negative() {
        let a = array![-3.0, -1.0, -7.0, -2.0];
        assert_eq!(a.maxval(), Ok(-1.0));
        assert_eq!(a.minval(), Ok(-7.0));
    }

    #[test]
    fn test_maxval_minval_two_elements() {
        let a = array![2.0, 8.0];
        assert_eq!(a.maxval(), Ok(8.0));
        assert_eq!(a.minval(), Ok(2.0));
    }

    #[test]
    fn test_maxval_nan_at_end() {
        let a = array![1.0, 2.0, f64::NAN];
        assert_eq!(a.maxval(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.minval(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_maxval_nan_as_first() {
        let a = array![f64::NAN, 1.0, 2.0];
        assert_eq!(a.maxval(), Err(ExtremaError::UndefinedOrder));
        assert_eq!(a.minval(), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_argmax_argmin_single() {
        let a = array![99.0];
        assert_eq!(a.argmax(), Ok(0));
        assert_eq!(a.argmin(), Ok(0));
    }

    #[test]
    fn test_argmax_argmin_empty() {
        let a: Array1<f64> = Array1::from_vec(vec![]);
        assert_eq!(a.argmax(), Err(ExtremaError::EmptyArray));
        assert_eq!(a.argmin(), Err(ExtremaError::EmptyArray));
    }

    #[test]
    fn test_argmax_returns_first_occurrence() {
        let a = array![1.0, 5.0, 5.0, 3.0];
        assert_eq!(a.argmax(), Ok(1)); // first 5.0
    }

    #[test]
    fn test_argmin_returns_first_occurrence() {
        let a = array![3.0, 1.0, 1.0, 5.0];
        assert_eq!(a.argmin(), Ok(1)); // first 1.0
    }

    #[test]
    fn test_argmax_argmin_2d() {
        let a = array![[10, 20], [30, 5]];
        assert_eq!(a.argmax(), Ok((1, 0))); // 30 at (1,0)
        assert_eq!(a.argmin(), Ok((1, 1))); // 5 at (1,1)
    }

    // ── along: single-row/col, NaN in specific lanes ───────────────

    #[test]
    fn test_maxval_along_single_row() {
        let a = array![[3.0, 1.0, 4.0]];
        assert_eq!(a.maxval_along(Axis(0)).unwrap(), array![3.0, 1.0, 4.0]);
        assert_eq!(a.maxval_along(Axis(1)).unwrap(), array![4.0]);
    }

    #[test]
    fn test_minval_along_single_row() {
        let a = array![[3.0, 1.0, 4.0]];
        assert_eq!(a.minval_along(Axis(0)).unwrap(), array![3.0, 1.0, 4.0]);
        assert_eq!(a.minval_along(Axis(1)).unwrap(), array![1.0]);
    }

    #[test]
    fn test_argmax_along_single_row() {
        let a = array![[3.0, 1.0, 4.0]];
        assert_eq!(a.argmax_along(Axis(0)).unwrap(), array![0, 0, 0]);
        assert_eq!(a.argmax_along(Axis(1)).unwrap(), array![2]);
    }

    #[test]
    fn test_argmin_along_single_row() {
        let a = array![[3.0, 1.0, 4.0]];
        assert_eq!(a.argmin_along(Axis(0)).unwrap(), array![0, 0, 0]);
        assert_eq!(a.argmin_along(Axis(1)).unwrap(), array![1]);
    }

    #[test]
    fn test_argmax_along_nan_in_later_lane() {
        // NaN appears in the second row, so it's encountered during lane iteration
        let a = array![[1.0, 2.0], [f64::NAN, 4.0]];
        assert_eq!(a.argmax_along(Axis(0)), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_argmin_along_nan_in_first_lane() {
        // NaN in the first row triggers error during first-lane NaN check
        let a = array![[f64::NAN, 2.0], [3.0, 4.0]];
        assert_eq!(a.argmin_along(Axis(0)), Err(ExtremaError::UndefinedOrder));
    }

    #[test]
    fn test_along_methods_with_integers() {
        let a = array![[10, 20, 30], [40, 5, 60]];
        assert_eq!(a.maxval_along(Axis(0)).unwrap(), array![40, 20, 60]);
        assert_eq!(a.minval_along(Axis(0)).unwrap(), array![10, 5, 30]);
        assert_eq!(a.argmax_along(Axis(0)).unwrap(), array![1, 0, 1]);
        assert_eq!(a.argmin_along(Axis(0)).unwrap(), array![0, 1, 0]);
    }

    // ── trapezoid ──────────────────────────────────────────────────

    #[test]
    fn test_trapezoid_basic() {
        // Integrate y=x from 0 to 2: exact answer = 2.0
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0, 2.0];
        let result = y.trapezoid(&x);
        assert!((result - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_trapezoid_constant_function() {
        // Integrate y=3 from 0 to 4: exact answer = 12.0
        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![3.0, 3.0, 3.0, 3.0, 3.0];
        let result = y.trapezoid(&x);
        assert!((result - 12.0).abs() < 1e-12);
    }

    #[test]
    fn test_trapezoid_two_points() {
        // Single trapezoid: (1+3)/2 * (2-0) = 4.0
        let x = array![0.0, 2.0];
        let y = array![1.0, 3.0];
        let result = y.trapezoid(&x);
        assert!((result - 4.0).abs() < 1e-12);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn test_trapezoid_single_point() {
        // Cannot integrate with fewer than 2 points
        let x = array![1.0];
        let y = array![5.0];
        let result = y.trapezoid(&x);
        assert_eq!(result, 0.0);
    }

    #[test]
    fn test_trapezoid_non_uniform_spacing() {
        // x = [0, 1, 4], y = [0, 1, 4] (y = x)
        // Panel 1: (0+1)/2 * (1-0) = 0.5
        // Panel 2: (1+4)/2 * (4-1) = 7.5
        // Total: 8.0; exact integral of x from 0..4 = 8.0
        let x = array![0.0, 1.0, 4.0];
        let y = array![0.0, 1.0, 4.0];
        let result = y.trapezoid(&x);
        assert!((result - 8.0).abs() < 1e-12);
    }

    #[test]
    fn test_trapezoid_negative_values() {
        // y = [-1, -2] over x = [0, 1]: (-1 + -2)/2 * 1 = -1.5
        let x = array![0.0, 1.0];
        let y = array![-1.0, -2.0];
        let result = y.trapezoid(&x);
        assert!((result - (-1.5)).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "Arrays must have the same length")]
    fn test_trapezoid_mismatched_lengths() {
        let x = array![0.0, 1.0, 2.0];
        let y = array![1.0, 2.0];
        y.trapezoid(&x);
    }

    // ── simpson ─────────────────────────────────────────────────────

    #[test]
    fn test_simpson_two_points() {
        let x = array![0.0, 1.0];
        let y = array![0.0, 1.0];
        assert_eq!(y.simpson(&x), 0.5);
    }

    #[test]
    fn test_simpson_cubic_uniform() {
        // y = x^3 with uniform spacing: composite Simpson is exact for cubics.
        let x = array![0.0, 1.0, 2.0];
        let y = array![0.0, 1.0, 8.0];
        assert_eq!(y.simpson(&x), 4.0);

        let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
        let y = array![0.0, 1.0, 8.0, 27.0, 64.0];
        assert_eq!(y.simpson(&x), 64.0);
    }

    #[test]
    fn test_simpson_quadratic_even() {
        // y = x^2 with 4 points (odd intervals): Simpson's 3/8 rule is exact
        // for quadratics (and cubics).
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 4.0, 9.0];
        assert!((y.simpson(&x) - 9.0).abs() < 1e-12);
    }

    #[test]
    fn test_simpson_cubic_even() {
        // y = x^3 with 4 points: Simpson's 3/8 rule is exact for cubics.
        let x = array![0.0, 1.0, 2.0, 3.0];
        let y = array![0.0, 1.0, 8.0, 27.0];
        assert!((y.simpson(&x) - 20.25).abs() < 1e-12);
    }

    #[test]
    fn test_simpson_cubic_even_non_uniform() {
        // The 3/8 weights integrate a cubic exactly even with non-uniform
        // spacing.
        let x = array![0.0, 0.5, 1.7, 3.0];
        let y = array![0.0, 0.125, 4.913, 27.0];
        assert!((y.simpson(&x) - 20.25).abs() < 1e-12);
    }

    #[test]
    fn test_simpson_even_constant_non_uniform() {
        // All intervals must be covered exactly once by the 1/3 panels plus
        // the 3/8 tail.
        let x = array![0.0, 0.3, 1.0, 2.5, 4.0, 6.0];
        let y = array![3.0, 3.0, 3.0, 3.0, 3.0, 3.0];
        assert!((y.simpson(&x) - 18.0).abs() < 1e-12);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn test_simpson_single_point() {
        let x = array![1.0];
        let y = array![5.0];
        assert_eq!(y.simpson(&x), 0.0);
    }

    #[test]
    #[should_panic(expected = "Arrays must have the same length")]
    fn test_simpson_mismatched_lengths() {
        let x = array![0.0, 1.0, 2.0];
        let y = array![1.0, 2.0];
        y.simpson(&x);
    }

    // ── as_real_slice ──────────────────────────────────────────────

    #[test]
    fn test_as_real_slice() {
        let a = array![1.0, 2.0, 3.0];
        let slice = a.as_real_slice();
        assert_eq!(slice, &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_as_real_slice_single() {
        let a = array![42.0];
        assert_eq!(a.as_real_slice(), &[42.0]);
    }
}

// ── find_index_le / find_index_ge ──────────────────────────────

#[test]
fn test_find_index_le_exact_match() {
    let arr = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(find_index_le(2.0, &arr), Some(1));
}

#[test]
fn test_find_index_le_between() {
    let arr = [1.0, 3.0, 5.0, 7.0];
    assert_eq!(find_index_le(4.0, &arr), Some(1)); // 3.0 <= 4.0 < 5.0
}

#[test]
fn test_find_index_le_empty() {
    let arr: [f64; 0] = [];
    assert_eq!(find_index_le(1.0, &arr), None);
}

#[test]
fn test_find_index_le_below_min() {
    let arr = [2.0, 3.0, 4.0];
    assert_eq!(find_index_le(1.0, &arr), None);
}

#[test]
fn test_find_index_le_at_last() {
    let arr = [1.0, 2.0, 3.0];
    // val >= last element returns None
    assert_eq!(find_index_le(3.0, &arr), None);
}

#[test]
fn test_find_index_le_above_last() {
    let arr = [1.0, 2.0, 3.0];
    assert_eq!(find_index_le(10.0, &arr), None);
}

#[test]
fn test_find_index_ge_exact_match() {
    let arr = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(find_index_ge(2.0, &arr), Some(1));
}

#[test]
fn test_find_index_ge_between() {
    let arr = [1.0, 3.0, 5.0, 7.0];
    assert_eq!(find_index_ge(4.0, &arr), Some(2)); // 5.0 >= 4.0
}

#[test]
fn test_find_index_ge_empty() {
    let arr: [f64; 0] = [];
    assert_eq!(find_index_ge(1.0, &arr), None);
}

#[test]
fn test_find_index_ge_above_max() {
    let arr = [1.0, 2.0, 3.0];
    assert_eq!(find_index_ge(10.0, &arr), None);
}

#[test]
fn test_find_index_ge_at_first() {
    let arr = [1.0, 2.0, 3.0];
    // val <= first element returns None
    assert_eq!(find_index_ge(1.0, &arr), None);
}

#[test]
fn test_find_index_ge_below_first() {
    let arr = [1.0, 2.0, 3.0];
    assert_eq!(find_index_ge(0.5, &arr), None);
}

// ── lower_bound_index / upper_bound_index ──────────────────────

#[test]
fn test_lower_bound_index_middle() {
    let arr = [1.0, 3.0, 5.0, 7.0];
    assert_eq!(lower_bound_index(4.0, &arr), 2);
}

#[test]
fn test_lower_bound_index_below() {
    let arr = [1.0, 3.0, 5.0];
    assert_eq!(lower_bound_index(0.0, &arr), 0);
}

#[test]
fn test_lower_bound_index_above() {
    let arr = [1.0, 3.0, 5.0];
    assert_eq!(lower_bound_index(10.0, &arr), 3);
}

#[test]
fn test_lower_bound_index_empty() {
    let arr: [f64; 0] = [];
    assert_eq!(lower_bound_index(1.0, &arr), 0);
}

#[test]
fn test_lower_bound_index_exact_match() {
    let arr = [1.0, 3.0, 5.0, 7.0];
    // exact match at interior: partition_point finds first x >= 3.0
    assert_eq!(lower_bound_index(3.0, &arr), 1);
}

#[test]
fn test_upper_bound_index_middle() {
    let arr = [1.0, 3.0, 5.0, 7.0];
    assert_eq!(upper_bound_index(4.0, &arr), 1); // 3.0 <= 4.0
}

#[test]
fn test_upper_bound_index_below() {
    let arr = [1.0, 3.0, 5.0];
    assert_eq!(upper_bound_index(0.0, &arr), 0); // clamped
}

#[test]
fn test_upper_bound_index_above() {
    let arr = [1.0, 3.0, 5.0];
    assert_eq!(upper_bound_index(10.0, &arr), 2); // clamped to last
}

#[test]
fn test_upper_bound_index_empty() {
    let arr: [f64; 0] = [];
    assert_eq!(upper_bound_index(1.0, &arr), 0);
}

#[test]
fn test_upper_bound_index_exact_match() {
    let arr = [1.0, 3.0, 5.0, 7.0];
    assert_eq!(upper_bound_index(3.0, &arr), 1);
}

// ── Monotonicity: more edge cases ──────────────────────────────

#[cfg(feature = "ndarray")]
mod ndarray_edge_tests {
    use ndarray::{Array1, array};
    use planetes_ext::arrays::*;

    #[test]
    fn test_single_element_monotonicity() {
        let a = array![42.0];
        assert!(a.is_monotonically_increasing().unwrap());
        assert!(a.is_monotonically_decreasing().unwrap());
        assert!(a.is_strictly_increasing().unwrap());
        assert!(a.is_strictly_decreasing().unwrap());
        assert!(a.is_monotonic().unwrap());
        assert!(a.is_strictly_monotonic().unwrap());
    }

    #[test]
    fn test_constant_array_monotonicity() {
        let a = array![3.0, 3.0, 3.0];
        assert!(a.is_monotonically_increasing().unwrap());
        assert!(a.is_monotonically_decreasing().unwrap());
        assert!(!a.is_strictly_increasing().unwrap());
        assert!(!a.is_strictly_decreasing().unwrap());
        assert!(a.is_monotonic().unwrap());
        assert!(!a.is_strictly_monotonic().unwrap());
    }

    #[test]
    fn test_is_monotonic_true_increasing() {
        let a = array![1.0, 2.0, 3.0];
        assert!(a.is_monotonic().unwrap());
    }

    #[test]
    fn test_is_monotonic_true_decreasing() {
        let a = array![3.0, 2.0, 1.0];
        assert!(a.is_monotonic().unwrap());
    }

    #[test]
    fn test_is_monotonic_false() {
        let a = array![1.0, 3.0, 2.0];
        assert!(!a.is_monotonic().unwrap());
    }

    #[test]
    fn test_is_monotonic_empty() {
        let a = Array1::<f64>::zeros(0);
        assert!(matches!(a.is_monotonic(), Err(ExtremaError::EmptyArray)));
    }

    #[test]
    fn test_is_monotonic_with_nan() {
        let a = array![1.0, f64::NAN, 3.0];
        assert!(matches!(
            a.is_monotonic(),
            Err(ExtremaError::UndefinedOrder)
        ));
    }

    #[test]
    fn test_is_strictly_monotonic_increasing() {
        let a = array![1.0, 2.0, 3.0];
        assert!(a.is_strictly_monotonic().unwrap());
    }

    #[test]
    fn test_is_strictly_monotonic_decreasing() {
        let a = array![3.0, 2.0, 1.0];
        assert!(a.is_strictly_monotonic().unwrap());
    }

    #[test]
    fn test_is_strictly_monotonic_false_due_to_equal() {
        let a = array![1.0, 2.0, 2.0, 3.0];
        assert!(!a.is_strictly_monotonic().unwrap());
    }

    #[test]
    fn test_is_strictly_monotonic_false_due_to_reversal() {
        let a = array![1.0, 3.0, 2.0];
        assert!(!a.is_strictly_monotonic().unwrap());
    }

    #[test]
    fn test_is_strictly_monotonic_empty() {
        let a = Array1::<f64>::zeros(0);
        assert!(matches!(
            a.is_strictly_monotonic(),
            Err(ExtremaError::EmptyArray)
        ));
    }

    #[test]
    fn test_is_strictly_monotonic_with_nan() {
        let a = array![1.0, f64::NAN, 3.0];
        assert!(matches!(
            a.is_strictly_monotonic(),
            Err(ExtremaError::UndefinedOrder)
        ));
    }

    #[test]
    fn test_nan_at_end_monotonicity() {
        let a = array![1.0, 2.0, f64::NAN];
        assert!(matches!(
            a.is_monotonically_increasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
        // is_monotonically_decreasing early-exits at (1.0, 2.0) with Ok(false)
        // before reaching NaN — this is correct short-circuit behavior.
        assert_eq!(a.is_monotonically_decreasing(), Ok(false));
        assert!(matches!(
            a.is_strictly_increasing(),
            Err(ExtremaError::UndefinedOrder)
        ));
        // Same early-exit as is_monotonically_decreasing.
        assert_eq!(a.is_strictly_decreasing(), Ok(false));
    }

    #[test]
    fn test_two_element_monotonicity() {
        let inc = array![1.0, 2.0];
        assert!(inc.is_strictly_increasing().unwrap());
        assert!(inc.is_monotonically_increasing().unwrap());
        assert!(!inc.is_strictly_decreasing().unwrap());
        assert!(!inc.is_monotonically_decreasing().unwrap());

        let dec = array![2.0, 1.0];
        assert!(dec.is_strictly_decreasing().unwrap());
        assert!(!dec.is_strictly_increasing().unwrap());

        let eq = array![1.0, 1.0];
        assert!(!eq.is_strictly_increasing().unwrap());
        assert!(!eq.is_strictly_decreasing().unwrap());
        assert!(eq.is_monotonically_increasing().unwrap());
        assert!(eq.is_monotonically_decreasing().unwrap());
    }

    // ── Special float values ───────────────────────────────────────

    #[test]
    fn test_extrema_with_infinity() {
        let a = array![1.0, f64::INFINITY, -f64::INFINITY, 0.0];
        assert_eq!(a.maxval(), Ok(f64::INFINITY));
        assert_eq!(a.minval(), Ok(f64::NEG_INFINITY));
        assert_eq!(a.minmax(), Ok((f64::NEG_INFINITY, f64::INFINITY)));
        assert_eq!(a.argmax(), Ok(1));
        assert_eq!(a.argmin(), Ok(2));
    }

    #[test]
    fn test_monotonicity_with_infinity() {
        let a = array![-f64::INFINITY, 0.0, f64::INFINITY];
        assert!(a.is_strictly_increasing().unwrap());
        assert!(a.is_monotonically_increasing().unwrap());
    }
}

#[test]
fn test_compensated_sum_cancellation() {
    let mut acc = CompensatedSum::new();
    acc.add(1.0);
    acc.add(1e100);
    acc.add(1.0);
    acc.add(-1e100);
    assert_eq!(acc.total(), 2.0);

    let from_iter: CompensatedSum = [1e16, 1.0, -1e16, 2.0].into_iter().collect();
    assert_eq!(from_iter.total(), 3.0);
}

#[test]
fn test_median_mad_std_and_rms() {
    assert_eq!(median(&[]), None);
    assert_eq!(median_in_place(&mut []), None);
    assert_eq!(mad_std(&[]), None);
    assert_eq!(rms(&[]), None);

    assert_eq!(median(&[5.0]), Some(5.0));
    assert_eq!(median(&[9.0, 1.0, 5.0, 3.0, 7.0]), Some(5.0));
    assert_eq!(median(&[10.0, 2.0, 6.0, 4.0]), Some(5.0));

    let mut data = [8.0, 2.0, 4.0, 6.0];
    assert_eq!(median_in_place(&mut data), Some(5.0));

    // Robust to a single extreme outlier.
    let est = mad_std(&[-2.0, -1.0, 0.0, 1.0, 2.0, 1e6]).unwrap();
    assert!((est - 1.5 * MAD_TO_STD).abs() < 1e-12);

    let r = rms(&[3.0, -4.0]).unwrap();
    assert!((r - 12.5_f64.sqrt()).abs() < 1e-14);
}
