use ndarray::array;
use planetes_ext::linalg::DenseMatrix;
use planetes_ext::linalg::solve_linear;
use planetes_ext::linalg::{FluxTridiagonalSolver, LuFactor, TridiagonalSolver};
use planetes_ext::types::{RMatrix, RVector};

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
