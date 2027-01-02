use std::f64::consts::PI;

use codata as cc;
use planetes_ext::physics::Blackbody;
use planetes_ext::physics::{
    doppler_b, kepler_velocity, omega_kepler, photon_occupation, sound_speed, thermal_speed,
};
#[cfg(feature = "ndarray")]
use planetes_ext::quadrature::gauss_legendre;

const H: f64 = cc::PLANCK_CONSTANT_CGS;
const K: f64 = cc::BOLTZMANN_CONSTANT_CGS;
const C: f64 = cc::SPEED_OF_LIGHT_IN_VACUUM_CGS;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn b_nu_matches_direct_formula() {
    for &t in &[10.0, 100.0, 1e4] {
        let bb = Blackbody::new(t);
        for &nu in &[1e9, 1e11, 1e13, 1e15] {
            let x = H * nu / (K * t);
            // Below x ~ 1e-2 the reference itself loses digits to cancellation.
            if !(1e-2..700.0).contains(&x) {
                continue;
            }
            let direct = 2.0 * H * nu.powi(3) / (C * C) / (x.exp() - 1.0);
            assert!(rel(bb.b_nu(nu), direct) < 1e-12, "t={t} nu={nu}");
        }
    }
}

#[test]
fn rayleigh_jeans_and_wien_limits() {
    let t = 1000.0;
    let bb = Blackbody::new(t);
    let nu_rj = 1e-8 * K * t / H;
    assert!(rel(bb.b_nu(nu_rj), 2.0 * nu_rj * nu_rj * K * t / (C * C)) < 1e-8);
    let nu_w = 300.0 * K * t / H;
    let wien = 2.0 * H * nu_w.powi(3) / (C * C) * (-H * nu_w / (K * t)).exp();
    assert!(rel(bb.b_nu(nu_w), wien) < 1e-12);
}

#[test]
fn zero_temperature_and_overflow_give_zero() {
    let cold = Blackbody::new(0.0);
    assert_eq!(cold.b_nu(1e12), 0.0);
    assert_eq!(cold.b_lambda(1e-4), 0.0);
    assert_eq!(cold.db_nu_dt(1e12), 0.0);
    assert_eq!(cold.db_lambda_dt(1e-4), 0.0);
    let bb = Blackbody::new(1.0);
    assert_eq!(bb.b_nu(1e15), 0.0);
    assert_eq!(bb.db_nu_dt(1e15), 0.0);
}

#[test]
fn wien_tail_fast_paths_match_exact_formula() {
    let t_hot = 1e6;
    let bb_hot = Blackbody::new(t_hot);
    let nu_per_x_hot = K * t_hot / H;
    for &x_target in &[39.9_f64, 40.0, 40.0001, 50.0, 300.0, 700.0, 740.0] {
        let nu = x_target * nu_per_x_hot;
        let x = (H / (K * t_hot)) * nu;
        let em1 = (-x).exp_m1();
        let exact = 2.0 * K / (C * C) * nu * nu * (x * x * (-x).exp() / (em1 * em1));
        assert_eq!(bb_hot.db_nu_dt(nu), exact, "x={x_target}");
    }
    assert!(bb_hot.db_nu_dt(740.0 * nu_per_x_hot) > 0.0);
    assert_eq!(bb_hot.db_nu_dt(745.1 * nu_per_x_hot), 0.0);
    assert_eq!(Blackbody::new(0.0).db_nu_dt(1e12), 0.0);

    let t = 100.0;
    let bb = Blackbody::new(t);
    let nu_per_x = K * t / H;
    assert!(bb.b_nu(700.0 * nu_per_x) > 0.0);
    assert_eq!(bb.b_nu(710.1 * nu_per_x), 0.0);
    let lam_below = C / (700.0 * nu_per_x);
    let lam_above = C / (710.1 * nu_per_x);
    assert!(bb.b_lambda(lam_below) > 0.0);
    assert_eq!(bb.b_lambda(lam_above), 0.0);
}

#[test]
fn b_lambda_matches_b_nu() {
    let bb = Blackbody::new(30.0);
    for &lam in &[3e-4, 1e-3, 1e-2, 1.0] {
        let nu = C / lam;
        assert!(rel(bb.b_lambda(lam), bb.b_nu(nu) * C / (lam * lam)) < 1e-12);
        assert!(rel(bb.db_lambda_dt(lam), bb.db_nu_dt(nu) * C / (lam * lam)) < 1e-12);
    }
}

#[test]
fn derivative_matches_finite_difference() {
    let t = 50.0;
    let dt = 1e-4 * t;
    for &nu in &[1e10, 1e12, 1e13] {
        let fd = (Blackbody::new(t + dt).b_nu(nu) - Blackbody::new(t - dt).b_nu(nu)) / (2.0 * dt);
        assert!(rel(Blackbody::new(t).db_nu_dt(nu), fd) < 1e-7, "nu={nu}");
    }
}

#[cfg(feature = "ndarray")]
#[test]
fn frequency_integral_is_stefan_boltzmann() {
    let t = 300.0;
    let bb = Blackbody::new(t);
    let (x, w) = gauss_legendre(1e-10, 80.0, 400);
    let nu_per_x = K * t / H;
    let integral: f64 = x
        .iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| wi * bb.b_nu(xi * nu_per_x) * nu_per_x)
        .sum();
    let sigma = cc::STEFAN_BOLTZMANN_CONSTANT_CGS;
    assert!(rel(PI * integral, sigma * t.powi(4)) < 1e-10);
}

#[test]
fn thermal_speeds() {
    let (t, m) = (1e4, cc::PROTON_MASS_CGS);
    assert!(rel(doppler_b(t, m), 1.2849e6) < 1e-4);
    assert!(rel(thermal_speed(t, m), 2.0 / PI.sqrt() * doppler_b(t, m)) < 1e-14);
    assert!(rel(sound_speed(t, m), doppler_b(t, m) / 2f64.sqrt()) < 1e-14);
}

#[test]
fn earth_orbit() {
    let (m, r) = (cc::astro::M_SUN_CGS, cc::astro::AU_CGS);
    assert!(rel(kepler_velocity(m, r), 2.978e6) < 1e-3);
    assert!(rel(omega_kepler(m, r) * r, kepler_velocity(m, r)) < 1e-14);
    let period_days = 2.0 * PI / omega_kepler(m, r) / 86_400.0;
    assert!(rel(period_days, 365.2569) < 1e-4);
}

#[test]
fn blackbody_temperature_and_photon_occupation_round_trip() {
    assert_eq!(Blackbody::temperature_nu(1e11, 0.0), 0.0);
    assert_eq!(Blackbody::temperature_lambda(1e-2, 0.0), 0.0);
    assert_eq!(photon_occupation(1e11, 0.0), 0.0);

    for &t in &[2.725, 30.0, 500.0, 5000.0] {
        let bb = Blackbody::new(t);
        for &nu in &[1e9, 2.3e11, 1e13, 1e14] {
            let i_nu = bb.b_nu(nu);
            if i_nu == 0.0 {
                continue;
            }
            assert!(
                rel(Blackbody::temperature_nu(nu, i_nu), t) < 1e-12,
                "t={t} nu={nu}"
            );
            let lam = C / nu;
            let i_lam = bb.b_lambda(lam);
            assert!(
                rel(Blackbody::temperature_lambda(lam, i_lam), t) < 1e-12,
                "t={t} lam={lam}"
            );

            // In LTE, n_bar = 1 / (exp(h nu / kT) - 1).
            let x = H * nu / (K * t);
            let expected_n = 1.0 / x.exp_m1();
            assert!(
                rel(photon_occupation(nu, i_nu), expected_n) < 1e-12,
                "t={t} nu={nu}"
            );
        }
    }

    // Deep Wien limit where 2 h nu^3 / (c^2 I_nu) overflows f64.
    let nu = 1e15_f64;
    let i_wien = 1e-305_f64;
    let expected_t = (H * nu / K) / ((2.0 * H / (C * C)).ln() + 3.0 * nu.ln() - i_wien.ln());
    assert!(rel(Blackbody::temperature_nu(nu, i_wien), expected_t) < 1e-12);
    let lam = 1e-5_f64;
    let expected_t_lam =
        (H * C / (K * lam)) / ((2.0 * H * C * C).ln() - 5.0 * lam.ln() - i_wien.ln());
    assert!(rel(Blackbody::temperature_lambda(lam, i_wien), expected_t_lam) < 1e-12);
}
