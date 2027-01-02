//! Physics formulas, in CGS units.

use std::f64::consts::PI;

use codata as cc;

const H: f64 = cc::PLANCK_CONSTANT_CGS;
const K: f64 = cc::BOLTZMANN_CONSTANT_CGS;
const C: f64 = cc::SPEED_OF_LIGHT_IN_VACUUM_CGS;
const G: f64 = cc::NEWTONIAN_CONSTANT_OF_GRAVITATION_CGS;

/// A blackbody at a given temperature.
///
/// The spectral radiance is the Planck function, per unit frequency,
/// $$B_\nu(T) = \frac{2 h \nu^3}{c^2} \frac{1}{e^{x} - 1}, \quad x = \frac{h \nu}{k T},$$
/// or per unit wavelength,
/// $$B_\lambda(T) = \frac{2 h c^2}{\lambda^5} \frac{1}{e^{x} - 1}, \quad x = \frac{h c}{\lambda k T}.$$
/// All methods are valid for $T \ge 0$ and positive $\nu$ or $\lambda$, and
/// return zero at $T = 0$.
///
/// # Examples
/// ```
/// use planetes_ext::physics::Blackbody;
///
/// let bb = Blackbody::new(100.0);
/// let nu = 1e12;
/// let lam = 2.997_924_58e10 / nu;
///
/// // B_lambda = B_nu c / lambda^2.
/// let ratio = bb.b_lambda(lam) / (bb.b_nu(nu) * 2.997_924_58e10 / (lam * lam));
/// assert!((ratio - 1.0).abs() < 1e-12);
///
/// assert_eq!(Blackbody::new(0.0).b_nu(nu), 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blackbody {
    /// $h / (k T)$.
    h_over_kt: f64,
}

impl Blackbody {
    /// A blackbody at temperature `t` (K).
    #[must_use]
    #[inline]
    pub fn new(t: f64) -> Self {
        Self {
            h_over_kt: H / (K * t),
        }
    }

    /// Spectral radiance per unit frequency $B_\nu$ (erg s$^{-1}$ cm$^{-2}$
    /// Hz$^{-1}$ sr$^{-1}$) at frequency `nu` (Hz).
    #[must_use]
    #[inline]
    pub fn b_nu(&self, nu: f64) -> f64 {
        let x = self.h_over_kt * nu;
        if x > 710.0 {
            return 0.0;
        }
        2.0 * H / (C * C) * nu * nu * nu / x.exp_m1()
    }

    /// Spectral radiance per unit wavelength $B_\lambda$ (erg s$^{-1}$
    /// cm$^{-2}$ cm$^{-1}$ sr$^{-1}$) at wavelength `lam` (cm).
    #[must_use]
    #[inline]
    pub fn b_lambda(&self, lam: f64) -> f64 {
        let x = self.h_over_kt * C / lam;
        if x > 710.0 {
            return 0.0;
        }
        2.0 * H * C * C / lam.powi(5) / x.exp_m1()
    }

    /// Temperature derivative $\partial B_\nu / \partial T$ (erg s$^{-1}$
    /// cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$ K$^{-1}$) at frequency `nu` (Hz),
    /// $$\frac{\partial B_\nu}{\partial T} = \frac{2 k \nu^2}{c^2}
    /// \frac{x^2 e^{x}}{(e^{x} - 1)^2}.$$
    #[must_use]
    #[inline]
    pub fn db_nu_dt(&self, nu: f64) -> f64 {
        let x = self.h_over_kt * nu;
        2.0 * K / (C * C) * nu * nu * x_squared_exp_ratio(x)
    }

    /// Temperature derivative $\partial B_\lambda / \partial T$ (erg s$^{-1}$
    /// cm$^{-2}$ cm$^{-1}$ sr$^{-1}$ K$^{-1}$) at wavelength `lam` (cm),
    /// $$\frac{\partial B_\lambda}{\partial T} = \frac{2 c k}{\lambda^4}
    /// \frac{x^2 e^{x}}{(e^{x} - 1)^2}.$$
    #[must_use]
    #[inline]
    pub fn db_lambda_dt(&self, lam: f64) -> f64 {
        let x = self.h_over_kt * C / lam;
        2.0 * C * K / lam.powi(4) * x_squared_exp_ratio(x)
    }

    /// Brightness temperature $T_{\mathrm{b}}$ ($\mathrm{K}$) corresponding to
    /// specific intensity `i_nu` ($\mathrm{erg\ s^{-1}\ cm^{-2}\ Hz^{-1}\ sr^{-1}}$)
    /// at frequency `nu` ($\mathrm{Hz}$),
    /// $$T_{\mathrm{b}} = \frac{h \nu}{k \ln\left(1 + \frac{2 h \nu^{3}}{c^{2} I_{\nu}}\right)}.$$
    ///
    /// Valid for $I_{\nu} \ge 0$ and $\nu > 0$, returning zero at $I_{\nu} = 0$.
    #[must_use]
    #[inline]
    pub fn temperature_nu(nu: f64, i_nu: f64) -> f64 {
        if i_nu == 0.0 {
            return 0.0;
        }
        let ratio = (2.0 * H * nu * nu * nu) / (C * C * i_nu);
        let denom = if ratio.is_finite() {
            ratio.ln_1p()
        } else {
            (2.0 * H / (C * C)).ln() + 3.0 * nu.ln() - i_nu.ln()
        };
        (H * nu / K) / denom
    }

    /// Brightness temperature $T_{\mathrm{b}}$ ($\mathrm{K}$) corresponding to
    /// specific intensity `i_lam` ($\mathrm{erg\ s^{-1}\ cm^{-2}\ cm^{-1}\ sr^{-1}}$)
    /// at wavelength `lam` ($\mathrm{cm}$),
    /// $$T_{\mathrm{b}} = \frac{h c}{\lambda k \ln\left(1 + \frac{2 h c^{2}}{\lambda^{5} I_{\lambda}}\right)}.$$
    ///
    /// Valid for $I_{\lambda} \ge 0$ and $\lambda > 0$, returning zero at
    /// $I_{\lambda} = 0$.
    #[must_use]
    #[inline]
    pub fn temperature_lambda(lam: f64, i_lam: f64) -> f64 {
        if i_lam == 0.0 {
            return 0.0;
        }
        let ratio = (2.0 * H * C * C) / (lam.powi(5) * i_lam);
        let denom = if ratio.is_finite() {
            ratio.ln_1p()
        } else {
            (2.0 * H * C * C).ln() - 5.0 * lam.ln() - i_lam.ln()
        };
        (H * C / (K * lam)) / denom
    }
}

/// Photon occupation number $\bar{n} = c^{2} J_{\nu} / (2 h \nu^{3})$
/// (dimensionless) at frequency `nu` ($\mathrm{Hz}$) and mean specific
/// intensity `j_nu` ($\mathrm{erg\ s^{-1}\ cm^{-2}\ Hz^{-1}\ sr^{-1}}$).
///
/// Valid for $J_{\nu} \ge 0$ and $\nu > 0$, returning zero at $J_{\nu} = 0$.
#[must_use]
#[inline]
pub fn photon_occupation(nu: f64, j_nu: f64) -> f64 {
    if j_nu == 0.0 {
        return 0.0;
    }
    let conversion = C * C / (2.0 * H);
    (j_nu.ln() + conversion.ln() - 3.0 * nu.ln()).exp()
}

/// $x^2 e^{x} / (e^{x} - 1)^2$, written with $e^{-x}$ so that it does not
/// overflow for large $x$.
#[inline]
fn x_squared_exp_ratio(x: f64) -> f64 {
    if x > 745.0 {
        return 0.0;
    }
    if x > 40.0 {
        return x * x * (-x).exp();
    }
    let em1 = (-x).exp_m1();
    x * x * (-x).exp() / (em1 * em1)
}

/// Mean thermal speed $\bar{v} = \sqrt{8 k T / (\pi m)}$ (cm s$^{-1}$) of
/// particles of mass `m` (g) at temperature `t` (K).
#[must_use]
#[inline]
pub fn thermal_speed(t: f64, m: f64) -> f64 {
    (8.0 * K * t / (PI * m)).sqrt()
}

/// Doppler parameter $b = \sqrt{2 k T / m}$ (cm s$^{-1}$), the most probable
/// speed of particles of mass `m` (g) at temperature `t` (K).
#[must_use]
#[inline]
pub fn doppler_b(t: f64, m: f64) -> f64 {
    (2.0 * K * t / m).sqrt()
}

/// Isothermal sound speed $c_{\mathrm{s}} = \sqrt{k T / m}$ (cm s$^{-1}$) of a gas with
/// mean particle mass `m` (g) at temperature `t` (K).
#[must_use]
#[inline]
pub fn sound_speed(t: f64, m: f64) -> f64 {
    (K * t / m).sqrt()
}

/// Keplerian orbital speed $v_{\mathrm{K}} = \sqrt{G M / r}$ (cm s$^{-1}$) at radius `r`
/// (cm) around a mass `m` (g).
#[must_use]
#[inline]
pub fn kepler_velocity(m: f64, r: f64) -> f64 {
    (G * m / r).sqrt()
}

/// Keplerian angular frequency $\Omega_{\mathrm{K}} = \sqrt{G M / r^3}$ (s$^{-1}$) at
/// radius `r` (cm) around a mass `m` (g).
#[must_use]
#[inline]
pub fn omega_kepler(m: f64, r: f64) -> f64 {
    (G * m / (r * r * r)).sqrt()
}
