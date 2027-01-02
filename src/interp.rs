//! Interpolation on sorted grids.

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

/// Strategy for evaluating points outside the sample grid.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Extrapolate {
    /// Return the nearest endpoint value.
    #[default]
    Clamp,
    /// Linearly extrapolate using the two nearest samples.
    Linear,
    /// Extrapolate with a log-log power law through the two boundary samples.
    PowerLaw,
    /// Return zero.
    Zero,
    /// Return the given value.
    Constant(f64),
    /// Taper linearly to zero over one cell beyond the boundary.
    LinearDrop,
    /// Treat out-of-bounds input as an error.
    Strict,
}

/// Error returned by interpolation functions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InterpError {
    /// A point fell outside the grid while the bound was [`Extrapolate::Strict`].
    OutOfBounds(f64),
    /// The values and the grid have different lengths.
    MismatchedLength,
    /// The grid is empty.
    EmptyGrid,
}

impl std::fmt::Display for InterpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InterpError::OutOfBounds(x) => write!(f, "x = {x} is out of bounds of the grid"),
            InterpError::MismatchedLength => write!(f, "values and grid have different lengths"),
            InterpError::EmptyGrid => write!(f, "grid is empty"),
        }
    }
}

impl std::error::Error for InterpError {}

/// Returns the left index of the cell containing `v`, clamped to `[0, n - 2]`.
///
/// `grid` must be sorted ascending with at least two entries.
#[inline]
fn cell_index(v: f64, grid: &[f64]) -> usize {
    grid.partition_point(|&g| g <= v)
        .saturating_sub(1)
        .min(grid.len() - 2)
}

/// Computes the out-of-bounds value for a given [`Extrapolate`] mode.
///
/// * `x` - The out-of-bounds coordinate.
/// * `x_b` - The boundary coordinate (the closest in-bounds sample).
/// * `f_b` - The value at the boundary.
/// * `neighbor` - The nearest interior sample `(x, f)`, if the grid has at
///   least two points.
#[inline]
fn extrapolate_value(
    mode: Extrapolate,
    x: f64,
    x_b: f64,
    f_b: f64,
    neighbor: Option<(f64, f64)>,
) -> Result<f64, InterpError> {
    match mode {
        Extrapolate::Clamp => Ok(f_b),
        Extrapolate::Linear => {
            let Some((x_n, f_n)) = neighbor else {
                return Ok(f_b);
            };
            Ok(f_b + (f_n - f_b) * (x - x_b) / (x_n - x_b))
        }
        Extrapolate::Zero => Ok(0.0),
        Extrapolate::Constant(c) => Ok(c),
        Extrapolate::LinearDrop => {
            let Some((x_n, _)) = neighbor else {
                return Ok(f_b);
            };
            let eps = (x - x_b) / (x_n - x_b);
            if eps > -1.0 {
                Ok((1.0 - eps.abs()) * f_b)
            } else {
                Ok(0.0)
            }
        }
        Extrapolate::PowerLaw => {
            let Some((x_n, f_n)) = neighbor else {
                return Ok(f_b);
            };
            if f_n > 0.0 && f_b > 0.0 {
                let ratio = f_n / f_b;
                let exponent = (x.ln() - x_b.ln()) / (x_n.ln() - x_b.ln());
                Ok(f_b * ratio.powf(exponent))
            } else {
                Ok(0.0)
            }
        }
        Extrapolate::Strict => Err(InterpError::OutOfBounds(x)),
    }
}

/// Linearly interpolate `x` onto the grid defined by `xp` and `yp`.
///
/// Values outside the grid are clamped to the nearest endpoint value. Use
/// [`linear_with`] for other out-of-bounds behavior.
///
/// # Arguments
/// * `x` - The coordinate to evaluate.
/// * `xp` - The sample coordinates, sorted in ascending order.
/// * `yp` - The sample values, one per entry in `xp`.
///
/// # Panics
/// Panics if `xp` and `yp` have different lengths, or if `xp` is empty.
///
/// # Examples
/// ```
/// use planetes_ext::interp;
///
/// let xp = [0.0, 1.0, 2.0];
/// let yp = [10.0, 20.0, 40.0];
/// assert_eq!(interp::linear(0.5, &xp, &yp), 15.0);
/// assert_eq!(interp::linear(-1.0, &xp, &yp), 10.0); // clamped below
/// assert_eq!(interp::linear(3.0, &xp, &yp), 40.0); // clamped above
/// ```
#[must_use]
#[inline]
pub fn linear(x: f64, xp: &[f64], yp: &[f64]) -> f64 {
    linear_with(x, xp, yp, Extrapolate::Clamp).unwrap()
}

/// Linearly interpolate `x` onto the grid defined by `xp` and `yp`, using an
/// explicit out-of-bounds [`Extrapolate`] strategy.
///
/// # Arguments
/// * `x` - The coordinate to evaluate.
/// * `xp` - The sample coordinates, sorted in ascending order.
/// * `yp` - The sample values, one per entry in `xp`.
/// * `extrapolate` - How to treat `x` outside `[xp[0], xp[n - 1]]`.
///
/// # Panics
/// Panics if `xp` and `yp` have different lengths, or if `xp` is empty.
///
/// # Errors
/// Returns [`InterpError::OutOfBounds`] if `x` is outside the grid and
/// [`Extrapolate::Strict`] is requested.
///
/// # Examples
/// ```
/// use planetes_ext::interp::{self, Extrapolate};
///
/// let xp = [0.0, 1.0, 2.0];
/// let yp = [10.0, 20.0, 40.0];
/// // Linearly extrapolate below the grid using the first two samples.
/// assert_eq!(interp::linear_with(-1.0, &xp, &yp, Extrapolate::Linear).unwrap(), 0.0);
/// ```
#[inline]
pub fn linear_with(
    x: f64,
    xp: &[f64],
    yp: &[f64],
    extrapolate: Extrapolate,
) -> Result<f64, InterpError> {
    assert_eq!(xp.len(), yp.len(), "xp and yp must have the same length");
    assert!(!xp.is_empty(), "xp must not be empty");
    if x.is_nan() {
        return Ok(f64::NAN);
    }

    let n = xp.len();

    if x < xp[0] {
        let neighbor = (n > 1).then(|| (xp[1], yp[1]));
        return extrapolate_value(extrapolate, x, xp[0], yp[0], neighbor);
    }
    if x > xp[n - 1] {
        let neighbor = (n > 1).then(|| (xp[n - 2], yp[n - 2]));
        return extrapolate_value(extrapolate, x, xp[n - 1], yp[n - 1], neighbor);
    }
    if n == 1 {
        return Ok(yp[0]);
    }

    let i = cell_index(x, xp);
    let x0 = xp[i];
    let x1 = xp[i + 1];
    let y0 = yp[i];
    let y1 = yp[i + 1];
    Ok(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
}

/// Interpolates `x` linearly in $(\ln x, \ln y)$ onto the positive grid
/// defined by `xp` and `yp`.
///
/// Values outside the grid are clamped to the nearest endpoint value. Use
/// [`log_log_with`] for other out-of-bounds behavior.
///
/// Tabulated nodes are returned exactly. On the open interval between two
/// nodes, if either endpoint value is zero the result is zero.
///
/// # Panics
/// Panics if `xp` and `yp` have different lengths, or if `xp` is empty.
///
/// # Examples
/// ```
/// use planetes_ext::interp;
///
/// let xp = [1.0, 2.0, 4.0];
/// let yp = [1.0, 8.0, 64.0]; // y = x^3
/// assert!((interp::log_log(3.0, &xp, &yp) - 27.0).abs() < 1e-12);
/// assert_eq!(interp::log_log(0.5, &xp, &yp), 1.0); // clamped below
/// assert_eq!(interp::log_log(8.0, &xp, &yp), 64.0); // clamped above
/// ```
#[must_use]
#[inline]
pub fn log_log(x: f64, xp: &[f64], yp: &[f64]) -> f64 {
    log_log_with(x, xp, yp, Extrapolate::Clamp).unwrap()
}

/// Interpolates `x` linearly in $(\ln x, \ln y)$ onto the positive grid
/// defined by `xp` and `yp`, using an explicit out-of-bounds [`Extrapolate`]
/// strategy.
///
/// Tabulated nodes are returned exactly. On the open interval between two
/// nodes, if either endpoint value is zero the result is zero.
///
/// # Panics
/// Panics if `xp` and `yp` have different lengths, or if `xp` is empty.
///
/// # Errors
/// Returns [`InterpError::OutOfBounds`] if `x` is outside the grid and
/// [`Extrapolate::Strict`] is requested.
///
/// # Examples
/// ```
/// use planetes_ext::interp::{self, Extrapolate};
///
/// let xp = [1.0, 2.0, 4.0];
/// let yp = [1.0, 4.0, 16.0]; // y = x^2
/// let val = interp::log_log_with(8.0, &xp, &yp, Extrapolate::PowerLaw).unwrap();
/// assert!((val - 64.0).abs() < 1e-12);
/// ```
#[inline]
pub fn log_log_with(
    x: f64,
    xp: &[f64],
    yp: &[f64],
    extrapolate: Extrapolate,
) -> Result<f64, InterpError> {
    assert_eq!(xp.len(), yp.len(), "xp and yp must have the same length");
    assert!(!xp.is_empty(), "xp must not be empty");
    if x.is_nan() {
        return Ok(f64::NAN);
    }

    let n = xp.len();

    if x < xp[0] {
        let neighbor = (n > 1).then(|| (xp[1], yp[1]));
        return extrapolate_value(extrapolate, x, xp[0], yp[0], neighbor);
    }
    if x > xp[n - 1] {
        let neighbor = (n > 1).then(|| (xp[n - 2], yp[n - 2]));
        return extrapolate_value(extrapolate, x, xp[n - 1], yp[n - 1], neighbor);
    }
    if n == 1 {
        return Ok(yp[0]);
    }

    let i = cell_index(x, xp);
    let x0 = xp[i];
    let x1 = xp[i + 1];
    let y0 = yp[i];
    let y1 = yp[i + 1];
    if x.total_cmp(&x0).is_eq() {
        return Ok(y0);
    }
    if x.total_cmp(&x1).is_eq() {
        return Ok(y1);
    }
    if y0 == 0.0 || y1 == 0.0 {
        return Ok(0.0);
    }

    // Subtract x0 before taking the logarithm when close to the lower node.
    let log_ratio = |w: f64| {
        if w * 0.5 <= x0 {
            ((w - x0) / x0).ln_1p()
        } else {
            w.ln() - x0.ln()
        }
    };
    let t = log_ratio(x) / log_ratio(x1);
    let ln_y0 = y0.ln();
    let ln_y1 = y1.ln();
    Ok(t.mul_add(ln_y1 - ln_y0, ln_y0).exp())
}

/// Bilinearly interpolate `(x, y)` onto the grid defined by `xp`, `yp` and `zp`.
///
/// `zp` has shape `(yp.len(), xp.len())`, where `zp[[iy, ix]]` holds the value
/// at `(xp[ix], yp[iy])`. Points outside the grid are clamped to the nearest
/// edge before interpolation; use [`bilinear_with`] for other behavior.
///
/// # Panics
/// Panics if `zp` does not have shape `(yp.len(), xp.len())`, or if `xp` or `yp`
/// has fewer than two points.
///
/// # Examples
/// ```
/// use ndarray::array;
/// use planetes_ext::interp;
///
/// let xp = [0.0, 1.0];
/// let yp = [0.0, 1.0];
/// let zp = array![[0.0, 0.0], [0.0, 1.0]]; // f(x, y) = x * y
/// assert_eq!(interp::bilinear(0.5, 0.5, &xp, &yp, zp.view()), 0.25);
/// assert_eq!(interp::bilinear(2.0, -1.0, &xp, &yp, zp.view()), 0.0); // clamped
/// ```
#[cfg(feature = "ndarray")]
#[must_use]
#[inline]
#[allow(clippy::needless_pass_by_value)]
pub fn bilinear(x: f64, y: f64, xp: &[f64], yp: &[f64], zp: ArrayView2<f64>) -> f64 {
    bilinear_with(x, y, xp, yp, zp, Extrapolate::Clamp, Extrapolate::Clamp).unwrap()
}

/// Bilinearly interpolate `(x, y)` onto the grid defined by `xp`, `yp` and `zp`,
/// using explicit out-of-bounds [`Extrapolate`] strategies below (`lower`) and
/// above (`upper`) the grid.
///
/// `zp` has shape `(yp.len(), xp.len())`, where `zp[[iy, ix]]` holds the value
/// at `(xp[ix], yp[iy])`. A point below the grid on either axis takes `lower`,
/// even if it is above the grid on the other axis; otherwise a point above the
/// grid on either axis takes `upper`. Only [`Extrapolate::Clamp`],
/// [`Extrapolate::Linear`], [`Extrapolate::Zero`], [`Extrapolate::Constant`]
/// and [`Extrapolate::Strict`] are supported in two dimensions.
///
/// # Panics
/// Panics if `zp` does not have shape `(yp.len(), xp.len())`, if `xp` or `yp`
/// has fewer than two points, or if [`Extrapolate::PowerLaw`] or
/// [`Extrapolate::LinearDrop`] is applied to an out-of-bounds point.
///
/// # Errors
/// Returns [`InterpError::OutOfBounds`] if `(x, y)` is outside the grid and the
/// applicable mode is [`Extrapolate::Strict`].
///
/// # Examples
/// ```
/// use ndarray::array;
/// use planetes_ext::interp::{self, Extrapolate};
///
/// let xp = [0.0, 1.0];
/// let yp = [0.0, 1.0];
/// let zp = array![[0.0, 0.0], [0.0, 1.0]]; // f(x, y) = x * y
/// let linear = Extrapolate::Linear;
/// assert_eq!(interp::bilinear_with(2.0, 3.0, &xp, &yp, zp.view(), linear, linear).unwrap(), 6.0);
/// ```
#[cfg(feature = "ndarray")]
#[inline]
#[allow(clippy::needless_pass_by_value)]
pub fn bilinear_with(
    x: f64,
    y: f64,
    xp: &[f64],
    yp: &[f64],
    zp: ArrayView2<f64>,
    lower: Extrapolate,
    upper: Extrapolate,
) -> Result<f64, InterpError> {
    assert_eq!(
        zp.dim(),
        (yp.len(), xp.len()),
        "zp must have shape (yp.len(), xp.len())"
    );
    assert!(xp.len() >= 2, "xp must have at least two points");
    assert!(yp.len() >= 2, "yp must have at least two points");
    if x.is_nan() || y.is_nan() {
        return Ok(f64::NAN);
    }

    let x_lo = x < xp[0];
    let y_lo = y < yp[0];
    let x_hi = x > xp[xp.len() - 1];
    let y_hi = y > yp[yp.len() - 1];

    if (x_lo || y_lo)
        && let Some(value) = bilinear_bound(lower, if x_lo { x } else { y })
    {
        return value;
    }
    if (x_hi || y_hi)
        && let Some(value) = bilinear_bound(upper, if x_hi { x } else { y })
    {
        return value;
    }

    let clamp = |v: f64, grid: &[f64]| {
        let (lo, hi) = (grid[0], grid[grid.len() - 1]);
        if v < lo && matches!(lower, Extrapolate::Clamp) {
            lo
        } else if v > hi && matches!(upper, Extrapolate::Clamp) {
            hi
        } else {
            v
        }
    };
    let xe = clamp(x, xp);
    let ye = clamp(y, yp);

    let ix = cell_index(xe, xp);
    let iy = cell_index(ye, yp);

    let x0 = xp[ix];
    let x1 = xp[ix + 1];
    let y0 = yp[iy];
    let y1 = yp[iy + 1];

    let f00 = zp[[iy, ix]];
    let f10 = zp[[iy, ix + 1]];
    let f01 = zp[[iy + 1, ix]];
    let f11 = zp[[iy + 1, ix + 1]];

    let dx = (xe - x0) / (x1 - x0);
    let dy = (ye - y0) / (y1 - y0);

    let top = f00 + (f10 - f00) * dx;
    let bot = f01 + (f11 - f01) * dx;
    Ok(top + (bot - top) * dy)
}

/// Returns the value of an out-of-bounds point `v` under `mode`, or `None` if
/// the point is to be interpolated (clamped or not).
#[cfg(feature = "ndarray")]
#[inline]
fn bilinear_bound(mode: Extrapolate, v: f64) -> Option<Result<f64, InterpError>> {
    match mode {
        Extrapolate::Zero => Some(Ok(0.0)),
        Extrapolate::Constant(c) => Some(Ok(c)),
        Extrapolate::Strict => Some(Err(InterpError::OutOfBounds(v))),
        Extrapolate::PowerLaw | Extrapolate::LinearDrop => {
            panic!("{mode:?} is not supported for 2D bilinear interpolation");
        }
        Extrapolate::Clamp | Extrapolate::Linear => None,
    }
}

/// Error returned when a cubic spline cannot be constructed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplineError {
    /// The x and y samples have different lengths.
    DifferentLengths,
    /// Fewer than two sample points were provided.
    InsufficientPoints,
    /// The x samples are not in strictly ascending order.
    UnsortedPoints,
    /// A numerically unstable pivot was encountered during construction.
    NumericalError,
}

impl std::fmt::Display for SplineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SplineError::DifferentLengths => write!(f, "x and y must have the same length"),
            SplineError::InsufficientPoints => write!(f, "at least two points are required"),
            SplineError::UnsortedPoints => write!(f, "x must be in strictly ascending order"),
            SplineError::NumericalError => write!(f, "numerically unstable spline construction"),
        }
    }
}

impl std::error::Error for SplineError {}

/// Natural cubic spline interpolator over a 1-D grid.
///
/// The spline is built once from sample points and then evaluated many times.
/// The second derivative vanishes at the endpoints (the "natural" boundary
/// condition). Out-of-bounds evaluations are clamped to the nearest endpoint
/// value; use [`eval_with`](CubicSpline::eval_with) for other behavior.
///
/// # Examples
/// ```
/// use planetes_ext::interp::CubicSpline;
///
/// let x = [0.0, 1.0, 2.0, 3.0];
/// let y = [0.0, 2.0, 4.0, 6.0];
/// let spline = CubicSpline::new(&x, &y).unwrap();
/// assert_eq!(spline.eval(1.5), 3.0);
/// ```
pub struct CubicSpline {
    x: Vec<f64>,
    y: Vec<f64>,
    y2: Vec<f64>,
}

impl CubicSpline {
    /// Constructs a natural cubic spline from sample points `(x, y)`.
    ///
    /// # Errors
    /// Returns an error if `x` and `y` differ in length, if fewer than two
    /// points are given, if `x` is not strictly ascending, or if construction
    /// is numerically unstable.
    pub fn new(x: &[f64], y: &[f64]) -> Result<CubicSpline, SplineError> {
        if x.len() != y.len() {
            return Err(SplineError::DifferentLengths);
        }
        let n = x.len();
        if n < 2 {
            return Err(SplineError::InsufficientPoints);
        }
        for i in 1..n {
            if x[i] <= x[i - 1] {
                return Err(SplineError::UnsortedPoints);
            }
        }

        let mut y2 = vec![0.0; n];
        let mut u = vec![0.0; n - 1];

        for i in 1..n - 1 {
            let sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]);
            let p = sig * y2[i - 1] + 2.0;
            if p.abs() < f64::EPSILON {
                return Err(SplineError::NumericalError);
            }
            y2[i] = (sig - 1.0) / p;
            u[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
            u[i] = (6.0 * u[i] / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p;
        }

        for i in (0..n - 1).rev() {
            y2[i] = y2[i] * y2[i + 1] + u[i];
        }

        Ok(CubicSpline {
            x: x.to_vec(),
            y: y.to_vec(),
            y2,
        })
    }

    /// Evaluates the spline at `x`.
    ///
    /// Out-of-bounds values are clamped to the nearest endpoint value. Use
    /// [`eval_with`](CubicSpline::eval_with) for other behavior.
    #[must_use]
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let n = self.x.len();
        if x < self.x[0] {
            return self.y[0];
        }
        if x > self.x[n - 1] {
            return self.y[n - 1];
        }
        self.eval_in_bounds(x)
    }

    /// Evaluates the spline at `x` with an explicit [`Extrapolate`] strategy.
    ///
    /// # Errors
    /// Returns [`InterpError::OutOfBounds`] if `x` is outside the grid and
    /// [`Extrapolate::Strict`] is requested.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::interp::{CubicSpline, Extrapolate};
    ///
    /// let x = [0.0, 1.0, 2.0];
    /// let y = [0.0, 2.0, 4.0];
    /// let spline = CubicSpline::new(&x, &y).unwrap();
    /// assert_eq!(spline.eval_with(-1.0, Extrapolate::Clamp).unwrap(), 0.0);
    /// assert_eq!(spline.eval_with(3.0, Extrapolate::Linear).unwrap(), 6.0);
    /// ```
    #[inline]
    pub fn eval_with(&self, x: f64, extrapolate: Extrapolate) -> Result<f64, InterpError> {
        if x.is_nan() {
            return Ok(f64::NAN);
        }
        let n = self.x.len();

        if x < self.x[0] {
            let neighbor = (n > 1).then(|| (self.x[1], self.y[1]));
            return extrapolate_value(extrapolate, x, self.x[0], self.y[0], neighbor);
        }
        if x > self.x[n - 1] {
            let neighbor = (n > 1).then(|| (self.x[n - 2], self.y[n - 2]));
            return extrapolate_value(extrapolate, x, self.x[n - 1], self.y[n - 1], neighbor);
        }

        Ok(self.eval_in_bounds(x))
    }

    /// Evaluates the cubic polynomial on the cell containing `x`.
    ///
    /// `x` must lie within `[self.x[0], self.x[self.x.len() - 1]]`.
    #[inline]
    fn eval_in_bounds(&self, x: f64) -> f64 {
        let k = cell_index(x, &self.x);
        let h = self.x[k + 1] - self.x[k];
        let a = (self.x[k + 1] - x) / h;
        let b = (x - self.x[k]) / h;
        a * self.y[k]
            + b * self.y[k + 1]
            + ((a * a * a - a) * self.y2[k] + (b * b * b - b) * self.y2[k + 1]) * (h * h) / 6.0
    }
}

/// Builder that remaps values onto a new grid.
///
/// Constructed via [`Remap::remap_from`]; configure the out-of-bounds behavior
/// with [`with_lower_bound`](RemapBuilder::with_lower_bound) and
/// [`with_upper_bound`](RemapBuilder::with_upper_bound), then finish with
/// [`onto_grid`](RemapBuilder::onto_grid).
#[must_use]
pub struct RemapBuilder<'a> {
    grid: &'a [f64],
    values: &'a [f64],
    lower: Extrapolate,
    upper: Extrapolate,
}

impl<'a> RemapBuilder<'a> {
    fn new(grid: &'a [f64], values: &'a [f64]) -> Self {
        Self {
            grid,
            values,
            lower: Extrapolate::Strict,
            upper: Extrapolate::Strict,
        }
    }

    /// Sets the behavior when `x_new` is below the lowest grid value.
    pub const fn with_lower_bound(mut self, mode: Extrapolate) -> Self {
        self.lower = mode;
        self
    }

    /// Sets the behavior when `x_new` is above the highest grid value.
    pub const fn with_upper_bound(mut self, mode: Extrapolate) -> Self {
        self.upper = mode;
        self
    }

    /// Remaps the values onto `x_new`, returning one value per entry.
    ///
    /// # Errors
    /// Returns an error if the values and grid differ in length, if the grid is
    /// empty, or if a point falls outside the grid and the relevant bound is
    /// [`Extrapolate::Strict`].
    pub fn onto_grid(self, x_new: &[f64]) -> Result<Vec<f64>, InterpError> {
        if self.values.len() != self.grid.len() {
            return Err(InterpError::MismatchedLength);
        }
        let n = self.grid.len();
        if n == 0 {
            return Err(InterpError::EmptyGrid);
        }
        let grid = self.grid;
        let values = self.values;

        let mut out = Vec::with_capacity(x_new.len());

        if n == 1 {
            let (x0, f0) = (grid[0], values[0]);
            for &x in x_new {
                if x < x0 {
                    out.push(extrapolate_value(self.lower, x, x0, f0, None)?);
                } else if x > x0 {
                    out.push(extrapolate_value(self.upper, x, x0, f0, None)?);
                } else {
                    out.push(f0);
                }
            }
            return Ok(out);
        }

        let x_lo = grid[0];
        let x_hi = grid[n - 1];
        let f_lo = values[0];
        let f_hi = values[n - 1];
        let low_neighbor = Some((grid[1], values[1]));
        let high_neighbor = Some((grid[n - 2], values[n - 2]));

        for &x in x_new {
            if x < x_lo {
                out.push(extrapolate_value(self.lower, x, x_lo, f_lo, low_neighbor)?);
                continue;
            }
            if x > x_hi {
                out.push(extrapolate_value(self.upper, x, x_hi, f_hi, high_neighbor)?);
                continue;
            }

            let i = cell_index(x, grid);
            let x0 = grid[i];
            let x1 = grid[i + 1];
            let f0 = values[i];
            let f1 = values[i + 1];
            let eps = (x - x0) / (x1 - x0);
            out.push(Self::interp_pair(eps, f0, f1));
        }

        Ok(out)
    }

    /// Log-space linear interpolation, falling back to linear when either
    /// endpoint is non-positive.
    #[inline]
    fn interp_pair(eps: f64, f0: f64, f1: f64) -> f64 {
        if f0 > 0.0 && f1 > 0.0 {
            ((1.0 - eps) * f0.ln() + eps * f1.ln()).exp()
        } else {
            (1.0 - eps) * f0 + eps * f1
        }
    }
}

/// Trait for remapping values from one grid onto another.
///
/// # Examples
/// ```
/// use planetes_ext::interp::{Extrapolate, Remap};
///
/// let grid = [1.0, 2.0, 4.0];
/// let values = [10.0, 40.0, 160.0];
/// let remapped = values
///     .remap_from(&grid)
///     .with_lower_bound(Extrapolate::Clamp)
///     .with_upper_bound(Extrapolate::Clamp)
///     .onto_grid(&[0.5, 3.0, 8.0])
///     .unwrap();
/// // 0.5 and 8.0 clamp to the boundary values; 3.0 is interpolated in log space.
/// assert_eq!(remapped[0], 10.0);
/// assert!((remapped[1] - 80.0).abs() < 1e-9);
/// assert_eq!(remapped[2], 160.0);
/// ```
pub trait Remap {
    /// Returns a builder that remaps `self` from `original_grid`.
    fn remap_from<'a>(&'a self, original_grid: &'a [f64]) -> RemapBuilder<'a>;
}

impl Remap for [f64] {
    fn remap_from<'a>(&'a self, original_grid: &'a [f64]) -> RemapBuilder<'a> {
        RemapBuilder::new(original_grid, self)
    }
}
