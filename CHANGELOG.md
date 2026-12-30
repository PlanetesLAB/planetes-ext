# Changelog

All notable changes to `planetes-ext` are documented in this file.

## [1.17.0] - 2026-12-30

### Added

- **Reusable linear solvers (`linalg`):** Added `TridiagonalSolver` (Thomas algorithm with cached multipliers), `FluxTridiagonalSolver` (conservative tridiagonal solver for mass/flux systems with multi-species and sink variants), and `LuFactor` (reusable partial-pivoting LU factorization with in-place and multi-RHS solves).
- **Voigt profile (`special::voigt`):** Added `voigt::scalar(x, y)` evaluating the Voigt function $H(x, y)$ across all $(x, y)$ regimes.
- **3D vector geometry (`types`):** Added `SphericalDirection` and inherent `Vec3` methods `normalized`, `normalize`, `lerp`, `rotated_x`, `rotated_y`, `rotated_z`, `to_spherical_direction`, and `rotated_uz`.

## [1.16.0] - 2026-12-29

### Added

- **Dense matrix trait (`linalg`):** Added `DenseMatrix` implemented for `ArrayBase<S, Ix2>` (`f64`) providing `cholesky`, `solve_lower_triangular`, `symmetric_eigen`, `condition_number_2`, and `sample_cov`.

### Changed

- **Blackbody Wien-tail shortcuts (`physics`):** Added exact IEEE-754 underflow and deep-Wien shortcuts to `Blackbody::b_nu`, `Blackbody::b_lambda`, and `db/dT` derivatives.

## [1.15.2] - 2026-12-18

### Changed

- Added `cargo-deny` supply-chain configuration (`deny.toml`), a 28-day Cargo dependency cooldown (`.cargo/config.toml`), a weekly scheduled audit workflow, and `publish = false`.

## [1.15.0] - 2026-12-11

### Removed

- **Ng convergence acceleration (`special`):** Removed `ng_coefficients` (domain-specific statistical-equilibrium acceleration is now maintained directly in `tracer`).

## [1.14.0] - 2026-12-08

### Added

- **Boolean array aliases (`types`):** Added `BMatrix` (`Array2<bool>`) and `BTensor` (`Array3<bool>`) alongside `BVector`.
- **Compensated summation and robust statistics (`arrays`):** Added Neumaier accumulator `CompensatedSum`, plus `median_in_place`, `median`, `mad_std`, and `rms`.
- **Log-log interpolation (`interp`):** Added `log_log` and `log_log_with` for interior power-law interpolation in $(\ln x, \ln y)$, with exact node preservation, zero-endpoint handling, and a `ln_1p` cancellation guard near the lower node.
- **Blackbody inversions and photon occupation (`physics`):** Added `Blackbody::temperature_nu` and `Blackbody::temperature_lambda` (CGS inverse Planck functions with deep-Wien overflow fallbacks) and `photon_occupation` ($c^{2} J_{\nu} / (2 h \nu^{3})$).
- **Fuzzy text matching (`text`):** Added Unicode-aware `levenshtein` edit distance and case-insensitive `closest_matches`.
- **Dense linear solver (`linalg`):** New module with zero-allocation in-place Gaussian elimination with partial pivoting (`solve_linear`).
- **Ng convergence acceleration (`special`):** Added `ng_coefficients` for weighted four-iterate fixed-point extrapolation (Ng 1974; Olson et al. 1986).

### Changed

- **Optional `ndarray` and `jiff` dependencies:** Gated `ndarray` behind the opt-in `ndarray` feature (also enabled by `complex`) and `jiff` behind the opt-in `time` feature, with `default = []`. Callers using `ndarray` types/modules (`linalg`, `quadrature`, `special::legendre`, `interp::bilinear*`, ndarray traits in `arrays`, array aliases in `types`) or `jiff`-backed time/progress APIs (`progress`, `time::parse_time`) must enable `features = ["ndarray"]` and/or `features = ["time"]`.

## [1.13.0] - 2026-12-04

### Added

- `Progress::every_percent(percent)` prints a line each time the finished items cross a multiple of `percent`% of the total, and when the last item finishes, without heartbeat lines, so that the number of lines is fixed whatever the run time.

## [1.12.0] - 2026-12-03

### Added

- `io::skip_line` advances a `BufRead` reader by one line. It clears and reuses a caller-provided `String`, which holds the consumed line after the call.

### Changed

- Raised the `jiff` requirement from `1.0.3` to `1.1.0`.

## [1.11.0] - 2026-11-29

### Added

- **Legendre functions (`special::legendre`):** `lpn(n, x)` gives the Legendre polynomials $P_{k}(x)$ and their derivatives for $k = 0, \dots, n$, and `lpmns(m, n, x)` gives the associated Legendre functions $P_{k}^{m}(x)$ and their derivatives (Ferrers definition, without the Condon-Shortley phase), following Zhang & Jin (1996). `lpmns` returns `LegendreError::UnsupportedOrder(m)` at $|x| = 1$ for $m > 2$.
- **Confluent hypergeometric function (`special::hypergeometric`):** `confluent_hypergeometric(a, b, x)`, Kummer's $M(a, b, x)$, following Zhang & Jin (1996). Behind the new `special` feature.
- **Timestamp parsing (`time`):** `parse_time`, the inverse of `TIME_FORMAT`, returning the instant as a `jiff::Timestamp` (the zone abbreviation is skipped and words after the UTC offset are ignored).
- New optional dependency: `statrs` (`0.19.1`, without default features), enabled by the `special` feature.

### Changed

- **`expint` moved to `special::exponential::expint`** (previously `special::expint`). Callers must update the import path.

### Documentation

- Added a docs CI workflow publishing the API docs at <https://docs.planeteslab.org/planetes-ext/>, set the crate `documentation` URL and `html_root_url`, so dependent crates link to them.
- Added this changelog.

## [1.10.1] - 2026-11-26

### Changed

- Raised the `jiff` requirement to `1.0.3`.

## [1.10.0] - 2026-11-26

### Added

- **Plain-text progress reporting (`progress`):** New module for HPC and batch logs. Every line is newline-terminated plain text, with no ANSI escapes and no carriage returns. It has building blocks (`Counter`, `Snapshot`, `Throttle`, `report_while`, `format_count`, `format_eta`, `DEFAULT_HEARTBEAT`) and ready-made `Progress` (heartbeat lines with an ETA, optional resumed/finished counts and compact counts) and `Stage` (start/end lines with elapsed time) reporters.
- **Timestamp format (`time`):** Added `TIME_FORMAT` (local time with time-zone abbreviation and UTC offset, e.g. `1970-01-01 12:00:00 UTC +00:00`).
- New dependency: `jiff`.

## [1.9.0] - 2026-11-21

### Added

- **Common physics formulas (`physics`):** New CGS module (wavelengths in cm) with `Blackbody::new(t)` and the methods `b_nu`, `b_lambda`, `db_nu_dt` and `db_lambda_dt`. The Planck function is written as $2 h \nu^{3} / c^{2} / \mathrm{expm1}(x)$, which is accurate in the Rayleigh-Jeans limit and goes to zero without overflow in the Wien limit, and $\partial B / \partial T$ is evaluated in a form that cannot overflow. Also added `thermal_speed` $\sqrt{8 k T / (\pi m)}$, `doppler_b` $\sqrt{2 k T / m}$, `sound_speed` $\sqrt{k T / m}$, `kepler_velocity` $\sqrt{G M / r}$ and `omega_kepler` $\sqrt{G M / r^{3}}$.
- New dependency: `codata` (`0.2.2`) for physical constants.

### Changed

- Updated dependencies.

## [1.8.0] - 2026-11-12

### Changed

- **`time::format_duration`:** Durations below one second are now shown in whole milliseconds (`500ms`, previously `0.5s`; `Duration::ZERO` gives `0ms`, previously `0.0s`).

## [1.7.0] - 2026-11-09

### Added

- **Release downloads (`release`):** New module for downloading data and executables from GitHub releases: `platform` (asset platform name, `linux-x86_64` or `macos-arm64`), `latest_version`, `install_resources` (unpacks a release's `resources/` folder into a target, replacing it only after a successful unpack) and `update_executable` (replaces the running executable with a newer release). Downloads use `curl` and `tar`.

## [1.6.0] - 2026-11-07

### Changed

- **`interp::bilinear_with`:** Now takes separate `lower` and `upper` `Extrapolate` modes, for points below and above the grid on either axis. This changes the signature (one `extrapolate` argument became two), so callers must be updated.

## [1.5.0] - 2026-11-07

### Added

- **`Extrapolate::Constant(f64)`:** Returns a given value outside the grid, in `linear_with`, `CubicSpline::eval_with`, remapping and `bilinear_with`.

### Changed

- `Extrapolate` no longer derives `Eq` (it now carries an `f64`). Exhaustive `match`es on `Extrapolate` need the new variant.

## [1.4.1] - 2026-11-07

### Fixed

- **`quadrature::gauss_legendre`:** Removed an extra Legendre evaluation after the Newton loop (the derivative from the last iteration is reused) and relaxed the Newton convergence tolerance from $10^{-15}$ to $10^{-14}$.

### Performance

- Inlined `special::expint`, `text::parse_list` and `text::get_field`.

## [1.4.0] - 2026-11-07

### Added

- **Simpson integration (`arrays`):** `Integrable::simpson` on non-uniform grids, alongside `trapezoid`.
- **Quadrature (`quadrature`):** `gauss_legendre(x1, x2, n)` nodes and weights on $[x_{1}, x_{2}]$.
- **Special functions (`special`):** Exponential integral `expint(n, x)` $E_{n}(x)$.
- **Text parsing (`text`):** `parse_list` (Python- and NumPy-style list strings) and `get_field` (trimmed fixed-column fields).
- **Durations (`time`):** `format_duration` (compact `1d 1h 1m 1s` style).

### Changed

- `CubicSpline::eval` no longer unwraps an infallible `eval_with` call. It now evaluates directly with clamping.

## [1.3.0] - 2026-11-03

### Added

- **Interpolation (`interp`):** 1D linear interpolation (`linear`, `linear_with`), 2D bilinear interpolation (`bilinear`, `bilinear_with`), natural cubic splines (`CubicSpline`, clamping out of bounds by default), and log-space remapping onto a new grid (`Remap` trait, `RemapBuilder` with separate lower/upper bounds), all sharing a single `Extrapolate` enum (`Clamp`, `Linear`, `PowerLaw`, `Zero`, `LinearDrop`, `Strict`) and the `InterpError`/`SplineError` error types.

### Changed

- Split `lib.rs` into per-module files (`arrays`, `interp`, `io`, `types`). Public paths are unchanged.
- Releases now use the shared PlanetesLAB release workflow.

## [1.2.0] - 2026-08-01

### Added

- `Neg` for `types::Vec3`.

## [1.1.1] - 2026-07-22

### Documentation

- Added the PlanetesLAB logo to the API docs.

## [1.1.0] - 2026-07-22

### Changed

- Fixed clippy warnings (no API changes).

## [1.0.1] - 2026-07-22

### Fixed

- Set the crate version in `Cargo.toml` to match the release (the `v1.0.0` tag still declared `0.3.0`).

## [1.0.0] - 2026-07-19

First stable release.

### Contents

- **`arrays`:** `ArrayExtrema` (`maxval`, `minval`, `minmax`, `argmax`, `argmin` and their `*_along` axis variants, rejecting NaN and empty input through `ExtremaError`), `Sequence` (monotonicity checks), `Integrable::trapezoid`, `AsRealSlice`, and sorted-array index searches (`find_index_le`, `find_index_ge`, `lower_bound_index`, `upper_bound_index`).
- **`types`:** `ndarray` aliases (`RVector`, `RMatrix`, `RTensor`, `RTensor4`, `UVector`, `IVector`, `BVector`, `UMatrix`, views and generic `Vector`/`Matrix`/`Tensor`), complex aliases (`CVector`, `CMatrix`, `CTensor`) behind the `complex` feature, and a 3D vector `Vec3` with arithmetic, `dot`, `cross` and `norm`.
- **`io`:** `load_file_as_str`.

### Changed

- Rewrote the `ArrayExtrema` methods as single passes without intermediate `Option` bookkeeping, and expanded the test suite.
- Fixed the release title in the release workflow.
