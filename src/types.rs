use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[cfg(feature = "ndarray")]
use ndarray::{Array1, Array2, Array3, Array4, ArrayView1};
use num_traits::Zero;

#[cfg(feature = "ndarray")]
/// Generic Vector (1D array)
pub type Vector<T> = Array1<T>;

#[cfg(feature = "ndarray")]
/// n-dimensional real vector (1D array).
pub type RVector = Array1<f64>;

#[cfg(feature = "ndarray")]
/// n-dimensional real vector view (1D view).
pub type RVecView<'a> = ArrayView1<'a, f64>;

#[cfg(feature = "ndarray")]
/// n-dimensional real vector mutable view (1D mutable view).
pub type RVecViewMut<'a> = ndarray::ArrayViewMut1<'a, f64>;

#[cfg(feature = "ndarray")]
/// Generic matrix (2D array)
pub type Matrix<T> = Array2<T>;

#[cfg(feature = "ndarray")]
/// 2-dimensional unsigned-integer matrix.
pub type UMatrix = Array2<usize>;

#[cfg(feature = "ndarray")]
/// A real matrix (2D ndarray).
pub type RMatrix = Array2<f64>;

#[cfg(feature = "ndarray")]
/// n-dimensional real matrix view (2D view)
pub type RMatView<'a> = ndarray::ArrayView2<'a, f64>;

#[cfg(feature = "ndarray")]
/// n-dimensional real matrix mutable view (2D mutable view)
pub type RMatViewMut<'a> = ndarray::ArrayViewMut2<'a, f64>;

#[cfg(feature = "ndarray")]
/// Generic tensor (3D array)
pub type Tensor<T> = Array3<T>;

#[cfg(feature = "ndarray")]
/// A real tensor (3D ndarray).
pub type RTensor = Array3<f64>;

#[cfg(feature = "ndarray")]
/// A 4-dimensional real tensor (4D ndarray).
pub type RTensor4 = Array4<f64>;

#[cfg(feature = "ndarray")]
/// 1-dimensional unsigned-integer vector.
pub type UVector = Array1<usize>;

#[cfg(feature = "ndarray")]
/// 1-dimensional signed-integer vector.
pub type IVector = Array1<isize>;

#[cfg(feature = "ndarray")]
/// 1-dimensional boolean vector.
pub type BVector = Array1<bool>;

#[cfg(feature = "ndarray")]
/// 2-dimensional boolean matrix.
pub type BMatrix = Array2<bool>;

#[cfg(feature = "ndarray")]
/// 3-dimensional boolean tensor.
pub type BTensor = Array3<bool>;

#[cfg(feature = "complex")]
use num_complex::Complex;

#[cfg(feature = "complex")]
/// A fixed-length array of complex ([f64]) numbers.
pub type CVector = Array1<Complex<f64>>;

#[cfg(feature = "complex")]
/// A 2-dimensional array (matrix) of complex ([f64]) numbers.
pub type CMatrix = Array2<Complex<f64>>;

#[cfg(feature = "complex")]
/// A 3-dimensional array (tensor) of complex ([f64]) numbers.
pub type CTensor = Array3<Complex<f64>>;

/// Direction cosines and sines $(\cos\theta, \sin\theta, \cos\phi, \sin\phi)$ of a
/// unit vector in spherical coordinates.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct SphericalDirection {
    pub cos_theta: f64,
    pub sin_theta: f64,
    pub cos_phi: f64,
    pub sin_phi: f64,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Default, Clone, Copy)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[must_use]
    #[inline]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[cfg(feature = "ndarray")]
    #[must_use]
    #[inline]
    pub fn to_array(&self) -> RVector {
        ndarray::array![self.x, self.y, self.z]
    }

    /// Creates a `Vec3` from a 1D array. The array must have exactly 3 elements.
    ///
    /// # Panics
    /// Panics if the input array does not have exactly 3 elements.
    #[cfg(feature = "ndarray")]
    #[must_use]
    #[inline]
    pub fn from_array(arr: &RVector) -> Self {
        assert_eq!(arr.len(), 3, "Array must have exactly 3 elements");
        Self {
            x: arr[0],
            y: arr[1],
            z: arr[2],
        }
    }

    #[inline]
    pub fn set(&mut self, x: f64, y: f64, z: f64) {
        self.x = x;
        self.y = y;
        self.z = z;
    }

    #[must_use]
    #[inline]
    pub fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    #[must_use]
    #[inline]
    pub fn one() -> Self {
        Self {
            x: 1.0,
            y: 1.0,
            z: 1.0,
        }
    }

    #[must_use]
    #[inline]
    pub fn norm(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    #[must_use]
    #[inline]
    pub fn dot(&self, other: &Vec3) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[must_use]
    #[inline]
    pub fn cross(&self, other: &Vec3) -> Vec3 {
        Vec3 {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Returns the unit vector along `self`, or `None` if $\|v\| < 10^{-50}$.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::types::Vec3;
    ///
    /// let u = Vec3::new(3.0, 4.0, 0.0).normalized().unwrap();
    /// assert!((u.x - 0.6).abs() < 1e-15);
    /// assert!((u.y - 0.8).abs() < 1e-15);
    /// assert!(Vec3::zero().normalized().is_none());
    /// ```
    #[must_use]
    #[inline]
    pub fn normalized(self) -> Option<Self> {
        let norm = self.norm();
        if norm < 1e-50 {
            return None;
        }
        Some(Self {
            x: self.x / norm,
            y: self.y / norm,
            z: self.z / norm,
        })
    }

    /// Normalizes `self` in place to unit length.
    ///
    /// Returns `true` on success, or `false` without modifying `self` if $\|v\| < 10^{-50}$.
    #[must_use]
    #[inline]
    pub fn normalize(&mut self) -> bool {
        let Some(unit) = self.normalized() else {
            return false;
        };
        *self = unit;
        true
    }

    /// Linearly interpolates between `self` ($t = 0$) and `other` ($t = 1$).
    #[must_use]
    #[inline]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
            z: self.z + (other.z - self.z) * t,
        }
    }

    /// Rotates `self` about the $x$-axis by an angle with cosine `cos_angle` and sine
    /// `sin_angle`.
    #[must_use]
    #[inline]
    pub fn rotated_x(self, cos_angle: f64, sin_angle: f64) -> Self {
        Self {
            x: self.x,
            y: self.y * cos_angle - self.z * sin_angle,
            z: self.y * sin_angle + self.z * cos_angle,
        }
    }

    /// Rotates `self` about the $y$-axis by an angle with cosine `cos_angle` and sine
    /// `sin_angle`.
    #[must_use]
    #[inline]
    pub fn rotated_y(self, cos_angle: f64, sin_angle: f64) -> Self {
        Self {
            x: self.x * cos_angle + self.z * sin_angle,
            y: self.y,
            z: -self.x * sin_angle + self.z * cos_angle,
        }
    }

    /// Rotates `self` about the $z$-axis by an angle with cosine `cos_angle` and sine
    /// `sin_angle`.
    #[must_use]
    #[inline]
    pub fn rotated_z(self, cos_angle: f64, sin_angle: f64) -> Self {
        Self {
            x: self.x * cos_angle - self.y * sin_angle,
            y: self.x * sin_angle + self.y * cos_angle,
            z: self.z,
        }
    }

    /// Direction cosines and sines $(\cos\theta, \sin\theta, \cos\phi, \sin\phi)$ of a
    /// unit vector `self` in spherical coordinates.
    #[must_use]
    #[inline]
    pub fn to_spherical_direction(&self) -> SphericalDirection {
        let cos_theta = self.z;
        let sin_theta = (1.0 - self.z.powi(2)).max(0.0).sqrt();
        let (cos_phi, sin_phi) = if sin_theta > 0.0 {
            (self.x / sin_theta, self.y / sin_theta)
        } else {
            (0.0, 1.0)
        };
        SphericalDirection {
            cos_theta,
            sin_theta,
            cos_phi,
            sin_phi,
        }
    }

    /// Rotates `self` from the reference frame whose $+z$-axis is $(0, 0, 1)$ into the
    /// frame whose $+z$-axis aligns with the unit vector `new_uz`, applying
    /// $R_{z}(\phi)\,R_{y}(\theta)$ where $(\theta, \phi)$ are the spherical angles of
    /// `new_uz`.
    ///
    /// # Examples
    /// ```
    /// use planetes_ext::types::Vec3;
    ///
    /// let axis = Vec3::new(0.0, 1.0, 0.0);
    /// let rotated = Vec3::new(0.0, 0.0, 1.0).rotated_uz(axis);
    /// assert!(rotated.x.abs() < 1e-15);
    /// assert!((rotated.y - 1.0).abs() < 1e-15);
    /// assert!(rotated.z.abs() < 1e-15);
    /// ```
    #[must_use]
    #[inline]
    pub fn rotated_uz(self, new_uz: Self) -> Self {
        let d = new_uz.to_spherical_direction();
        self.rotated_y(d.cos_theta, d.sin_theta)
            .rotated_z(d.cos_phi, d.sin_phi)
    }
}

// Vector * scalar
impl Mul<f64> for Vec3 {
    type Output = Vec3;

    #[inline]
    fn mul(self, rhs: f64) -> Vec3 {
        Vec3 {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

// scalar * Vector (optional but often useful)
impl Mul<Vec3> for f64 {
    type Output = Vec3;

    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        rhs * self
    }
}

impl MulAssign<f64> for Vec3 {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

// Vector + Vector
impl Add for Vec3 {
    type Output = Vec3;

    #[inline]
    fn add(self, rhs: Vec3) -> Vec3 {
        Vec3 {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Vec3) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Vec3;

    #[inline]
    fn sub(self, rhs: Vec3) -> Vec3 {
        Vec3 {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Vec3) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Div<f64> for Vec3 {
    type Output = Vec3;

    #[inline]
    fn div(self, rhs: f64) -> Vec3 {
        Vec3 {
            x: self.x / rhs,
            y: self.y / rhs,
            z: self.z / rhs,
        }
    }
}

impl DivAssign<f64> for Vec3 {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
    }
}

// Enable iterator .sum()
impl Sum for Vec3 {
    #[inline]
    fn sum<I: Iterator<Item = Vec3>>(iter: I) -> Vec3 {
        iter.fold(Vec3::zero(), |a, b| a + b)
    }
}

impl Zero for Vec3 {
    #[inline]
    fn zero() -> Self {
        Vec3::zero()
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0
    }
}

impl Neg for Vec3 {
    type Output = Vec3;

    #[inline]
    fn neg(self) -> Vec3 {
        Vec3 {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::Vec3;

    #[test]
    fn normalize_and_lerp() {
        let mut v = Vec3::new(2.0, -3.0, 6.0);
        assert!(v.normalize());
        assert!((v.norm() - 1.0).abs() < 1e-15);
        assert!((v.x - 2.0 / 7.0).abs() < 1e-15);

        let mut tiny = Vec3::new(1e-60, 0.0, 0.0);
        assert!(!tiny.normalize());
        assert_eq!(tiny.x, 1e-60);

        let mid = Vec3::new(1.0, 2.0, 3.0).lerp(Vec3::new(5.0, -2.0, 7.0), 0.25);
        assert!((mid.x - 2.0).abs() < 1e-15);
        assert!((mid.y - 1.0).abs() < 1e-15);
        assert!((mid.z - 4.0).abs() < 1e-15);
    }

    #[test]
    fn axis_rotations_and_local_frame_transform() {
        let (c, s) = (FRAC_PI_2.cos(), FRAC_PI_2.sin());

        let rx = Vec3::new(0.0, 1.0, 0.0).rotated_x(c, s);
        assert!((rx.z - 1.0).abs() < 1e-15);

        let ry = Vec3::new(0.0, 0.0, 1.0).rotated_y(c, s);
        assert!((ry.x - 1.0).abs() < 1e-15);

        let rz = Vec3::new(1.0, 0.0, 0.0).rotated_z(c, s);
        assert!((rz.y - 1.0).abs() < 1e-15);

        // Rotating +z onto an arbitrary unit axis returns that axis, and rotating an
        // arbitrary vector preserves its dot product with +z.
        let axis = Vec3::new(0.3, -0.5, 0.8).normalized().unwrap();
        let aligned = Vec3::new(0.0, 0.0, 1.0).rotated_uz(axis);
        assert!((aligned.x - axis.x).abs() < 1e-14);
        assert!((aligned.y - axis.y).abs() < 1e-14);
        assert!((aligned.z - axis.z).abs() < 1e-14);

        let local = Vec3::new(0.2, 0.6, -0.7).normalized().unwrap();
        let global = local.rotated_uz(axis);
        assert!((global.norm() - 1.0).abs() < 1e-14);
        assert!((global.dot(&axis) - local.z).abs() < 1e-14);

        // Pole fallback (sin_theta == 0) stays unit length and maps +z to ±z.
        let south = Vec3::new(0.0, 0.0, -1.0);
        let mapped = Vec3::new(0.0, 0.0, 1.0).rotated_uz(south);
        assert!((mapped.z + 1.0).abs() < 1e-15);
    }
}
