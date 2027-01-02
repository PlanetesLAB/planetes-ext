#[cfg(feature = "ndarray")]
use std::fmt;

#[cfg(feature = "ndarray")]
use ndarray::{ArrayBase, Axis, Ix1, OwnedRepr};
#[cfg(feature = "ndarray")]
use ndarray::{Data, Dimension, RemoveAxis};

#[cfg(feature = "ndarray")]
use crate::types::RVector;

/// Error type for extrema operations
#[cfg(feature = "ndarray")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtremaError {
    EmptyArray,
    UndefinedOrder, // e.g., NaN encountered
}

#[cfg(feature = "ndarray")]
impl fmt::Display for ExtremaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExtremaError::EmptyArray => write!(f, "cannot compute extrema of empty array"),
            ExtremaError::UndefinedOrder => {
                write!(f, "undefined order: encountered NaN or incomparable values")
            }
        }
    }
}

#[cfg(feature = "ndarray")]
impl std::error::Error for ExtremaError {}

/// Extension trait providing convenience methods for computing extrema
/// (minima, maxima) and their indices on [`ndarray::ArrayBase`] values.
#[cfg(feature = "ndarray")]
pub trait ArrayExtrema<T, D>
where
    D: Dimension,
{
    /// Returns the maximum value in the array.
    ///
    /// Returns `Err(ExtremaError::UndefinedOrder)` if any NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::arrays::ArrayExtrema;
    /// use planetes_ext::arrays::ExtremaError;
    ///
    /// let a = array![1, 3, 2];
    /// assert_eq!(a.maxval(), Ok(3));
    ///
    /// let empty: ndarray::Array1<i32> = ndarray::Array1::from_vec(vec![]);
    /// assert_eq!(empty.maxval(), Err(ExtremaError::EmptyArray));
    /// ```
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn maxval(&self) -> Result<T, ExtremaError>;

    /// Returns the minimum value in the array.
    ///
    /// Returns `Err(ExtremaError::UndefinedOrder)` if any NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn minval(&self) -> Result<T, ExtremaError>;

    /// Returns the minimum and maximum values in the array.
    ///
    /// Returns `Err(ExtremaError::UndefinedOrder)` if any NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn minmax(&self) -> Result<(T, T), ExtremaError>;

    /// Returns an array of maximum values along the given axis.
    ///
    /// Each element of the returned array is the maximum of the slice taken
    /// along axis. Returns `Err(ExtremaError::UndefinedOrder)` if NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Panics
    /// Panics if any subview is empty, though this cannot occur if self
    /// itself is non-empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn maxval_along(&self, axis: Axis)
    -> Result<ArrayBase<OwnedRepr<T>, D::Smaller>, ExtremaError>;

    /// Returns an array of minimum values along the given axis.
    ///
    /// Each element of the returned array is the minimum of the slice taken
    /// along axis. Returns `Err(ExtremaError::UndefinedOrder)` if NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn minval_along(&self, axis: Axis)
    -> Result<ArrayBase<OwnedRepr<T>, D::Smaller>, ExtremaError>;

    /// Returns the index of the maximum element in the array.
    ///
    /// Returns `Err(ExtremaError::UndefinedOrder)` if any NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// The index is returned in [`ndarray::Dimension::Pattern`] form, which matches the array's dimensionality.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn argmax(&self) -> Result<D::Pattern, ExtremaError>;

    /// Returns the index of the minimum element in the array.
    ///
    /// Returns `Err(ExtremaError::UndefinedOrder)` if any NaN values are encountered,
    /// or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn argmin(&self) -> Result<D::Pattern, ExtremaError>;

    /// Returns an array of indices of the maximum elements along the given axis.
    ///
    /// Each element in the returned array is the index (within the axis) of the
    /// maximum value of the corresponding subview. Returns `Err(ExtremaError::UndefinedOrder)`
    /// if NaN values are encountered, or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn argmax_along(
        &self,
        axis: Axis,
    ) -> Result<ArrayBase<OwnedRepr<usize>, D::Smaller>, ExtremaError>;

    /// Returns an array of indices of the minimum elements along the given axis.
    ///
    /// Each element in the returned array is the index (within the axis) of the
    /// minimum value of the corresponding subview. Returns `Err(ExtremaError::UndefinedOrder)`
    /// if NaN values are encountered, or `Err(ExtremaError::EmptyArray)` if the array is empty.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    /// * `Err(ExtremaError::UndefinedOrder)` if any element is NaN or otherwise incomparable.
    fn argmin_along(
        &self,
        axis: Axis,
    ) -> Result<ArrayBase<OwnedRepr<usize>, D::Smaller>, ExtremaError>;
}

#[cfg(feature = "ndarray")]
impl<T, S, D> ArrayExtrema<T, D> for ArrayBase<S, D>
where
    T: PartialOrd + Copy,
    S: Data<Elem = T>,
    D: Dimension + RemoveAxis,
{
    #[inline]
    fn maxval(&self) -> Result<T, ExtremaError> {
        let mut iter = self.iter();
        let &first = iter.next().ok_or(ExtremaError::EmptyArray)?;
        if first.partial_cmp(&first).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }
        let mut max_val = first;
        for &val in iter {
            match val.partial_cmp(&max_val) {
                Some(std::cmp::Ordering::Greater) => max_val = val,
                Some(_) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }
        }
        Ok(max_val)
    }

    #[inline]
    fn minval(&self) -> Result<T, ExtremaError> {
        let mut iter = self.iter();
        let &first = iter.next().ok_or(ExtremaError::EmptyArray)?;
        if first.partial_cmp(&first).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }
        let mut min_val = first;
        for &val in iter {
            match val.partial_cmp(&min_val) {
                Some(std::cmp::Ordering::Less) => min_val = val,
                Some(_) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }
        }
        Ok(min_val)
    }

    #[inline]
    fn minmax(&self) -> Result<(T, T), ExtremaError> {
        let mut iter = self.iter();
        let &first = iter.next().ok_or(ExtremaError::EmptyArray)?;
        if first.partial_cmp(&first).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }
        let mut min_val = first;
        let mut max_val = first;
        for &val in iter {
            match val.partial_cmp(&min_val) {
                Some(std::cmp::Ordering::Less) => min_val = val,
                Some(_) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }
            match val.partial_cmp(&max_val) {
                Some(std::cmp::Ordering::Greater) => max_val = val,
                Some(_) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }
        }
        Ok((min_val, max_val))
    }

    #[inline]
    fn maxval_along(
        &self,
        axis: Axis,
    ) -> Result<ArrayBase<OwnedRepr<T>, D::Smaller>, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let first = self.index_axis(axis, 0);
        for &val in &first {
            if val.partial_cmp(&val).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }
        }
        let mut result = first.to_owned();

        for i in 1..self.len_of(axis) {
            let lane = self.index_axis(axis, i);
            for (r, &v) in result.iter_mut().zip(lane.iter()) {
                match v.partial_cmp(r) {
                    Some(std::cmp::Ordering::Greater) => *r = v,
                    Some(_) => {}
                    None => return Err(ExtremaError::UndefinedOrder),
                }
            }
        }

        Ok(result)
    }

    #[inline]
    fn minval_along(
        &self,
        axis: Axis,
    ) -> Result<ArrayBase<OwnedRepr<T>, D::Smaller>, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let first = self.index_axis(axis, 0);
        for &val in &first {
            if val.partial_cmp(&val).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }
        }
        let mut result = first.to_owned();

        for i in 1..self.len_of(axis) {
            let lane = self.index_axis(axis, i);
            for (r, &v) in result.iter_mut().zip(lane.iter()) {
                match v.partial_cmp(r) {
                    Some(std::cmp::Ordering::Less) => *r = v,
                    Some(_) => {}
                    None => return Err(ExtremaError::UndefinedOrder),
                }
            }
        }

        Ok(result)
    }

    #[inline]
    fn argmax(&self) -> Result<D::Pattern, ExtremaError> {
        let mut iter = self.indexed_iter();
        let (first_idx, &first_val) = iter.next().ok_or(ExtremaError::EmptyArray)?;
        if first_val.partial_cmp(&first_val).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }
        let mut best_idx = first_idx;
        let mut best_val = first_val;
        for (idx, &val) in iter {
            match val.partial_cmp(&best_val) {
                Some(std::cmp::Ordering::Greater) => {
                    best_idx = idx;
                    best_val = val;
                }
                Some(_) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }
        }
        Ok(best_idx)
    }

    #[inline]
    fn argmin(&self) -> Result<D::Pattern, ExtremaError> {
        let mut iter = self.indexed_iter();
        let (first_idx, &first_val) = iter.next().ok_or(ExtremaError::EmptyArray)?;
        if first_val.partial_cmp(&first_val).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }
        let mut best_idx = first_idx;
        let mut best_val = first_val;
        for (idx, &val) in iter {
            match val.partial_cmp(&best_val) {
                Some(std::cmp::Ordering::Less) => {
                    best_idx = idx;
                    best_val = val;
                }
                Some(_) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }
        }
        Ok(best_idx)
    }

    #[inline]
    fn argmax_along(
        &self,
        axis: Axis,
    ) -> Result<ArrayBase<OwnedRepr<usize>, D::Smaller>, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let first = self.index_axis(axis, 0);
        for &val in &first {
            if val.partial_cmp(&val).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }
        }
        let mut best_vals = first.to_owned();
        let mut best_idxs = first.map(|_| 0usize);

        for i in 1..self.len_of(axis) {
            let lane = self.index_axis(axis, i);
            for ((bv, bi), &v) in best_vals
                .iter_mut()
                .zip(best_idxs.iter_mut())
                .zip(lane.iter())
            {
                match v.partial_cmp(bv) {
                    Some(std::cmp::Ordering::Greater) => {
                        *bv = v;
                        *bi = i;
                    }
                    Some(_) => {}
                    None => return Err(ExtremaError::UndefinedOrder),
                }
            }
        }

        Ok(best_idxs)
    }

    #[inline]
    fn argmin_along(
        &self,
        axis: Axis,
    ) -> Result<ArrayBase<OwnedRepr<usize>, D::Smaller>, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let first = self.index_axis(axis, 0);
        for &val in &first {
            if val.partial_cmp(&val).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }
        }
        let mut best_vals = first.to_owned();
        let mut best_idxs = first.map(|_| 0usize);

        for i in 1..self.len_of(axis) {
            let lane = self.index_axis(axis, i);
            for ((bv, bi), &v) in best_vals
                .iter_mut()
                .zip(best_idxs.iter_mut())
                .zip(lane.iter())
            {
                match v.partial_cmp(bv) {
                    Some(std::cmp::Ordering::Less) => {
                        *bv = v;
                        *bi = i;
                    }
                    Some(_) => {}
                    None => return Err(ExtremaError::UndefinedOrder),
                }
            }
        }

        Ok(best_idxs)
    }
}

/// Trait providing monotonicity checks for 1-D ndarray arrays.
#[cfg(feature = "ndarray")]
pub trait Sequence<T>
where
    T: PartialOrd + Copy,
{
    /// Returns true if the array is monotonically (non-strictly) increasing.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    fn is_monotonically_increasing(&self) -> Result<bool, ExtremaError>;

    /// Returns true if the array is monotonically (non-strictly) decreasing.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    fn is_monotonically_decreasing(&self) -> Result<bool, ExtremaError>;

    /// Returns true if the array is strictly increasing.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    fn is_strictly_increasing(&self) -> Result<bool, ExtremaError>;

    /// Returns true if the array is strictly decreasing.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    fn is_strictly_decreasing(&self) -> Result<bool, ExtremaError>;

    /// Returns true if the array is strictly monotonic.
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    fn is_strictly_monotonic(&self) -> Result<bool, ExtremaError>;

    /// Returns true if the array is monotonic (non-decreasing or non-increasing).
    ///
    /// # Errors
    /// * `Err(ExtremaError::EmptyArray)` if the array has no elements.
    fn is_monotonic(&self) -> Result<bool, ExtremaError>;
}

#[cfg(feature = "ndarray")]
impl<T, S> Sequence<T> for ArrayBase<S, Ix1>
where
    T: PartialOrd + Copy,
    S: Data<Elem = T>,
{
    #[inline]
    fn is_monotonically_increasing(&self) -> Result<bool, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let mut iter = self.iter().copied();
        let mut prev = iter.next().unwrap();

        if prev.partial_cmp(&prev).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }

        for curr in iter {
            if curr.partial_cmp(&curr).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }

            match curr.partial_cmp(&prev) {
                Some(std::cmp::Ordering::Less) => return Ok(false),
                Some(_) => {} // >= ok
                None => return Err(ExtremaError::UndefinedOrder),
            }

            prev = curr;
        }

        Ok(true)
    }

    #[inline]
    fn is_monotonically_decreasing(&self) -> Result<bool, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let mut iter = self.iter().copied();
        let mut prev = iter.next().unwrap();

        if prev.partial_cmp(&prev).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }

        for curr in iter {
            if curr.partial_cmp(&curr).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }

            match curr.partial_cmp(&prev) {
                Some(std::cmp::Ordering::Greater) => return Ok(false),
                Some(_) => {} // <= ok
                None => return Err(ExtremaError::UndefinedOrder),
            }

            prev = curr;
        }

        Ok(true)
    }

    #[inline]
    fn is_strictly_increasing(&self) -> Result<bool, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let mut iter = self.iter().copied();
        let mut prev = iter.next().unwrap();

        if prev.partial_cmp(&prev).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }

        for curr in iter {
            if curr.partial_cmp(&curr).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }

            match curr.partial_cmp(&prev) {
                Some(std::cmp::Ordering::Greater) => {} // required
                _ => return Ok(false),                  // <= means not strictly
            }

            prev = curr;
        }

        Ok(true)
    }

    #[inline]
    fn is_strictly_decreasing(&self) -> Result<bool, ExtremaError> {
        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let mut iter = self.iter().copied();
        let mut prev = iter.next().unwrap();

        if prev.partial_cmp(&prev).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }

        for curr in iter {
            if curr.partial_cmp(&curr).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }

            match curr.partial_cmp(&prev) {
                Some(std::cmp::Ordering::Less) => {} // required
                _ => return Ok(false),               // >= means not strictly
            }

            prev = curr;
        }

        Ok(true)
    }

    #[inline]
    fn is_strictly_monotonic(&self) -> Result<bool, ExtremaError> {
        use std::cmp::Ordering;

        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let mut iter = self.iter().copied();
        let mut prev = iter.next().unwrap();

        if prev.partial_cmp(&prev).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }

        let mut direction: Option<Ordering> = None;

        for curr in iter {
            if curr.partial_cmp(&curr).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }

            match curr.partial_cmp(&prev) {
                Some(Ordering::Greater) => {
                    if direction == Some(Ordering::Less) {
                        return Ok(false);
                    }
                    direction = Some(Ordering::Greater);
                }
                Some(Ordering::Less) => {
                    if direction == Some(Ordering::Greater) {
                        return Ok(false);
                    }
                    direction = Some(Ordering::Less);
                }
                Some(Ordering::Equal) => return Ok(false),
                None => return Err(ExtremaError::UndefinedOrder),
            }

            prev = curr;
        }

        Ok(true)
    }

    #[inline]
    fn is_monotonic(&self) -> Result<bool, ExtremaError> {
        use std::cmp::Ordering;

        if self.is_empty() {
            return Err(ExtremaError::EmptyArray);
        }

        let mut iter = self.iter().copied();
        let mut prev = iter.next().unwrap();

        if prev.partial_cmp(&prev).is_none() {
            return Err(ExtremaError::UndefinedOrder);
        }

        let mut seen_increase = false;
        let mut seen_decrease = false;

        for curr in iter {
            if curr.partial_cmp(&curr).is_none() {
                return Err(ExtremaError::UndefinedOrder);
            }

            match curr.partial_cmp(&prev) {
                Some(Ordering::Greater) => seen_increase = true,
                Some(Ordering::Less) => seen_decrease = true,
                Some(Ordering::Equal) => {}
                None => return Err(ExtremaError::UndefinedOrder),
            }

            if seen_increase && seen_decrease {
                return Ok(false);
            }

            prev = curr;
        }

        Ok(true)
    }
}

#[cfg(feature = "ndarray")]
pub trait Integrable {
    fn trapezoid(&self, x: &RVector) -> f64;

    /// Computes the integral using Simpson's rule.
    ///
    /// `x` must be sorted in strictly ascending order; spacing may be
    /// non-uniform. When the number of points is even, Simpson's 3/8 rule is
    /// applied to the last three intervals.
    ///
    /// # Panics
    /// Panics if `self` and `x` have different lengths.
    ///
    /// # Examples
    /// ```
    /// use ndarray::array;
    /// use planetes_ext::arrays::Integrable;
    ///
    /// let x = array![0.0, 1.0, 2.0];
    /// let y = array![0.0, 1.0, 8.0]; // y = x^3
    /// assert_eq!(y.simpson(&x), 4.0);
    /// ```
    fn simpson(&self, x: &RVector) -> f64;
}

/// Simpson's 1/3 rule over one panel of three points.
#[cfg(feature = "ndarray")]
#[inline]
fn simpson_panel(x: &[f64], y: &[f64]) -> f64 {
    let h0 = x[1] - x[0];
    let h1 = x[2] - x[1];
    let hsum = h0 + h1;
    hsum / 6.0
        * (y[0] * (2.0 - h1 / h0) + y[1] * (hsum * hsum / (h0 * h1)) + y[2] * (2.0 - h0 / h1))
}

/// Simpson's 3/8 rule over the last three intervals of four points.
#[cfg(feature = "ndarray")]
#[inline]
fn simpson_38_tail(x: &[f64], y: &[f64]) -> f64 {
    let h0 = x[1] - x[0];
    let h1 = x[2] - x[1];
    let h2 = x[3] - x[2];
    let d = h0 + h1 + h2;
    let d3 = d * d * d;
    let w0 = d * (3.0 * h0 * h0 + 2.0 * h0 * h1 - 2.0 * h0 * h2 - h1 * h1 + h2 * h2)
        / (12.0 * h0 * (h0 + h1));
    let w1 = (h0 + h1 - h2) * d3 / (12.0 * h0 * h1 * (h1 + h2));
    let w2 = (h1 + h2 - h0) * d3 / (12.0 * h1 * h2 * (h0 + h1));
    let w3 = d * (h0 * h0 - 2.0 * h0 * h2 - h1 * h1 + 2.0 * h1 * h2 + 3.0 * h2 * h2)
        / (12.0 * h2 * (h1 + h2));
    w0 * y[0] + w1 * y[1] + w2 * y[2] + w3 * y[3]
}

#[cfg(feature = "ndarray")]
impl Integrable for RVector {
    #[inline]
    fn trapezoid(&self, x: &RVector) -> f64 {
        assert_eq!(self.len(), x.len(), "Arrays must have the same length");
        let n = self.len();
        if n < 2 {
            return 0.0;
        }
        let ys = self.as_slice().expect("y array must be contiguous");
        let xs = x.as_slice().expect("x array must be contiguous");
        let mut sum = 0.0;
        for i in 0..n - 1 {
            sum += (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]);
        }
        sum * 0.5
    }

    #[inline]
    fn simpson(&self, x: &RVector) -> f64 {
        assert_eq!(self.len(), x.len(), "Arrays must have the same length");
        let n = self.len();
        if n < 2 {
            return 0.0;
        }
        let ys = self.as_slice().expect("y array must be contiguous");
        let xs = x.as_slice().expect("x array must be contiguous");

        if n == 2 {
            return (ys[0] + ys[1]) * (xs[1] - xs[0]) * 0.5;
        }

        let panels = xs.windows(3).step_by(2).zip(ys.windows(3).step_by(2));
        let mut sum = 0.0;
        if n % 2 == 1 {
            for (xp, yp) in panels {
                sum += simpson_panel(xp, yp);
            }
        } else {
            // Leave the last three intervals for Simpson's 3/8 rule.
            for (xp, yp) in panels.take((n - 4) / 2) {
                sum += simpson_panel(xp, yp);
            }
            sum += simpson_38_tail(&xs[n - 4..], &ys[n - 4..]);
        }
        sum
    }
}

#[cfg(feature = "ndarray")]
pub trait AsRealSlice {
    /// Returns a reference to the underlying real slice, assuming it is contiguous (standard layout).
    fn as_real_slice(&self) -> &[f64];
}

#[cfg(feature = "ndarray")]
impl<S> AsRealSlice for ArrayBase<S, Ix1>
where
    S: Data<Elem = f64>,
{
    #[inline]
    fn as_real_slice(&self) -> &[f64] {
        self.as_slice().expect("1-D Array assumed contiguous.")
    }
}

/// Returns the index of the largest element in a sorted slice that is
/// less than or equal to the given value.
///
/// # Arguments
/// * `val` - The target value to compare against.
/// * `array` - A slice of `f64` values. Must be sorted in non-decreasing order.
///
/// # Returns
/// * `Some(index)` if an element exists in `array` such that:
///   - `array[index] <= val`
///   - and `array[index + 1] > val` (or `index` is the last valid element).
/// * `None` if:
///   - the slice is empty
///   - `val` is smaller than the first element
///   - `val` is greater than or equal to the last element
///
/// # Complexity
/// Runs in O(log n) time using binary search via `partition_point`.
///
/// # Example
/// ```
/// use planetes_ext::arrays::find_index_le;
///
/// let arr = [1.0, 2.5, 4.0, 7.0];
/// assert_eq!(find_index_le(3.0, &arr), Some(1)); // arr[1] = 2.5
/// assert_eq!(find_index_le(1.0, &arr), Some(0));
/// assert_eq!(find_index_le(7.0, &arr), None);
/// assert_eq!(find_index_le(0.5, &arr), None);
/// ```
#[must_use]
#[inline]
pub fn find_index_le(val: f64, array: &[f64]) -> Option<usize> {
    if array.is_empty() || val < array[0] || val >= array[array.len() - 1] {
        return None;
    }
    let idx = array.partition_point(|&x| x <= val);
    if idx > 0 { Some(idx - 1) } else { None }
}

/// Returns the index of the smallest element in a sorted slice that is
/// greater than or equal to the given value.
///
/// # Arguments
/// * `val` - The target value to compare against.
/// * `array` - A slice of `f64` values. Must be sorted in non-decreasing order.
///
/// # Returns
/// * `Some(index)` if an element exists in `array` such that:
///   - `array[index] >= val`
///   - and `array[index - 1] < val` (or `index` is the first valid element).
/// * `None` if:
///   - the slice is empty
///   - `val` is smaller than or equal to the first element
///   - `val` is greater than the last element
///
/// # Complexity
/// Runs in O(log n) time using binary search via `partition_point`.
///
/// # Example
/// ```
/// use planetes_ext::arrays::find_index_ge;
///
/// let arr = [1.0, 2.5, 4.0, 7.0];
/// assert_eq!(find_index_ge(3.0, &arr), Some(2)); // arr[2] = 4.0
/// assert_eq!(find_index_ge(2.5, &arr), Some(1));
/// assert_eq!(find_index_ge(0.5, &arr), None);
/// assert_eq!(find_index_ge(8.0, &arr), None);
/// ```
#[must_use]
#[inline]
pub fn find_index_ge(val: f64, array: &[f64]) -> Option<usize> {
    if array.is_empty() || val > array[array.len() - 1] || val <= array[0] {
        return None;
    }
    let idx = array.partition_point(|&x| x < val);
    if idx < array.len() { Some(idx) } else { None }
}

/// Returns the index of the first element in a sorted slice that is
/// **greater than or equal to** `val`.
///
/// This is equivalent to [`find_index_ge`] but clamps the result to valid indices.
/// If `val` is less than or equal to the first element, returns `0`.
/// If `val` is greater than or equal to the last element, returns `array.len()`.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::lower_bound_index;
///
/// let arr = [1.0, 3.0, 5.0, 7.0];
///
/// // Insert before any elements ≥ 4.0 → index 2
/// assert_eq!(lower_bound_index(4.0, &arr), 2);
///
/// // Value below first → index 0
/// assert_eq!(lower_bound_index(0.5, &arr), 0);
///
/// // Value above last → index len = 4
/// assert_eq!(lower_bound_index(10.0, &arr), arr.len());
/// ```
/// # See Also
/// [`upper_bound_index`], [`find_index_ge`]
#[must_use]
#[inline]
pub fn lower_bound_index(val: f64, array: &[f64]) -> usize {
    if array.is_empty() {
        return 0;
    }

    if val <= array[0] {
        return 0;
    }

    if val >= array[array.len() - 1] {
        return array.len();
    }

    array.partition_point(|&x| x < val)
}

/// Returns the index of the **last element ≤ `val`** in a sorted slice.
///
/// This behaves similarly to [`find_index_le`] but clamps the result to valid indices.
/// If `val` is less than the first element, returns `0`.
/// If `val` is greater than or equal to the last element, returns `array.len() - 1`.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::upper_bound_index;
/// let arr = [1.0, 3.0, 5.0, 7.0];
///
/// // Largest element ≤ 4.0 is 3.0 at index 1
/// assert_eq!(upper_bound_index(4.0, &arr), 1);
///
/// // Value below first → clamp to 0
/// assert_eq!(upper_bound_index(0.5, &arr), 0);
///
/// // Value above last → clamp to last index = 3
/// assert_eq!(upper_bound_index(10.0, &arr), arr.len() - 1);
/// ```
/// # See Also
/// [`lower_bound_index`], [`find_index_le`]
#[must_use]
#[inline]
pub fn upper_bound_index(val: f64, array: &[f64]) -> usize {
    if array.is_empty() {
        return 0;
    }

    if val < array[0] {
        return 0;
    }

    if val >= array[array.len() - 1] {
        return array.len() - 1;
    }

    array.partition_point(|&x| x <= val) - 1
}

/// Scaling factor converting median absolute deviation to Gaussian standard
/// deviation, $1 / \Phi^{-1}(3/4)$.
pub const MAD_TO_STD: f64 = 1.482_602_218_505_602;

/// Neumaier compensated floating-point accumulator.
///
/// Tracks a running round-off correction so small terms are preserved when
/// added to a larger partial sum or when opposite-sign terms cancel.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::CompensatedSum;
///
/// let mut acc = CompensatedSum::new();
/// acc.add(1.0);
/// acc.add(1e100);
/// acc.add(1.0);
/// acc.add(-1e100);
/// assert_eq!(acc.total(), 2.0);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    /// Creates an accumulator initialized to zero.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            correction: 0.0,
        }
    }

    /// Adds `value` to the running sum.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    /// Returns the compensated total.
    #[must_use]
    #[inline]
    pub const fn total(self) -> f64 {
        self.sum + self.correction
    }
}

impl FromIterator<f64> for CompensatedSum {
    #[inline]
    fn from_iter<I: IntoIterator<Item = f64>>(iter: I) -> Self {
        let mut acc = Self::new();
        for value in iter {
            acc.add(value);
        }
        acc
    }
}

/// Returns the median of `values` by partitioning the slice in place.
///
/// Returns `None` if `values` is empty. The slice elements are reordered in
/// place without allocating.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::median_in_place;
///
/// let mut odd = [3.0, 1.0, 2.0];
/// assert_eq!(median_in_place(&mut odd), Some(2.0));
///
/// let mut even = [4.0, 1.0, 3.0, 2.0];
/// assert_eq!(median_in_place(&mut even), Some(2.5));
/// assert_eq!(median_in_place(&mut []), None);
/// ```
#[must_use]
#[inline]
pub fn median_in_place(values: &mut [f64]) -> Option<f64> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    let mid = n / 2;
    let (left, hi, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    if n.is_multiple_of(2) {
        let lo = left.iter().copied().max_by(f64::total_cmp)?;
        Some(lo.midpoint(*hi))
    } else {
        Some(*hi)
    }
}

/// Returns the median of `values`, or `None` if empty.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::median;
///
/// assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
/// assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
/// assert_eq!(median(&[]), None);
/// ```
#[must_use]
#[inline]
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut scratch = values.to_vec();
    median_in_place(&mut scratch)
}

/// Returns the Gaussian-equivalent standard deviation estimated from the
/// median absolute deviation,
/// $\hat{\sigma} = 1.482602218505602 \times \operatorname{median}(|x_{i} - \operatorname{median}(x)|)$,
/// or `None` if `values` is empty.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::mad_std;
///
/// let est = mad_std(&[-1.0, 0.0, 1.0, 100.0]).unwrap();
/// assert!((est - 1.482_602_218_505_602).abs() < 1e-12);
/// assert_eq!(mad_std(&[]), None);
/// ```
#[must_use]
#[inline]
pub fn mad_std(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut scratch = values.to_vec();
    let med = median_in_place(&mut scratch)?;
    for value in &mut scratch {
        *value = (*value - med).abs();
    }
    median_in_place(&mut scratch).map(|mad| MAD_TO_STD * mad)
}

/// Returns the root-mean-square $\sqrt{\frac{1}{N} \sum_{i} x_{i}^{2}}$ of
/// `values` using [`CompensatedSum`], or `None` if empty.
///
/// # Examples
/// ```
/// use planetes_ext::arrays::rms;
///
/// assert_eq!(rms(&[3.0, -4.0, 0.0, 5.0]), Some(3.535_533_905_932_737_8));
/// assert_eq!(rms(&[]), None);
/// ```
#[must_use]
#[inline]
#[allow(clippy::cast_precision_loss)]
pub fn rms(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sum_sq = CompensatedSum::new();
    for &value in values {
        sum_sq.add(value * value);
    }
    Some((sum_sq.total() / values.len() as f64).sqrt())
}
