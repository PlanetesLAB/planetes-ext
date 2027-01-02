#![allow(clippy::cast_precision_loss)]
#![allow(clippy::float_cmp)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::too_many_lines)]

mod arrays;
mod interp;
#[cfg(feature = "ndarray")]
mod linalg;
mod physics;
#[cfg(feature = "time")]
mod progress;
#[cfg(feature = "ndarray")]
mod quadrature;
mod special;
mod text;
mod time;
mod types;
