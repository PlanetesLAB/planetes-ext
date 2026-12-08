#![doc(
    html_root_url = "https://docs.planeteslab.org/planetes-ext/",
    html_logo_url = "https://raw.githubusercontent.com/PlanetesLAB/release-workflows/refs/heads/main/rustdoc-logo.jpg"
)]
#![allow(clippy::many_single_char_names)]

pub mod arrays;
pub mod interp;
pub mod io;
#[cfg(feature = "ndarray")]
pub mod linalg;
pub mod physics;
#[cfg(feature = "time")]
pub mod progress;
#[cfg(feature = "ndarray")]
pub mod quadrature;
pub mod release;
pub mod special;
pub mod text;
pub mod time;
pub mod types;
