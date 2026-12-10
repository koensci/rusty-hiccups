//! Core library for `rusty-hiccups`: sparse banded Hi-C/Micro-C storage,
//! `.mcool`/`.pairs.gz` I/O, expected curves, rolling 2D Juicer HiCCUPS kernels,
//! exact Poisson upper-tail BH-FDR statistics, and centroid clustering.

pub mod caller;
pub mod cluster;
pub mod expected;
pub mod io;
pub mod kernels;
pub mod matrix;
pub mod stats;
