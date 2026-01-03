//! Core SVD algorithm module
//!
//! Implements weighted PCA/SVD for direction prediction.

mod config;
mod predictor;
mod svd_core;

pub use config::{RadiusRange, SvdConfig};
pub use predictor::{SvdPredictor, TrackPrediction};
pub use svd_core::{weighted_pca, PcaResult};
