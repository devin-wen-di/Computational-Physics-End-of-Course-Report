//! SVD-based Direction Prediction for TPC Reconstruction
//!
//! This crate implements SVD (Singular Value Decomposition) based direction
//! prediction as a traditional (non-neural-network) baseline algorithm.
//!
//! # Algorithm Overview
//!
//! 1. **Head Position Estimation**: Find the skeleton point closest to the true
//!    head position, compute the mean arc-length across all tracks.
//!
//! 2. **Direction Prediction**: For each track:
//!    - Use the skeleton point at mean arc-length as the sphere center
//!    - Select diff points within radius r from the center
//!    - Perform weighted PCA/SVD on the selected points
//!    - The first principal component is the predicted direction
//!
//! # Modules
//!
//! - [`data`]: Data loading and preprocessing
//! - [`algorithm`]: Core SVD algorithm implementation
//! - [`inference`]: Prediction and evaluation

pub mod algorithm;
pub mod data;
pub mod inference;

// Re-export main types
pub use algorithm::{SvdConfig, SvdPredictor};
pub use data::SvdDataset;
pub use inference::{Evaluator, EvaluationResult};
