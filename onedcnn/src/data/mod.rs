//! Data handling module for 1DCNN
//!
//! This module provides:
//! - Data loading from skeleton pickle files
//! - Skeleton interpolation and preprocessing
//! - Dataset and DataLoader implementations

mod dataset;
mod loader;
mod preprocessor;

pub use dataset::{OneDCNNDataset, Sample};
pub use loader::DataLoader;
pub use preprocessor::{uniform_interpolate_skeleton, InterpolationResult};
