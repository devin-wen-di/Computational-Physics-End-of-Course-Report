//! Training module for 1DCNN
//!
//! This module provides:
//! - Training loop with early stopping
//! - Hyperparameter configuration
//! - Grid search for hyperparameter optimization

mod hyperparams;
mod mesh_search;
mod trainer;

pub use hyperparams::HyperParams;
pub use mesh_search::{GridSearchConfig, GridSearchResult, MeshOptimizer};
pub use trainer::{EpochResult, TrainConfig, Trainer};
