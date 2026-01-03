//! Neural network module for 1DCNN
//!
//! This module provides:
//! - Dir1DCNN model implementation
//! - Custom layer definitions
//! - Activation functions

mod conv1d_model;
mod layers;

pub use conv1d_model::{angle_error, cosine_loss, create_var_builder, min_angle_error, Dir1DCNN, ModelConfig};
pub use layers::{AdaptiveAvgPool1d, Conv1dBlock};
