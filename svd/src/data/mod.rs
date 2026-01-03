//! Data module for SVD algorithm
//!
//! Handles loading skeleton data and diff point clouds.

mod dataset;
mod loader;

pub use dataset::{SvdDataset, TrackData};
pub use loader::load_skeleton_data;
