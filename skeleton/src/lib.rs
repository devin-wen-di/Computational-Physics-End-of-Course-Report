//! Skeleton extraction library for TPC event data.
//!
//! This crate provides a complete pipeline for extracting skeletons from
//! diffusion coordinates in TPC (Time Projection Chamber) event data.
//!
//! # Overview
//!
//! The skeleton extraction process consists of the following steps:
//! 1. **Voxelization**: Convert continuous diffusion coordinates to discrete voxels
//! 2. **KNN Graph Construction**: Build a K-nearest neighbors graph from voxels
//! 3. **BFS Traversal**: Compute hop distances from the highest-weight voxel
//! 4. **Weighted Centroid Extraction**: Calculate skeleton points as weighted centroids per hop
//!
//! # Example
//!
//! ```rust,ignore
//! use skeleton::{run_skeleton_extraction, SkeletonConfig};
//!
//! let config = SkeletonConfig::default();
//! run_skeleton_extraction(&config)?;
//! ```

mod core;
mod io;
mod knn;
mod voxelize;

pub use core::{process_event, run_skeleton_extraction, SkeletonConfig};
pub use io::{list_input_files, load_events, save_results, EventRecord, EventResult};
pub use knn::{compute_hops, skeleton_weighted_centroids};
pub use voxelize::{voxelize, VoxelData};
