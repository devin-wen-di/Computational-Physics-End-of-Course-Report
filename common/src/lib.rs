//! Common utilities and data types for TPC reconstruction pipeline.
//!
//! This crate provides shared functionality across the TPC reconstruction
//! project, including:
//!
//! - Data structures for events and results
//! - I/O utilities for pickle file handling
//! - Configuration management
//! - Path constants and helpers
//!
//! # Example
//!
//! ```rust,ignore
//! use common::{EventData, SkeletonData, load_skeleton_pickle};
//!
//! let data = load_skeleton_pickle("/path/to/file.pkl")?;
//! ```

pub mod config;
pub mod data_types;
pub mod io_utils;
pub mod paths;

pub use config::ProjectConfig;
pub use data_types::{EventData, SkeletonData};
pub use io_utils::{load_skeleton_pickle, save_pickle};
pub use paths::{default_paths, ProjectPaths};
