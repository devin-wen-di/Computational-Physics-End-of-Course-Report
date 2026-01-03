//! Path constants and helpers for the TPC reconstruction pipeline.
//!
//! This module provides standardized paths for data directories
//! across the project.

use std::path::PathBuf;

/// Project path configuration.
#[derive(Debug, Clone)]
pub struct ProjectPaths {
    /// Root directory of the project
    pub root: PathBuf,
    /// Raw data directory
    pub raw_data: PathBuf,
    /// Interim data directory (skeleton output)
    pub interim_data: PathBuf,
    /// Processed data directory (DGCNN output)
    pub processed_data: PathBuf,
    /// Models directory
    pub models: PathBuf,
    /// Results directory
    pub results: PathBuf,
}

impl ProjectPaths {
    /// Creates a new `ProjectPaths` from a root directory.
    ///
    /// # Arguments
    ///
    /// * `root` - Root directory of the project
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let paths = ProjectPaths::new("/home/user/TPCreco");
    /// ```
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root: PathBuf = root.into();
        Self {
            raw_data: root.join("data/raw"),
            interim_data: root.join("data/interim"),
            processed_data: root.join("data/processed"),
            models: root.join("models"),
            results: root.join("results"),
            root,
        }
    }

    /// Returns the skeleton output directory for a specific dataset.
    ///
    /// # Arguments
    ///
    /// * `dataset_name` - Name of the dataset (e.g., "20data")
    pub fn skeleton_output(&self, dataset_name: &str) -> PathBuf {
        self.interim_data.join("skeleton").join(dataset_name)
    }

    /// Returns the DGCNN output directory for a specific dataset.
    ///
    /// # Arguments
    ///
    /// * `dataset_name` - Name of the dataset (e.g., "20data")
    pub fn dgcnn_output(&self, dataset_name: &str) -> PathBuf {
        self.processed_data.join("dgcnn").join(dataset_name)
    }

    /// Returns the model save path for a specific energy.
    ///
    /// # Arguments
    ///
    /// * `energy_kev` - Energy in KeV
    /// * `version` - Model version string
    pub fn model_path(&self, energy_kev: u32, version: &str) -> PathBuf {
        self.models
            .join(format!("DGCNN_best_{energy_kev}keV_{version}.pt"))
    }
}

/// Returns the default project paths for this installation.
///
/// This assumes the project is located at `/home/di_wen/work/rust_projects/TPCreco`.
pub fn default_paths() -> ProjectPaths {
    ProjectPaths::new("/home/di_wen/work/rust_projects/TPCreco")
}

/// Default energy levels for processing.
pub const DEFAULT_ENERGIES: &[u32] = &[200, 250, 500, 1000, 1250, 1500, 1750, 2000];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_project_paths() {
        let paths = ProjectPaths::new("/test/root");
        assert_eq!(paths.raw_data, PathBuf::from("/test/root/data/raw"));
        assert_eq!(
            paths.skeleton_output("20data"),
            PathBuf::from("/test/root/data/interim/skeleton/20data")
        );
    }
}
