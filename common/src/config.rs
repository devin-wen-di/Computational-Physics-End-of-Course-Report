//! Configuration management for TPC reconstruction pipeline.
//!
//! This module provides configuration structures and serialization
//! for storing and loading run parameters.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Project-wide configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectConfig {
    /// Version tag for this configuration
    pub version_tag: String,
    /// Timestamp of when config was created
    pub timestamp: String,
    /// Energy levels to process
    pub energies: Vec<u32>,
    /// Random seed
    pub seed: u64,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            version_tag: "v1".to_string(),
            timestamp: chrono_timestamp(),
            energies: vec![250, 500, 1000, 1250, 1500, 1750, 2000],
            seed: 42,
        }
    }
}

impl ProjectConfig {
    /// Creates a new configuration with given parameters.
    pub fn new(version_tag: &str, energies: Vec<u32>, seed: u64) -> Self {
        Self {
            version_tag: version_tag.to_string(),
            timestamp: chrono_timestamp(),
            energies,
            seed,
        }
    }

    /// Saves configuration to a JSON file.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to save the config file
    ///
    /// # Returns
    ///
    /// * `Ok(())` - Successfully saved
    /// * `Err` - If file cannot be written
    pub fn save(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, json).with_context(|| format!("Failed to save config to {path:?}"))
    }

    /// Loads configuration from a JSON file.
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the config file
    ///
    /// # Returns
    ///
    /// * `Ok(ProjectConfig)` - Successfully loaded
    /// * `Err` - If file cannot be read or parsed
    pub fn load(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config from {path:?}"))?;
        serde_json::from_str(&json).with_context(|| format!("Failed to parse config from {path:?}"))
    }
}

/// SVD results for sphere parameters per energy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvdParams {
    /// Sphere radius in mm
    pub radius_mm: f64,
    /// Mean arc length to sphere center
    pub mean_s_closest_mm: f64,
}

/// Loads SVD parameters from a dictionary or defaults.
///
/// # Arguments
///
/// * `energy_kev` - Energy level in KeV
///
/// # Returns
///
/// Default SVD parameters for the energy level.
pub fn get_default_svd_params(energy_kev: u32) -> SvdParams {
    // Default parameters based on typical values
    // These should ideally be loaded from an external file
    match energy_kev {
        200 => SvdParams {
            radius_mm: 3.0,
            mean_s_closest_mm: 1.5,
        },
        250 => SvdParams {
            radius_mm: 4.0,
            mean_s_closest_mm: 2.0,
        },
        500 => SvdParams {
            radius_mm: 6.0,
            mean_s_closest_mm: 3.0,
        },
        1000 => SvdParams {
            radius_mm: 10.0,
            mean_s_closest_mm: 5.0,
        },
        1250 => SvdParams {
            radius_mm: 12.0,
            mean_s_closest_mm: 6.0,
        },
        1500 => SvdParams {
            radius_mm: 14.0,
            mean_s_closest_mm: 7.0,
        },
        1750 => SvdParams {
            radius_mm: 16.0,
            mean_s_closest_mm: 8.0,
        },
        2000 => SvdParams {
            radius_mm: 18.0,
            mean_s_closest_mm: 9.0,
        },
        _ => SvdParams {
            radius_mm: 10.0,
            mean_s_closest_mm: 5.0,
        },
    }
}

/// Generates a timestamp string.
fn chrono_timestamp() -> String {
    // Simple timestamp without external dependency
    use std::time::{SystemTime, UNIX_EPOCH};
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}", duration.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = ProjectConfig::default();
        assert_eq!(config.version_tag, "v1");
        assert!(!config.energies.is_empty());
    }

    #[test]
    fn test_svd_params() {
        let params = get_default_svd_params(1000);
        assert!(params.radius_mm > 0.0);
        assert!(params.mean_s_closest_mm > 0.0);
    }
}
