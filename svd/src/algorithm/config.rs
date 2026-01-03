//! SVD configuration

use serde::{Deserialize, Serialize};

/// Configuration for SVD-based direction prediction
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvdConfig {
    /// Radius for selecting points around sphere center (mm)
    pub radius: f64,
    /// Mean arc-length for head estimation (computed from data if None)
    pub mean_s: Option<f64>,
}

impl Default for SvdConfig {
    fn default() -> Self {
        Self {
            radius: 8.0,
            mean_s: None,
        }
    }
}

impl SvdConfig {
    /// Create config with specific radius
    pub fn with_radius(radius: f64) -> Self {
        Self {
            radius,
            mean_s: None,
        }
    }

    /// Set mean arc-length
    pub fn with_mean_s(mut self, mean_s: f64) -> Self {
        self.mean_s = Some(mean_s);
        self
    }
}

/// Range of radii for grid search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiusRange {
    /// Start radius (mm)
    pub start: f64,
    /// End radius (mm)
    pub end: f64,
    /// Step size (mm)
    pub step: f64,
}

impl Default for RadiusRange {
    fn default() -> Self {
        Self {
            start: 3.0,
            end: 15.0,
            step: 1.0,
        }
    }
}

impl RadiusRange {
    /// Generate list of radii
    pub fn to_vec(&self) -> Vec<f64> {
        let mut radii = Vec::new();
        let mut r = self.start;
        while r <= self.end + 1e-10 {
            radii.push(r);
            r += self.step;
        }
        radii
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radius_range() {
        let range = RadiusRange {
            start: 3.0,
            end: 6.0,
            step: 1.0,
        };
        let radii = range.to_vec();
        assert_eq!(radii, vec![3.0, 4.0, 5.0, 6.0]);
    }
}
