//! Shared data type definitions for the TPC reconstruction pipeline.
//!
//! This module defines common data structures used throughout the project,
//! ensuring consistent data representation between skeleton extraction
//! and DGCNN processing stages.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Raw event data from TPC detector.
///
/// Contains the diffusion coordinates and optional original coordinates
/// for a single event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawEventData {
    /// X diffusion coordinates (continuous values)
    pub diff_x: Vec<f64>,
    /// Y diffusion coordinates (continuous values)
    pub diff_y: Vec<f64>,
    /// Z diffusion coordinates (continuous values)
    pub diff_z: Vec<f64>,
    /// Point counts/weights for each coordinate
    pub n: Vec<usize>,
    /// Optional original X coordinates (start, end)
    pub x: Option<Vec<f64>>,
    /// Optional original Y coordinates (start, end)
    pub y: Option<Vec<f64>>,
    /// Optional original Z coordinates (start, end)
    pub z: Option<Vec<f64>>,
}

/// Event data for DGCNN training/inference.
///
/// Contains extracted head points and direction for a single track.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventData {
    /// Event ID
    pub event_id: i64,
    /// Track ID
    pub track_id: i64,
    /// Head points (voxel coordinates near track start)
    pub head_points: Vec<[f64; 3]>,
    /// True direction vector (unit vector)
    pub direction: [f64; 3],
    /// Additional features (optional)
    pub features: Option<Vec<Vec<f64>>>,
}

/// Skeleton extraction result data.
///
/// Contains voxelized coordinates, hop distances, and skeleton points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkeletonData {
    /// Event ID
    pub event_id: i64,
    /// Track ID
    pub track_id: i64,
    /// Voxel coordinates as (N, 3) array
    #[serde(with = "array2_serde")]
    pub voxel_coords: Array2<f64>,
    /// BFS hop distances from starting voxel
    pub bfs_hops: Vec<usize>,
    /// Skeleton points as (M, 3) array
    #[serde(with = "array2_serde")]
    pub skeleton_points: Array2<f64>,
    /// SVD-computed direction (optional)
    pub svd_direction: Option<[f64; 3]>,
    /// Point counts per voxel
    pub voxel_counts: Vec<usize>,
    /// Optional original X coordinates (start, end)
    pub true_x: Option<Vec<f64>>,
    /// Optional original Y coordinates (start, end)
    pub true_y: Option<Vec<f64>>,
    /// Optional original Z coordinates (start, end)
    pub true_z: Option<Vec<f64>>,
}

impl SkeletonData {
    /// Returns the number of voxels in this skeleton.
    #[inline]
    pub fn num_voxels(&self) -> usize {
        self.voxel_coords.nrows()
    }

    /// Returns the number of skeleton points.
    #[inline]
    pub fn num_skeleton_points(&self) -> usize {
        self.skeleton_points.nrows()
    }

    /// Computes the true direction label from original coordinates.
    ///
    /// Returns `None` if original coordinates are not available or invalid.
    ///
    /// # Returns
    ///
    /// Normalized direction vector (dx, dy, dz) pointing from end to start.
    pub fn compute_direction_label(&self) -> Option<[f64; 3]> {
        let x = self.true_x.as_ref()?;
        let y = self.true_y.as_ref()?;
        let z = self.true_z.as_ref()?;

        if x.len() < 2 || y.len() < 2 || z.len() < 2 {
            return None;
        }

        // Direction from end (index 1) to start (index 0)
        let dx = x[0] - x[1];
        let dy = y[0] - y[1];
        let dz = z[0] - z[1];

        // Normalize
        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
        if norm < 1e-12 {
            return None;
        }

        Some([dx / norm, dy / norm, dz / norm])
    }

    /// Gets skeleton points as a vector of (x, y, z) tuples.
    ///
    /// Points are returned in reverse order (from head to tail).
    pub fn get_skeleton_points_reversed(&self) -> Vec<(f64, f64, f64)> {
        let n = self.skeleton_points.nrows();
        (0..n)
            .rev()
            .map(|i| {
                (
                    self.skeleton_points[[i, 0]],
                    self.skeleton_points[[i, 1]],
                    self.skeleton_points[[i, 2]],
                )
            })
            .collect()
    }

    /// Computes arc length along the skeleton.
    ///
    /// Returns cumulative distances from the first skeleton point.
    pub fn compute_arc_lengths(&self) -> Vec<f64> {
        let points = self.get_skeleton_points_reversed();
        if points.is_empty() {
            return vec![];
        }

        let mut s = vec![0.0];
        for i in 1..points.len() {
            let (x0, y0, z0) = points[i - 1];
            let (x1, y1, z1) = points[i];
            let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2) + (z1 - z0).powi(2)).sqrt();
            s.push(s[i - 1] + dist);
        }
        s
    }
}

/// DGCNN prediction result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionResult {
    /// Event ID
    pub event_id: i64,
    /// Track ID
    pub track_id: i64,
    /// Predicted direction (unit vector)
    pub predicted_direction: [f64; 3],
    /// True direction (if available)
    pub true_direction: Option<[f64; 3]>,
    /// Angular error in degrees (if true direction available)
    pub angular_error: Option<f64>,
    /// Confidence score (optional)
    pub confidence: Option<f64>,
}

impl PredictionResult {
    /// Computes angular error between predicted and true directions.
    ///
    /// # Arguments
    ///
    /// * `pred` - Predicted direction vector
    /// * `true_dir` - True direction vector
    ///
    /// # Returns
    ///
    /// Angular error in degrees.
    pub fn compute_angular_error(pred: &[f64; 3], true_dir: &[f64; 3]) -> f64 {
        // Normalize both vectors
        let pred_norm = (pred[0].powi(2) + pred[1].powi(2) + pred[2].powi(2)).sqrt();
        let true_norm = (true_dir[0].powi(2) + true_dir[1].powi(2) + true_dir[2].powi(2)).sqrt();

        if pred_norm < 1e-12 || true_norm < 1e-12 {
            return 180.0;
        }

        let pred_n = [pred[0] / pred_norm, pred[1] / pred_norm, pred[2] / pred_norm];
        let true_n = [
            true_dir[0] / true_norm,
            true_dir[1] / true_norm,
            true_dir[2] / true_norm,
        ];

        // Dot product
        let dot = pred_n[0] * true_n[0] + pred_n[1] * true_n[1] + pred_n[2] * true_n[2];
        let cos_angle = dot.clamp(-1.0, 1.0);
        cos_angle.acos().to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_direction_label() {
        let data = SkeletonData {
            event_id: 0,
            track_id: 0,
            voxel_coords: arr2(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            bfs_hops: vec![0, 1, 2],
            skeleton_points: arr2(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            svd_direction: None,
            voxel_counts: vec![1, 1, 1],
            true_x: Some(vec![0.0, 3.0]),
            true_y: Some(vec![0.0, 0.0]),
            true_z: Some(vec![0.0, 0.0]),
        };

        let label = data.compute_direction_label().unwrap();
        assert!((label[0] - (-1.0)).abs() < 1e-10);
        assert!(label[1].abs() < 1e-10);
        assert!(label[2].abs() < 1e-10);
    }

    #[test]
    fn test_angular_error() {
        let pred = [1.0, 0.0, 0.0];
        let true_dir = [1.0, 0.0, 0.0];
        let error = PredictionResult::compute_angular_error(&pred, &true_dir);
        assert!(error < 1e-10);

        let pred2 = [1.0, 0.0, 0.0];
        let true_dir2 = [-1.0, 0.0, 0.0];
        let error2 = PredictionResult::compute_angular_error(&pred2, &true_dir2);
        assert!((error2 - 180.0).abs() < 1e-10);
    }
}

/// Custom serde module for Array2<f64>
mod array2_serde {
    use ndarray::Array2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Array2Wrapper {
        shape: (usize, usize),
        data: Vec<f64>,
    }

    pub fn serialize<S>(array: &Array2<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let shape = (array.nrows(), array.ncols());
        let data: Vec<f64> = array.iter().copied().collect();
        let wrapper = Array2Wrapper { shape, data };
        wrapper.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Array2<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wrapper = Array2Wrapper::deserialize(deserializer)?;
        Array2::from_shape_vec(wrapper.shape, wrapper.data).map_err(serde::de::Error::custom)
    }
}
