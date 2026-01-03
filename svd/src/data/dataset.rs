//! Dataset structures for SVD algorithm

use serde::{Deserialize, Serialize};
use std::path::Path;

use super::load_skeleton_data;
use anyhow::Result;

/// Data for a single track
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackData {
    /// Event ID
    pub event_id: i64,
    /// Track ID within event
    pub track_id: i64,
    /// True head position [x, y, z]
    pub true_head: [f64; 3],
    /// True direction (unit vector) [dx, dy, dz]
    pub true_direction: [f64; 3],
    /// Skeleton points (ordered from tail to head)
    pub skeleton_points: Vec<[f64; 3]>,
    /// Diff point cloud
    pub diff_points: Vec<[f64; 3]>,
    /// Weights for each diff point
    pub weights: Vec<f64>,
}

impl TrackData {
    /// Compute arc-length array for skeleton
    pub fn compute_arc_lengths(&self) -> Vec<f64> {
        let n = self.skeleton_points.len();
        if n == 0 {
            return vec![];
        }

        let mut s = vec![0.0];
        for i in 1..n {
            let p0 = &self.skeleton_points[i - 1];
            let p1 = &self.skeleton_points[i];
            let ds = ((p1[0] - p0[0]).powi(2)
                + (p1[1] - p0[1]).powi(2)
                + (p1[2] - p0[2]).powi(2))
            .sqrt();
            s.push(s[i - 1] + ds);
        }
        s
    }

    /// Find the skeleton point closest to true head
    pub fn find_closest_to_head(&self) -> (usize, f64) {
        let s = self.compute_arc_lengths();

        let mut min_dist = f64::INFINITY;
        let mut min_idx = 0;

        for (i, pt) in self.skeleton_points.iter().enumerate() {
            let dist = ((pt[0] - self.true_head[0]).powi(2)
                + (pt[1] - self.true_head[1]).powi(2)
                + (pt[2] - self.true_head[2]).powi(2))
            .sqrt();

            if dist < min_dist {
                min_dist = dist;
                min_idx = i;
            }
        }

        let s_closest = if min_idx < s.len() { s[min_idx] } else { 0.0 };
        (min_idx, s_closest)
    }

    /// Get skeleton point at given arc-length
    pub fn get_point_at_arc_length(&self, target_s: f64) -> [f64; 3] {
        let s = self.compute_arc_lengths();

        // Find closest arc-length
        let mut min_diff = f64::INFINITY;
        let mut best_idx = 0;

        for (i, &si) in s.iter().enumerate() {
            let diff = (si - target_s).abs();
            if diff < min_diff {
                min_diff = diff;
                best_idx = i;
            }
        }

        self.skeleton_points[best_idx]
    }
}

/// Dataset containing multiple tracks
#[derive(Debug, Clone)]
pub struct SvdDataset {
    /// All track data
    pub tracks: Vec<TrackData>,
    /// Energy level (keV)
    pub energy_kev: Option<u32>,
}

impl SvdDataset {
    /// Create a new empty dataset
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            energy_kev: None,
        }
    }

    /// Load dataset from pickle file
    pub fn from_pickle(path: &Path, energy_kev: Option<u32>) -> Result<Self> {
        let tracks = load_skeleton_data(path)?;
        Ok(Self { tracks, energy_kev })
    }

    /// Number of tracks
    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// Compute mean arc-length of closest-to-head points
    pub fn compute_mean_s_closest(&self) -> f64 {
        if self.tracks.is_empty() {
            return 0.0;
        }

        let sum: f64 = self
            .tracks
            .iter()
            .map(|t| t.find_closest_to_head().1)
            .sum();

        sum / self.tracks.len() as f64
    }
}

impl Default for SvdDataset {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_track() -> TrackData {
        TrackData {
            event_id: 1,
            track_id: 0,
            true_head: [10.0, 0.0, 0.0],
            true_direction: [1.0, 0.0, 0.0],
            skeleton_points: vec![
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [9.0, 0.0, 0.0],
            ],
            diff_points: vec![[5.0, 0.1, 0.0], [5.0, -0.1, 0.0]],
            weights: vec![1.0, 1.0],
        }
    }

    #[test]
    fn test_arc_lengths() {
        let track = create_test_track();
        let s = track.compute_arc_lengths();

        assert_eq!(s.len(), 4);
        assert!((s[0] - 0.0).abs() < 1e-10);
        assert!((s[1] - 3.0).abs() < 1e-10);
        assert!((s[2] - 6.0).abs() < 1e-10);
        assert!((s[3] - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_find_closest_to_head() {
        let track = create_test_track();
        let (idx, s_closest) = track.find_closest_to_head();

        // Last point [9,0,0] is closest to head [10,0,0]
        assert_eq!(idx, 3);
        assert!((s_closest - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_get_point_at_arc_length() {
        let track = create_test_track();
        let pt = track.get_point_at_arc_length(6.0);

        assert!((pt[0] - 6.0).abs() < 1e-10);
        assert!((pt[1] - 0.0).abs() < 1e-10);
    }
}
