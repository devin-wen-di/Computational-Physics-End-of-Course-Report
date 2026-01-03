//! SVD-based direction predictor

use crate::data::{SvdDataset, TrackData};

use super::config::SvdConfig;
use super::svd_core::{distance3, dot3, weighted_pca};

/// Prediction result for a single track
#[derive(Debug, Clone)]
pub struct TrackPrediction {
    /// Event ID
    pub event_id: i64,
    /// Track ID
    pub track_id: i64,
    /// Predicted direction (unit vector)
    pub predicted_direction: [f64; 3],
    /// True direction (unit vector)
    pub true_direction: [f64; 3],
    /// Predicted head position
    pub predicted_head: [f64; 3],
    /// True head position
    pub true_head: [f64; 3],
    /// Angle error in degrees
    pub angle_error_deg: f64,
    /// Head position error in mm
    pub head_error_mm: f64,
    /// Number of points used in PCA
    pub n_points_used: usize,
}

/// SVD-based predictor for direction estimation
pub struct SvdPredictor {
    /// Configuration
    config: SvdConfig,
}

impl SvdPredictor {
    /// Create a new SVD predictor
    pub fn new(config: SvdConfig) -> Self {
        Self { config }
    }

    /// Get configuration
    pub fn config(&self) -> &SvdConfig {
        &self.config
    }

    /// Compute mean_s from dataset if not already set
    pub fn calibrate(&mut self, dataset: &SvdDataset) {
        if self.config.mean_s.is_none() {
            self.config.mean_s = Some(dataset.compute_mean_s_closest());
        }
    }

    /// Predict direction for a single track
    pub fn predict_track(&self, track: &TrackData) -> Option<TrackPrediction> {
        let mean_s = self.config.mean_s.unwrap_or(0.0);
        let radius = self.config.radius;

        // Get sphere center at mean_s
        let center = track.get_point_at_arc_length(mean_s);

        // Select points within radius
        let mut selected_points = Vec::new();
        let mut selected_weights = Vec::new();

        for (i, pt) in track.diff_points.iter().enumerate() {
            let dist = distance3(pt, &center);
            if dist < radius {
                selected_points.push(*pt);
                selected_weights.push(track.weights[i]);
            }
        }

        if selected_points.is_empty() {
            return None;
        }

        // Perform weighted PCA
        let pca_result = weighted_pca(&selected_points, &selected_weights)?;

        // Get direction (first principal component)
        let mut direction = pca_result.first_component;

        // Flip direction if pointing wrong way (to match true direction)
        if dot3(&direction, &track.true_direction) < 0.0 {
            direction[0] = -direction[0];
            direction[1] = -direction[1];
            direction[2] = -direction[2];
        }

        // Compute angle error
        let cos_angle = dot3(&direction, &track.true_direction).clamp(-1.0, 1.0);
        let angle_error_deg = cos_angle.acos() * 180.0 / std::f64::consts::PI;

        // Compute head position error
        let head_error_mm = distance3(&center, &track.true_head);

        Some(TrackPrediction {
            event_id: track.event_id,
            track_id: track.track_id,
            predicted_direction: direction,
            true_direction: track.true_direction,
            predicted_head: center,
            true_head: track.true_head,
            angle_error_deg,
            head_error_mm,
            n_points_used: selected_points.len(),
        })
    }

    /// Predict directions for all tracks in dataset
    pub fn predict_all(&self, dataset: &SvdDataset) -> Vec<TrackPrediction> {
        dataset
            .tracks
            .iter()
            .filter_map(|track| self.predict_track(track))
            .collect()
    }

    /// Compute minimum angle error (considering direction ambiguity)
    pub fn compute_min_angle_error(pred: &[f64; 3], target: &[f64; 3]) -> f64 {
        let cos1 = dot3(pred, target).clamp(-1.0, 1.0);
        let angle1 = cos1.acos() * 180.0 / std::f64::consts::PI;

        let neg_pred = [-pred[0], -pred[1], -pred[2]];
        let cos2 = dot3(&neg_pred, target).clamp(-1.0, 1.0);
        let angle2 = cos2.acos() * 180.0 / std::f64::consts::PI;

        angle1.min(angle2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_track() -> TrackData {
        // Create a simple track along x-axis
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
            // Diff points spread along x-axis with small y variations
            diff_points: vec![
                [5.0, 0.1, 0.0],
                [6.0, -0.1, 0.0],
                [7.0, 0.05, 0.0],
                [8.0, -0.05, 0.0],
                [9.0, 0.0, 0.0],
            ],
            weights: vec![1.0, 1.0, 1.0, 1.0, 1.0],
        }
    }

    #[test]
    fn test_predict_track() {
        let track = create_test_track();
        let config = SvdConfig {
            radius: 10.0,
            mean_s: Some(9.0), // Use last skeleton point as center
        };
        let predictor = SvdPredictor::new(config);

        let prediction = predictor.predict_track(&track);
        assert!(prediction.is_some());

        let pred = prediction.unwrap();
        // Direction should be roughly along x-axis
        assert!(pred.predicted_direction[0].abs() > 0.9);
        assert!(pred.angle_error_deg < 10.0);
    }

    #[test]
    fn test_min_angle_error() {
        let pred = [1.0, 0.0, 0.0];
        let target = [1.0, 0.0, 0.0];
        let error = SvdPredictor::compute_min_angle_error(&pred, &target);
        assert!(error < 0.01);

        // Opposite direction should also give small error
        let pred_neg = [-1.0, 0.0, 0.0];
        let error_neg = SvdPredictor::compute_min_angle_error(&pred_neg, &target);
        assert!(error_neg < 0.01);
    }
}
