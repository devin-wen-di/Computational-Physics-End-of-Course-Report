//! Evaluator for SVD predictions

use serde::{Deserialize, Serialize};

use crate::algorithm::{SvdConfig, SvdPredictor, TrackPrediction};
use crate::data::SvdDataset;

use super::metrics::{compute_rmse, compute_statistics};

/// Complete evaluation result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationResult {
    /// Energy level (keV)
    pub energy_kev: Option<u32>,
    /// Mean arc-length used (mm)
    pub mean_s_mm: f64,
    /// Radius used (mm)
    pub radius_mm: f64,
    /// Direction RMSE (degrees)
    pub direction_rmse_deg: f64,
    /// Direction mean error (degrees)
    pub direction_mean_deg: f64,
    /// Direction median error (degrees)
    pub direction_median_deg: f64,
    /// Head position error mean (mm)
    pub head_error_mean_mm: f64,
    /// Head position error median (mm)
    pub head_error_median_mm: f64,
    /// Head position error std (mm)
    pub head_error_std_mm: f64,
    /// Number of valid tracks
    pub valid_tracks: usize,
    /// Total tracks
    pub total_tracks: usize,
}

/// Evaluator for SVD-based predictions
pub struct Evaluator {
    /// Predictions
    predictions: Vec<TrackPrediction>,
    /// Dataset
    dataset: SvdDataset,
    /// Predictor configuration
    config: SvdConfig,
}

impl Evaluator {
    /// Create a new evaluator
    pub fn new(dataset: SvdDataset, config: SvdConfig) -> Self {
        Self {
            predictions: Vec::new(),
            dataset,
            config,
        }
    }

    /// Run prediction and evaluation
    pub fn evaluate(&mut self) -> EvaluationResult {
        let mut predictor = SvdPredictor::new(self.config.clone());

        // Calibrate mean_s if not set
        predictor.calibrate(&self.dataset);
        self.config = predictor.config().clone();

        // Run predictions
        self.predictions = predictor.predict_all(&self.dataset);

        // Collect errors
        let angle_errors: Vec<f64> = self.predictions.iter().map(|p| p.angle_error_deg).collect();

        let head_errors: Vec<f64> = self.predictions.iter().map(|p| p.head_error_mm).collect();

        // Compute statistics
        let angle_stats = compute_statistics(&angle_errors);
        let head_stats = compute_statistics(&head_errors);
        let direction_rmse = compute_rmse(&angle_errors);

        EvaluationResult {
            energy_kev: self.dataset.energy_kev,
            mean_s_mm: self.config.mean_s.unwrap_or(0.0),
            radius_mm: self.config.radius,
            direction_rmse_deg: direction_rmse,
            direction_mean_deg: angle_stats.mean,
            direction_median_deg: angle_stats.median,
            head_error_mean_mm: head_stats.mean,
            head_error_median_mm: head_stats.median,
            head_error_std_mm: head_stats.std,
            valid_tracks: self.predictions.len(),
            total_tracks: self.dataset.len(),
        }
    }

    /// Get predictions
    pub fn predictions(&self) -> &[TrackPrediction] {
        &self.predictions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TrackData;

    #[test]
    fn test_evaluator() {
        let tracks = vec![TrackData {
            event_id: 1,
            track_id: 0,
            true_head: [10.0, 0.0, 0.0],
            true_direction: [1.0, 0.0, 0.0],
            skeleton_points: vec![
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
            ],
            diff_points: vec![
                [8.0, 0.1, 0.0],
                [9.0, -0.1, 0.0],
                [10.0, 0.0, 0.0],
            ],
            weights: vec![1.0, 1.0, 1.0],
        }];

        let dataset = SvdDataset {
            tracks,
            energy_kev: Some(1000),
        };

        let config = SvdConfig::with_radius(5.0);
        let mut evaluator = Evaluator::new(dataset, config);
        let result = evaluator.evaluate();

        assert_eq!(result.valid_tracks, 1);
        assert_eq!(result.total_tracks, 1);
    }
}
