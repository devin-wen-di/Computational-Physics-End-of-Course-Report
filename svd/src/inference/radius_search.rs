//! Radius search for optimal SVD parameters

use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::algorithm::{RadiusRange, SvdConfig, SvdPredictor};
use crate::data::SvdDataset;

use super::metrics::compute_rmse;

/// Result for a single radius search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiusSearchResult {
    /// Energy level (keV)
    pub energy_kev: Option<u32>,
    /// Mean arc-length (mm)
    pub mean_s_mm: f64,
    /// Head error mean (mm)
    pub head_error_mean_mm: f64,
    /// Head error median (mm)
    pub head_error_median_mm: f64,
    /// Head error std (mm)
    pub head_error_std_mm: f64,
    /// Radius (mm)
    pub radius_mm: f64,
    /// Direction RMSE (degrees)
    pub direction_rmse_deg: f64,
    /// Direction mean error (degrees)
    pub direction_mean_deg: f64,
    /// Direction median error (degrees)
    pub direction_median_deg: f64,
    /// Number of valid tracks
    pub valid_tracks: usize,
}

/// Searcher for optimal radius
pub struct RadiusSearcher {
    /// Dataset
    dataset: SvdDataset,
    /// Radius range
    radius_range: RadiusRange,
    /// Mean arc-length (calibrated from data)
    mean_s: f64,
}

impl RadiusSearcher {
    /// Create a new radius searcher
    pub fn new(dataset: SvdDataset, radius_range: RadiusRange) -> Self {
        let mean_s = dataset.compute_mean_s_closest();
        Self {
            dataset,
            radius_range,
            mean_s,
        }
    }

    /// Evaluate a single radius
    fn evaluate_radius(&self, radius: f64) -> RadiusSearchResult {
        let config = SvdConfig {
            radius,
            mean_s: Some(self.mean_s),
        };

        let predictor = SvdPredictor::new(config);
        let predictions = predictor.predict_all(&self.dataset);

        // Collect errors
        let angle_errors: Vec<f64> = predictions.iter().map(|p| p.angle_error_deg).collect();
        let head_errors: Vec<f64> = predictions.iter().map(|p| p.head_error_mm).collect();

        // Compute statistics
        let direction_rmse = compute_rmse(&angle_errors);

        let (mean_angle, median_angle) = if !angle_errors.is_empty() {
            let mut sorted = angle_errors.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = angle_errors.iter().sum::<f64>() / angle_errors.len() as f64;
            let median = sorted[sorted.len() / 2];
            (mean, median)
        } else {
            (0.0, 0.0)
        };

        let (head_mean, head_median, head_std) = if !head_errors.is_empty() {
            let mut sorted = head_errors.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = head_errors.iter().sum::<f64>() / head_errors.len() as f64;
            let median = sorted[sorted.len() / 2];
            let variance =
                head_errors.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / head_errors.len() as f64;
            (mean, median, variance.sqrt())
        } else {
            (0.0, 0.0, 0.0)
        };

        RadiusSearchResult {
            energy_kev: self.dataset.energy_kev,
            mean_s_mm: self.mean_s,
            head_error_mean_mm: head_mean,
            head_error_median_mm: head_median,
            head_error_std_mm: head_std,
            radius_mm: radius,
            direction_rmse_deg: direction_rmse,
            direction_mean_deg: mean_angle,
            direction_median_deg: median_angle,
            valid_tracks: predictions.len(),
        }
    }

    /// Run search over all radii
    pub fn search(&self) -> Vec<RadiusSearchResult> {
        let radii = self.radius_range.to_vec();

        let pb = ProgressBar::new(radii.len() as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})")
                .unwrap()
                .progress_chars("#>-"),
        );

        let results: Vec<RadiusSearchResult> = radii
            .iter()
            .map(|&r| {
                let result = self.evaluate_radius(r);
                pb.inc(1);
                result
            })
            .collect();

        pb.finish_with_message("Search complete");

        results
    }

    /// Run parallel search over all radii
    pub fn search_parallel(&self) -> Vec<RadiusSearchResult> {
        let radii = self.radius_range.to_vec();

        let results: Vec<RadiusSearchResult> = radii
            .par_iter()
            .map(|&r| self.evaluate_radius(r))
            .collect();

        // Sort by radius
        let mut sorted = results;
        sorted.sort_by(|a, b| a.radius_mm.partial_cmp(&b.radius_mm).unwrap());

        sorted
    }

    /// Find best radius (lowest RMSE)
    pub fn find_best_radius(&self) -> Option<RadiusSearchResult> {
        let results = self.search_parallel();

        results
            .into_iter()
            .min_by(|a, b| a.direction_rmse_deg.partial_cmp(&b.direction_rmse_deg).unwrap())
    }

    /// Get mean_s value
    pub fn mean_s(&self) -> f64 {
        self.mean_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TrackData;

    #[test]
    fn test_radius_searcher() {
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

        let radius_range = RadiusRange {
            start: 3.0,
            end: 5.0,
            step: 1.0,
        };

        let searcher = RadiusSearcher::new(dataset, radius_range);
        let results = searcher.search_parallel();

        assert_eq!(results.len(), 3); // 3, 4, 5
    }
}
