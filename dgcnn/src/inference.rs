//! Inference module for DGCNN
//!
//! This module provides prediction functionality for trained models,
//! including batch prediction and result saving.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use crate::data::{normalize, DataLoader, DgcnnDataset};
use crate::model::PointCloudDirectionGNN;
use common::data_types::PredictionResult;
use common::io_utils::save_pickle;
use indicatif::{ProgressBar, ProgressStyle};
use std::path::Path;

/// Predictor for DGCNN model
pub struct Predictor {
    /// Variable map containing model parameters
    varmap: VarMap,
    /// The model
    model: PointCloudDirectionGNN,
    /// Device
    device: Device,
    /// Number of neighbors for KNN
    k: usize,
}

impl Predictor {
    /// Create a new predictor
    ///
    /// # Arguments
    /// * `model_path` - Path to model checkpoint
    /// * `k` - Number of neighbors for KNN
    /// * `dropout` - Dropout rate (used during model creation)
    /// * `device` - Device to run on
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        k: usize,
        dropout: f64,
        device: Device,
    ) -> Result<Self> {
        let mut varmap = VarMap::new();
        
        // Load weights
        varmap.load(model_path).context("Failed to load model checkpoint")?;
        
        let vb = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = PointCloudDirectionGNN::new(vb, k, dropout)?;

        Ok(Self {
            varmap,
            model,
            device,
            k,
        })
    }

    /// Predict direction for a single point cloud
    ///
    /// # Arguments
    /// * `points` - Point cloud tensor [num_points, 3]
    ///
    /// # Returns
    /// Predicted direction [3]
    pub fn predict_single(&self, points: &Tensor) -> Result<Tensor> {
        // Add batch dimension
        let points = points.unsqueeze(0)?;

        // Normalize
        let points = normalize::normalize(&points)?;

        // Predict
        let pred = self.model.forward(&points)?;

        // Remove batch dimension
        Ok(pred.squeeze(0)?)
    }

    /// Predict directions for a batch of point clouds
    ///
    /// # Arguments
    /// * `points` - Point cloud tensor [batch_size, num_points, 3]
    ///
    /// # Returns
    /// Predicted directions [batch_size, 3]
    pub fn predict_batch(&self, points: &Tensor) -> Result<Tensor> {
        let points = normalize::normalize(points)?;
        Ok(self.model.forward(&points)?)
    }

    /// Predict on a dataset and return results
    ///
    /// # Arguments
    /// * `dataset` - Dataset to predict on
    /// * `batch_size` - Batch size for prediction
    ///
    /// # Returns
    /// Vector of prediction results
    pub fn predict_dataset(
        &self,
        dataset: &DgcnnDataset,
        batch_size: usize,
    ) -> Result<Vec<PredictionResult>> {
        let mut results = Vec::new();
        let mut loader = DataLoader::new(dataset, batch_size, false);

        let pb = ProgressBar::new(loader.num_batches() as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len}")?
                .progress_chars("#>-"),
        );

        let events = dataset.events();
        let mut event_idx = 0;

        while let Some(batch_result) = loader.next_batch() {
            let (points, true_directions, _masks) = batch_result?;
            let pred_directions = self.predict_batch(&points)?;

            // Convert to results
            let batch_size = points.dims()[0];
            for i in 0..batch_size {
                let pred_dir = pred_directions.get(i)?;
                let true_dir = true_directions.get(i)?;

                let pred_vec: Vec<f32> = pred_dir.to_vec1()?;
                let true_vec: Vec<f32> = true_dir.to_vec1()?;

                // Compute angular error
                let cos_sim: f32 = pred_vec
                    .iter()
                    .zip(true_vec.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let angular_error = cos_sim.abs().min(1.0).acos().to_degrees();

                // Get event info
                let event = &events[event_idx];

                results.push(PredictionResult {
                    event_id: event.event_id,
                    track_id: event.track_id,
                    predicted_direction: [
                        pred_vec[0] as f64,
                        pred_vec[1] as f64,
                        pred_vec[2] as f64,
                    ],
                    true_direction: Some([
                        true_vec[0] as f64,
                        true_vec[1] as f64,
                        true_vec[2] as f64,
                    ]),
                    angular_error: Some(angular_error as f64),
                    confidence: None,
                });

                event_idx += 1;
            }

            pb.inc(1);
        }

        pb.finish_with_message("Prediction complete");

        Ok(results)
    }

    /// Evaluate model on a dataset
    ///
    /// # Arguments
    /// * `dataset` - Dataset to evaluate on
    /// * `batch_size` - Batch size
    ///
    /// # Returns
    /// Tuple of (mean_angular_error, std_angular_error, median_angular_error)
    pub fn evaluate(&self, dataset: &DgcnnDataset, batch_size: usize) -> Result<(f64, f64, f64)> {
        let results = self.predict_dataset(dataset, batch_size)?;

        let errors: Vec<f64> = results.iter().filter_map(|r| r.angular_error).collect();

        if errors.is_empty() {
            anyhow::bail!("No angular errors computed");
        }

        let n = errors.len() as f64;
        let mean = errors.iter().sum::<f64>() / n;
        let variance = errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n;
        let std = variance.sqrt();

        let mut sorted_errors = errors.clone();
        sorted_errors.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = if sorted_errors.len() % 2 == 0 {
            (sorted_errors[sorted_errors.len() / 2 - 1] + sorted_errors[sorted_errors.len() / 2])
                / 2.0
        } else {
            sorted_errors[sorted_errors.len() / 2]
        };

        log::info!(
            "Evaluation: mean={:.2}°, std={:.2}°, median={:.2}°",
            mean,
            std,
            median
        );

        Ok((mean, std, median))
    }

    /// Get the device
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Save prediction results to file
pub fn save_results<P: AsRef<Path>>(results: &[PredictionResult], path: P) -> Result<()> {
    // Save as JSON
    let json_path = path.as_ref().with_extension("json");
    let json = serde_json::to_string_pretty(results)?;
    std::fs::write(&json_path, json)?;

    log::info!("Saved {} results to {:?}", results.len(), json_path);

    // Also save as pickle via Python
    save_pickle(results, path.as_ref())?;

    Ok(())
}

/// Load and predict on raw skeleton data
pub fn predict_from_skeleton_files<P: AsRef<Path>>(
    predictor: &Predictor,
    input_dir: P,
    output_path: P,
    hop_threshold: usize,
    max_points: usize,
    batch_size: usize,
) -> Result<Vec<PredictionResult>> {
    log::info!("Loading skeleton data from {:?}", input_dir.as_ref());

    let dataset = DgcnnDataset::from_directory(
        input_dir,
        predictor.device().clone(),
        hop_threshold,
        max_points,
    )?;

    log::info!("Loaded {} events", dataset.len());

    let results = predictor.predict_dataset(&dataset, batch_size)?;

    save_results(&results, output_path)?;

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prediction_result_serialization() {
        let result = PredictionResult {
            event_id: 1,
            track_id: 1,
            predicted_direction: [1.0, 0.0, 0.0],
            true_direction: Some([0.0, 1.0, 0.0]),
            angular_error: Some(90.0),
            confidence: Some(0.95),
        };

        let json = serde_json::to_string(&result).unwrap();
        let parsed: PredictionResult = serde_json::from_str(&json).unwrap();

        assert_eq!(result.event_id, parsed.event_id);
    }
}
