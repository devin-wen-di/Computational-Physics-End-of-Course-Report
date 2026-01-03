//! Evaluator for model performance assessment

use anyhow::Result;
use candle_core::Device;
use std::path::Path;

use crate::data::{DataLoader, OneDCNNDataset};
use crate::neural_network::{min_angle_error, ModelConfig};
use super::{compute_statistics, EvaluationMetrics, Predictor};

/// Evaluator for model evaluation
pub struct Evaluator {
    /// Predictor instance
    predictor: Predictor,
}

impl Evaluator {
    /// Create a new evaluator
    ///
    /// # Arguments
    /// * `config` - Model configuration
    /// * `device` - Device for evaluation
    pub fn new(config: &ModelConfig, device: Device) -> Result<Self> {
        let predictor = Predictor::new(config, device)?;
        Ok(Self { predictor })
    }

    /// Load model from checkpoint
    pub fn load<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        self.predictor.load(path)
    }

    /// Evaluate on a dataset
    ///
    /// # Arguments
    /// * `dataset` - Dataset to evaluate on
    /// * `indices` - Sample indices to evaluate
    /// * `batch_size` - Batch size for evaluation
    ///
    /// # Returns
    /// Evaluation metrics
    pub fn evaluate(
        &self,
        dataset: &OneDCNNDataset,
        indices: &[usize],
        batch_size: usize,
    ) -> Result<EvaluationMetrics> {
        let mut all_errors = Vec::with_capacity(indices.len());

        // Process in batches
        let mut loader = DataLoader::new(
            dataset,
            indices.to_vec(),
            batch_size,
            false, // no shuffle
            false, // don't drop last
        );

        for batch_result in loader.iter() {
            let (input, target) = batch_result?;

            // Forward pass
            let output = self.predictor.predict_batch(&input)?;

            // Compute minimum angle errors
            let errors = min_angle_error(&output, &target)?;
            let errors_vec: Vec<f32> = errors.to_vec1()?;

            all_errors.extend(errors_vec.into_iter().map(|e| e as f64));
        }

        Ok(compute_statistics(&all_errors))
    }

    /// Compute RMSE on a dataset subset
    ///
    /// # Arguments
    /// * `dataset` - Dataset to evaluate on
    /// * `indices` - Sample indices
    /// * `batch_size` - Batch size
    ///
    /// # Returns
    /// RMSE in degrees
    pub fn compute_rmse(
        &self,
        dataset: &OneDCNNDataset,
        indices: &[usize],
        batch_size: usize,
    ) -> Result<f64> {
        let metrics = self.evaluate(dataset, indices, batch_size)?;
        Ok(metrics.rmse)
    }
}
