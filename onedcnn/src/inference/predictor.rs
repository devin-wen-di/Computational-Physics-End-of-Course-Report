//! Predictor for batch inference

use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::VarMap;
use std::path::Path;

use crate::data::OneDCNNDataset;
use crate::neural_network::{create_var_builder, Dir1DCNN, ModelConfig};
use common::data_types::PredictionResult;

/// Predictor for direction inference
pub struct Predictor {
    /// Model
    model: Dir1DCNN,
    /// Variable map
    varmap: VarMap,
    /// Device
    #[allow(dead_code)]
    device: Device,
    /// Sequence length
    #[allow(dead_code)]
    seq_len: usize,
}

impl Predictor {
    /// Create a new predictor
    ///
    /// # Arguments
    /// * `config` - Model configuration
    /// * `device` - Device for inference
    pub fn new(config: &ModelConfig, device: Device) -> Result<Self> {
        let (varmap, vb) = create_var_builder(&device)?;
        let model = Dir1DCNN::new(config, vb)?;

        Ok(Self {
            model,
            varmap,
            device,
            seq_len: config.seq_len,
        })
    }

    /// Load model from checkpoint
    pub fn load<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        self.varmap.load(path.as_ref())?;
        log::info!("Loaded model from {:?}", path.as_ref());
        Ok(())
    }

    /// Predict direction for a single sequence
    ///
    /// # Arguments
    /// * `sequence` - Input sequence tensor [3, seq_len]
    ///
    /// # Returns
    /// Predicted direction [3]
    pub fn predict_single(&self, sequence: &Tensor) -> Result<[f64; 3]> {
        // Add batch dimension
        let input = sequence.unsqueeze(0)?;
        
        // Forward pass
        let output = self.model.forward(&input)?;
        
        // Extract result
        let output_vec: Vec<f32> = output.squeeze(0)?.to_vec1()?;
        
        Ok([
            output_vec[0] as f64,
            output_vec[1] as f64,
            output_vec[2] as f64,
        ])
    }

    /// Predict directions for a batch
    ///
    /// # Arguments
    /// * `sequences` - Input tensor [batch_size, 3, seq_len]
    ///
    /// # Returns
    /// Predicted directions [batch_size, 3]
    pub fn predict_batch(&self, sequences: &Tensor) -> Result<Tensor> {
        Ok(self.model.forward(sequences)?)
    }

    /// Predict on entire dataset
    ///
    /// # Arguments
    /// * `dataset` - Dataset to predict on
    /// * `batch_size` - Batch size for inference
    ///
    /// # Returns
    /// Vector of prediction results
    pub fn predict_dataset(
        &self,
        dataset: &OneDCNNDataset,
        batch_size: usize,
    ) -> Result<Vec<PredictionResult>> {
        let n_samples = dataset.len();
        let mut results = Vec::with_capacity(n_samples);

        // Process in batches
        for start in (0..n_samples).step_by(batch_size) {
            let end = (start + batch_size).min(n_samples);
            let indices: Vec<usize> = (start..end).collect();

            let (input, target) = dataset.get_batch(&indices)?;

            // Forward pass
            let output = self.model.forward(&input)?;
            let output_vec: Vec<f32> = output.flatten_all()?.to_vec1()?;
            let target_vec: Vec<f32> = target.flatten_all()?.to_vec1()?;

            // Convert to results
            for (i, idx) in indices.iter().enumerate() {
                let sample = dataset.get(*idx).unwrap();

                let pred_offset = i * 3;
                let predicted = [
                    output_vec[pred_offset] as f64,
                    output_vec[pred_offset + 1] as f64,
                    output_vec[pred_offset + 2] as f64,
                ];

                let true_dir = [
                    target_vec[pred_offset] as f64,
                    target_vec[pred_offset + 1] as f64,
                    target_vec[pred_offset + 2] as f64,
                ];

                // Compute angular error (considering direction ambiguity)
                let angle1 = compute_angle(&predicted, &true_dir);
                let neg_pred = [-predicted[0], -predicted[1], -predicted[2]];
                let angle2 = compute_angle(&neg_pred, &true_dir);
                let angular_error = angle1.min(angle2);

                results.push(PredictionResult {
                    event_id: sample.event_id,
                    track_id: sample.track_id,
                    predicted_direction: predicted,
                    true_direction: Some(true_dir),
                    angular_error: Some(angular_error),
                    confidence: None,
                });
            }
        }

        Ok(results)
    }

    /// Get device
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Compute angle between two direction vectors (in degrees)
fn compute_angle(pred: &[f64; 3], target: &[f64; 3]) -> f64 {
    let dot = pred[0] * target[0] + pred[1] * target[1] + pred[2] * target[2];
    let clamped = dot.clamp(-1.0, 1.0);
    clamped.acos().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_angle() {
        // Same direction
        let pred = [1.0, 0.0, 0.0];
        let target = [1.0, 0.0, 0.0];
        let angle = compute_angle(&pred, &target);
        assert!(angle.abs() < 1e-6);

        // Perpendicular
        let pred2 = [1.0, 0.0, 0.0];
        let target2 = [0.0, 1.0, 0.0];
        let angle2 = compute_angle(&pred2, &target2);
        assert!((angle2 - 90.0).abs() < 1e-6);

        // Opposite
        let pred3 = [1.0, 0.0, 0.0];
        let target3 = [-1.0, 0.0, 0.0];
        let angle3 = compute_angle(&pred3, &target3);
        assert!((angle3 - 180.0).abs() < 1e-6);
    }
}
