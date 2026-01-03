//! Dir1DCNN Model Implementation
//!
//! This module implements the 1D CNN model for direction prediction,
//! following the Python reference implementation.

use anyhow::Result as AnyResult;
use candle_core::{Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, VarMap};
use serde::{Deserialize, Serialize};

use super::layers::{AdaptiveAvgPool1d, Conv1dBlock};

/// Model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Input sequence length
    pub seq_len: usize,
    /// Convolution kernel size
    pub kernel_size: usize,
    /// Learning rate
    pub learning_rate: f64,
    /// Weight decay for optimizer
    pub weight_decay: f64,
    /// Number of training epochs
    pub epochs: usize,
    /// Batch size
    pub batch_size: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            seq_len: 128,
            kernel_size: 5,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            epochs: 100,
            batch_size: 32,
        }
    }
}

/// Dir1DCNN Model for direction prediction
///
/// Architecture:
/// - Conv1d(3 -> 32, kernel_size) + ReLU + BatchNorm
/// - Conv1d(32 -> 64, kernel_size) + ReLU + BatchNorm
/// - AdaptiveAvgPool1d(seq_len)
/// - Flatten
/// - Linear(64 * seq_len -> 128) + ReLU
/// - Linear(128 -> 3)
/// - L2 Normalize output
#[derive(Debug, Clone)]
pub struct Dir1DCNN {
    /// First convolutional block
    conv1: Conv1dBlock,
    /// Second convolutional block
    conv2: Conv1dBlock,
    /// Adaptive pooling layer
    pool: AdaptiveAvgPool1d,
    /// First fully connected layer
    fc1: Linear,
    /// Output layer
    fc2: Linear,
    /// Sequence length (for pooling)
    seq_len: usize,
}

impl Dir1DCNN {
    /// Create a new Dir1DCNN model
    ///
    /// # Arguments
    /// * `config` - Model configuration
    /// * `vb` - Variable builder for parameters
    pub fn new(config: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let seq_len = config.seq_len;
        let kernel_size = config.kernel_size;

        // Convolutional backbone
        let conv1 = Conv1dBlock::new(3, 32, kernel_size, true, vb.pp("conv1"))?;
        let conv2 = Conv1dBlock::new(32, 64, kernel_size, true, vb.pp("conv2"))?;

        // Adaptive pooling
        let pool = AdaptiveAvgPool1d::new(seq_len);

        // Fully connected head
        let fc1 = candle_nn::linear(64 * seq_len, 128, vb.pp("fc1"))?;
        let fc2 = candle_nn::linear(128, 3, vb.pp("fc2"))?;

        Ok(Self {
            conv1,
            conv2,
            pool,
            fc1,
            fc2,
            seq_len,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch_size, 3, seq_len]
    ///
    /// # Returns
    /// Output tensor [batch_size, 3] (normalized direction vectors)
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Convolutional layers
        let z = self.conv1.forward(x)?;
        let z = self.conv2.forward(&z)?;

        // Adaptive pooling
        let z = self.pool.forward(&z)?;

        // Flatten: [batch, 64, seq_len] -> [batch, 64 * seq_len]
        let batch_size = z.dims()[0];
        let z = z.reshape((batch_size, 64 * self.seq_len))?;

        // Fully connected layers
        let z = self.fc1.forward(&z)?;
        let z = z.relu()?;
        let out = self.fc2.forward(&z)?;

        // L2 normalize to unit vectors
        let norm = out.sqr()?.sum_keepdim(1)?.sqrt()?;
        let norm = (norm + 1e-8)?;
        let normalized = out.broadcast_div(&norm)?;

        Ok(normalized)
    }
}

/// Create VarBuilder and VarMap for model initialization
pub fn create_var_builder(device: &Device) -> AnyResult<(VarMap, VarBuilder<'_>)> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, device);
    Ok((varmap, vb))
}

/// Cosine similarity loss: 1 - mean(pred · target)
pub fn cosine_loss(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
    // Element-wise product and sum along feature dimension
    let dot = (pred * target)?.sum(1)?;
    let mean_similarity = dot.mean(0)?;

    // Loss = 1 - similarity
    let one = Tensor::new(1.0f32, pred.device())?;
    one.broadcast_sub(&mean_similarity)
}

/// Compute angle error in degrees using CPU fallback for acos
pub fn angle_error(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
    // Cosine similarity
    let dot = (pred * target)?.sum(1)?;

    // Clamp to [-1, 1] range
    let clamped = dot.clamp(-1.0, 1.0)?;

    // Get values to CPU for acos computation (candle doesn't have acos)
    let values: Vec<f32> = clamped.to_vec1()?;
    let to_deg = (180.0 / std::f64::consts::PI) as f32;

    let angles_deg: Vec<f32> = values.iter().map(|&v| v.acos() * to_deg).collect();

    Tensor::from_vec(angles_deg, clamped.shape(), clamped.device())
}

/// Compute minimum angle error (considering direction ambiguity)
pub fn min_angle_error(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
    let angle1 = angle_error(pred, target)?;
    let neg_pred = pred.neg()?;
    let angle2 = angle_error(&neg_pred, target)?;
    
    // Element-wise minimum
    angle1.minimum(&angle2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_forward() -> Result<()> {
        let device = Device::Cpu;
        let (_varmap, vb) = create_var_builder(&device).unwrap();

        let config = ModelConfig {
            seq_len: 64,
            kernel_size: 5,
            ..Default::default()
        };

        let model = Dir1DCNN::new(&config, vb)?;

        // Create dummy input: [2, 3, 64]
        let input = Tensor::randn(0.0f32, 1.0, (2, 3, 64), &device)?;
        let output = model.forward(&input)?;

        assert_eq!(output.dims(), &[2, 3]);

        // Check output is normalized (approximately unit vectors)
        let norms = output.sqr()?.sum(1)?.sqrt()?;
        let norms_vec: Vec<f32> = norms.to_vec1()?;
        for n in norms_vec {
            assert!((n - 1.0).abs() < 0.1, "Output should be unit vectors");
        }

        Ok(())
    }

    #[test]
    fn test_cosine_loss() -> Result<()> {
        let device = Device::Cpu;

        // Same direction -> loss should be 0
        let pred = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], (2, 3), &device)?;
        let target = pred.clone();
        let loss = cosine_loss(&pred, &target)?;
        let loss_val: f32 = loss.to_scalar()?;
        assert!(loss_val.abs() < 1e-5);

        // Opposite direction -> loss should be 2
        let pred2 = Tensor::from_slice(&[1.0f32, 0.0, 0.0], (1, 3), &device)?;
        let target2 = Tensor::from_slice(&[-1.0f32, 0.0, 0.0], (1, 3), &device)?;
        let loss2 = cosine_loss(&pred2, &target2)?;
        let loss_val2: f32 = loss2.to_scalar()?;
        assert!((loss_val2 - 2.0).abs() < 1e-5);

        Ok(())
    }

    #[test]
    fn test_angle_error() -> Result<()> {
        let device = Device::Cpu;

        // Same direction -> 0 degrees
        let pred = Tensor::from_slice(&[1.0f32, 0.0, 0.0], (1, 3), &device)?;
        let target = pred.clone();
        let angle = angle_error(&pred, &target)?;
        let angle_val: f32 = angle.to_vec1()?[0];
        assert!(angle_val.abs() < 1e-3);

        // Perpendicular -> 90 degrees
        let pred2 = Tensor::from_slice(&[1.0f32, 0.0, 0.0], (1, 3), &device)?;
        let target2 = Tensor::from_slice(&[0.0f32, 1.0, 0.0], (1, 3), &device)?;
        let angle2 = angle_error(&pred2, &target2)?;
        let angle_val2: f32 = angle2.to_vec1()?[0];
        assert!((angle_val2 - 90.0).abs() < 1e-3);

        Ok(())
    }
}
