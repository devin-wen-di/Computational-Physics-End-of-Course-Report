//! Custom neural network layers for 1DCNN
//!
//! Provides Conv1d blocks with batch normalization and adaptive pooling.

use candle_core::{Module, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, VarBuilder};

/// Conv1d block with optional batch normalization
#[derive(Debug, Clone)]
pub struct Conv1dBlock {
    conv: Conv1d,
    /// Whether to apply batch normalization
    use_bn: bool,
    /// Batch norm running mean
    bn_mean: Option<Tensor>,
    /// Batch norm running var
    bn_var: Option<Tensor>,
    /// Batch norm weight (gamma)
    bn_weight: Option<Tensor>,
    /// Batch norm bias (beta)
    bn_bias: Option<Tensor>,
    /// Epsilon for batch norm
    bn_eps: f64,
}

impl Conv1dBlock {
    /// Create a new Conv1d block
    ///
    /// # Arguments
    /// * `in_channels` - Number of input channels
    /// * `out_channels` - Number of output channels
    /// * `kernel_size` - Convolution kernel size
    /// * `use_bn` - Whether to use batch normalization
    /// * `vb` - Variable builder for parameter initialization
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        use_bn: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let padding = kernel_size / 2;
        let config = Conv1dConfig {
            padding,
            ..Default::default()
        };

        let conv = candle_nn::conv1d(in_channels, out_channels, kernel_size, config, vb.pp("conv"))?;

        // Initialize batch normalization parameters if needed
        let (bn_mean, bn_var, bn_weight, bn_bias) = if use_bn {
            let mean = vb
                .get_with_hints((out_channels,), "bn_mean", candle_nn::Init::Const(0.0))?;
            let var = vb
                .get_with_hints((out_channels,), "bn_var", candle_nn::Init::Const(1.0))?;
            let weight = vb
                .get_with_hints((out_channels,), "bn_weight", candle_nn::Init::Const(1.0))?;
            let bias = vb
                .get_with_hints((out_channels,), "bn_bias", candle_nn::Init::Const(0.0))?;
            (Some(mean), Some(var), Some(weight), Some(bias))
        } else {
            (None, None, None, None)
        };

        Ok(Self {
            conv,
            use_bn,
            bn_mean,
            bn_var,
            bn_weight,
            bn_bias,
            bn_eps: 1e-5,
        })
    }

    /// Forward pass with ReLU activation
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Convolution
        let mut out = self.conv.forward(x)?;

        // ReLU activation
        out = out.relu()?;

        // Batch normalization (inference mode - using running stats)
        if self.use_bn {
            out = self.batch_norm(&out)?;
        }

        Ok(out)
    }

    /// Apply batch normalization
    fn batch_norm(&self, x: &Tensor) -> Result<Tensor> {
        let mean = self.bn_mean.as_ref().unwrap();
        let var = self.bn_var.as_ref().unwrap();
        let weight = self.bn_weight.as_ref().unwrap();
        let bias = self.bn_bias.as_ref().unwrap();

        // x shape: [batch, channels, seq_len]
        // mean/var shape: [channels]
        
        // Reshape for broadcasting: [1, channels, 1]
        let mean = mean.unsqueeze(0)?.unsqueeze(2)?;
        let var = var.unsqueeze(0)?.unsqueeze(2)?;
        let weight = weight.unsqueeze(0)?.unsqueeze(2)?;
        let bias = bias.unsqueeze(0)?.unsqueeze(2)?;

        // Normalize: (x - mean) / sqrt(var + eps)
        let std = (var + self.bn_eps)?.sqrt()?;
        let normalized = x.broadcast_sub(&mean)?.broadcast_div(&std)?;

        // Scale and shift: weight * normalized + bias
        let scaled = normalized.broadcast_mul(&weight)?.broadcast_add(&bias)?;

        Ok(scaled)
    }
}

/// Adaptive average pooling for 1D sequences
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool1d {
    /// Target output size
    output_size: usize,
}

impl AdaptiveAvgPool1d {
    /// Create new adaptive average pool layer
    pub fn new(output_size: usize) -> Self {
        Self { output_size }
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch, channels, seq_len]
    ///
    /// # Returns
    /// Output tensor [batch, channels, output_size]
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        if dims.len() != 3 {
            return Err(candle_core::Error::Msg(
                "AdaptiveAvgPool1d expects 3D input [batch, channels, seq_len]".to_string(),
            ));
        }

        let input_size = dims[2];
        let output_size = self.output_size;

        if input_size == output_size {
            return Ok(x.clone());
        }

        // For each output position, compute average of corresponding input region
        let mut outputs = Vec::with_capacity(output_size);

        for i in 0..output_size {
            // Calculate input region for this output position
            let start = (i * input_size) / output_size;
            let end = ((i + 1) * input_size) / output_size;

            // Get slice and compute mean
            let slice = x.narrow(2, start, end - start)?;
            let pooled = slice.mean_keepdim(2)?;
            outputs.push(pooled);
        }

        // Concatenate along sequence dimension
        Tensor::cat(&outputs, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    

    #[test]
    fn test_adaptive_pool() -> Result<()> {
        let device = Device::Cpu;
        
        // Create input: [2, 3, 10] -> pool to 5
        let data: Vec<f32> = (0..60).map(|i| i as f32).collect();
        let x = Tensor::from_slice(&data, (2, 3, 10), &device)?;

        let pool = AdaptiveAvgPool1d::new(5);
        let out = pool.forward(&x)?;

        assert_eq!(out.dims(), &[2, 3, 5]);
        Ok(())
    }
}
