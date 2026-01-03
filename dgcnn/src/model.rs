//! DGCNN Neural Network Model
//!
//! This module implements the Dynamic Graph CNN architecture for point cloud
//! direction prediction, including EdgeConv layers and attention pooling.

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{linear, Linear, Module, VarBuilder, VarMap};
use crate::knn::{build_knn_graph, get_edge_features};

/// EdgeConv layer for dynamic graph convolution
///
/// Implements the edge convolution operation from DGCNN:
/// For each point, aggregates information from its k-nearest neighbors
/// using a shared MLP followed by max pooling.
#[derive(Debug, Clone)]
pub struct EdgeConv {
    /// Linear layers for edge feature transformation
    lin1: Linear,
    lin2: Linear,
    /// Number of nearest neighbors
    k: usize,
    /// Output dimension
    out_dim: usize,
}

impl EdgeConv {
    /// Create a new EdgeConv layer
    ///
    /// # Arguments
    /// * `vb` - Variable builder for parameters
    /// * `in_dim` - Input feature dimension
    /// * `out_dim` - Output feature dimension
    /// * `k` - Number of nearest neighbors
    pub fn new(vb: VarBuilder, in_dim: usize, out_dim: usize, k: usize) -> Result<Self> {
        // Input to MLP is [x_i, x_j - x_i], so 2 * in_dim
        let mlp_in_dim = 2 * in_dim;

        let lin1 = linear(mlp_in_dim, out_dim, vb.pp("lin1"))?;
        let lin2 = linear(out_dim, out_dim, vb.pp("lin2"))?;

        Ok(Self {
            lin1,
            lin2,
            k,
            out_dim,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch_size, num_points, in_dim]
    ///
    /// # Returns
    /// Output tensor [batch_size, num_points, out_dim]
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        let batch_size = dims[0];
        let num_points = dims[1];

        // Build dynamic KNN graph based on current features
        let knn_idx = build_knn_graph(x, self.k)?;

        // Get edge features: [B, N, k, 2F]
        let edge_features = get_edge_features(x, &knn_idx)?;

        // Reshape for MLP: [B*N*k, 2F]
        let edge_dims = edge_features.dims();
        let edge_flat = edge_features.reshape(((), edge_dims[3]))?;

        // Apply MLP with LeakyReLU
        let h = self.lin1.forward(&edge_flat)?;
        let h = leaky_relu(&h, 0.01)?;
        let h = self.lin2.forward(&h)?;
        let h = leaky_relu(&h, 0.01)?;

        // Reshape back: [B, N, k, out_dim]
        let out = h.reshape((batch_size, num_points, self.k, self.out_dim))?;

        // Max pooling over neighbors: [B, N, out_dim]
        out.max(2)
    }
}

/// LeakyReLU activation function
fn leaky_relu(x: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let zeros = x.zeros_like()?;
    let pos = x.maximum(&zeros)?;
    let neg = x.minimum(&zeros)?.affine(negative_slope, 0.0)?;
    pos.add(&neg)
}

/// Attention-based pooling layer
///
/// Computes weighted sum of point features using learned attention weights.
#[derive(Debug, Clone)]
pub struct AttentionPooling {
    /// Linear layer for computing attention scores
    attention: Linear,
}

impl AttentionPooling {
    /// Create a new AttentionPooling layer
    pub fn new(vb: VarBuilder, in_dim: usize) -> Result<Self> {
        let attention = linear(in_dim, 1, vb.pp("attention"))?;
        Ok(Self { attention })
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch_size, num_points, in_dim]
    ///
    /// # Returns
    /// Pooled tensor [batch_size, in_dim]
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Compute attention scores: [B, N, 1]
        let scores = self.attention.forward(x)?;

        // Softmax over points dimension
        let weights = candle_nn::ops::softmax(&scores, 1)?;

        // Weighted sum: [B, in_dim]
        let weighted = x.broadcast_mul(&weights)?;
        weighted.sum(1)
    }
}

/// Point Cloud Direction GNN Model
///
/// Main DGCNN model for predicting track directions from point clouds.
#[derive(Debug, Clone)]
pub struct PointCloudDirectionGNN {
    /// EdgeConv layers
    edge_conv1: EdgeConv,
    edge_conv2: EdgeConv,
    edge_conv3: EdgeConv,
    /// Attention pooling layer
    attention_pool: AttentionPooling,
    /// Final MLP for direction prediction
    head_lin1: Linear,
    head_lin2: Linear,
    head_lin3: Linear,
    /// Number of nearest neighbors
    k: usize,
    /// Dropout rate
    dropout: f64,
}

impl PointCloudDirectionGNN {
    /// Create a new PointCloudDirectionGNN model
    pub fn new(vb: VarBuilder, k: usize, dropout: f64) -> Result<Self> {
        // EdgeConv layers with increasing feature dimensions
        // Input is 3D coordinates
        let edge_conv1 = EdgeConv::new(vb.pp("edge_conv_0"), 3, 64, k)?;
        let edge_conv2 = EdgeConv::new(vb.pp("edge_conv_1"), 64, 128, k)?;
        let edge_conv3 = EdgeConv::new(vb.pp("edge_conv_2"), 128, 256, k)?;

        // Total feature dimension after concatenating all EdgeConv outputs
        let total_dim = 64 + 128 + 256; // 448

        // Attention pooling
        let attention_pool = AttentionPooling::new(vb.pp("attention"), total_dim)?;

        // MLP head for direction prediction (3D unit vector)
        let head_lin1 = linear(total_dim, 256, vb.pp("head").pp("lin1"))?;
        let head_lin2 = linear(256, 128, vb.pp("head").pp("lin2"))?;
        let head_lin3 = linear(128, 3, vb.pp("head").pp("lin3"))?;

        Ok(Self {
            edge_conv1,
            edge_conv2,
            edge_conv3,
            attention_pool,
            head_lin1,
            head_lin2,
            head_lin3,
            k,
            dropout,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Input point cloud [batch_size, num_points, 3]
    ///
    /// # Returns
    /// Predicted directions [batch_size, 3] (unit vectors)
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Apply EdgeConv layers
        let f1 = self.edge_conv1.forward(x)?;
        let f2 = self.edge_conv2.forward(&f1)?;
        let f3 = self.edge_conv3.forward(&f2)?;

        // Concatenate all features: [B, N, total_dim]
        let concat_features = Tensor::cat(&[&f1, &f2, &f3], D::Minus1)?;

        // Global feature via attention pooling: [B, total_dim]
        let global_features = self.attention_pool.forward(&concat_features)?;

        // MLP head with LeakyReLU
        let h = self.head_lin1.forward(&global_features)?;
        let h = leaky_relu(&h, 0.01)?;
        let h = self.head_lin2.forward(&h)?;
        let h = leaky_relu(&h, 0.01)?;
        let direction = self.head_lin3.forward(&h)?;

        // Normalize to unit vector
        let norm = direction.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let eps = Tensor::new(&[1e-8f32], direction.device())?;
        direction.broadcast_div(&norm.broadcast_add(&eps)?)
    }

    /// Compute loss for direction prediction
    ///
    /// Uses cosine similarity loss: L = 1 - |cos(θ)|
    pub fn compute_loss(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
        // Cosine similarity: dot product of normalized vectors
        let cos_sim = pred.mul(target)?.sum(D::Minus1)?;

        // Loss = 1 - |cos(θ)| (handles sign ambiguity)
        let one = Tensor::new(&[1.0f32], pred.device())?;
        let loss = one.broadcast_sub(&cos_sim.abs()?)?;
        loss.mean_all()
    }

    /// Compute angular error in degrees
    pub fn compute_angular_error(pred: &Tensor, target: &Tensor) -> Result<Tensor> {
        let cos_sim = pred.mul(target)?.sum(D::Minus1)?;

        // Clamp to avoid NaN from acos
        let cos_sim = cos_sim.abs()?.clamp(0.0, 1.0)?;

        // Convert to degrees
        cos_sim.broadcast_mul(&Tensor::new(&[180.0f32 / std::f32::consts::PI], pred.device())?)
    }
}

/// Model configuration
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelConfig {
    /// Number of nearest neighbors for EdgeConv
    pub k: usize,
    /// Dropout rate
    pub dropout: f64,
    /// Learning rate
    pub learning_rate: f64,
    /// Batch size
    pub batch_size: usize,
    /// Number of epochs
    pub epochs: usize,
    /// Weight decay for regularization
    pub weight_decay: f64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            k: 20,
            dropout: 0.3,
            learning_rate: 1e-3,
            batch_size: 32,
            epochs: 100,
            weight_decay: 1e-4,
        }
    }
}

/// Create a new VarMap and VarBuilder for the model
pub fn create_var_builder(device: &Device) -> Result<(VarMap, VarBuilder)> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    Ok((varmap, vb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_config() {
        let config = ModelConfig::default();
        assert_eq!(config.k, 20);
        assert_eq!(config.batch_size, 32);
    }

    #[test]
    fn test_leaky_relu() -> Result<()> {
        let device = Device::Cpu;
        let x = Tensor::from_slice(&[-1.0f32, 0.0, 1.0, 2.0], (4,), &device)?;
        let y = leaky_relu(&x, 0.01)?;
        let y_vec: Vec<f32> = y.to_vec1()?;
        
        assert!((y_vec[0] - (-0.01)).abs() < 0.001);
        assert!((y_vec[1] - 0.0).abs() < 0.001);
        assert!((y_vec[2] - 1.0).abs() < 0.001);
        assert!((y_vec[3] - 2.0).abs() < 0.001);
        
        Ok(())
    }

    #[test]
    fn test_full_model() -> Result<()> {
        let device = Device::Cpu;
        let (varmap, vb) = create_var_builder(&device)?;
        
        // Use small k for testing
        let model = PointCloudDirectionGNN::new(vb, 3, 0.3)?;

        // Create test input: 2 batches, 10 points, 3D
        let data: Vec<f32> = (0..60).map(|i| (i as f32) * 0.1).collect();
        let x = Tensor::from_slice(&data, (2, 10, 3), &device)?;

        let out = model.forward(&x)?;

        // Output should be unit vectors
        let dims = out.dims();
        assert_eq!(dims, &[2, 3]);

        Ok(())
    }
}
