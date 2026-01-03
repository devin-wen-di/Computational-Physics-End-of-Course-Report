//! Hyperparameter configuration for 1DCNN training

use serde::{Deserialize, Serialize};

/// Hyperparameters for model and training
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HyperParams {
    /// Sequence length for input
    pub seq_len: usize,
    /// Learning rate
    pub learning_rate: f64,
    /// Batch size
    pub batch_size: usize,
    /// Convolution kernel size
    pub kernel_size: usize,
    /// Interpolation factor (points per unit length)
    pub factor: f64,
    /// Number of training epochs
    pub max_epochs: usize,
    /// Early stopping patience
    pub patience: usize,
    /// Random seed for reproducibility
    pub random_state: u64,
}

impl Default for HyperParams {
    fn default() -> Self {
        Self {
            seq_len: 128,
            learning_rate: 1e-3,
            batch_size: 32,
            kernel_size: 5,
            factor: 10.0,
            max_epochs: 100,
            patience: 10,
            random_state: 42,
        }
    }
}

impl HyperParams {
    /// Create with specific sequence length
    pub fn with_seq_len(mut self, seq_len: usize) -> Self {
        self.seq_len = seq_len;
        self
    }

    /// Create with specific learning rate
    pub fn with_lr(mut self, lr: f64) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Create with specific batch size
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Create with specific kernel size
    pub fn with_kernel_size(mut self, kernel_size: usize) -> Self {
        self.kernel_size = kernel_size;
        self
    }
}
