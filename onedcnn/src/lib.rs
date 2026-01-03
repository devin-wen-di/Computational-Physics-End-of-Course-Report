//! 1D CNN Direction Prediction for TPC Reconstruction
//!
//! This crate provides a 1D convolutional neural network for predicting
//! particle direction from skeleton sequences in Time Projection Chamber
//! (TPC) event data.
//!
//! # Overview
//!
//! The 1DCNN algorithm processes skeleton coordinate sequences and predicts
//! the initial direction of particles. It follows this pipeline:
//!
//! 1. **Data Loading**: Load skeleton data from pickle files
//! 2. **Preprocessing**: Uniform arc-length interpolation of skeletons
//! 3. **Model**: 1D CNN with BatchNorm and adaptive pooling
//! 4. **Training**: Adam optimizer with early stopping
//! 5. **Inference**: Batch prediction with direction normalization
//!
//! # Architecture
//!
//! ```text
//! Input [batch, 3, seq_len]
//!     │
//!     ├── Conv1d(3→32, k) + ReLU + BatchNorm
//!     │
//!     ├── Conv1d(32→64, k) + ReLU + BatchNorm
//!     │
//!     ├── AdaptiveAvgPool1d(seq_len)
//!     │
//!     ├── Flatten → Linear(64*seq_len → 128) + ReLU
//!     │
//!     └── Linear(128 → 3) → L2 Normalize
//!
//! Output [batch, 3] (unit direction vectors)
//! ```
//!
//! # Example
//!
//! ```rust,ignore
//! use onedcnn::{OneDCNNDataset, Dir1DCNN, ModelConfig, Trainer, TrainConfig};
//! use candle_core::Device;
//!
//! // Load data
//! let dataset = OneDCNNDataset::from_directory(
//!     "data/interim/skeleton",
//!     128,  // seq_len
//!     10.0, // factor
//!     Device::cuda_if_available(0)?,
//! )?;
//!
//! // Split data
//! let (train_idx, val_idx, test_idx) = dataset.split(0.7, 0.15, 42);
//!
//! // Train
//! let config = TrainConfig::default();
//! let trainer = Trainer::new(config, Device::cuda_if_available(0)?)?;
//! let results = trainer.train(&dataset, &train_idx, &val_idx)?;
//! ```

pub mod data;
pub mod inference;
pub mod neural_network;
pub mod training;

// Re-export main types
pub use data::{OneDCNNDataset, DataLoader, Sample};
pub use inference::{Evaluator, EvaluationMetrics, Predictor};
pub use neural_network::{Dir1DCNN, ModelConfig};
pub use training::{GridSearchConfig, GridSearchResult, HyperParams, MeshOptimizer, TrainConfig, Trainer};
