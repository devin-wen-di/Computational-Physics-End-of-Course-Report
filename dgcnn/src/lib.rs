//! DGCNN Direction Prediction Model
//!
//! This crate implements the Dynamic Graph Convolutional Neural Network (DGCNN)
//! for predicting track directions in TPC reconstruction.
//!
//! # Modules
//! - `data`: Data loading and preprocessing
//! - `knn`: K-Nearest Neighbors graph construction
//! - `model`: Neural network architecture (EdgeConv, Attention Pooling)
//! - `training`: Training loop and optimization
//! - `inference`: Prediction and evaluation

pub mod data;
pub mod knn;
pub mod model;
pub mod training;
pub mod inference;

pub use data::{DgcnnDataset, DataLoader};
pub use knn::build_knn_graph;
pub use model::{PointCloudDirectionGNN, EdgeConv, AttentionPooling, ModelConfig};
pub use training::{Trainer, TrainConfig};
pub use inference::Predictor;
