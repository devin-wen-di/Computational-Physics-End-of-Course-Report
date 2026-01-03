//! Training module for DGCNN
//!
//! This module provides training functionality including:
//! - Training loop with progress tracking
//! - Validation and evaluation
//! - Model checkpointing
//! - Hyperparameter optimization

use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::{Optimizer, VarMap, AdamW, ParamsAdamW};
use crate::data::{DgcnnDataset, DataLoader};
use crate::model::{create_var_builder, ModelConfig, PointCloudDirectionGNN};
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Training configuration
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TrainConfig {
    /// Model configuration
    pub model: ModelConfig,
    /// Path to training data
    pub train_data_path: String,
    /// Path to validation data (optional)
    pub val_data_path: Option<String>,
    /// Path to save model checkpoints
    pub checkpoint_path: String,
    /// Hop threshold for extracting head points
    pub hop_threshold: usize,
    /// Maximum points per sample
    pub max_points: usize,
    /// Save checkpoint every N epochs
    pub save_every: usize,
    /// Early stopping patience
    pub patience: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            model: ModelConfig::default(),
            train_data_path: "data/interim/skeleton".to_string(),
            val_data_path: None,
            checkpoint_path: "models/dgcnn".to_string(),
            hop_threshold: 3,
            max_points: 512,
            save_every: 10,
            patience: 20,
        }
    }
}

/// Training result for one epoch
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochResult {
    pub epoch: usize,
    pub train_loss: f64,
    pub train_angular_error: f64,
    pub val_loss: Option<f64>,
    pub val_angular_error: Option<f64>,
}

/// Trainer for DGCNN model
pub struct Trainer {
    /// Variable map containing model parameters
    varmap: VarMap,
    /// The model
    model: PointCloudDirectionGNN,
    /// Configuration
    config: TrainConfig,
    /// Device
    device: Device,
    /// Best validation loss for early stopping
    best_val_loss: f64,
    /// Epochs without improvement
    epochs_without_improvement: usize,
}

impl Trainer {
    /// Create a new trainer
    pub fn new(config: TrainConfig, device: Device) -> Result<Self> {
        let (varmap, vb) = create_var_builder(&device)?;
        let model = PointCloudDirectionGNN::new(vb, config.model.k, config.model.dropout)?;

        Ok(Self {
            varmap,
            model,
            config,
            device,
            best_val_loss: f64::INFINITY,
            epochs_without_improvement: 0,
        })
    }

    /// Load model from checkpoint
    pub fn load_checkpoint<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        self.varmap.load(path)?;
        Ok(())
    }

    /// Save model checkpoint
    pub fn save_checkpoint<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.varmap.save(path)?;
        Ok(())
    }

    /// Train for one epoch
    fn train_epoch(
        &self,
        train_loader: &mut DataLoader,
        optimizer: &mut impl Optimizer,
    ) -> Result<(f64, f64)> {
        let mut total_loss = 0.0;
        let mut total_error = 0.0;
        let mut num_batches = 0;

        train_loader.reset();

        while let Some(batch_result) = train_loader.next_batch() {
            let (points, directions, _masks) = batch_result?;

            // Forward pass
            let pred = self.model.forward(&points)?;
            let loss = PointCloudDirectionGNN::compute_loss(&pred, &directions)?;

            // Backward pass
            optimizer.backward_step(&loss)?;

            // Track metrics
            let loss_val: f32 = loss.to_scalar()?;
            let angular_error = compute_mean_angular_error(&pred, &directions)?;

            total_loss += loss_val as f64;
            total_error += angular_error;
            num_batches += 1;
        }

        Ok((
            total_loss / num_batches as f64,
            total_error / num_batches as f64,
        ))
    }

    /// Evaluate on a dataset
    fn evaluate(&self, loader: &mut DataLoader) -> Result<(f64, f64)> {
        let mut total_loss = 0.0;
        let mut total_error = 0.0;
        let mut num_batches = 0;

        loader.reset();

        while let Some(batch_result) = loader.next_batch() {
            let (points, directions, _masks) = batch_result?;

            let pred = self.model.forward(&points)?;
            let loss = PointCloudDirectionGNN::compute_loss(&pred, &directions)?;

            let loss_val: f32 = loss.to_scalar()?;
            let angular_error = compute_mean_angular_error(&pred, &directions)?;

            total_loss += loss_val as f64;
            total_error += angular_error;
            num_batches += 1;
        }

        Ok((
            total_loss / num_batches as f64,
            total_error / num_batches as f64,
        ))
    }

    /// Full training loop
    pub fn train(
        &mut self,
        train_dataset: &DgcnnDataset,
        val_dataset: Option<&DgcnnDataset>,
    ) -> Result<Vec<EpochResult>> {
        let mut results = Vec::new();

        // Create checkpoint directory
        std::fs::create_dir_all(&self.config.checkpoint_path)?;

        // Create optimizer
        let params = ParamsAdamW {
            lr: self.config.model.learning_rate,
            weight_decay: self.config.model.weight_decay,
            ..Default::default()
        };
        let mut optimizer = AdamW::new(self.varmap.all_vars(), params)?;

        // Progress bar
        let pb = ProgressBar::new(self.config.model.epochs as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template(
                    "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
                )?
                .progress_chars("#>-"),
        );

        for epoch in 0..self.config.model.epochs {
            // Training
            let mut train_loader =
                DataLoader::new(train_dataset, self.config.model.batch_size, true);
            let (train_loss, train_error) = self.train_epoch(&mut train_loader, &mut optimizer)?;

            // Validation
            let (val_loss, val_error) = if let Some(val_data) = val_dataset {
                let mut val_loader =
                    DataLoader::new(val_data, self.config.model.batch_size, false);
                let (loss, error) = self.evaluate(&mut val_loader)?;
                (Some(loss), Some(error))
            } else {
                (None, None)
            };

            // Record results
            let result = EpochResult {
                epoch,
                train_loss,
                train_angular_error: train_error,
                val_loss,
                val_angular_error: val_error,
            };
            results.push(result.clone());

            // Log progress
            log::info!(
                "Epoch {}: train_loss={:.4}, train_err={:.2}°{}",
                epoch,
                train_loss,
                train_error,
                val_loss
                    .map(|l| format!(", val_loss={:.4}, val_err={:.2}°", l, val_error.unwrap()))
                    .unwrap_or_default()
            );

            // Early stopping check
            if let Some(loss) = val_loss {
                if loss < self.best_val_loss {
                    self.best_val_loss = loss;
                    self.epochs_without_improvement = 0;

                    // Save best model
                    let best_path = format!("{}/best_model.safetensors", self.config.checkpoint_path);
                    self.save_checkpoint(&best_path)?;
                    log::info!("Saved best model with val_loss={:.4}", loss);
                } else {
                    self.epochs_without_improvement += 1;
                    if self.epochs_without_improvement >= self.config.patience {
                        log::info!(
                            "Early stopping after {} epochs without improvement",
                            self.epochs_without_improvement
                        );
                        break;
                    }
                }
            }

            // Periodic checkpoint
            if (epoch + 1) % self.config.save_every == 0 {
                let path = format!(
                    "{}/checkpoint_epoch_{}.safetensors",
                    self.config.checkpoint_path,
                    epoch + 1
                );
                self.save_checkpoint(&path)?;
            }

            pb.inc(1);
        }

        pb.finish_with_message("Training complete");

        // Save final model
        let final_path = format!("{}/final_model.safetensors", self.config.checkpoint_path);
        self.save_checkpoint(&final_path)?;

        Ok(results)
    }
}

/// Compute mean angular error between predictions and targets
fn compute_mean_angular_error(pred: &Tensor, target: &Tensor) -> Result<f64> {
    let cos_sim = pred.mul(target)?.sum(candle_core::D::Minus1)?;
    let cos_sim_vec: Vec<f32> = cos_sim.to_vec1()?;

    let errors: Vec<f64> = cos_sim_vec
        .iter()
        .map(|&c| (c.abs().min(1.0).acos() * 180.0 / std::f32::consts::PI) as f64)
        .collect();

    Ok(errors.iter().sum::<f64>() / errors.len() as f64)
}

/// Hyperparameter optimization using grid search
pub struct HyperparamOptimizer {
    /// Base configuration
    base_config: TrainConfig,
    /// Device
    device: Device,
}

impl HyperparamOptimizer {
    /// Create a new hyperparameter optimizer
    pub fn new(base_config: TrainConfig, device: Device) -> Self {
        Self {
            base_config,
            device,
        }
    }

    /// Run grid search over hyperparameters
    pub fn grid_search(
        &self,
        k_values: &[usize],
        dropout_values: &[f64],
        lr_values: &[f64],
        train_dataset: &DgcnnDataset,
        val_dataset: &DgcnnDataset,
    ) -> Result<(ModelConfig, f64)> {
        let mut best_config = self.base_config.model.clone();
        let mut best_loss = f64::INFINITY;

        let total_combinations = k_values.len() * dropout_values.len() * lr_values.len();
        log::info!(
            "Starting grid search over {} combinations",
            total_combinations
        );

        for &k in k_values {
            for &dropout in dropout_values {
                for &lr in lr_values {
                    let mut config = self.base_config.clone();
                    config.model.k = k;
                    config.model.dropout = dropout;
                    config.model.learning_rate = lr;
                    config.model.epochs = 20; // Quick search

                    log::info!("Testing k={}, dropout={}, lr={}", k, dropout, lr);

                    let mut trainer = Trainer::new(config, self.device.clone())?;
                    let results = trainer.train(train_dataset, Some(val_dataset))?;

                    if let Some(last_result) = results.last() {
                        if let Some(val_loss) = last_result.val_loss {
                            if val_loss < best_loss {
                                best_loss = val_loss;
                                best_config = ModelConfig {
                                    k,
                                    dropout,
                                    learning_rate: lr,
                                    ..self.base_config.model.clone()
                                };
                                log::info!(
                                    "New best: k={}, dropout={}, lr={}, loss={:.4}",
                                    k,
                                    dropout,
                                    lr,
                                    val_loss
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok((best_config, best_loss))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = TrainConfig::default();
        assert_eq!(config.model.k, 20);
        assert_eq!(config.model.epochs, 100);
    }
}
