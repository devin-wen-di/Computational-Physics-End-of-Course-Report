//! Training loop implementation with early stopping

use anyhow::Result;
use candle_core::Device;
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarMap};
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::data::{DataLoader, OneDCNNDataset};
use crate::neural_network::{cosine_loss, create_var_builder, min_angle_error, Dir1DCNN, ModelConfig};

use super::HyperParams;

/// Training configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Path to training data directory
    pub train_data_path: String,
    /// Path to validation data (optional)
    pub val_data_path: Option<String>,
    /// Path to save checkpoints
    pub checkpoint_path: String,
    /// Hyperparameters
    pub hyperparams: HyperParams,
    /// Train/val/test split ratios
    pub train_ratio: f64,
    pub val_ratio: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            train_data_path: "data/interim/skeleton".to_string(),
            val_data_path: None,
            checkpoint_path: "models/onedcnn".to_string(),
            hyperparams: HyperParams::default(),
            train_ratio: 0.70,
            val_ratio: 0.15,
        }
    }
}

/// Result for a single training epoch
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochResult {
    /// Epoch number (1-indexed)
    pub epoch: usize,
    /// Training loss
    pub train_loss: f64,
    /// Validation loss (if available)
    pub val_loss: Option<f64>,
    /// Training RMSE angle error (degrees)
    pub train_rmse: f64,
    /// Validation RMSE angle error (degrees)
    pub val_rmse: Option<f64>,
}

/// Trainer for 1DCNN model
pub struct Trainer {
    /// Model
    model: Dir1DCNN,
    /// Variable map for parameters
    varmap: VarMap,
    /// Training device
    #[allow(dead_code)]
    device: Device,
    /// Configuration
    config: TrainConfig,
}

impl Trainer {
    /// Create a new trainer
    ///
    /// # Arguments
    /// * `config` - Training configuration
    /// * `device` - Device for training
    pub fn new(config: TrainConfig, device: Device) -> Result<Self> {
        let (varmap, vb) = create_var_builder(&device)?;

        let model_config = ModelConfig {
            seq_len: config.hyperparams.seq_len,
            kernel_size: config.hyperparams.kernel_size,
            learning_rate: config.hyperparams.learning_rate,
            batch_size: config.hyperparams.batch_size,
            ..Default::default()
        };

        let model = Dir1DCNN::new(&model_config, vb)?;

        Ok(Self {
            model,
            varmap,
            device,
            config,
        })
    }

    /// Train the model
    ///
    /// # Arguments
    /// * `train_dataset` - Training dataset
    /// * `val_indices` - Validation sample indices
    ///
    /// # Returns
    /// Vector of epoch results
    pub fn train(
        &self,
        dataset: &OneDCNNDataset,
        train_indices: &[usize],
        val_indices: &[usize],
    ) -> Result<Vec<EpochResult>> {
        let hp = &self.config.hyperparams;
        let mut results = Vec::new();

        // Create checkpoint directory
        std::fs::create_dir_all(&self.config.checkpoint_path)?;

        // Create optimizer
        let params = ParamsAdamW {
            lr: hp.learning_rate,
            weight_decay: 1e-4,
            ..Default::default()
        };
        let mut optimizer = AdamW::new(self.varmap.all_vars(), params)?;

        // Create data loaders
        let mut train_loader = DataLoader::new(
            dataset,
            train_indices.to_vec(),
            hp.batch_size,
            true,  // shuffle
            false, // don't drop last
        );

        let mut val_loader = DataLoader::new(
            dataset,
            val_indices.to_vec(),
            hp.batch_size,
            false, // no shuffle
            false,
        );

        // Early stopping
        let mut best_val_loss = f64::INFINITY;
        let mut wait = 0;
        // We'll use VarMap's save/load instead of storing state manually
        let mut _best_epoch = 0;

        // Progress bar
        let pb = ProgressBar::new(hp.max_epochs as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})")?
                .progress_chars("#>-"),
        );

        for epoch in 1..=hp.max_epochs {
            // Training phase
            let (train_loss, train_rmse) = self.train_epoch(&mut train_loader, &mut optimizer)?;

            // Validation phase
            let (val_loss, val_rmse) = self.evaluate(&mut val_loader)?;

            // Record results
            let result = EpochResult {
                epoch,
                train_loss,
                train_rmse,
                val_loss: Some(val_loss),
                val_rmse: Some(val_rmse),
            };
            results.push(result);

            // Early stopping check
            if val_loss < best_val_loss - 1e-6 {
                best_val_loss = val_loss;
                wait = 0;
                _best_epoch = epoch;
                // Save best checkpoint immediately
                let best_path = format!("{}/best_model.safetensors", self.config.checkpoint_path);
                self.varmap.save(&best_path)?;
            } else {
                wait += 1;
                if wait >= hp.patience {
                    log::info!("Early stopping at epoch {}", epoch);
                    break;
                }
            }

            pb.inc(1);
            log::info!(
                "Epoch {:3} | Train Loss: {:.4} | Val Loss: {:.4} | Train RMSE: {:.2}° | Val RMSE: {:.2}°",
                epoch, train_loss, val_loss, train_rmse, val_rmse
            );
        }

        pb.finish_with_message("Training complete");

        // Best model was already saved during training
        log::info!(
            "Best model saved to {}/best_model.safetensors",
            self.config.checkpoint_path
        );

        Ok(results)
    }

    /// Train for one epoch
    fn train_epoch(
        &self,
        loader: &mut DataLoader,
        optimizer: &mut AdamW,
    ) -> Result<(f64, f64)> {
        let mut total_loss = 0.0;
        let mut total_rmse = 0.0;
        let mut n_samples = 0usize;

        for batch_result in loader.iter() {
            let (input, target) = batch_result?;
            let batch_size = input.dims()[0];

            // Forward pass
            let output = self.model.forward(&input)?;

            // Compute loss
            let loss = cosine_loss(&output, &target)?;

            // Backward pass
            optimizer.backward_step(&loss)?;

            // Compute metrics
            let loss_val: f32 = loss.to_scalar()?;
            total_loss += loss_val as f64 * batch_size as f64;

            // Compute angle error
            let angles = min_angle_error(&output, &target)?;
            let angles_vec: Vec<f32> = angles.to_vec1()?;
            let rmse: f64 = angles_vec.iter().map(|&a| (a as f64).powi(2)).sum();
            total_rmse += rmse;

            n_samples += batch_size;
        }

        let avg_loss = total_loss / n_samples as f64;
        let avg_rmse = (total_rmse / n_samples as f64).sqrt();

        Ok((avg_loss, avg_rmse))
    }

    /// Evaluate on validation set
    fn evaluate(&self, loader: &mut DataLoader) -> Result<(f64, f64)> {
        let mut total_loss = 0.0;
        let mut total_rmse = 0.0;
        let mut n_samples = 0usize;

        for batch_result in loader.iter() {
            let (input, target) = batch_result?;
            let batch_size = input.dims()[0];

            // Forward pass (no gradient)
            let output = self.model.forward(&input)?;

            // Compute loss
            let loss = cosine_loss(&output, &target)?;
            let loss_val: f32 = loss.to_scalar()?;
            total_loss += loss_val as f64 * batch_size as f64;

            // Compute angle error
            let angles = min_angle_error(&output, &target)?;
            let angles_vec: Vec<f32> = angles.to_vec1()?;
            let rmse: f64 = angles_vec.iter().map(|&a| (a as f64).powi(2)).sum();
            total_rmse += rmse;

            n_samples += batch_size;
        }

        let avg_loss = total_loss / n_samples as f64;
        let avg_rmse = (total_rmse / n_samples as f64).sqrt();

        Ok((avg_loss, avg_rmse))
    }

    /// Save model checkpoint
    pub fn save_checkpoint<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.varmap.save(path.as_ref())?;
        log::info!("Saved checkpoint to {:?}", path.as_ref());
        Ok(())
    }

    /// Load model checkpoint
    pub fn load_checkpoint<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        self.varmap.load(path.as_ref())?;
        log::info!("Loaded checkpoint from {:?}", path.as_ref());
        Ok(())
    }

    /// Get test RMSE
    pub fn evaluate_test(&self, dataset: &OneDCNNDataset, test_indices: &[usize]) -> Result<f64> {
        let hp = &self.config.hyperparams;
        let mut test_loader = DataLoader::new(
            dataset,
            test_indices.to_vec(),
            hp.batch_size,
            false,
            false,
        );

        let (_, rmse) = self.evaluate(&mut test_loader)?;
        Ok(rmse)
    }
}
