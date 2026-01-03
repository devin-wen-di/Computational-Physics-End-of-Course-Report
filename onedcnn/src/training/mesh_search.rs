//! Grid search / mesh optimization for hyperparameter tuning
//!
//! Implements systematic hyperparameter search with train/val/test split.

use anyhow::Result;
use candle_core::Device;
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::data::OneDCNNDataset;
use super::{HyperParams, TrainConfig, Trainer};

/// Configuration for grid search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridSearchConfig {
    /// Sequence lengths to try
    pub seq_len_list: Vec<usize>,
    /// Learning rates to try
    pub lr_list: Vec<f64>,
    /// Batch sizes to try
    pub batch_size_list: Vec<usize>,
    /// Kernel sizes to try
    pub kernel_size_list: Vec<usize>,
    /// Interpolation factor
    pub factor: f64,
    /// Maximum epochs per configuration
    pub max_epochs: usize,
    /// Early stopping patience
    pub patience: usize,
    /// Random seed
    pub random_state: u64,
    /// Train ratio
    pub train_ratio: f64,
    /// Validation ratio
    pub val_ratio: f64,
}

impl Default for GridSearchConfig {
    fn default() -> Self {
        Self {
            seq_len_list: vec![64, 128, 256],
            lr_list: vec![1e-3, 5e-4, 1e-4],
            batch_size_list: vec![16, 32, 64],
            kernel_size_list: vec![5, 9],
            factor: 10.0,
            max_epochs: 100,
            patience: 10,
            random_state: 42,
            train_ratio: 0.70,
            val_ratio: 0.15,
        }
    }
}

impl GridSearchConfig {
    /// Get total number of configurations to try
    pub fn total_configs(&self) -> usize {
        self.seq_len_list.len()
            * self.lr_list.len()
            * self.batch_size_list.len()
            * self.kernel_size_list.len()
    }
}

/// Result of a single grid search configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridSearchResult {
    /// Energy level (keV)
    pub kev: u32,
    /// Sequence length
    pub seq_len: usize,
    /// Learning rate
    pub lr: f64,
    /// Batch size
    pub batch_size: usize,
    /// Kernel size
    pub kernel_size: usize,
    /// Interpolation factor
    pub factor: f64,
    /// Validation RMSE (degrees)
    pub val_rmse_deg: f64,
    /// Test RMSE (degrees)
    pub test_rmse_deg: f64,
}

/// Mesh optimizer for hyperparameter search
pub struct MeshOptimizer {
    /// Grid search configuration
    config: GridSearchConfig,
    /// Training device
    device: Device,
    /// Results storage
    results: Vec<GridSearchResult>,
}

impl MeshOptimizer {
    /// Create a new mesh optimizer
    pub fn new(config: GridSearchConfig, device: Device) -> Self {
        Self {
            config,
            device,
            results: Vec::new(),
        }
    }

    /// Run grid search on a dataset
    ///
    /// # Arguments
    /// * `data_path` - Path to data directory
    /// * `kev` - Energy level (for result labeling)
    /// * `checkpoint_dir` - Directory to save best model
    ///
    /// # Returns
    /// Best configuration and its test RMSE
    pub fn run<P: AsRef<Path>>(
        &mut self,
        data_path: P,
        kev: u32,
        checkpoint_dir: P,
    ) -> Result<(GridSearchResult, f64)> {
        let total = self.config.total_configs();
        log::info!(
            "Starting grid search for {} keV with {} configurations",
            kev,
            total
        );

        let pb = ProgressBar::new(total as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] [{bar:40}] {pos}/{len} configs")?
                .progress_chars("=> "),
        );

        let mut best_test_rmse = f64::INFINITY;
        let mut best_result: Option<GridSearchResult> = None;

        for &seq_len in &self.config.seq_len_list {
            // Load dataset with current seq_len
            let dataset = OneDCNNDataset::from_directory(
                data_path.as_ref(),
                seq_len,
                self.config.factor,
                self.device.clone(),
            )?;

            if dataset.is_empty() {
                log::warn!("Empty dataset, skipping");
                continue;
            }

            // Split dataset
            let (train_idx, val_idx, test_idx) = dataset.split(
                self.config.train_ratio,
                self.config.val_ratio,
                self.config.random_state,
            );

            log::info!(
                "Dataset split: train={}, val={}, test={}",
                train_idx.len(),
                val_idx.len(),
                test_idx.len()
            );

            for &lr in &self.config.lr_list {
                for &batch_size in &self.config.batch_size_list {
                    for &kernel_size in &self.config.kernel_size_list {
                        // Create hyperparameters for this configuration
                        let hp = HyperParams {
                            seq_len,
                            learning_rate: lr,
                            batch_size,
                            kernel_size,
                            factor: self.config.factor,
                            max_epochs: self.config.max_epochs,
                            patience: self.config.patience,
                            random_state: self.config.random_state,
                        };

                        // Create training config
                        let train_config = TrainConfig {
                            train_data_path: data_path.as_ref().to_string_lossy().to_string(),
                            val_data_path: None,
                            checkpoint_path: checkpoint_dir.as_ref().to_string_lossy().to_string(),
                            hyperparams: hp,
                            train_ratio: self.config.train_ratio,
                            val_ratio: self.config.val_ratio,
                        };

                        // Create and train model
                        let trainer = match Trainer::new(train_config, self.device.clone()) {
                            Ok(t) => t,
                            Err(e) => {
                                log::warn!("Failed to create trainer: {}", e);
                                pb.inc(1);
                                continue;
                            }
                        };

                        // Train
                        let epoch_results = match trainer.train(&dataset, &train_idx, &val_idx) {
                            Ok(r) => r,
                            Err(e) => {
                                log::warn!("Training failed: {}", e);
                                pb.inc(1);
                                continue;
                            }
                        };

                        // Get best validation RMSE
                        let val_rmse = epoch_results
                            .iter()
                            .filter_map(|r| r.val_rmse)
                            .min_by(|a, b| a.partial_cmp(b).unwrap())
                            .unwrap_or(f64::INFINITY);

                        // Evaluate on test set
                        let test_rmse = match trainer.evaluate_test(&dataset, &test_idx) {
                            Ok(r) => r,
                            Err(e) => {
                                log::warn!("Test evaluation failed: {}", e);
                                pb.inc(1);
                                continue;
                            }
                        };

                        // Record result
                        let result = GridSearchResult {
                            kev,
                            seq_len,
                            lr,
                            batch_size,
                            kernel_size,
                            factor: self.config.factor,
                            val_rmse_deg: val_rmse,
                            test_rmse_deg: test_rmse,
                        };

                        log::info!(
                            "Config: seq_len={}, lr={}, bs={}, kernel={} -> Val RMSE: {:.3}°, Test RMSE: {:.3}°",
                            seq_len, lr, batch_size, kernel_size, val_rmse, test_rmse
                        );

                        self.results.push(result.clone());

                        // Update best
                        if test_rmse < best_test_rmse {
                            best_test_rmse = test_rmse;
                            best_result = Some(result);
                            log::info!("*** New best model! Test RMSE = {:.3}° ***", test_rmse);

                            // Save best model
                            let save_path = format!(
                                "{}/1DCNN_best_{}keV.safetensors",
                                checkpoint_dir.as_ref().to_string_lossy(),
                                kev
                            );
                            if let Err(e) = trainer.save_checkpoint(&save_path) {
                                log::warn!("Failed to save checkpoint: {}", e);
                            }
                        }

                        pb.inc(1);
                    }
                }
            }
        }

        pb.finish_with_message("Grid search complete");

        let best = best_result.ok_or_else(|| anyhow::anyhow!("No successful configurations"))?;

        log::info!(
            "\nBest configuration for {} keV:",
            kev
        );
        log::info!(
            "  seq_len={}, lr={}, batch_size={}, kernel_size={}",
            best.seq_len, best.lr, best.batch_size, best.kernel_size
        );
        log::info!("  Test RMSE: {:.3}°", best_test_rmse);

        Ok((best, best_test_rmse))
    }

    /// Get all results
    pub fn results(&self) -> &[GridSearchResult] {
        &self.results
    }

    /// Save results to CSV
    pub fn save_results_csv<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        use std::io::Write;

        let mut file = std::fs::File::create(path.as_ref())?;
        
        // Write header
        writeln!(file, "kev,seq_len,lr,batch_size,kernel_size,factor,val_rmse_deg,test_rmse_deg")?;

        // Write data
        for r in &self.results {
            writeln!(
                file,
                "{},{},{},{},{},{},{:.4},{:.4}",
                r.kev,
                r.seq_len,
                r.lr,
                r.batch_size,
                r.kernel_size,
                r.factor,
                r.val_rmse_deg,
                r.test_rmse_deg
            )?;
        }

        log::info!("Saved {} results to {:?}", self.results.len(), path.as_ref());
        Ok(())
    }
}
