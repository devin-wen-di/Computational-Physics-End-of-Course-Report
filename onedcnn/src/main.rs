//! 1DCNN Direction Prediction CLI
//!
//! Command-line interface for training, evaluation, and grid search.
//!
//! # Usage
//!
//! ```bash
//! # Train a model
//! onedcnn train --data-dir data/interim/skeleton --checkpoint-dir models/onedcnn
//!
//! # Run grid search
//! onedcnn grid-search --data-dir data/interim/skeleton/1000KeV.pkl --kev 1000
//!
//! # Predict with a trained model
//! onedcnn predict --model models/onedcnn/best.safetensors --input data/test.pkl
//!
//! # Evaluate a model
//! onedcnn evaluate --model models/onedcnn/best.safetensors --data-dir data/interim/skeleton
//! ```

use anyhow::Result;
use candle_core::Device;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

use onedcnn::{
    GridSearchConfig, MeshOptimizer, ModelConfig, OneDCNNDataset, Predictor, TrainConfig, Trainer,
};

#[derive(Parser)]
#[command(name = "onedcnn")]
#[command(about = "1D CNN direction prediction for TPC reconstruction")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Train a 1DCNN model
    Train {
        /// Path to data directory
        #[arg(short, long)]
        data_dir: PathBuf,

        /// Path to save checkpoints
        #[arg(short, long, default_value = "models/onedcnn")]
        checkpoint_dir: PathBuf,

        /// Sequence length
        #[arg(long, default_value = "128")]
        seq_len: usize,

        /// Learning rate
        #[arg(long, default_value = "0.001")]
        lr: f64,

        /// Batch size
        #[arg(long, default_value = "32")]
        batch_size: usize,

        /// Kernel size
        #[arg(long, default_value = "5")]
        kernel_size: usize,

        /// Max epochs
        #[arg(long, default_value = "100")]
        epochs: usize,

        /// Early stopping patience
        #[arg(long, default_value = "10")]
        patience: usize,

        /// Use CPU only
        #[arg(long)]
        cpu: bool,
    },

    /// Run grid search optimization
    GridSearch {
        /// Path to data directory
        #[arg(short, long)]
        data_dir: PathBuf,

        /// Energy level (keV)
        #[arg(long)]
        kev: u32,

        /// Path to save checkpoints
        #[arg(short, long, default_value = "models/onedcnn")]
        checkpoint_dir: PathBuf,

        /// Path to save results CSV
        #[arg(long, default_value = "results/onedcnn_grid_search.csv")]
        output_csv: PathBuf,

        /// Max epochs per configuration
        #[arg(long, default_value = "100")]
        max_epochs: usize,

        /// Use CPU only
        #[arg(long)]
        cpu: bool,
    },

    /// Predict directions using a trained model
    Predict {
        /// Path to model checkpoint
        #[arg(short, long)]
        model: PathBuf,

        /// Path to input data
        #[arg(short, long)]
        input: PathBuf,

        /// Path to output JSON
        #[arg(short, long, default_value = "results/predictions.json")]
        output: PathBuf,

        /// Sequence length
        #[arg(long, default_value = "128")]
        seq_len: usize,

        /// Batch size
        #[arg(long, default_value = "64")]
        batch_size: usize,

        /// Use CPU only
        #[arg(long)]
        cpu: bool,
    },

    /// Evaluate a trained model
    Evaluate {
        /// Path to model checkpoint
        #[arg(short, long)]
        model: PathBuf,

        /// Path to data directory
        #[arg(short, long)]
        data_dir: PathBuf,

        /// Sequence length
        #[arg(long, default_value = "128")]
        seq_len: usize,

        /// Batch size
        #[arg(long, default_value = "64")]
        batch_size: usize,

        /// Use CPU only
        #[arg(long)]
        cpu: bool,
    },
}

fn get_device(cpu: bool) -> Result<Device> {
    if cpu {
        Ok(Device::Cpu)
    } else {
        match Device::cuda_if_available(0) {
            Ok(d) => {
                log::info!("Using CUDA device");
                Ok(d)
            }
            Err(_) => {
                log::info!("CUDA not available, using CPU");
                Ok(Device::Cpu)
            }
        }
    }
}

fn main() -> Result<()> {
    // Initialize logging
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Train {
            data_dir,
            checkpoint_dir,
            seq_len,
            lr,
            batch_size,
            kernel_size,
            epochs,
            patience,
            cpu,
        } => {
            let device = get_device(cpu)?;

            log::info!("Loading dataset from {:?}", data_dir);
            let dataset = OneDCNNDataset::from_directory(&data_dir, seq_len, 10.0, device.clone())?;

            if dataset.is_empty() {
                anyhow::bail!("Dataset is empty");
            }

            log::info!("Loaded {} samples", dataset.len());

            // Split dataset
            let (train_idx, val_idx, test_idx) = dataset.split(0.70, 0.15, 42);
            log::info!(
                "Split: train={}, val={}, test={}",
                train_idx.len(),
                val_idx.len(),
                test_idx.len()
            );

            // Create config
            let config = TrainConfig {
                train_data_path: data_dir.to_string_lossy().to_string(),
                checkpoint_path: checkpoint_dir.to_string_lossy().to_string(),
                hyperparams: onedcnn::HyperParams {
                    seq_len,
                    learning_rate: lr,
                    batch_size,
                    kernel_size,
                    max_epochs: epochs,
                    patience,
                    ..Default::default()
                },
                ..Default::default()
            };

            // Train
            let trainer = Trainer::new(config, device)?;
            let results = trainer.train(&dataset, &train_idx, &val_idx)?;

            // Evaluate on test set
            let test_rmse = trainer.evaluate_test(&dataset, &test_idx)?;
            log::info!("Test RMSE: {:.3}°", test_rmse);

            // Save training history
            let history_path = format!("{}/training_history.json", checkpoint_dir.display());
            let history_json = serde_json::to_string_pretty(&results)?;
            std::fs::write(&history_path, history_json)?;
            log::info!("Saved training history to {}", history_path);
        }

        Commands::GridSearch {
            data_dir,
            kev,
            checkpoint_dir,
            output_csv,
            max_epochs,
            cpu,
        } => {
            let device = get_device(cpu)?;

            // Create output directories
            std::fs::create_dir_all(&checkpoint_dir)?;
            if let Some(parent) = output_csv.parent() {
                std::fs::create_dir_all(parent)?;
            }

            // Configure grid search
            let config = GridSearchConfig {
                seq_len_list: vec![64, 128, 256],
                lr_list: vec![1e-3, 5e-4, 1e-4],
                batch_size_list: vec![16, 32, 64],
                kernel_size_list: vec![5, 9],
                max_epochs,
                ..Default::default()
            };

            log::info!(
                "Starting grid search with {} configurations",
                config.total_configs()
            );

            // Run grid search
            let mut optimizer = MeshOptimizer::new(config, device);
            let (best_result, best_rmse) = optimizer.run(&data_dir, kev, &checkpoint_dir)?;

            log::info!("\n=== Grid Search Complete ===");
            log::info!("Best configuration:");
            log::info!("  seq_len: {}", best_result.seq_len);
            log::info!("  learning_rate: {}", best_result.lr);
            log::info!("  batch_size: {}", best_result.batch_size);
            log::info!("  kernel_size: {}", best_result.kernel_size);
            log::info!("  Test RMSE: {:.3}°", best_rmse);

            // Save results
            optimizer.save_results_csv(&output_csv)?;
            log::info!("Saved results to {:?}", output_csv);
        }

        Commands::Predict {
            model,
            input,
            output,
            seq_len,
            batch_size,
            cpu,
        } => {
            let device = get_device(cpu)?;

            // Load model
            let config = ModelConfig {
                seq_len,
                kernel_size: 5,
                ..Default::default()
            };

            let mut predictor = Predictor::new(&config, device.clone())?;
            predictor.load(&model)?;

            // Load dataset
            log::info!("Loading data from {:?}", input);
            let dataset = OneDCNNDataset::from_directory(&input, seq_len, 10.0, device)?;

            log::info!("Predicting on {} samples", dataset.len());
            let results = predictor.predict_dataset(&dataset, batch_size)?;

            // Save results
            if let Some(parent) = output.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let json = serde_json::to_string_pretty(&results)?;
            std::fs::write(&output, json)?;

            log::info!("Saved {} predictions to {:?}", results.len(), output);

            // Print summary
            let errors: Vec<f64> = results
                .iter()
                .filter_map(|r| r.angular_error)
                .collect();
            if !errors.is_empty() {
                let rmse = onedcnn::inference::compute_rmse(&errors);
                log::info!("Overall RMSE: {:.3}°", rmse);
            }
        }

        Commands::Evaluate {
            model,
            data_dir,
            seq_len,
            batch_size,
            cpu,
        } => {
            let device = get_device(cpu)?;

            // Load model
            let config = ModelConfig {
                seq_len,
                kernel_size: 5,
                ..Default::default()
            };

            let mut evaluator = onedcnn::Evaluator::new(&config, device.clone())?;
            evaluator.load(&model)?;

            // Load dataset
            log::info!("Loading data from {:?}", data_dir);
            let dataset = OneDCNNDataset::from_directory(&data_dir, seq_len, 10.0, device)?;

            log::info!("Evaluating on {} samples", dataset.len());

            // Evaluate on all samples
            let indices: Vec<usize> = (0..dataset.len()).collect();
            let metrics = evaluator.evaluate(&dataset, &indices, batch_size)?;

            log::info!("\n=== Evaluation Results ===");
            log::info!("Samples: {}", metrics.n_samples);
            log::info!("Mean Error: {:.3}°", metrics.mean_error);
            log::info!("Median Error: {:.3}°", metrics.median_error);
            log::info!("Std Error: {:.3}°", metrics.std_error);
            log::info!("RMSE: {:.3}°", metrics.rmse);
            log::info!("25th Percentile: {:.3}°", metrics.p25);
            log::info!("75th Percentile: {:.3}°", metrics.p75);
            log::info!("90th Percentile: {:.3}°", metrics.p90);
            log::info!("Max Error: {:.3}°", metrics.max_error);
        }
    }

    Ok(())
}
