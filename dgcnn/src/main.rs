//! DGCNN Direction Prediction CLI
//!
//! This binary provides command-line interface for training, optimizing,
//! and running inference with the DGCNN model.

use anyhow::Result;
use clap::{Parser, Subcommand};
use candle_core::Device;
use env_logger::Builder;
use log::LevelFilter;

use dgcnn::{
    data::DgcnnDataset,
    inference::{predict_from_skeleton_files, Predictor},
    model::ModelConfig,
    training::{HyperparamOptimizer, TrainConfig, Trainer},
};

#[derive(Parser)]
#[command(name = "dgcnn")]
#[command(about = "DGCNN Direction Prediction for TPC Reconstruction")]
#[command(version = "0.1.0")]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Use GPU if available
    #[arg(long, global = true, default_value = "false")]
    gpu: bool,

    /// Verbosity level
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
}

#[derive(Subcommand)]
enum Commands {
    /// Train the DGCNN model
    Train {
        /// Path to training data directory
        #[arg(short, long)]
        train_data: String,

        /// Path to validation data directory (optional)
        #[arg(short, long)]
        val_data: Option<String>,

        /// Path to save model checkpoints
        #[arg(short, long, default_value = "models/dgcnn")]
        output: String,

        /// Number of nearest neighbors for EdgeConv
        #[arg(short, long, default_value = "20")]
        k: usize,

        /// Dropout rate
        #[arg(long, default_value = "0.3")]
        dropout: f64,

        /// Learning rate
        #[arg(short, long, default_value = "0.001")]
        lr: f64,

        /// Batch size
        #[arg(short, long, default_value = "32")]
        batch_size: usize,

        /// Number of epochs
        #[arg(short, long, default_value = "100")]
        epochs: usize,

        /// Hop threshold for head point extraction
        #[arg(long, default_value = "3")]
        hop_threshold: usize,

        /// Maximum points per sample
        #[arg(long, default_value = "512")]
        max_points: usize,

        /// Early stopping patience
        #[arg(long, default_value = "20")]
        patience: usize,
    },

    /// Optimize hyperparameters
    Optimize {
        /// Path to training data directory
        #[arg(short, long)]
        train_data: String,

        /// Path to validation data directory
        #[arg(short, long)]
        val_data: String,

        /// Path to save best model
        #[arg(short, long, default_value = "models/dgcnn_optimized")]
        output: String,

        /// K values to search (comma-separated)
        #[arg(long, default_value = "10,20,30")]
        k_values: String,

        /// Dropout values to search (comma-separated)
        #[arg(long, default_value = "0.2,0.3,0.4")]
        dropout_values: String,

        /// Learning rate values to search (comma-separated)
        #[arg(long, default_value = "0.0001,0.001,0.01")]
        lr_values: String,

        /// Hop threshold for head point extraction
        #[arg(long, default_value = "3")]
        hop_threshold: usize,

        /// Maximum points per sample
        #[arg(long, default_value = "512")]
        max_points: usize,
    },

    /// Run prediction on skeleton data
    Predict {
        /// Path to model checkpoint
        #[arg(short, long)]
        model: String,

        /// Path to input skeleton data directory
        #[arg(short, long)]
        input: String,

        /// Path to save predictions
        #[arg(short, long)]
        output: String,

        /// Number of nearest neighbors (must match training)
        #[arg(short, long, default_value = "20")]
        k: usize,

        /// Dropout rate (must match training)
        #[arg(long, default_value = "0.3")]
        dropout: f64,

        /// Batch size for inference
        #[arg(short, long, default_value = "64")]
        batch_size: usize,

        /// Hop threshold for head point extraction
        #[arg(long, default_value = "3")]
        hop_threshold: usize,

        /// Maximum points per sample
        #[arg(long, default_value = "512")]
        max_points: usize,
    },

    /// Evaluate model on test data
    Evaluate {
        /// Path to model checkpoint
        #[arg(short, long)]
        model: String,

        /// Path to test data directory
        #[arg(short, long)]
        test_data: String,

        /// Number of nearest neighbors (must match training)
        #[arg(short, long, default_value = "20")]
        k: usize,

        /// Dropout rate (must match training)
        #[arg(long, default_value = "0.3")]
        dropout: f64,

        /// Batch size for evaluation
        #[arg(short, long, default_value = "64")]
        batch_size: usize,

        /// Hop threshold for head point extraction
        #[arg(long, default_value = "3")]
        hop_threshold: usize,

        /// Maximum points per sample
        #[arg(long, default_value = "512")]
        max_points: usize,
    },
}

fn get_device(use_gpu: bool) -> Device {
    if use_gpu {
        match Device::cuda_if_available(0) {
            Ok(device) if device.is_cuda() => {
                log::info!("Using CUDA device");
                device
            }
            _ => {
                log::info!("CUDA not available, using CPU");
                Device::Cpu
            }
        }
    } else {
        log::info!("Using CPU device");
        Device::Cpu
    }
}

fn setup_logging(verbosity: u8) {
    let level = match verbosity {
        0 => LevelFilter::Warn,
        1 => LevelFilter::Info,
        2 => LevelFilter::Debug,
        _ => LevelFilter::Trace,
    };

    Builder::new()
        .filter_level(level)
        .format_timestamp_millis()
        .init();
}

fn parse_values<T: std::str::FromStr>(s: &str) -> Result<Vec<T>>
where
    T::Err: std::fmt::Debug,
{
    s.split(',')
        .map(|v| {
            v.trim()
                .parse::<T>()
                .map_err(|e| anyhow::anyhow!("Parse error: {:?}", e))
        })
        .collect()
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    setup_logging(cli.verbose);

    let device = get_device(cli.gpu);

    match cli.command {
        Commands::Train {
            train_data,
            val_data,
            output,
            k,
            dropout,
            lr,
            batch_size,
            epochs,
            hop_threshold,
            max_points,
            patience,
        } => {
            log::info!("Starting training...");

            // Load datasets
            log::info!("Loading training data from {}", train_data);
            let train_dataset =
                DgcnnDataset::from_directory(&train_data, device.clone(), hop_threshold, max_points)?;
            log::info!("Loaded {} training events", train_dataset.len());

            let val_dataset = if let Some(val_path) = val_data.clone() {
                log::info!("Loading validation data from {}", val_path);
                let dataset =
                    DgcnnDataset::from_directory(&val_path, device.clone(), hop_threshold, max_points)?;
                log::info!("Loaded {} validation events", dataset.len());
                Some(dataset)
            } else {
                None
            };

            // Create config
            let config = TrainConfig {
                model: ModelConfig {
                    k,
                    dropout,
                    learning_rate: lr,
                    batch_size,
                    epochs,
                    ..Default::default()
                },
                train_data_path: train_data,
                val_data_path: val_data,
                checkpoint_path: output.clone(),
                hop_threshold,
                max_points,
                patience,
                ..Default::default()
            };

            // Train
            let mut trainer = Trainer::new(config, device)?;
            let results = trainer.train(&train_dataset, val_dataset.as_ref())?;

            log::info!("Training complete. {} epochs run.", results.len());

            // Save training history
            let history_path = format!("{}/training_history.json", output);
            let history_json = serde_json::to_string_pretty(&results)?;
            std::fs::write(&history_path, history_json)?;
            log::info!("Saved training history to {}", history_path);
        }

        Commands::Optimize {
            train_data,
            val_data,
            output,
            k_values,
            dropout_values,
            lr_values,
            hop_threshold,
            max_points,
        } => {
            log::info!("Starting hyperparameter optimization...");

            let k_vals: Vec<usize> = parse_values(&k_values)?;
            let dropout_vals: Vec<f64> = parse_values(&dropout_values)?;
            let lr_vals: Vec<f64> = parse_values(&lr_values)?;

            log::info!("K values: {:?}", k_vals);
            log::info!("Dropout values: {:?}", dropout_vals);
            log::info!("LR values: {:?}", lr_vals);

            // Load datasets
            let train_dataset =
                DgcnnDataset::from_directory(&train_data, device.clone(), hop_threshold, max_points)?;

            let val_dataset =
                DgcnnDataset::from_directory(&val_data, device.clone(), hop_threshold, max_points)?;

            // Optimize
            let base_config = TrainConfig {
                checkpoint_path: output.clone(),
                hop_threshold,
                max_points,
                ..Default::default()
            };

            let optimizer = HyperparamOptimizer::new(base_config, device);
            let (best_config, best_loss) = optimizer.grid_search(
                &k_vals,
                &dropout_vals,
                &lr_vals,
                &train_dataset,
                &val_dataset,
            )?;

            log::info!(
                "Best configuration: k={}, dropout={}, lr={}, val_loss={:.4}",
                best_config.k,
                best_config.dropout,
                best_config.learning_rate,
                best_loss
            );

            // Save best config
            let config_path = format!("{}/best_config.json", output);
            let config_json = serde_json::to_string_pretty(&best_config)?;
            std::fs::write(&config_path, config_json)?;
            log::info!("Saved best config to {}", config_path);
        }

        Commands::Predict {
            model,
            input,
            output,
            k,
            dropout,
            batch_size,
            hop_threshold,
            max_points,
        } => {
            log::info!("Starting prediction...");

            let predictor = Predictor::new(&model, k, dropout, device)?;

            let results = predict_from_skeleton_files(
                &predictor,
                &input,
                &output,
                hop_threshold,
                max_points,
                batch_size,
            )?;

            log::info!("Predicted {} events", results.len());
        }

        Commands::Evaluate {
            model,
            test_data,
            k,
            dropout,
            batch_size,
            hop_threshold,
            max_points,
        } => {
            log::info!("Starting evaluation...");

            let predictor = Predictor::new(&model, k, dropout, device.clone())?;

            let dataset =
                DgcnnDataset::from_directory(&test_data, device, hop_threshold, max_points)?;

            let (mean_err, std_err, median_err) = predictor.evaluate(&dataset, batch_size)?;

            println!("Evaluation Results:");
            println!("  Mean Angular Error:   {:.2}°", mean_err);
            println!("  Std Angular Error:    {:.2}°", std_err);
            println!("  Median Angular Error: {:.2}°", median_err);
        }
    }

    Ok(())
}
