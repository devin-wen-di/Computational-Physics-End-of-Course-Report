//! SVD-based Direction Prediction CLI
//!
//! Command-line interface for SVD direction prediction.

use anyhow::Result;
use clap::{Parser, Subcommand};
use csv::Writer;
use std::path::PathBuf;

use svd::algorithm::{RadiusRange, SvdConfig};
use svd::data::SvdDataset;
use svd::inference::{Evaluator, RadiusSearchResult, RadiusSearcher};

#[derive(Parser)]
#[command(name = "svd")]
#[command(about = "SVD-based direction prediction for TPC reconstruction")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Evaluate SVD with a specific radius
    Evaluate {
        /// Path to skeleton pickle file
        #[arg(short, long)]
        input: PathBuf,

        /// Radius for point selection (mm)
        #[arg(short, long, default_value = "8.0")]
        radius: f64,

        /// Energy level (keV) for labeling results
        #[arg(short, long)]
        energy: Option<u32>,

        /// Output JSON file for results
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Search for optimal radius
    RadiusSearch {
        /// Path to skeleton pickle file
        #[arg(short, long)]
        input: PathBuf,

        /// Start radius (mm)
        #[arg(long, default_value = "3.0")]
        start: f64,

        /// End radius (mm)
        #[arg(long, default_value = "15.0")]
        end: f64,

        /// Step size (mm)
        #[arg(long, default_value = "1.0")]
        step: f64,

        /// Energy level (keV) for labeling results
        #[arg(short, long)]
        energy: Option<u32>,

        /// Output CSV file for results
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Batch evaluation over multiple energy levels
    Batch {
        /// Directory containing skeleton pickle files
        #[arg(short, long)]
        input_dir: PathBuf,

        /// Energy levels (keV), comma-separated
        #[arg(long, default_value = "250,500,1000,1250,1500,1750,2000")]
        energies: String,

        /// Radius range start (mm)
        #[arg(long, default_value = "3.0")]
        start: f64,

        /// Radius range end (mm)
        #[arg(long, default_value = "15.0")]
        end: f64,

        /// Step size (mm)
        #[arg(long, default_value = "1.0")]
        step: f64,

        /// Output CSV file for results
        #[arg(short, long)]
        output: PathBuf,
    },
}

fn main() -> Result<()> {
    env_logger::init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Evaluate {
            input,
            radius,
            energy,
            output,
        } => {
            println!("Loading data from {:?}...", input);
            let dataset = SvdDataset::from_pickle(&input, energy)?;
            println!("  Loaded {} tracks", dataset.len());

            let config = SvdConfig::with_radius(radius);
            let mut evaluator = Evaluator::new(dataset, config);
            let result = evaluator.evaluate();

            println!("\nResults:");
            println!("  Mean s_closest: {:.3} mm", result.mean_s_mm);
            println!("  Radius: {:.1} mm", result.radius_mm);
            println!("  Direction RMSE: {:.3}°", result.direction_rmse_deg);
            println!("  Direction Mean: {:.3}°", result.direction_mean_deg);
            println!("  Direction Median: {:.3}°", result.direction_median_deg);
            println!("  Head Error Mean: {:.3} mm", result.head_error_mean_mm);
            println!("  Head Error Median: {:.3} mm", result.head_error_median_mm);
            println!(
                "  Valid Tracks: {}/{}",
                result.valid_tracks, result.total_tracks
            );

            if let Some(output_path) = output {
                let json = serde_json::to_string_pretty(&result)?;
                std::fs::write(&output_path, json)?;
                println!("\nResults saved to {:?}", output_path);
            }
        }

        Commands::RadiusSearch {
            input,
            start,
            end,
            step,
            energy,
            output,
        } => {
            println!("Loading data from {:?}...", input);
            let dataset = SvdDataset::from_pickle(&input, energy)?;
            println!("  Loaded {} tracks", dataset.len());

            let radius_range = RadiusRange { start, end, step };
            let searcher = RadiusSearcher::new(dataset, radius_range);

            println!("\nMean s_closest: {:.3} mm", searcher.mean_s());
            println!("Searching radii from {:.1} to {:.1} mm (step {:.1})...", start, end, step);

            let results = searcher.search();

            println!("\nResults:");
            println!("{:>8} {:>12} {:>12} {:>12}", "Radius", "RMSE", "Mean", "Valid");
            for r in &results {
                println!(
                    "{:>8.1} {:>12.3}° {:>12.3}° {:>12}",
                    r.radius_mm, r.direction_rmse_deg, r.direction_mean_deg, r.valid_tracks
                );
            }

            // Find best
            if let Some(best) = results
                .iter()
                .min_by(|a, b| a.direction_rmse_deg.partial_cmp(&b.direction_rmse_deg).unwrap())
            {
                println!(
                    "\nBest radius: {:.1} mm (RMSE = {:.3}°)",
                    best.radius_mm, best.direction_rmse_deg
                );
            }

            if let Some(output_path) = output {
                write_csv(&output_path, &results)?;
                println!("\nResults saved to {:?}", output_path);
            }
        }

        Commands::Batch {
            input_dir,
            energies,
            start,
            end,
            step,
            output,
        } => {
            let energy_list: Vec<u32> = energies
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();

            println!("Batch evaluation for energies: {:?}", energy_list);
            println!("Input directory: {:?}", input_dir);

            let mut all_results = Vec::new();

            for &energy in &energy_list {
                let file_path = input_dir.join(format!("{}KeV.pkl", energy));

                if !file_path.exists() {
                    println!("× {} keV file not found: {:?}", energy, file_path);
                    continue;
                }

                println!("\n{}", "=".repeat(60));
                println!("Processing {} keV...", energy);

                match SvdDataset::from_pickle(&file_path, Some(energy)) {
                    Ok(dataset) => {
                        println!("  Loaded {} tracks", dataset.len());

                        let radius_range = RadiusRange { start, end, step };
                        let searcher = RadiusSearcher::new(dataset, radius_range);
                        println!("  Mean s_closest: {:.3} mm", searcher.mean_s());

                        let results = searcher.search_parallel();

                        for r in &results {
                            println!(
                                "  r = {:2.0} mm → RMSE = {:.3}° (valid {}/...)",
                                r.radius_mm, r.direction_rmse_deg, r.valid_tracks
                            );
                        }

                        all_results.extend(results);
                    }
                    Err(e) => {
                        println!("× {} keV loading failed: {}", energy, e);
                    }
                }
            }

            // Write all results to CSV
            write_csv(&output, &all_results)?;
            println!("\nAll results saved to {:?}", output);
        }
    }

    Ok(())
}

/// Write results to CSV file
fn write_csv(path: &PathBuf, results: &[RadiusSearchResult]) -> Result<()> {
    let mut writer = Writer::from_path(path)?;

    // Write header
    writer.write_record([
        "energy_keV",
        "mean_s_closest_mm",
        "head_prediction_error_mean_mm",
        "head_prediction_error_median_mm",
        "head_prediction_error_std_mm",
        "radius_mm",
        "direction_rmse_deg",
        "direction_mean_error_deg",
        "direction_median_error_deg",
        "valid_tracks",
    ])?;

    // Write data
    for r in results {
        writer.write_record([
            r.energy_kev.map(|e| e.to_string()).unwrap_or_default(),
            format!("{:.3}", r.mean_s_mm),
            format!("{:.3}", r.head_error_mean_mm),
            format!("{:.3}", r.head_error_median_mm),
            format!("{:.3}", r.head_error_std_mm),
            format!("{:.0}", r.radius_mm),
            format!("{:.3}", r.direction_rmse_deg),
            format!("{:.3}", r.direction_mean_deg),
            format!("{:.3}", r.direction_median_deg),
            r.valid_tracks.to_string(),
        ])?;
    }

    writer.flush()?;
    Ok(())
}
