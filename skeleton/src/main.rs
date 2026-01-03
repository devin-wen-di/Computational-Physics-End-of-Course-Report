//! TPC Skeleton Extraction Tool
//!
//! This is the main entry point for the TPC skeleton extraction pipeline.
//!
//! # Usage
//!
//! ```bash
//! # Process with default settings
//! cargo run --release -p skeleton
//!
//! # Process with custom directories
//! cargo run --release -p skeleton -- --input-dir /path/to/input --output-dir /path/to/output
//!
//! # Limit number of events per file
//! cargo run --release -p skeleton -- --max-events 100
//! ```

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;

use skeleton::{run_skeleton_extraction, SkeletonConfig};

/// Default input directory containing raw pickle files.
const DEFAULT_INPUT_DIR: &str = "/home/di_wen/work/rust_projects/TPCreco/data/raw/20minidata";

/// Default output directory for processed skeleton data.
const DEFAULT_OUTPUT_DIR: &str =
    "/home/di_wen/work/rust_projects/TPCreco/data/interim/skeleton/20data";

/// TPC Skeleton Extraction Tool
///
/// Extracts skeleton structures from TPC event data using voxelization,
/// KNN graph construction, and weighted centroid calculation.
#[derive(Parser, Debug)]
#[command(
    name = "skeleton",
    version,
    about = "Skeleton extraction pipeline for TPC event data"
)]
struct Args {
    /// Input directory containing pickle files.
    #[arg(long, default_value = DEFAULT_INPUT_DIR)]
    input_dir: PathBuf,

    /// Output directory for skeleton pickles.
    #[arg(long, default_value = DEFAULT_OUTPUT_DIR)]
    output_dir: PathBuf,

    /// Optional maximum number of events per file.
    #[arg(long)]
    max_events: Option<usize>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("TPC Skeleton Extraction");
    println!("=======================");
    println!("Input directory:  {}", args.input_dir.display());
    println!("Output directory: {}", args.output_dir.display());
    if let Some(max) = args.max_events {
        println!("Max events:       {max}");
    }
    println!();

    let config = SkeletonConfig {
        input_dir: args.input_dir,
        output_dir: args.output_dir,
        max_events: args.max_events,
    };

    run_skeleton_extraction(&config)?;

    println!("\nDone.");
    Ok(())
}
