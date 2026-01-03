//! Main skeleton extraction module providing the processing pipeline.
//!
//! This module coordinates the skeleton extraction process by combining
//! voxelization, KNN graph construction, and weighted centroid calculation.
//!
//! # Usage
//!
//! The main entry point is [`run_skeleton_extraction`], which processes all
//! input files and saves results to the output directory.
//!
//! ```rust,ignore
//! use skeleton::{run_skeleton_extraction, SkeletonConfig};
//!
//! let config = SkeletonConfig {
//!     input_dir: PathBuf::from("/data/raw"),
//!     output_dir: PathBuf::from("/data/output"),
//!     max_events: None,
//! };
//!
//! run_skeleton_extraction(&config)?;
//! ```

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::io::{list_input_files, load_events, save_results, EventRecord, EventResult};
use crate::knn::{compute_hops, skeleton_weighted_centroids};
use crate::voxelize::voxelize;

/// Configuration for skeleton extraction.
#[derive(Debug, Clone)]
pub struct SkeletonConfig {
    /// Input directory containing pickle files
    pub input_dir: PathBuf,
    /// Output directory for processed results
    pub output_dir: PathBuf,
    /// Optional limit on number of events per file
    pub max_events: Option<usize>,
}

impl Default for SkeletonConfig {
    fn default() -> Self {
        Self {
            input_dir: PathBuf::from("/home/di_wen/work/rust_projects/TPCreco/data/raw/20minidata"),
            output_dir: PathBuf::from(
                "/home/di_wen/work/rust_projects/TPCreco/data/interim/skeleton/20data",
            ),
            max_events: None,
        }
    }
}

/// Processes a single event record and extracts the skeleton.
///
/// This function performs the complete skeleton extraction pipeline:
/// 1. Voxelizes the diffusion coordinates
/// 2. Builds a KNN graph and computes hop distances via BFS
/// 3. Calculates weighted centroids per hop to form the skeleton
///
/// # Arguments
///
/// * `event` - Reference to the event record containing diffusion coordinates
///
/// # Returns
///
/// * `Some(EventResult)` - Successfully processed event with skeleton data
/// * `None` - Event could not be processed (insufficient voxels, empty data, etc.)
///
/// # Algorithm Steps
///
/// 1. **Voxelization**: Convert continuous (diffX, diffY, diffZ) to integer voxel
///    coordinates, counting points per voxel
///
/// 2. **KNN + BFS**: Build k-nearest neighbors graph (k=10) and perform BFS
///    from the highest-weight voxel to compute hop distances
///
/// 3. **Skeleton Extraction**: For each hop value, compute the weighted centroid
///    of all voxels at that hop distance
///
/// # Example
///
/// ```rust,ignore
/// let event = EventRecord {
///     diff_x: vec![1.2, 1.8, 2.5],
///     diff_y: vec![0.5, 0.3, 1.7],
///     diff_z: vec![3.1, 3.9, 3.2],
///     x: Some(1.5),
///     y: Some(0.5),
///     z: Some(3.4),
/// };
///
/// if let Some(result) = process_event(&event) {
///     println!("Skeleton has {} points", result.skeleton_x.len());
/// }
/// ```
///
/// # Failure Cases
///
/// Returns `None` if:
/// - Input arrays are empty
/// - Less than 2 unique voxels exist (cannot form a skeleton)
/// - Voxelization fails
pub fn process_event(event: &EventRecord) -> Option<EventResult> {
    // Step 1: Voxelize the diffusion coordinates
    let voxel_data = voxelize(&event.diff_x, &event.diff_y, &event.diff_z)?;

    // Need at least 2 voxels to form a meaningful skeleton
    if voxel_data.len() < 2 {
        return None;
    }

    // Step 2: Build KNN graph and compute hop distances
    let coords = voxel_data.to_coords_vec();
    let weights = voxel_data.weights();
    let hops = compute_hops(&coords, &weights);

    // Step 3: Compute skeleton weighted centroids
    let (skeleton_x, skeleton_y, skeleton_z) =
        skeleton_weighted_centroids(&coords, &weights, &hops);

    Some(EventResult {
        voxel_x: voxel_data.voxel_x,
        voxel_y: voxel_data.voxel_y,
        voxel_z: voxel_data.voxel_z,
        counts: voxel_data.counts,
        hops,
        skeleton_x,
        skeleton_y,
        skeleton_z,
        x: event.x,
        y: event.y,
        z: event.z,
    })
}

/// Processes all events from a single input file and saves results.
///
/// # Arguments
///
/// * `input_path` - Path to the input pickle file
/// * `output_path` - Path for the output pickle file
/// * `max_events` - Optional limit on number of events to process
///
/// # Returns
///
/// * `Ok((processed, skipped))` - Number of successfully processed and skipped events
/// * `Err` - If loading or saving fails
///
/// # Example
///
/// ```rust,ignore
/// let (processed, skipped) = process_file(
///     Path::new("/data/input.pkl"),
///     Path::new("/data/output.pkl"),
///     None,
/// )?;
/// println!("Processed: {}, Skipped: {}", processed, skipped);
/// ```
fn process_file(
    input_path: &Path,
    output_path: &Path,
    max_events: Option<usize>,
) -> Result<(usize, usize)> {
    // Load events from input file
    let events = load_events(input_path, max_events)?;

    if events.is_empty() {
        return Ok((0, 0));
    }

    let total = events.len();
    let mut results = Vec::with_capacity(total);
    let mut skipped = 0usize;

    // Process each event
    for (idx, event) in events.iter().enumerate() {
        if let Some(result) = process_event(event) {
            results.push(result);
        } else {
            skipped += 1;
            if skipped <= 5 {
                println!("  Event {idx} skipped (insufficient voxel data)");
            }
        }
    }

    if skipped > 5 {
        println!("  ... and {} more skipped events", skipped - 5);
    }

    // Save results
    if !results.is_empty() {
        save_results(&results, output_path)?;
    }

    Ok((results.len(), skipped))
}

/// Runs the complete skeleton extraction pipeline.
///
/// This is the main entry point for processing multiple input files.
/// It scans the input directory for pickle files, processes each one,
/// and saves results to the output directory.
///
/// # Arguments
///
/// * `config` - Configuration specifying input/output directories and options
///
/// # Returns
///
/// * `Ok(())` - All files processed successfully
/// * `Err` - If a critical error occurs during processing
///
/// # Processing Flow
///
/// 1. Scan input directory for files matching `Elec_DriftChamber_*KeV_seed*.pkl`
/// 2. For each file:
///    - Load events
///    - Process each event (voxelize → KNN → skeleton)
///    - Save results to `{energy}KeV_seed{seed}.pkl`
/// 3. Report summary statistics
///
/// # Example
///
/// ```rust,ignore
/// let config = SkeletonConfig {
///     input_dir: PathBuf::from("/data/raw/20minidata"),
///     output_dir: PathBuf::from("/data/interim/skeleton/20data"),
///     max_events: Some(100),
/// };
///
/// run_skeleton_extraction(&config)?;
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - Input directory does not exist
/// - Critical file I/O errors occur
/// - Python/pandas operations fail
///
/// Note: Individual event processing failures are logged but do not
/// cause the entire operation to fail.
pub fn run_skeleton_extraction(config: &SkeletonConfig) -> Result<()> {
    // Ensure output directory exists
    std::fs::create_dir_all(&config.output_dir).with_context(|| {
        format!(
            "Failed to create output directory {}",
            config.output_dir.display()
        )
    })?;

    // List input files
    let input_files = list_input_files(&config.input_dir)
        .with_context(|| format!("Failed to list files in {}", config.input_dir.display()))?;

    if input_files.is_empty() {
        println!("No input files found in {}", config.input_dir.display());
        return Ok(());
    }

    println!(
        "Found {} input files in {}",
        input_files.len(),
        config.input_dir.display()
    );

    // Process each file
    let mut total_processed = 0usize;
    let mut total_skipped = 0usize;

    for (energy, seed, input_path) in &input_files {
        println!("Processing {energy} KeV (seed {seed})...");

        let output_filename = format!("{energy}KeV_seed{seed}.pkl");
        let output_path = config.output_dir.join(&output_filename);

        match process_file(input_path, &output_path, config.max_events) {
            Ok((processed, skipped)) => {
                if processed > 0 {
                    println!(
                        "  Completed: {processed} events processed, {skipped} skipped, saved to {}",
                        output_path.display()
                    );
                } else {
                    println!("  No events to save (all {skipped} skipped)");
                }
                total_processed += processed;
                total_skipped += skipped;
            }
            Err(e) => {
                println!("  Error processing file: {e}");
            }
        }
    }

    println!("\nSummary:");
    println!("  Total processed: {total_processed}");
    println!("  Total skipped: {total_skipped}");
    println!("  Output directory: {}", config.output_dir.display());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_process_event_basic() {
        let event = EventRecord {
            diff_x: vec![0.1, 0.9, 1.2, 2.1, 2.8],
            diff_y: vec![0.5, 0.3, 1.1, 1.9, 2.1],
            diff_z: vec![0.2, 0.8, 1.3, 2.2, 2.7],
            x: Some(1.0),
            y: Some(1.0),
            z: Some(1.0),
        };

        let result = process_event(&event);
        assert!(result.is_some());

        let result = result.unwrap();
        assert!(!result.skeleton_x.is_empty());
        assert_eq!(result.skeleton_x.len(), result.skeleton_y.len());
        assert_eq!(result.skeleton_x.len(), result.skeleton_z.len());
    }

    #[test]
    fn test_process_event_empty() {
        let event = EventRecord {
            diff_x: vec![],
            diff_y: vec![],
            diff_z: vec![],
            x: None,
            y: None,
            z: None,
        };

        let result = process_event(&event);
        assert!(result.is_none());
    }

    #[test]
    fn test_process_event_single_voxel() {
        // All points in the same voxel - should fail (need at least 2 voxels)
        let event = EventRecord {
            diff_x: vec![0.1, 0.2, 0.3],
            diff_y: vec![0.1, 0.2, 0.3],
            diff_z: vec![0.1, 0.2, 0.3],
            x: None,
            y: None,
            z: None,
        };

        let result = process_event(&event);
        assert!(result.is_none());
    }

    #[test]
    fn test_skeleton_config_default() {
        let config = SkeletonConfig::default();
        assert!(config.input_dir.to_string_lossy().contains("20minidata"));
        assert!(config.output_dir.to_string_lossy().contains("20data"));
        assert!(config.max_events.is_none());
    }
}
