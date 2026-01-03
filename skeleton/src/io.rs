//! I/O module for loading and saving skeleton extraction data.
//!
//! This module handles:
//! - Loading event data from pickle files using PyO3
//! - Saving processed skeleton results to pickle files
//! - Data structure definitions for input/output

use std::path::Path;

use anyhow::{Context, Result};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};

/// Raw event record loaded from input pickle files.
///
/// Contains the diffusion coordinates and optional original coordinates
/// for a single event in the TPC detector.
#[derive(Debug, Clone)]
pub struct EventRecord {
    /// X diffusion coordinates (continuous values)
    pub diff_x: Vec<f64>,
    /// Y diffusion coordinates (continuous values)
    pub diff_y: Vec<f64>,
    /// Z diffusion coordinates (continuous values)
    pub diff_z: Vec<f64>,
    /// Optional original X coordinate
    pub x: Option<f64>,
    /// Optional original Y coordinate
    pub y: Option<f64>,
    /// Optional original Z coordinate
    pub z: Option<f64>,
}

/// Processed event result after skeleton extraction.
///
/// Contains voxelized data, hop information, and extracted skeleton coordinates.
#[derive(Debug, Clone)]
pub struct EventResult {
    /// Voxel X coordinates (integer values)
    pub voxel_x: Vec<i32>,
    /// Voxel Y coordinates (integer values)
    pub voxel_y: Vec<i32>,
    /// Voxel Z coordinates (integer values)
    pub voxel_z: Vec<i32>,
    /// Number of points in each voxel
    pub counts: Vec<usize>,
    /// Hop distance from the starting voxel for each voxel
    pub hops: Vec<i32>,
    /// Skeleton X coordinates (weighted centroids)
    pub skeleton_x: Vec<f64>,
    /// Skeleton Y coordinates (weighted centroids)
    pub skeleton_y: Vec<f64>,
    /// Skeleton Z coordinates (weighted centroids)
    pub skeleton_z: Vec<f64>,
    /// Optional original X coordinate
    pub x: Option<f64>,
    /// Optional original Y coordinate
    pub y: Option<f64>,
    /// Optional original Z coordinate
    pub z: Option<f64>,
}

/// Loads event records from a pickle file.
///
/// This function uses PyO3 to call Python's pandas library for reading
/// pickle files containing TPC event data.
///
/// # Arguments
///
/// * `file_path` - Path to the pickle file
/// * `max_events` - Optional limit on number of events to load
///
/// # Returns
///
/// * `Ok(Vec<EventRecord>)` - Successfully loaded events
/// * `Err` - If file doesn't exist, is unreadable, or has invalid format
///
/// # File Format
///
/// Expected pickle file structure (pandas DataFrame):
/// - `diffX`: array of X diffusion coordinates
/// - `diffY`: array of Y diffusion coordinates
/// - `diffZ`: array of Z diffusion coordinates
/// - `X`: (optional) original X coordinate
/// - `Y`: (optional) original Y coordinate
/// - `Z`: (optional) original Z coordinate
///
/// # Example
///
/// ```rust,ignore
/// let events = load_events("/path/to/data.pkl", Some(100))?;
/// println!("Loaded {} events", events.len());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - The file does not exist
/// - The file cannot be read by pandas
/// - Required columns (diffX, diffY, diffZ) are missing
/// - Data types are incompatible
pub fn load_events(file_path: &Path, max_events: Option<usize>) -> Result<Vec<EventRecord>> {
    if !file_path.exists() {
        return Ok(Vec::new());
    }

    let path_str = file_path.to_string_lossy().to_string();

    Python::with_gil(|py| -> PyResult<Vec<EventRecord>> {
        let locals = PyDict::new(py);
        locals.set_item("path", &path_str)?;
        locals.set_item("limit", max_events)?;

        let pandas = PyModule::import(py, "pandas")?;
        locals.set_item("pd", pandas)?;

        let math = PyModule::import(py, "math")?;
        locals.set_item("math", math)?;

        // Execute Python code to load and convert data
        py.run(
            r#"
def _convert_series(df, limit, pd, math):
    """Convert DataFrame rows to list of dicts with proper type handling."""
    if limit is not None:
        df = df.iloc[:limit]
    records = []
    for _, row in df.iterrows():
        def to_list(value):
            if value is None:
                return []
            if hasattr(value, "tolist"):
                return list(value.tolist())
            return list(value)
        rec = {
            "diffX": to_list(row["diffX"]),
            "diffY": to_list(row["diffY"]),
            "diffZ": to_list(row["diffZ"]),
        }
        def to_scalar(value):
            if value is None:
                return None
            if hasattr(value, "tolist"):
                try:
                    value = value.tolist()
                except Exception:
                    pass
            if isinstance(value, (list, tuple)):
                if not value:
                    return None
                value = value[0]
            if hasattr(value, "item"):
                try:
                    value = value.item()
                except Exception:
                    pass
            try:
                result = float(value)
            except (TypeError, ValueError):
                return None
            if math.isnan(result):
                return None
            return result

        rec["X"] = to_scalar(row.get("X"))
        rec["Y"] = to_scalar(row.get("Y"))
        rec["Z"] = to_scalar(row.get("Z"))
        records.append(rec)
    return records

df = pd.read_pickle(path)
records = _convert_series(df, limit, pd, math)
"#,
            None,
            Some(locals),
        )?;

        // Extract records from Python
        let Some(records_any) = locals.get_item("records")? else {
            return Ok(Vec::new());
        };
        let py_records: &PyList = records_any.downcast::<PyList>()?;

        let mut events = Vec::with_capacity(py_records.len());
        for item in py_records {
            let record: &PyDict = item.downcast::<PyDict>()?;

            // Extract required fields
            let Some(diffx_any) = record.get_item("diffX")? else {
                continue;
            };
            let Some(diffy_any) = record.get_item("diffY")? else {
                continue;
            };
            let Some(diffz_any) = record.get_item("diffZ")? else {
                continue;
            };

            let diff_x: Vec<f64> = diffx_any.extract()?;
            let diff_y: Vec<f64> = diffy_any.extract()?;
            let diff_z: Vec<f64> = diffz_any.extract()?;

            // Validate array lengths match
            if diff_x.len() != diff_y.len() || diff_x.len() != diff_z.len() {
                continue;
            }

            // Helper to extract optional scalar
            let get_optional = |key: &str| -> PyResult<Option<f64>> {
                match record.get_item(key)? {
                    Some(value) => value.extract().map(Some).or(Ok(None)),
                    None => Ok(None),
                }
            };

            events.push(EventRecord {
                diff_x,
                diff_y,
                diff_z,
                x: get_optional("X")?,
                y: get_optional("Y")?,
                z: get_optional("Z")?,
            });
        }
        Ok(events)
    })
    .with_context(|| format!("Failed to load events from {path_str}"))
}

/// Saves processed event results to a pickle file.
///
/// This function uses PyO3 to call Python's pandas library for writing
/// processed skeleton data to pickle files.
///
/// # Arguments
///
/// * `results` - Slice of processed event results
/// * `output_path` - Path for the output pickle file
///
/// # Returns
///
/// * `Ok(())` - Successfully saved results
/// * `Err` - If the file cannot be written
///
/// # Output Format
///
/// Creates a pandas DataFrame with columns:
/// - `diffX`: voxel X coordinates
/// - `diffY`: voxel Y coordinates
/// - `diffZ`: voxel Z coordinates
/// - `X`: original X coordinate (if available)
/// - `Y`: original Y coordinate (if available)
/// - `Z`: original Z coordinate (if available)
/// - `N`: point counts per voxel
/// - `hops`: hop distances
/// - `skeleton_x`: skeleton X coordinates
/// - `skeleton_y`: skeleton Y coordinates
/// - `skeleton_z`: skeleton Z coordinates
///
/// # Example
///
/// ```rust,ignore
/// let results: Vec<EventResult> = process_events(&events);
/// save_results(&results, Path::new("/output/1000KeV_seed0.pkl"))?;
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - Parent directory cannot be created
/// - File cannot be written
/// - Pandas encounters an error during serialization
pub fn save_results(results: &[EventResult], output_path: &Path) -> Result<()> {
    let path_str = output_path.to_string_lossy().to_string();

    Python::with_gil(|py| -> PyResult<()> {
        let records = PyList::empty(py);

        for result in results {
            let record = PyDict::new(py);
            record.set_item("diffX", &result.voxel_x)?;
            record.set_item("diffY", &result.voxel_y)?;
            record.set_item("diffZ", &result.voxel_z)?;
            record.set_item("X", result.x)?;
            record.set_item("Y", result.y)?;
            record.set_item("Z", result.z)?;
            record.set_item("N", &result.counts)?;
            record.set_item("hops", &result.hops)?;
            record.set_item("skeleton_x", &result.skeleton_x)?;
            record.set_item("skeleton_y", &result.skeleton_y)?;
            record.set_item("skeleton_z", &result.skeleton_z)?;
            records.append(record)?;
        }

        let locals = PyDict::new(py);
        locals.set_item("records", records)?;
        locals.set_item("out_path", &path_str)?;

        py.run(
            r"
import pandas as pd
from pathlib import Path
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(records)
df.to_pickle(out_path)
",
            None,
            Some(locals),
        )
    })
    .with_context(|| format!("Failed to save results to {path_str}"))
}

/// Lists all pickle files in a directory matching the expected naming pattern.
///
/// Searches for files matching `Elec_DriftChamber_*KeV_seed*.pkl` pattern.
///
/// # Arguments
///
/// * `input_dir` - Directory to search for pickle files
///
/// # Returns
///
/// A vector of (energy, seed, path) tuples for each found file.
///
/// # Example
///
/// ```rust,ignore
/// let files = list_input_files(Path::new("/data/raw"))?;
/// for (energy, seed, path) in files {
///     println!("Found {} KeV seed {} at {:?}", energy, seed, path);
/// }
/// ```
pub fn list_input_files(input_dir: &Path) -> Result<Vec<(u32, u32, std::path::PathBuf)>> {
    let mut files = Vec::new();

    if !input_dir.exists() {
        return Ok(files);
    }

    for entry in std::fs::read_dir(input_dir)? {
        let entry = entry?;
        let path = entry.path();

        if !path.is_file() {
            continue;
        }

        let file_name = match path.file_name().and_then(|s| s.to_str()) {
            Some(name) => name,
            None => continue,
        };

        // Parse filename: Elec_DriftChamber_{energy}KeV_seed{seed}.pkl
        if !file_name.starts_with("Elec_DriftChamber_") || !file_name.ends_with(".pkl") {
            continue;
        }

        // Extract energy and seed
        let parts: Vec<&str> = file_name
            .trim_start_matches("Elec_DriftChamber_")
            .trim_end_matches(".pkl")
            .split('_')
            .collect();

        if parts.len() != 2 {
            continue;
        }

        // Parse energy (e.g., "1000KeV" -> 1000)
        let energy: u32 = match parts[0].trim_end_matches("KeV").parse() {
            Ok(e) => e,
            Err(_) => continue,
        };

        // Parse seed (e.g., "seed0" -> 0)
        let seed: u32 = match parts[1].trim_start_matches("seed").parse() {
            Ok(s) => s,
            Err(_) => continue,
        };

        files.push((energy, seed, path));
    }

    // Sort by energy, then seed
    files.sort_by_key(|(e, s, _)| (*e, *s));

    Ok(files)
}
