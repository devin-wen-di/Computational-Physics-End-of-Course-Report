//! I/O utilities for the TPC reconstruction pipeline.
//!
//! This module provides functions for loading and saving pickle files
//! using PyO3 to interface with Python's pandas library.

use std::path::Path;

use anyhow::{Context, Result};
use ndarray::Array2;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};

use crate::data_types::SkeletonData;

/// Loads skeleton data from a pickle file.
///
/// # Arguments
///
/// * `file_path` - Path to the pickle file
/// * `max_events` - Optional limit on number of events to load
///
/// # Returns
///
/// * `Ok(Vec<SkeletonData>)` - Successfully loaded skeleton data
/// * `Err` - If file doesn't exist or cannot be read
///
/// # Example
///
/// ```rust,ignore
/// let data = load_skeleton_pickle("/path/to/1000KeV_seed0.pkl", None)?;
/// println!("Loaded {} events", data.len());
/// ```
pub fn load_skeleton_pickle(
    file_path: &Path,
    max_events: Option<usize>,
) -> Result<Vec<SkeletonData>> {
    if !file_path.exists() {
        return Ok(Vec::new());
    }

    let path_str = file_path.to_string_lossy().to_string();

    Python::with_gil(|py| -> PyResult<Vec<SkeletonData>> {
        let locals = PyDict::new(py);
        locals.set_item("path", &path_str)?;
        locals.set_item("limit", max_events)?;

        let pandas = PyModule::import(py, "pandas")?;
        locals.set_item("pd", pandas)?;

        let numpy = PyModule::import(py, "numpy")?;
        locals.set_item("np", numpy)?;

        py.run(
            r#"
df = pd.read_pickle(path)
if limit is not None:
    df = df.iloc[:limit]

records = []
for idx, row in df.iterrows():
    def to_list(val):
        if val is None:
            return []
        if hasattr(val, 'tolist'):
            return val.tolist()
        return list(val)
    
    def to_optional_list(val):
        if val is None:
            return None
        if hasattr(val, 'tolist'):
            v = val.tolist()
        else:
            v = list(val) if hasattr(val, '__iter__') else [val]
        return v if v else None
    
    # Get basic coordinates
    diff_x = to_list(row.get('diffX', []))
    diff_y = to_list(row.get('diffY', []))
    diff_z = to_list(row.get('diffZ', []))
    n_list = to_list(row.get('N', []))
    hops_list = to_list(row.get('hops', []))
    skeleton_x = to_list(row.get('skeleton_x', []))
    skeleton_y = to_list(row.get('skeleton_y', []))
    skeleton_z = to_list(row.get('skeleton_z', []))
    
    # Build voxel_coords as flat list [(x0,y0,z0), (x1,y1,z1), ...]
    n_voxels = len(diff_x)
    voxel_coords_flat = []
    for i in range(n_voxels):
        voxel_coords_flat.extend([float(diff_x[i]), float(diff_y[i]), float(diff_z[i])])
    
    # Build skeleton_points as flat list
    n_skeleton = len(skeleton_x)
    skeleton_points_flat = []
    for i in range(n_skeleton):
        skeleton_points_flat.extend([skeleton_x[i], skeleton_y[i], skeleton_z[i]])
    
    # Convert hops to usize (unsigned)
    bfs_hops = [int(h) if h >= 0 else 0 for h in hops_list]
    
    rec = {
        'event_id': int(row.get('event_id', idx)) if 'event_id' in row else int(idx),
        'track_id': int(row.get('track_id', 0)) if 'track_id' in row else 0,
        'voxel_coords_flat': voxel_coords_flat,
        'n_voxels': n_voxels,
        'bfs_hops': bfs_hops,
        'skeleton_points_flat': skeleton_points_flat,
        'n_skeleton': n_skeleton,
        'voxel_counts': [int(c) for c in n_list],
        'true_x': to_optional_list(row.get('X')),
        'true_y': to_optional_list(row.get('Y')),
        'true_z': to_optional_list(row.get('Z')),
    }
    records.append(rec)
"#,
            None,
            Some(locals),
        )?;

        let Some(records_any) = locals.get_item("records")? else {
            return Ok(Vec::new());
        };
        let py_records: &PyList = records_any.downcast::<PyList>()?;

        let mut results = Vec::with_capacity(py_records.len());
        for item in py_records {
            let record: &PyDict = item.downcast::<PyDict>()?;

            let event_id: i64 = record
                .get_item("event_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);
            let track_id: i64 = record
                .get_item("track_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);

            let voxel_coords_flat: Vec<f64> = record
                .get_item("voxel_coords_flat")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let n_voxels: usize = record
                .get_item("n_voxels")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);

            let bfs_hops: Vec<usize> = record
                .get_item("bfs_hops")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();

            let skeleton_points_flat: Vec<f64> = record
                .get_item("skeleton_points_flat")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let n_skeleton: usize = record
                .get_item("n_skeleton")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(0);

            let voxel_counts: Vec<usize> = record
                .get_item("voxel_counts")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();

            let true_x: Option<Vec<f64>> = record
                .get_item("true_x")?
                .and_then(|v| v.extract().ok());
            let true_y: Option<Vec<f64>> = record
                .get_item("true_y")?
                .and_then(|v| v.extract().ok());
            let true_z: Option<Vec<f64>> = record
                .get_item("true_z")?
                .and_then(|v| v.extract().ok());

            // Build ndarray from flat data
            let voxel_coords = if n_voxels > 0 && voxel_coords_flat.len() == n_voxels * 3 {
                Array2::from_shape_vec((n_voxels, 3), voxel_coords_flat)
                    .unwrap_or_else(|_| Array2::zeros((0, 3)))
            } else {
                Array2::zeros((0, 3))
            };

            let skeleton_points = if n_skeleton > 0 && skeleton_points_flat.len() == n_skeleton * 3 {
                Array2::from_shape_vec((n_skeleton, 3), skeleton_points_flat)
                    .unwrap_or_else(|_| Array2::zeros((0, 3)))
            } else {
                Array2::zeros((0, 3))
            };

            // Compute SVD direction if we have skeleton points
            let svd_direction = if skeleton_points.nrows() >= 2 {
                compute_svd_direction(&skeleton_points)
            } else {
                None
            };

            results.push(SkeletonData {
                event_id,
                track_id,
                voxel_coords,
                bfs_hops,
                skeleton_points,
                svd_direction,
                voxel_counts,
                true_x,
                true_y,
                true_z,
            });
        }

        Ok(results)
    })
    .with_context(|| format!("Failed to load skeleton data from {path_str}"))
}

/// Computes principal direction from skeleton points using simple PCA approximation.
fn compute_svd_direction(points: &Array2<f64>) -> Option<[f64; 3]> {
    if points.nrows() < 2 {
        return None;
    }

    // Simple approach: direction from first to last skeleton point
    let first = (points[[0, 0]], points[[0, 1]], points[[0, 2]]);
    let last_idx = points.nrows() - 1;
    let last = (
        points[[last_idx, 0]],
        points[[last_idx, 1]],
        points[[last_idx, 2]],
    );

    let dx = last.0 - first.0;
    let dy = last.1 - first.1;
    let dz = last.2 - first.2;

    let norm = (dx * dx + dy * dy + dz * dz).sqrt();
    if norm < 1e-12 {
        return None;
    }

    Some([dx / norm, dy / norm, dz / norm])
}

/// Saves data to a pickle file using pandas.
///
/// # Arguments
///
/// * `data` - List of dictionaries to save
/// * `output_path` - Path for the output file
///
/// # Returns
///
/// * `Ok(())` - Successfully saved
/// * `Err` - If file cannot be written
pub fn save_pickle<T: serde::Serialize>(data: &[T], output_path: &Path) -> Result<()> {
    let path_str = output_path.to_string_lossy().to_string();
    let json_str = serde_json::to_string(data)?;

    Python::with_gil(|py| -> PyResult<()> {
        let locals = PyDict::new(py);
        locals.set_item("json_str", &json_str)?;
        locals.set_item("out_path", &path_str)?;

        py.run(
            r"
import pandas as pd
import json
from pathlib import Path

Path(out_path).parent.mkdir(parents=True, exist_ok=True)
records = json.loads(json_str)
df = pd.DataFrame(records)
df.to_pickle(out_path)
",
            None,
            Some(locals),
        )
    })
    .with_context(|| format!("Failed to save pickle to {path_str}"))
}

/// Lists pickle files in a directory matching a pattern.
///
/// # Arguments
///
/// * `dir` - Directory to search
/// * `prefix` - File prefix to match (e.g., "Elec_DriftChamber_" or "")
/// * `suffix` - File suffix to match (e.g., ".pkl")
///
/// # Returns
///
/// List of matching file paths.
pub fn list_pickle_files(dir: &Path, prefix: &str, suffix: &str) -> Result<Vec<std::path::PathBuf>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();

        if !path.is_file() {
            continue;
        }

        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if name.starts_with(prefix) && name.ends_with(suffix) {
                files.push(path);
            }
        }
    }

    files.sort();
    Ok(files)
}

/// Parses energy and seed from a filename.
///
/// Expected format: `{energy}KeV_seed{seed}.pkl` or `Elec_DriftChamber_{energy}KeV_seed{seed}.pkl`
///
/// # Arguments
///
/// * `filename` - Name of the file
///
/// # Returns
///
/// * `Some((energy, seed))` - If parsing succeeded
/// * `None` - If format doesn't match
pub fn parse_energy_seed(filename: &str) -> Option<(u32, u32)> {
    let name = filename
        .trim_start_matches("Elec_DriftChamber_")
        .trim_end_matches(".pkl");

    let parts: Vec<&str> = name.split('_').collect();
    if parts.len() != 2 {
        return None;
    }

    let energy: u32 = parts[0].trim_end_matches("KeV").parse().ok()?;
    let seed: u32 = parts[1].trim_start_matches("seed").parse().ok()?;

    Some((energy, seed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_energy_seed() {
        assert_eq!(parse_energy_seed("1000KeV_seed0.pkl"), Some((1000, 0)));
        assert_eq!(parse_energy_seed("250KeV_seed2.pkl"), Some((250, 2)));
        assert_eq!(
            parse_energy_seed("Elec_DriftChamber_1500KeV_seed1.pkl"),
            Some((1500, 1))
        );
        assert_eq!(parse_energy_seed("invalid.pkl"), None);
    }
}
