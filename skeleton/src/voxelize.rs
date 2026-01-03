//! Voxelization module for converting continuous coordinates to discrete voxels.
//!
//! This module provides functionality to convert continuous diffusion coordinates
//! (diffX, diffY, diffZ) into discrete voxel coordinates with associated counts.
//!
//! # Algorithm
//!
//! The voxelization process:
//! 1. Takes continuous 3D coordinates
//! 2. Applies `floor()` to each coordinate to map to integer voxel indices
//! 3. Counts the number of points falling into each voxel
//! 4. Returns sorted voxel coordinates with their respective counts

use std::cmp::Ordering;
use std::collections::HashMap;

use itertools::izip;

/// Result of voxelization containing voxel coordinates and point counts.
///
/// Each voxel is represented by its integer coordinates (x, y, z) and
/// the number of original points that fall within that voxel.
#[derive(Debug, Clone)]
pub struct VoxelData {
    /// X coordinates of voxels (integer values after floor operation)
    pub voxel_x: Vec<i32>,
    /// Y coordinates of voxels (integer values after floor operation)
    pub voxel_y: Vec<i32>,
    /// Z coordinates of voxels (integer values after floor operation)
    pub voxel_z: Vec<i32>,
    /// Number of points in each voxel
    pub counts: Vec<usize>,
}

impl VoxelData {
    /// Returns the number of voxels.
    #[inline]
    pub fn len(&self) -> usize {
        self.voxel_x.len()
    }

    /// Returns true if there are no voxels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.voxel_x.is_empty()
    }

    /// Returns an iterator over voxel coordinates as tuples.
    pub fn coords_iter(&self) -> impl Iterator<Item = (i32, i32, i32)> + '_ {
        self.voxel_x
            .iter()
            .zip(&self.voxel_y)
            .zip(&self.voxel_z)
            .map(|((&x, &y), &z)| (x, y, z))
    }

    /// Returns voxel coordinates as a vector of tuples.
    pub fn to_coords_vec(&self) -> Vec<(i32, i32, i32)> {
        self.coords_iter().collect()
    }

    /// Returns voxel counts as f64 weights.
    pub fn weights(&self) -> Vec<f64> {
        self.counts.iter().map(|&c| c as f64).collect()
    }
}

/// Voxelizes continuous diffusion coordinates into discrete voxels.
///
/// This function takes continuous 3D coordinates and converts them into
/// discrete voxel coordinates by applying `floor()` to each coordinate.
/// Points falling into the same voxel are counted.
///
/// # Arguments
///
/// * `diff_x` - Slice of X diffusion coordinates
/// * `diff_y` - Slice of Y diffusion coordinates
/// * `diff_z` - Slice of Z diffusion coordinates
///
/// # Returns
///
/// * `Some(VoxelData)` - Contains voxel coordinates and counts if successful
/// * `None` - If input arrays are empty or have mismatched lengths
///
/// # Algorithm Details
///
/// 1. Each coordinate (x, y, z) is floored to get integer voxel indices
/// 2. A HashMap counts occurrences of each unique voxel
/// 3. Results are sorted by (x, y, z) for deterministic ordering
///
/// # Example
///
/// ```rust,ignore
/// let diff_x = vec![1.2, 1.8, 2.5];
/// let diff_y = vec![0.5, 0.3, 1.7];
/// let diff_z = vec![3.1, 3.9, 3.2];
///
/// if let Some(voxels) = voxelize(&diff_x, &diff_y, &diff_z) {
///     println!("Found {} unique voxels", voxels.len());
/// }
/// ```
///
/// # Errors
///
/// Returns `None` if:
/// - Any input slice is empty
/// - Input slices have different lengths
pub fn voxelize(diff_x: &[f64], diff_y: &[f64], diff_z: &[f64]) -> Option<VoxelData> {
    // Validate input
    if diff_x.is_empty() {
        return None;
    }
    if diff_x.len() != diff_y.len() || diff_x.len() != diff_z.len() {
        return None;
    }

    // Build voxel map with counts
    let mut map: HashMap<(i32, i32, i32), usize> = HashMap::new();
    for (&x, &y, &z) in izip!(diff_x, diff_y, diff_z) {
        let vx = x.floor() as i32;
        let vy = y.floor() as i32;
        let vz = z.floor() as i32;
        *map.entry((vx, vy, vz)).or_insert(0) += 1;
    }

    if map.is_empty() {
        return None;
    }

    // Sort entries for deterministic output
    let mut entries: Vec<((i32, i32, i32), usize)> = map.into_iter().collect();
    entries.sort_by(|a, b| match a.0 .0.cmp(&b.0 .0) {
        Ordering::Equal => match a.0 .1.cmp(&b.0 .1) {
            Ordering::Equal => a.0 .2.cmp(&b.0 .2),
            other => other,
        },
        other => other,
    });

    // Extract into separate vectors
    let capacity = entries.len();
    let mut voxel_x = Vec::with_capacity(capacity);
    let mut voxel_y = Vec::with_capacity(capacity);
    let mut voxel_z = Vec::with_capacity(capacity);
    let mut counts = Vec::with_capacity(capacity);

    for ((x, y, z), count) in entries {
        voxel_x.push(x);
        voxel_y.push(y);
        voxel_z.push(z);
        counts.push(count);
    }

    Some(VoxelData {
        voxel_x,
        voxel_y,
        voxel_z,
        counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_voxelize_basic() {
        // Note: (1.2, 0.5, 3.1) floors to (1, 0, 3)
        //       (1.8, 0.3, 3.9) floors to (1, 0, 3) - same voxel!
        //       (2.5, 1.7, 3.2) floors to (2, 1, 3)
        let diff_x = vec![1.2, 1.8, 2.5];
        let diff_y = vec![0.5, 0.3, 1.7];
        let diff_z = vec![3.1, 3.9, 3.2];

        let result = voxelize(&diff_x, &diff_y, &diff_z).unwrap();
        // Two unique voxels: (1,0,3) with count 2, and (2,1,3) with count 1
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_voxelize_same_voxel() {
        // All points fall into the same voxel
        let diff_x = vec![1.1, 1.2, 1.3];
        let diff_y = vec![2.1, 2.2, 2.3];
        let diff_z = vec![3.1, 3.2, 3.3];

        let result = voxelize(&diff_x, &diff_y, &diff_z).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result.counts[0], 3);
    }

    #[test]
    fn test_voxelize_empty() {
        let result = voxelize(&[], &[], &[]);
        assert!(result.is_none());
    }

    #[test]
    fn test_voxelize_mismatched_lengths() {
        let diff_x = vec![1.0, 2.0];
        let diff_y = vec![1.0];
        let diff_z = vec![1.0, 2.0];

        let result = voxelize(&diff_x, &diff_y, &diff_z);
        assert!(result.is_none());
    }
}
