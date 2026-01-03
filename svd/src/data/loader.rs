//! Data loading utilities for SVD algorithm

use anyhow::{Context, Result};
use common::load_skeleton_pickle;
use std::path::Path;

use super::TrackData;

/// Load skeleton data from a pickle file
///
/// # Arguments
/// * `path` - Path to the pickle file
///
/// # Returns
/// Vector of TrackData for each track in the file
pub fn load_skeleton_data(path: &Path) -> Result<Vec<TrackData>> {
    let skeletons = load_skeleton_pickle(path, None)
        .with_context(|| format!("Failed to load skeleton data from {:?}", path))?;

    let mut tracks = Vec::with_capacity(skeletons.len());

    for skeleton in skeletons {
        // Extract true head position from true_x, true_y, true_z
        let true_head = match (&skeleton.true_x, &skeleton.true_y, &skeleton.true_z) {
            (Some(x), Some(y), Some(z)) if !x.is_empty() && !y.is_empty() && !z.is_empty() => {
                [x[0], y[0], z[0]]
            }
            _ => continue, // Skip if no original data
        };

        // Extract true direction using the helper method
        let true_direction = match skeleton.compute_direction_label() {
            Some(dir) => dir,
            None => continue,
        };

        // Skeleton points (reversed: from tail to head)
        let skeleton_points = skeleton
            .get_skeleton_points_reversed()
            .iter()
            .map(|&(x, y, z)| [x, y, z])
            .collect::<Vec<_>>();

        if skeleton_points.is_empty() {
            continue;
        }

        // Diff points from voxel coordinates with weights
        let n_voxels = skeleton.num_voxels();
        let mut diff_points = Vec::with_capacity(n_voxels);
        let mut weights = Vec::with_capacity(n_voxels);

        for i in 0..n_voxels {
            diff_points.push([
                skeleton.voxel_coords[[i, 0]],
                skeleton.voxel_coords[[i, 1]],
                skeleton.voxel_coords[[i, 2]],
            ]);
            // Use voxel counts as weights
            let w = if i < skeleton.voxel_counts.len() {
                skeleton.voxel_counts[i] as f64
            } else {
                1.0
            };
            weights.push(w);
        }

        tracks.push(TrackData {
            event_id: skeleton.event_id,
            track_id: skeleton.track_id,
            true_head,
            true_direction,
            skeleton_points,
            diff_points,
            weights,
        });
    }

    Ok(tracks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_track_data_creation() {
        let track = TrackData {
            event_id: 1,
            track_id: 0,
            true_head: [0.0, 0.0, 0.0],
            true_direction: [1.0, 0.0, 0.0],
            skeleton_points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            diff_points: vec![[0.5, 0.1, 0.0]],
            weights: vec![1.0],
        };

        assert_eq!(track.skeleton_points.len(), 2);
        assert_eq!(track.diff_points.len(), 1);
    }
}
