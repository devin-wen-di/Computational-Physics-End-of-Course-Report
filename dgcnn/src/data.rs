//! Data loading and preprocessing for DGCNN
//!
//! This module handles loading skeleton data, extracting head points,
//! and preparing batches for training/inference.

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use common::data_types::{EventData, SkeletonData};
use common::io_utils::load_skeleton_pickle;
use rand::seq::SliceRandom;
use rand::thread_rng;
use rayon::prelude::*;
use std::path::Path;

/// Dataset for DGCNN training
#[derive(Debug)]
pub struct DgcnnDataset {
    /// List of event data (head points and directions)
    events: Vec<EventData>,
    /// Device to place tensors on
    device: Device,
    /// Maximum number of points per sample (for padding)
    max_points: usize,
    /// Hop threshold for extracting head points
    hop_threshold: usize,
}

impl DgcnnDataset {
    /// Create a new dataset from a directory of skeleton pickle files
    ///
    /// # Arguments
    /// * `data_dir` - Directory containing skeleton pickle files
    /// * `device` - Device to place tensors on
    /// * `hop_threshold` - Maximum hop distance to consider as head point
    /// * `max_points` - Maximum number of points per sample
    pub fn from_directory<P: AsRef<Path>>(
        data_dir: P,
        device: Device,
        hop_threshold: usize,
        max_points: usize,
    ) -> Result<Self> {
        let data_dir = data_dir.as_ref();

        // Find all pickle files
        let pickle_files: Vec<_> = std::fs::read_dir(data_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .map(|ext| ext == "pkl")
                    .unwrap_or(false)
            })
            .map(|e| e.path())
            .collect();

        log::info!(
            "Found {} pickle files in {:?}",
            pickle_files.len(),
            data_dir
        );

        // Load and process files in parallel
        let events: Vec<EventData> = pickle_files
            .par_iter()
            .filter_map(|path| match Self::load_and_process_file(path, hop_threshold) {
                Ok(events) => Some(events),
                Err(e) => {
                    log::warn!("Failed to load {:?}: {}", path, e);
                    None
                }
            })
            .flatten()
            .collect();

        log::info!("Loaded {} events total", events.len());

        Ok(Self {
            events,
            device,
            max_points,
            hop_threshold,
        })
    }

    /// Load and process a single skeleton file
    fn load_and_process_file<P: AsRef<Path>>(
        path: P,
        hop_threshold: usize,
    ) -> Result<Vec<EventData>> {
        let skeletons = load_skeleton_pickle(path.as_ref(), None)?;

        // Extract event data from each skeleton
        let events: Vec<EventData> = skeletons
            .into_iter()
            .filter_map(|skeleton| Self::extract_event_data(&skeleton, hop_threshold).ok())
            .collect();

        Ok(events)
    }

    /// Extract head points and direction from skeleton data
    fn extract_event_data(skeleton: &SkeletonData, hop_threshold: usize) -> Result<EventData> {
        // Filter points by hop distance to get head points
        let head_indices: Vec<usize> = skeleton
            .bfs_hops
            .iter()
            .enumerate()
            .filter(|(_, &hop)| hop <= hop_threshold)
            .map(|(i, _)| i)
            .collect();

        if head_indices.is_empty() {
            anyhow::bail!("No head points found with hop threshold {}", hop_threshold);
        }

        // Extract head point coordinates
        let head_points: Vec<[f64; 3]> = head_indices
            .iter()
            .map(|&i| {
                [
                    skeleton.voxel_coords[[i, 0]],
                    skeleton.voxel_coords[[i, 1]],
                    skeleton.voxel_coords[[i, 2]],
                ]
            })
            .collect();

        // Direction comes from the skeleton's SVD analysis
        let direction = skeleton
            .svd_direction
            .context("Skeleton missing direction")?;

        Ok(EventData {
            event_id: skeleton.event_id,
            track_id: skeleton.track_id,
            head_points,
            direction,
            features: None,
        })
    }

    /// Get the number of events in the dataset
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Check if dataset is empty
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Get a batch of data
    ///
    /// # Arguments
    /// * `indices` - Indices of events to include in batch
    ///
    /// # Returns
    /// Tuple of (point_clouds, directions, masks)
    pub fn get_batch(
        &self,
        indices: &[usize],
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let batch_size = indices.len();

        // Pre-allocate data
        let mut points_data = vec![0.0f32; batch_size * self.max_points * 3];
        let mut directions_data = vec![0.0f32; batch_size * 3];
        let mut masks_data = vec![0.0f32; batch_size * self.max_points];

        for (batch_idx, &event_idx) in indices.iter().enumerate() {
            let event = &self.events[event_idx];

            // Copy points (with truncation or padding)
            let num_points = event.head_points.len().min(self.max_points);
            for (point_idx, point) in event.head_points.iter().take(num_points).enumerate() {
                let offset = (batch_idx * self.max_points + point_idx) * 3;
                points_data[offset] = point[0] as f32;
                points_data[offset + 1] = point[1] as f32;
                points_data[offset + 2] = point[2] as f32;

                // Set mask
                masks_data[batch_idx * self.max_points + point_idx] = 1.0;
            }

            // Copy direction
            let dir_offset = batch_idx * 3;
            directions_data[dir_offset] = event.direction[0] as f32;
            directions_data[dir_offset + 1] = event.direction[1] as f32;
            directions_data[dir_offset + 2] = event.direction[2] as f32;
        }

        let points = Tensor::from_slice(
            &points_data,
            (batch_size, self.max_points, 3),
            &self.device,
        )?;

        let directions = Tensor::from_slice(&directions_data, (batch_size, 3), &self.device)?;

        let masks = Tensor::from_slice(&masks_data, (batch_size, self.max_points), &self.device)?;

        Ok((points, directions, masks))
    }

    /// Shuffle the dataset
    pub fn shuffle(&mut self) {
        let mut rng = thread_rng();
        self.events.shuffle(&mut rng);
    }

    /// Get all events
    pub fn events(&self) -> &[EventData] {
        &self.events
    }

    /// Get device
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Data loader for batching
pub struct DataLoader<'a> {
    dataset: &'a DgcnnDataset,
    batch_size: usize,
    shuffle: bool,
    indices: Vec<usize>,
    current_idx: usize,
}

impl<'a> DataLoader<'a> {
    /// Create a new data loader
    pub fn new(dataset: &'a DgcnnDataset, batch_size: usize, shuffle: bool) -> Self {
        let mut indices: Vec<usize> = (0..dataset.len()).collect();
        if shuffle {
            let mut rng = thread_rng();
            indices.shuffle(&mut rng);
        }

        Self {
            dataset,
            batch_size,
            shuffle,
            indices,
            current_idx: 0,
        }
    }

    /// Reset the loader for a new epoch
    pub fn reset(&mut self) {
        self.current_idx = 0;
        if self.shuffle {
            let mut rng = thread_rng();
            self.indices.shuffle(&mut rng);
        }
    }

    /// Get the number of batches
    pub fn num_batches(&self) -> usize {
        (self.dataset.len() + self.batch_size - 1) / self.batch_size
    }

    /// Get next batch
    pub fn next_batch(&mut self) -> Option<Result<(Tensor, Tensor, Tensor)>> {
        if self.current_idx >= self.indices.len() {
            return None;
        }

        let end_idx = (self.current_idx + self.batch_size).min(self.indices.len());
        let batch_indices: Vec<usize> = self.indices[self.current_idx..end_idx].to_vec();
        self.current_idx = end_idx;

        Some(self.dataset.get_batch(&batch_indices))
    }
}

/// Point cloud normalization utilities
pub mod normalize {
    use candle_core::{Result, Tensor, D};

    /// Center point cloud to have zero mean
    pub fn center(points: &Tensor) -> Result<Tensor> {
        let mean = points.mean_keepdim(1)?;
        points.broadcast_sub(&mean)
    }

    /// Scale point cloud to fit in unit sphere
    pub fn scale_to_unit_sphere(points: &Tensor) -> Result<Tensor> {
        let centered = center(points)?;
        let norms = centered.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let max_norm = norms.max_keepdim(1)?;
        let eps = Tensor::new(&[1e-8f32], points.device())?;
        centered.broadcast_div(&max_norm.broadcast_add(&eps)?)
    }

    /// Apply both centering and scaling
    pub fn normalize(points: &Tensor) -> Result<Tensor> {
        scale_to_unit_sphere(points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_center() -> Result<()> {
        let device = Device::Cpu;
        let points = Tensor::from_slice(
            &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            (1, 2, 3),
            &device,
        )?;

        let centered = normalize::center(&points)?;
        let mean = centered.mean(1)?;

        // Mean should be approximately zero
        let mean_vec: Vec<f32> = mean.flatten_all()?.to_vec1()?;
        for v in mean_vec {
            assert!(v.abs() < 1e-5);
        }

        Ok(())
    }
}
