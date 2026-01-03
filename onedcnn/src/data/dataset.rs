//! Dataset definition for 1DCNN training
//!
//! Provides SkeletonDirDataset implementation compatible with the training pipeline.

use anyhow::Result;
use candle_core::{Device, Tensor};
use rayon::prelude::*;
use std::path::Path;

use super::preprocessor::{prepare_sequence, uniform_interpolate_skeleton};
use common::io_utils::load_skeleton_pickle;

/// A single training/inference sample
#[derive(Debug, Clone)]
pub struct Sample {
    /// Event ID
    pub event_id: i64,
    /// Track ID
    pub track_id: i64,
    /// Input sequence (3, seq_len) flattened
    pub sequence: Vec<f32>,
    /// Target direction (unit vector)
    pub direction: [f32; 3],
}

/// Dataset for 1DCNN direction prediction
#[derive(Debug)]
pub struct OneDCNNDataset {
    /// Preprocessed samples
    samples: Vec<Sample>,
    /// Sequence length
    seq_len: usize,
    /// Device for tensors
    device: Device,
}

impl OneDCNNDataset {
    /// Create a new dataset from skeleton pickle files in a directory.
    ///
    /// # Arguments
    /// * `data_dir` - Directory containing pickle files
    /// * `seq_len` - Target sequence length (will be padded/truncated)
    /// * `factor` - Interpolation factor (points per unit length)
    /// * `device` - Device for tensor operations
    pub fn from_directory<P: AsRef<Path>>(
        data_dir: P,
        seq_len: usize,
        factor: f64,
        device: Device,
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
        let samples: Vec<Sample> = pickle_files
            .par_iter()
            .filter_map(|path| {
                match Self::load_and_process_file(path, seq_len, factor) {
                    Ok(samples) => Some(samples),
                    Err(e) => {
                        log::warn!("Failed to load {:?}: {}", path, e);
                        None
                    }
                }
            })
            .flatten()
            .collect();

        log::info!("Loaded {} samples total", samples.len());

        Ok(Self {
            samples,
            seq_len,
            device,
        })
    }

    /// Load and process a single pickle file
    fn load_and_process_file<P: AsRef<Path>>(
        path: P,
        seq_len: usize,
        factor: f64,
    ) -> Result<Vec<Sample>> {
        let skeletons = load_skeleton_pickle(path.as_ref(), None)?;

        let mut samples = Vec::new();

        for skeleton in skeletons {
            // Get skeleton points
            let n_points = skeleton.skeleton_points.nrows();
            if n_points < 2 {
                continue;
            }

            // Extract skeleton coordinates
            let sx: Vec<f64> = (0..n_points)
                .map(|i| skeleton.skeleton_points[[i, 0]])
                .collect();
            let sy: Vec<f64> = (0..n_points)
                .map(|i| skeleton.skeleton_points[[i, 1]])
                .collect();
            let sz: Vec<f64> = (0..n_points)
                .map(|i| skeleton.skeleton_points[[i, 2]])
                .collect();

            // Compute differences (similar to Python's np.diff approach)
            let diff_x: Vec<f64> = sx.windows(2).map(|w| w[1] - w[0]).collect();
            let diff_y: Vec<f64> = sy.windows(2).map(|w| w[1] - w[0]).collect();
            let diff_z: Vec<f64> = sz.windows(2).map(|w| w[1] - w[0]).collect();

            // Interpolate the differences
            let interp = match uniform_interpolate_skeleton(
                &diff_x, &diff_y, &diff_z, factor, seq_len, true,
            ) {
                Some(r) => r,
                None => continue,
            };

            // Prepare sequence
            let sequence = prepare_sequence(&interp, seq_len);

            // Get true direction from original coordinates
            let direction = match (&skeleton.true_x, &skeleton.true_y, &skeleton.true_z) {
                (Some(x), Some(y), Some(z)) if x.len() >= 2 && y.len() >= 2 && z.len() >= 2 => {
                    // Direction from end to start (similar to Python)
                    let dx = x[0] - x[1];
                    let dy = y[0] - y[1];
                    let dz = z[0] - z[1];
                    let norm = (dx * dx + dy * dy + dz * dz).sqrt();
                    if norm < 1e-12 {
                        continue;
                    }
                    [
                        (dx / norm) as f32,
                        (dy / norm) as f32,
                        (dz / norm) as f32,
                    ]
                }
                _ => continue,
            };

            samples.push(Sample {
                event_id: skeleton.event_id,
                track_id: skeleton.track_id,
                sequence,
                direction,
            });
        }

        Ok(samples)
    }

    /// Get the number of samples
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Check if dataset is empty
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Get sequence length
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Get a reference to all samples
    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }

    /// Get sample by index
    pub fn get(&self, idx: usize) -> Option<&Sample> {
        self.samples.get(idx)
    }

    /// Get a batch of samples as tensors
    ///
    /// # Arguments
    /// * `indices` - Sample indices to include in batch
    ///
    /// # Returns
    /// Tuple of (input_tensor, target_tensor) where:
    /// - input_tensor: [batch_size, 3, seq_len]
    /// - target_tensor: [batch_size, 3]
    pub fn get_batch(&self, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        let batch_size = indices.len();

        // Prepare input data
        let mut input_data = vec![0.0f32; batch_size * 3 * self.seq_len];
        let mut target_data = vec![0.0f32; batch_size * 3];

        for (batch_idx, &sample_idx) in indices.iter().enumerate() {
            let sample = &self.samples[sample_idx];

            // Copy sequence data
            let offset = batch_idx * 3 * self.seq_len;
            input_data[offset..offset + 3 * self.seq_len].copy_from_slice(&sample.sequence);

            // Copy target direction
            let target_offset = batch_idx * 3;
            target_data[target_offset] = sample.direction[0];
            target_data[target_offset + 1] = sample.direction[1];
            target_data[target_offset + 2] = sample.direction[2];
        }

        // Create tensors
        let input = Tensor::from_slice(&input_data, (batch_size, 3, self.seq_len), &self.device)?;
        let target = Tensor::from_slice(&target_data, (batch_size, 3), &self.device)?;

        Ok((input, target))
    }

    /// Split dataset into train/val/test subsets
    ///
    /// # Arguments
    /// * `train_ratio` - Fraction for training (e.g., 0.7)
    /// * `val_ratio` - Fraction for validation (e.g., 0.15)
    /// * `seed` - Random seed for reproducibility
    ///
    /// # Returns
    /// Tuple of (train_indices, val_indices, test_indices)
    pub fn split(
        &self,
        train_ratio: f64,
        val_ratio: f64,
        seed: u64,
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        use rand::prelude::*;
        use rand::SeedableRng;

        let n = self.samples.len();
        let mut indices: Vec<usize> = (0..n).collect();

        // Shuffle with seed
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        indices.shuffle(&mut rng);

        // Calculate split points
        let train_end = (n as f64 * train_ratio).round() as usize;
        let val_end = train_end + (n as f64 * val_ratio).round() as usize;

        let train_indices = indices[..train_end].to_vec();
        let val_indices = indices[train_end..val_end].to_vec();
        let test_indices = indices[val_end..].to_vec();

        (train_indices, val_indices, test_indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_creation() {
        let sample = Sample {
            event_id: 0,
            track_id: 0,
            sequence: vec![0.0; 3 * 64],
            direction: [1.0, 0.0, 0.0],
        };

        assert_eq!(sample.sequence.len(), 192);
        assert!((sample.direction[0] - 1.0).abs() < 1e-6);
    }
}
