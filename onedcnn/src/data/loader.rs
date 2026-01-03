//! Data loader for batch iteration
//!
//! Provides an iterator interface for training and evaluation.

use anyhow::Result;
use candle_core::Tensor;
use rand::prelude::*;

use super::dataset::OneDCNNDataset;

/// DataLoader for iterating over batches
pub struct DataLoader<'a> {
    /// Reference to dataset
    dataset: &'a OneDCNNDataset,
    /// Sample indices to iterate over
    indices: Vec<usize>,
    /// Batch size
    batch_size: usize,
    /// Whether to shuffle
    shuffle: bool,
    /// Current position
    current: usize,
    /// Drop incomplete last batch
    drop_last: bool,
}

impl<'a> DataLoader<'a> {
    /// Create a new DataLoader
    ///
    /// # Arguments
    /// * `dataset` - Dataset to load from
    /// * `indices` - Subset indices to iterate over
    /// * `batch_size` - Number of samples per batch
    /// * `shuffle` - Whether to shuffle before each epoch
    /// * `drop_last` - Whether to drop incomplete final batch
    pub fn new(
        dataset: &'a OneDCNNDataset,
        indices: Vec<usize>,
        batch_size: usize,
        shuffle: bool,
        drop_last: bool,
    ) -> Self {
        Self {
            dataset,
            indices,
            batch_size,
            shuffle,
            current: 0,
            drop_last,
        }
    }

    /// Get total number of batches
    pub fn num_batches(&self) -> usize {
        let n = self.indices.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            (n + self.batch_size - 1) / self.batch_size
        }
    }

    /// Get total number of samples
    pub fn num_samples(&self) -> usize {
        self.indices.len()
    }

    /// Reset iterator and optionally shuffle
    pub fn reset(&mut self) {
        self.current = 0;
        if self.shuffle {
            let mut rng = rand::thread_rng();
            self.indices.shuffle(&mut rng);
        }
    }

    /// Get next batch
    pub fn next_batch(&mut self) -> Option<Result<(Tensor, Tensor)>> {
        if self.current >= self.indices.len() {
            return None;
        }

        let end = (self.current + self.batch_size).min(self.indices.len());
        
        // Check if we should drop incomplete batch
        if self.drop_last && (end - self.current) < self.batch_size {
            return None;
        }

        let batch_indices: Vec<usize> = self.indices[self.current..end].to_vec();
        self.current = end;

        Some(self.dataset.get_batch(&batch_indices))
    }
}

/// Iterate over all batches, resetting first
pub struct BatchIterator<'a, 'b> {
    loader: &'b mut DataLoader<'a>,
}

impl<'a, 'b> Iterator for BatchIterator<'a, 'b> {
    type Item = Result<(Tensor, Tensor)>;

    fn next(&mut self) -> Option<Self::Item> {
        self.loader.next_batch()
    }
}

impl<'a> DataLoader<'a> {
    /// Get an iterator over batches
    pub fn iter(&mut self) -> BatchIterator<'a, '_> {
        self.reset();
        BatchIterator { loader: self }
    }
}
