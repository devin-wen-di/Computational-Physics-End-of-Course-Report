//! Core SVD/PCA implementation for weighted point clouds

use nalgebra::{DMatrix, SymmetricEigen};

/// Result of weighted PCA
#[derive(Debug, Clone)]
pub struct PcaResult {
    /// First principal component (direction)
    pub first_component: [f64; 3],
    /// Second principal component
    pub second_component: [f64; 3],
    /// Third principal component
    pub third_component: [f64; 3],
    /// Eigenvalues (sorted descending)
    pub eigenvalues: [f64; 3],
    /// Weighted centroid
    pub centroid: [f64; 3],
}

/// Perform weighted PCA on 3D points
///
/// # Arguments
/// * `points` - Array of 3D points
/// * `weights` - Weight for each point
///
/// # Returns
/// PCA result with principal components and eigenvalues
pub fn weighted_pca(points: &[[f64; 3]], weights: &[f64]) -> Option<PcaResult> {
    if points.is_empty() || points.len() != weights.len() {
        return None;
    }

    let _n = points.len();

    // Compute total weight
    let total_weight: f64 = weights.iter().sum();
    if total_weight < 1e-12 {
        return None;
    }

    // Compute weighted centroid
    let mut centroid = [0.0f64; 3];
    for (pt, &w) in points.iter().zip(weights.iter()) {
        centroid[0] += pt[0] * w;
        centroid[1] += pt[1] * w;
        centroid[2] += pt[2] * w;
    }
    centroid[0] /= total_weight;
    centroid[1] /= total_weight;
    centroid[2] /= total_weight;

    // Compute weighted covariance matrix
    // cov = sum(w_i * (x_i - mean) * (x_i - mean)^T) / total_weight
    let mut cov = [[0.0f64; 3]; 3];

    for (pt, &w) in points.iter().zip(weights.iter()) {
        let centered = [pt[0] - centroid[0], pt[1] - centroid[1], pt[2] - centroid[2]];

        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += w * centered[i] * centered[j];
            }
        }
    }

    for i in 0..3 {
        for j in 0..3 {
            cov[i][j] /= total_weight;
        }
    }

    // Convert to nalgebra matrix
    let cov_matrix = DMatrix::from_row_slice(
        3,
        3,
        &[
            cov[0][0], cov[0][1], cov[0][2], cov[1][0], cov[1][1], cov[1][2], cov[2][0], cov[2][1],
            cov[2][2],
        ],
    );

    // Compute eigendecomposition
    let eigen = SymmetricEigen::new(cov_matrix);

    // Get eigenvalues and eigenvectors
    let eigenvalues = eigen.eigenvalues;
    let eigenvectors = eigen.eigenvectors;

    // Sort by eigenvalue (descending)
    let mut indices: Vec<usize> = (0..3).collect();
    indices.sort_by(|&a, &b| eigenvalues[b].partial_cmp(&eigenvalues[a]).unwrap());

    let get_component = |idx: usize| -> [f64; 3] {
        [
            eigenvectors[(0, idx)],
            eigenvectors[(1, idx)],
            eigenvectors[(2, idx)],
        ]
    };

    Some(PcaResult {
        first_component: get_component(indices[0]),
        second_component: get_component(indices[1]),
        third_component: get_component(indices[2]),
        eigenvalues: [
            eigenvalues[indices[0]],
            eigenvalues[indices[1]],
            eigenvalues[indices[2]],
        ],
        centroid,
    })
}

/// Compute dot product of two 3D vectors
#[inline]
pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Normalize a 3D vector in place
#[inline]
#[allow(dead_code)]
pub fn normalize3(v: &mut [f64; 3]) {
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm > 1e-12 {
        v[0] /= norm;
        v[1] /= norm;
        v[2] /= norm;
    }
}

/// Compute distance between two 3D points
#[inline]
pub fn distance3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weighted_pca_simple() {
        // Points along x-axis with equal weights
        let points = vec![
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        let weights = vec![1.0, 1.0, 1.0];

        let result = weighted_pca(&points, &weights).unwrap();

        // First PC should be along x-axis
        assert!(result.first_component[0].abs() > 0.99);
        assert!(result.first_component[1].abs() < 0.01);
        assert!(result.first_component[2].abs() < 0.01);

        // Centroid should be at origin
        assert!(result.centroid[0].abs() < 1e-10);
    }

    #[test]
    fn test_weighted_pca_weighted() {
        // Points with different weights
        let points = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ];
        let weights = vec![1.0, 0.0, 1.0]; // Middle point has zero weight

        let result = weighted_pca(&points, &weights).unwrap();

        // Centroid should be at (1, 0, 0) since only first and last points count equally
        assert!((result.centroid[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_dot3() {
        let a = [1.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        assert!((dot3(&a, &b) - 0.0).abs() < 1e-10);

        let c = [1.0, 2.0, 3.0];
        let d = [4.0, 5.0, 6.0];
        assert!((dot3(&c, &d) - 32.0).abs() < 1e-10);
    }

    #[test]
    fn test_normalize3() {
        let mut v = [3.0, 4.0, 0.0];
        normalize3(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-10);
        assert!((v[1] - 0.8).abs() < 1e-10);
    }
}
