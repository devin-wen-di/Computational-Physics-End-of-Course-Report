//! K-Nearest Neighbors (KNN) graph construction and BFS traversal module.
//!
//! This module provides algorithms for building a KNN graph from voxel coordinates
//! and computing hop distances using Breadth-First Search (BFS).
//!
//! # Algorithm Overview
//!
//! 1. **KNN Graph Construction**: For each voxel, find its k nearest neighbors
//!    based on Euclidean distance (default k=10 or fewer if not enough voxels)
//!
//! 2. **BFS Traversal**: Starting from the voxel with highest weight (most points),
//!    traverse the KNN graph using BFS to compute hop distances
//!
//! 3. **Weighted Centroid Extraction**: Group voxels by hop distance and compute
//!    weighted centroids to form the skeleton

use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};

/// Default number of neighbors for KNN graph construction.
const DEFAULT_K_NEIGHBORS: usize = 10;

/// Computes hop distances from the highest-weight voxel using KNN graph and BFS.
///
/// This function builds a K-nearest neighbors graph from the voxel coordinates
/// and then performs a Breadth-First Search starting from the voxel with the
/// highest weight to compute hop distances.
///
/// # Arguments
///
/// * `coords` - Slice of 3D integer coordinates (x, y, z) for each voxel
/// * `weights` - Slice of weights (typically point counts) for each voxel
///
/// # Returns
///
/// A vector of hop distances for each voxel, where:
/// - `0` indicates the starting voxel (highest weight)
/// - Positive values indicate the number of hops from the starting voxel
/// - `-1` indicates unreachable voxels (disconnected from the graph)
///
/// # Algorithm Details
///
/// 1. For each voxel, compute Euclidean distances to all other voxels
/// 2. Select the k nearest neighbors (k = min(10, n-1))
/// 3. Find the voxel with maximum weight as the starting point
/// 4. Perform BFS to assign hop distances
///
/// # Example
///
/// ```rust,ignore
/// let coords = vec![(0, 0, 0), (1, 0, 0), (2, 0, 0)];
/// let weights = vec![5.0, 3.0, 2.0];
///
/// let hops = compute_hops(&coords, &weights);
/// // hops[0] = 0 (starting point, highest weight)
/// // hops[1] = 1 (one hop from start)
/// // hops[2] = 2 (two hops from start)
/// ```
///
/// # Complexity
///
/// - Time: O(n² log n) for KNN construction + O(n) for BFS
/// - Space: O(n × k) for neighbor lists
///
/// # Panics
///
/// Panics if `coords` and `weights` have different lengths.
pub fn compute_hops(coords: &[(i32, i32, i32)], weights: &[f64]) -> Vec<i32> {
    assert_eq!(
        coords.len(),
        weights.len(),
        "coords and weights must have the same length"
    );

    let n = coords.len();
    if n < 2 {
        return vec![-1; n];
    }

    // Determine k for KNN (at most 10, but limited by available neighbors)
    let k = usize::min(DEFAULT_K_NEIGHBORS, n - 1);

    // Build KNN adjacency list
    let neighbors = build_knn_graph(coords, k);

    // Find starting point (voxel with maximum weight)
    let start_idx = find_max_weight_index(weights);

    // Perform BFS to compute hop distances
    bfs_hops(&neighbors, start_idx, n)
}

/// Builds a K-nearest neighbors graph from voxel coordinates.
///
/// # Arguments
///
/// * `coords` - Slice of 3D coordinates
/// * `k` - Number of neighbors to find for each voxel
///
/// # Returns
///
/// A vector where each element contains indices of the k nearest neighbors.
fn build_knn_graph(coords: &[(i32, i32, i32)], k: usize) -> Vec<Vec<usize>> {
    let n = coords.len();
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::with_capacity(k); n];

    for i in 0..n {
        let (xi, yi, zi) = coords[i];

        // Compute distances to all other voxels
        let mut distances: Vec<(usize, f64)> = Vec::with_capacity(n - 1);
        for (j, &(xj, yj, zj)) in coords.iter().enumerate() {
            if i == j {
                continue;
            }
            let dx = f64::from(xi - xj);
            let dy = f64::from(yi - yj);
            let dz = f64::from(zi - zj);
            let dist_sq = dx * dx + dy * dy + dz * dz;
            distances.push((j, dist_sq));
        }

        // Sort by distance and take k nearest
        distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        neighbors[i] = distances.into_iter().take(k).map(|(idx, _)| idx).collect();
    }

    neighbors
}

/// Finds the index of the maximum weight.
///
/// # Arguments
///
/// * `weights` - Slice of weights
///
/// # Returns
///
/// Index of the maximum weight, or 0 if the slice is empty.
fn find_max_weight_index(weights: &[f64]) -> usize {
    weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        .map_or(0, |(idx, _)| idx)
}

/// Performs BFS to compute hop distances from a starting node.
///
/// # Arguments
///
/// * `neighbors` - Adjacency list representation of the graph
/// * `start_idx` - Starting node index
/// * `n` - Total number of nodes
///
/// # Returns
///
/// Vector of hop distances, with -1 for unreachable nodes.
fn bfs_hops(neighbors: &[Vec<usize>], start_idx: usize, n: usize) -> Vec<i32> {
    let mut hops = vec![-1; n];
    let mut queue = VecDeque::new();

    hops[start_idx] = 0;
    queue.push_back(start_idx);

    while let Some(current) = queue.pop_front() {
        let next_hop = hops[current] + 1;
        for &neighbor in &neighbors[current] {
            if hops[neighbor] == -1 {
                hops[neighbor] = next_hop;
                queue.push_back(neighbor);
            }
        }
    }

    hops
}

/// Computes weighted centroids for each hop value to form the skeleton.
///
/// This function groups voxels by their hop distance and computes the
/// weighted centroid of each group, producing a sequence of 3D points
/// that form the skeleton of the event track.
///
/// # Arguments
///
/// * `coords` - Slice of 3D voxel coordinates
/// * `weights` - Slice of weights (point counts) for each voxel
/// * `hops` - Slice of hop distances for each voxel
///
/// # Returns
///
/// A tuple of three vectors (sx, sy, sz) representing skeleton coordinates,
/// sorted by hop value from 0 to max hop.
///
/// # Algorithm Details
///
/// For each unique hop value h:
/// 1. Find all voxels with hop distance = h
/// 2. Compute weighted centroid: (Σ(coord × weight)) / Σ(weight)
/// 3. Add centroid to skeleton
///
/// # Example
///
/// ```rust,ignore
/// let coords = vec![(0, 0, 0), (1, 0, 0), (2, 1, 0)];
/// let weights = vec![5.0, 3.0, 2.0];
/// let hops = vec![0, 1, 2];
///
/// let (sx, sy, sz) = skeleton_weighted_centroids(&coords, &weights, &hops);
/// // sx = [0.0, 1.0, 2.0]
/// // sy = [0.0, 0.0, 1.0]
/// // sz = [0.0, 0.0, 0.0]
/// ```
///
/// # Notes
///
/// - Voxels with negative hop values (unreachable) are ignored
/// - Voxels with zero or negative weights are ignored
/// - Results are sorted by hop value in ascending order
pub fn skeleton_weighted_centroids(
    coords: &[(i32, i32, i32)],
    weights: &[f64],
    hops: &[i32],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Accumulate weighted sums per hop value
    // Map: hop -> (sum_x, sum_y, sum_z, total_weight)
    let mut sums: HashMap<i32, (f64, f64, f64, f64)> = HashMap::new();

    for (idx, &hop) in hops.iter().enumerate() {
        // Skip unreachable voxels
        if hop < 0 {
            continue;
        }

        let weight = weights[idx];
        // Skip zero/negative weights
        if weight <= 0.0 {
            continue;
        }

        let (x, y, z) = coords[idx];
        let entry = sums.entry(hop).or_insert((0.0, 0.0, 0.0, 0.0));
        entry.0 += f64::from(x) * weight;
        entry.1 += f64::from(y) * weight;
        entry.2 += f64::from(z) * weight;
        entry.3 += weight;
    }

    // Sort by hop value
    let mut hops_sorted: Vec<i32> = sums.keys().copied().collect();
    hops_sorted.sort_unstable();

    // Compute centroids
    let capacity = hops_sorted.len();
    let mut sx = Vec::with_capacity(capacity);
    let mut sy = Vec::with_capacity(capacity);
    let mut sz = Vec::with_capacity(capacity);

    for hop in hops_sorted {
        if let Some((sum_x, sum_y, sum_z, total_w)) = sums.get(&hop) {
            if *total_w > 0.0 {
                sx.push(sum_x / total_w);
                sy.push(sum_y / total_w);
                sz.push(sum_z / total_w);
            }
        }
    }

    (sx, sy, sz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_hops_linear() {
        // Linear arrangement of voxels
        // With k=min(10, 3)=3 neighbors, all nodes connect to each other
        let coords = vec![(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)];
        let weights = vec![10.0, 3.0, 2.0, 1.0]; // First has highest weight

        let hops = compute_hops(&coords, &weights);
        assert_eq!(hops[0], 0); // Starting point
        assert_eq!(hops[1], 1);
        // hops[2] and hops[3] depend on which neighbors are found first
        // With full connectivity, they should be reachable in 1-2 hops
        assert!(hops[2] >= 1 && hops[2] <= 2);
        assert!(hops[3] >= 1 && hops[3] <= 2);
    }

    #[test]
    fn test_compute_hops_single_voxel() {
        let coords = vec![(0, 0, 0)];
        let weights = vec![1.0];

        let hops = compute_hops(&coords, &weights);
        assert_eq!(hops, vec![-1]);
    }

    #[test]
    fn test_compute_hops_empty() {
        let coords: Vec<(i32, i32, i32)> = vec![];
        let weights: Vec<f64> = vec![];

        let hops = compute_hops(&coords, &weights);
        assert!(hops.is_empty());
    }

    #[test]
    fn test_skeleton_weighted_centroids() {
        let coords = vec![(0, 0, 0), (2, 0, 0), (1, 1, 0)];
        let weights = vec![2.0, 2.0, 1.0];
        let hops = vec![0, 0, 1]; // Two voxels at hop 0, one at hop 1

        let (sx, sy, sz) = skeleton_weighted_centroids(&coords, &weights, &hops);

        // Hop 0: weighted average of (0,0,0) with w=2 and (2,0,0) with w=2
        // x = (0*2 + 2*2) / 4 = 1.0
        assert!((sx[0] - 1.0).abs() < 1e-10);
        assert!((sy[0] - 0.0).abs() < 1e-10);
        assert!((sz[0] - 0.0).abs() < 1e-10);

        // Hop 1: just (1,1,0)
        assert!((sx[1] - 1.0).abs() < 1e-10);
        assert!((sy[1] - 1.0).abs() < 1e-10);
        assert!((sz[1] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_skeleton_weighted_centroids_with_negative_hops() {
        let coords = vec![(0, 0, 0), (1, 1, 1)];
        let weights = vec![1.0, 1.0];
        let hops = vec![0, -1]; // Second voxel is unreachable

        let (sx, sy, sz) = skeleton_weighted_centroids(&coords, &weights, &hops);

        assert_eq!(sx.len(), 1);
        assert!((sx[0] - 0.0).abs() < 1e-10);
    }
}
