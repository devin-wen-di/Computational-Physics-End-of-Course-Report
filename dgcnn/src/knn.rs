//! K-Nearest Neighbors graph construction for DGCNN
//!
//! This module provides functions to construct KNN graphs for point clouds,
//! which is essential for the Dynamic Graph CNN architecture.

use candle_core::{DType, Result, Tensor};

/// Compute pairwise distances between all points in a batch
///
/// # Arguments
/// * `x` - Input tensor of shape [batch_size, num_points, num_features]
///
/// # Returns
/// Distance matrix of shape [batch_size, num_points, num_points]
fn compute_pairwise_distances(x: &Tensor) -> Result<Tensor> {
    // x: [B, N, F]
    let dims = x.dims();
    let _batch_size = dims[0];
    let _num_points = dims[1];
    let _num_features = dims[2];

    // x^2 sum over features: [B, N, 1]
    let x_sq = x.sqr()?.sum_keepdim(2)?;

    // (x_i - x_j)^2 = x_i^2 + x_j^2 - 2*x_i*x_j
    // inner product: [B, N, N]
    let x_t = x.transpose(1, 2)?;
    let inner = x.matmul(&x_t)?;

    // distances: [B, N, N]
    let x_sq_t = x_sq.transpose(1, 2)?;
    let distances = (x_sq.broadcast_add(&x_sq_t)? - inner.affine(2.0, 0.0)?)?;

    Ok(distances)
}

/// Build KNN graph for a batch of point clouds
///
/// # Arguments
/// * `x` - Input tensor of shape [batch_size, num_points, num_features]
/// * `k` - Number of nearest neighbors
///
/// # Returns
/// Index tensor of shape [batch_size, num_points, k] containing indices of k nearest neighbors
pub fn build_knn_graph(x: &Tensor, k: usize) -> Result<Tensor> {
    let distances = compute_pairwise_distances(x)?;
    let dims = distances.dims();
    let batch_size = dims[0];
    let num_points = dims[1];

    // Get k nearest neighbors (smallest distances)
    // Candle doesn't have topk, so we use argsort
    let neg_distances = distances.neg()?;
    
    // Process each batch separately
    let mut indices_vec = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let batch_dist = neg_distances.get(b)?;
        let mut batch_indices = Vec::with_capacity(num_points);
        
        for i in 0..num_points {
            let row = batch_dist.get(i)?;
            let sorted_idx = row.arg_sort_last_dim(false)?;
            let top_k = sorted_idx.narrow(0, 0, k)?;
            batch_indices.push(top_k);
        }
        
        let batch_tensor = Tensor::stack(&batch_indices, 0)?;
        indices_vec.push(batch_tensor);
    }

    Tensor::stack(&indices_vec, 0)
}

/// Build edge features for EdgeConv
///
/// Given a point cloud and KNN indices, construct edge features
/// by concatenating [x_i, x_j - x_i] for each edge (i, j)
///
/// # Arguments
/// * `x` - Input tensor of shape [batch_size, num_points, num_features]
/// * `knn_idx` - KNN indices of shape [batch_size, num_points, k]
///
/// # Returns
/// Edge features of shape [batch_size, num_points, k, 2*num_features]
pub fn get_edge_features(x: &Tensor, knn_idx: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let batch_size = dims[0];
    let num_points = dims[1];
    let num_features = dims[2];
    let k = knn_idx.dims()[2];
    let device = x.device();

    let mut edge_features_vec = Vec::with_capacity(batch_size);

    for b in 0..batch_size {
        let x_batch = x.get(b)?; // [N, F]
        let idx_batch = knn_idx.get(b)?; // [N, k]

        let mut point_features = Vec::with_capacity(num_points);
        for i in 0..num_points {
            let x_i = x_batch.get(i)?; // [F]
            let neighbors_idx = idx_batch.get(i)?; // [k]
            
            // Gather neighbor features
            let neighbors_idx_u32 = neighbors_idx.to_dtype(DType::U32)?;
            let x_neighbors = x_batch.index_select(&neighbors_idx_u32, 0)?; // [k, F]
            
            // Expand x_i to [k, F]
            let x_i_expanded = x_i.unsqueeze(0)?.broadcast_as(&[k, num_features])?;
            
            // Edge feature: [x_i, x_j - x_i]
            let diff = x_neighbors.sub(&x_i_expanded)?;
            let edge_feat = Tensor::cat(&[&x_i_expanded, &diff], 1)?; // [k, 2F]
            
            point_features.push(edge_feat);
        }
        
        let batch_features = Tensor::stack(&point_features, 0)?; // [N, k, 2F]
        edge_features_vec.push(batch_features);
    }

    Tensor::stack(&edge_features_vec, 0) // [B, N, k, 2F]
}

/// Compute KNN indices using a simple CPU-based approach
/// More efficient for small point clouds
pub fn knn_simple(points: &[[f32; 3]], k: usize) -> Vec<Vec<usize>> {
    let n = points.len();
    let mut result = Vec::with_capacity(n);

    for i in 0..n {
        let mut distances: Vec<(usize, f32)> = (0..n)
            .map(|j| {
                let dx = points[i][0] - points[j][0];
                let dy = points[i][1] - points[j][1];
                let dz = points[i][2] - points[j][2];
                (j, dx * dx + dy * dy + dz * dz)
            })
            .collect();
        
        distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        let neighbors: Vec<usize> = distances.iter().take(k).map(|(idx, _)| *idx).collect();
        result.push(neighbors);
    }

    result
}

/// Extract head points from skeleton data (points with low hop distance)
pub fn extract_head_points(
    points: &[[f64; 3]],
    hops: &[usize],
    threshold: usize,
) -> Vec<[f64; 3]> {
    points
        .iter()
        .zip(hops.iter())
        .filter(|(_, &hop)| hop <= threshold)
        .map(|(p, _)| *p)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_knn_simple() {
        let points = vec![
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];

        let k = 3;
        let knn = knn_simple(&points, k);

        assert_eq!(knn.len(), 5);
        for neighbors in &knn {
            assert_eq!(neighbors.len(), k);
        }

        // Point 0 should have itself as nearest neighbor
        assert_eq!(knn[0][0], 0);
    }

    #[test]
    fn test_extract_head_points() {
        let points = vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ];
        let hops = vec![0, 1, 2, 3];
        
        let head = extract_head_points(&points, &hops, 1);
        assert_eq!(head.len(), 2);
    }

    #[test]
    fn test_knn_graph_tensor() -> Result<()> {
        let device = Device::Cpu;
        
        // Create simple test data: 2 batches, 5 points each, 3 features
        let data: Vec<f32> = (0..30).map(|i| i as f32 * 0.1).collect();
        let x = Tensor::from_slice(&data, (2, 5, 3), &device)?;

        let k = 3;
        let knn_idx = build_knn_graph(&x, k)?;

        let dims = knn_idx.dims();
        assert_eq!(dims, &[2, 5, 3]);
        
        Ok(())
    }
}
