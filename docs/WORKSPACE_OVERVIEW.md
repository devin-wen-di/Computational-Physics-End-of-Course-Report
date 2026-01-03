# TPCreco

This document consolidates the workspace structure and key code excerpts for the TPC reconstruction project, covering `skeleton`, `onedcnn`, `dgcnn`, and `svd` pipelines. It links to all source files and includes representative snippets to keep this reference readable.

## Cargo.toml (workspace)

```toml
[workspace]
resolver = "2"
members = [
    "common",
    "skeleton",
    "dgcnn",
    "onedcnn",
    "svd",
]

[workspace.package]
version = "0.1.0"
edition = "2021"
authors = ["Di Wen"]
license = "MIT"

[workspace.dependencies]
anyhow = "1.0"
clap = { version = "4.5", features = ["derive"] }
pyo3 = { version = "0.20", features = ["auto-initialize"] }
itertools = "0.12"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
ndarray = "0.16"
ndarray-linalg = "0.16"
rayon = "1.10"
log = "0.4"
env_logger = "0.11"
indicatif = "0.17"

candle-core = "0.8"
candle-nn = "0.8"

rand = "0.8"
rand_distr = "0.4"
```

---

## common/src/

### lib.rs

```rust
//! Common utilities and data types for TPC reconstruction pipeline.
//!
//! This crate provides shared functionality across the TPC reconstruction
//! project, including:
//!
//! - Data structures for events and results
//! - I/O utilities for pickle file handling
//! - Configuration management
//! - Path constants and helpers
//!
//! # Example
//!
//! ```rust,ignore
//! use common::{EventData, SkeletonData, load_skeleton_pickle};
//!
//! let data = load_skeleton_pickle("/path/to/file.pkl")?;
//! ```

pub mod config;
pub mod data_types;
pub mod io_utils;
pub mod paths;

pub use config::ProjectConfig;
pub use data_types::{EventData, SkeletonData};
pub use io_utils::{load_skeleton_pickle, save_pickle};
pub use paths::{default_paths, ProjectPaths};
```

- See files:
  - [common/src/config.rs](../common/src/config.rs)
  - [common/src/data_types.rs](../common/src/data_types.rs)
  - [common/src/io_utils.rs](../common/src/io_utils.rs)
  - [common/src/paths.rs](../common/src/paths.rs)

---

## skeleton/src/

- Files:
  - [skeleton/src/lib.rs](../skeleton/src/lib.rs)
  - [skeleton/src/main.rs](../skeleton/src/main.rs)
  - [skeleton/src/core.rs](../skeleton/src/core.rs)
  - [skeleton/src/voxelize.rs](../skeleton/src/voxelize.rs)
  - [skeleton/src/knn.rs](../skeleton/src/knn.rs)
  - [skeleton/src/io.rs](../skeleton/src/io.rs)

---

## dgcnn/src/

- Files:
  - [dgcnn/src/lib.rs](../dgcnn/src/lib.rs)
  - [dgcnn/src/main.rs](../dgcnn/src/main.rs)
  - [dgcnn/src/model.rs](../dgcnn/src/model.rs)
  - [dgcnn/src/data.rs](../dgcnn/src/data.rs)
  - [dgcnn/src/knn.rs](../dgcnn/src/knn.rs)
  - [dgcnn/src/training.rs](../dgcnn/src/training.rs)
  - [dgcnn/src/inference.rs](../dgcnn/src/inference.rs)

---

## onedcnn/src/

- Files:
  - [onedcnn/src/lib.rs](../onedcnn/src/lib.rs)
  - [onedcnn/src/main.rs](../onedcnn/src/main.rs)
  - [onedcnn/src/data/mod.rs](../onedcnn/src/data/mod.rs)
  - [onedcnn/src/data/preprocessor.rs](../onedcnn/src/data/preprocessor.rs)
  - [onedcnn/src/data/dataset.rs](../onedcnn/src/data/dataset.rs)
  - [onedcnn/src/data/loader.rs](../onedcnn/src/data/loader.rs)
  - [onedcnn/src/neural_network/mod.rs](../onedcnn/src/neural_network/mod.rs)
  - [onedcnn/src/neural_network/layers.rs](../onedcnn/src/neural_network/layers.rs)
  - [onedcnn/src/neural_network/conv1d_model.rs](../onedcnn/src/neural_network/conv1d_model.rs)
  - [onedcnn/src/training/mod.rs](../onedcnn/src/training/mod.rs)
  - [onedcnn/src/training/hyperparams.rs](../onedcnn/src/training/hyperparams.rs)
  - [onedcnn/src/training/trainer.rs](../onedcnn/src/training/trainer.rs)
  - [onedcnn/src/training/mesh_search.rs](../onedcnn/src/training/mesh_search.rs)
  - [onedcnn/src/inference/mod.rs](../onedcnn/src/inference/mod.rs)
  - [onedcnn/src/inference/predictor.rs](../onedcnn/src/inference/predictor.rs)
  - [onedcnn/src/inference/evaluator.rs](../onedcnn/src/inference/evaluator.rs)
  - [onedcnn/src/inference/metrics.rs](../onedcnn/src/inference/metrics.rs)

### Example: 1DCNN model forward (excerpt)
```rust
// onedcnn/src/neural_network/conv1d_model.rs (excerpt)
// Dir1DCNN forward normalizes output to unit vectors
let out = self.fc2.forward(&z)?;
let norm = out.sqr()?.sum_keepdim(1)?.sqrt()?;
let norm = (norm + 1e-8)?;
let normalized = out.broadcast_div(&norm)?;
```

---

## svd/src/

- Files:
  - [svd/src/lib.rs](../svd/src/lib.rs)
  - [svd/src/main.rs](../svd/src/main.rs)
  - [svd/src/data/mod.rs](../svd/src/data/mod.rs)
  - [svd/src/data/dataset.rs](../svd/src/data/dataset.rs)
  - [svd/src/data/loader.rs](../svd/src/data/loader.rs)
  - [svd/src/algorithm/mod.rs](../svd/src/algorithm/mod.rs)
  - [svd/src/algorithm/config.rs](../svd/src/algorithm/config.rs)
  - [svd/src/algorithm/svd_core.rs](../svd/src/algorithm/svd_core.rs)
  - [svd/src/algorithm/predictor.rs](../svd/src/algorithm/predictor.rs)
  - [svd/src/inference/mod.rs](../svd/src/inference/mod.rs)
  - [svd/src/inference/evaluator.rs](../svd/src/inference/evaluator.rs)
  - [svd/src/inference/metrics.rs](../svd/src/inference/metrics.rs)
  - [svd/src/inference/radius_search.rs](../svd/src/inference/radius_search.rs)

### Example: Weighted PCA (excerpt)
```rust
// svd/src/algorithm/svd_core.rs (excerpt)
let total_weight: f64 = weights.iter().sum();
let mut centroid = [0.0f64; 3];
for (pt, &w) in points.iter().zip(weights.iter()) {
    centroid[0] += pt[0] * w;
    centroid[1] += pt[1] * w;
    centroid[2] += pt[2] * w;
}
centroid[0] /= total_weight; centroid[1] /= total_weight; centroid[2] /= total_weight;
```

---

## Data Flow

- Raw point cloud (pickle) → `skeleton` (BFS + voxel) → `SkeletonData`
- `SkeletonData` → `dgcnn` (graph NN), `onedcnn` (1D CNN), `svd` (weighted PCA)
- Outputs: direction predictions (3D unit vectors), evaluation metrics

## CLI Commands

```bash
# Skeleton extraction
skeleton extract --input data.pkl --output skeleton.pkl

# DGCNN
dgcnn train --data skeleton.pkl --output model.safetensors
dgcnn predict --model model.safetensors --data test.pkl
dgcnn evaluate --model model.safetensors --data test.pkl

# 1DCNN
onedcnn train --data skeleton.pkl --checkpoint checkpoints/
onedcnn grid-search --data skeleton.pkl --output results.json
onedcnn predict --checkpoint best.safetensors --data test.pkl
onedcnn evaluate --checkpoint best.safetensors --data test.pkl

# SVD
svd evaluate --input skeleton.pkl --radius 8.0
svd radius-search --input skeleton.pkl --start 3 --end 15 --step 1
svd batch --input-dir data/ --energies 250,500,1000 --output results.csv
```