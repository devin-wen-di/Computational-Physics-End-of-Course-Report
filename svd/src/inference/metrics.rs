//! Statistical metrics for evaluation

/// Statistics for a set of values
#[derive(Debug, Clone)]
pub struct Statistics {
    /// Mean value
    pub mean: f64,
    /// Median value
    pub median: f64,
    /// Standard deviation
    pub std: f64,
    /// Minimum value
    pub min: f64,
    /// Maximum value
    pub max: f64,
    /// Count
    pub count: usize,
}

impl Default for Statistics {
    fn default() -> Self {
        Self {
            mean: 0.0,
            median: 0.0,
            std: 0.0,
            min: 0.0,
            max: 0.0,
            count: 0,
        }
    }
}

/// Compute RMSE (Root Mean Square Error)
pub fn compute_rmse(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    let sum_sq: f64 = values.iter().map(|v| v * v).sum();
    (sum_sq / values.len() as f64).sqrt()
}

/// Compute statistics for a set of values
pub fn compute_statistics(values: &[f64]) -> Statistics {
    if values.is_empty() {
        return Statistics::default();
    }

    let n = values.len();
    let count = n;

    // Mean
    let sum: f64 = values.iter().sum();
    let mean = sum / n as f64;

    // Sorted for median, min, max
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let min = sorted[0];
    let max = sorted[n - 1];

    // Median
    let median = if n % 2 == 0 {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    };

    // Standard deviation
    let variance: f64 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    let std = variance.sqrt();

    Statistics {
        mean,
        median,
        std,
        min,
        max,
        count,
    }
}

/// Compute percentile
#[allow(dead_code)]
pub fn compute_percentile(values: &[f64], percentile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let idx = ((percentile / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_rmse() {
        let values = vec![1.0, 2.0, 3.0];
        let rmse = compute_rmse(&values);
        // RMSE = sqrt((1 + 4 + 9) / 3) = sqrt(14/3) ≈ 2.16
        assert!((rmse - 2.160246899469).abs() < 1e-6);
    }

    #[test]
    fn test_compute_statistics() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let stats = compute_statistics(&values);

        assert!((stats.mean - 3.0).abs() < 1e-10);
        assert!((stats.median - 3.0).abs() < 1e-10);
        assert!((stats.min - 1.0).abs() < 1e-10);
        assert!((stats.max - 5.0).abs() < 1e-10);
        assert_eq!(stats.count, 5);
    }

    #[test]
    fn test_compute_percentile() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let p50 = compute_percentile(&values, 50.0);
        // 50th percentile of [1..10] should be around 5.5
        assert!((p50 - 5.5).abs() < 1.5);
    }
}
