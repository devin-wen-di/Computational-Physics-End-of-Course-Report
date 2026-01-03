//! Evaluation metrics for direction prediction

use serde::{Deserialize, Serialize};

/// Evaluation metrics container
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationMetrics {
    /// Number of samples
    pub n_samples: usize,
    /// Mean angular error (degrees)
    pub mean_error: f64,
    /// Median angular error (degrees)
    pub median_error: f64,
    /// Standard deviation of angular error
    pub std_error: f64,
    /// RMSE of angular error (degrees)
    pub rmse: f64,
    /// 25th percentile
    pub p25: f64,
    /// 75th percentile
    pub p75: f64,
    /// 90th percentile
    pub p90: f64,
    /// Maximum error
    pub max_error: f64,
}

/// Compute RMSE from a vector of angle errors
pub fn compute_rmse(errors: &[f64]) -> f64 {
    if errors.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = errors.iter().map(|e| e.powi(2)).sum();
    (sum_sq / errors.len() as f64).sqrt()
}

/// Compute comprehensive statistics for angle errors
pub fn compute_statistics(errors: &[f64]) -> EvaluationMetrics {
    let n = errors.len();
    if n == 0 {
        return EvaluationMetrics {
            n_samples: 0,
            mean_error: 0.0,
            median_error: 0.0,
            std_error: 0.0,
            rmse: 0.0,
            p25: 0.0,
            p75: 0.0,
            p90: 0.0,
            max_error: 0.0,
        };
    }

    // Sort for percentile calculations
    let mut sorted = errors.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Mean
    let mean: f64 = errors.iter().sum::<f64>() / n as f64;

    // Median
    let median = if n % 2 == 0 {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    };

    // Standard deviation
    let variance: f64 = errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n as f64;
    let std = variance.sqrt();

    // RMSE
    let rmse = compute_rmse(errors);

    // Percentiles
    let p25 = percentile(&sorted, 0.25);
    let p75 = percentile(&sorted, 0.75);
    let p90 = percentile(&sorted, 0.90);

    // Max
    let max_error = sorted.last().copied().unwrap_or(0.0);

    EvaluationMetrics {
        n_samples: n,
        mean_error: mean,
        median_error: median,
        std_error: std,
        rmse,
        p25,
        p75,
        p90,
        max_error,
    }
}

/// Calculate percentile using linear interpolation
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }

    let n = sorted.len() as f64;
    let idx = p * (n - 1.0);
    let lower = idx.floor() as usize;
    let upper = idx.ceil() as usize;

    if lower == upper {
        sorted[lower]
    } else {
        let frac = idx - lower as f64;
        sorted[lower] * (1.0 - frac) + sorted[upper] * frac
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_rmse() {
        let errors = vec![1.0, 2.0, 3.0, 4.0];
        let rmse = compute_rmse(&errors);
        let expected = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0_f64).sqrt();
        assert!((rmse - expected).abs() < 1e-10);
    }

    #[test]
    fn test_percentile() {
        let sorted = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((percentile(&sorted, 0.0) - 1.0).abs() < 1e-10);
        assert!((percentile(&sorted, 0.5) - 3.0).abs() < 1e-10);
        assert!((percentile(&sorted, 1.0) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_statistics() {
        let errors = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let stats = compute_statistics(&errors);

        assert_eq!(stats.n_samples, 5);
        assert!((stats.mean_error - 3.0).abs() < 1e-10);
        assert!((stats.median_error - 3.0).abs() < 1e-10);
    }
}
