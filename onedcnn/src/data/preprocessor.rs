//! Skeleton preprocessing and interpolation
//!
//! Implements uniform arc-length interpolation for skeleton sequences,
//! converting variable-length skeletons to fixed-length sequences.


/// Result of skeleton interpolation
#[derive(Debug, Clone)]
pub struct InterpolationResult {
    /// Interpolated X coordinates
    pub xi: Vec<f64>,
    /// Interpolated Y coordinates
    pub yi: Vec<f64>,
    /// Interpolated Z coordinates
    pub zi: Vec<f64>,
    /// Arc length values
    pub s_uniform: Vec<f64>,
    /// X derivatives
    pub dxi: Vec<f64>,
    /// Y derivatives
    pub dyi: Vec<f64>,
    /// Z derivatives
    pub dzi: Vec<f64>,
}

/// Uniform arc-length interpolation for skeleton points.
///
/// This function resamples skeleton points uniformly along the arc length,
/// creating evenly spaced points along the skeleton curve.
///
/// # Arguments
/// * `sx` - X coordinates of skeleton points
/// * `sy` - Y coordinates of skeleton points
/// * `sz` - Z coordinates of skeleton points
/// * `factor` - Points per unit length (default 10.0)
/// * `min_points` - Minimum number of output points (default 10)
/// * `reverse` - Whether to reverse the input order (default true)
///
/// # Returns
/// * `Some(InterpolationResult)` if successful
/// * `None` if input has fewer than 2 points
pub fn uniform_interpolate_skeleton(
    sx: &[f64],
    sy: &[f64],
    sz: &[f64],
    factor: f64,
    min_points: usize,
    reverse: bool,
) -> Option<InterpolationResult> {
    if sx.len() < 2 || sy.len() < 2 || sz.len() < 2 {
        return None;
    }

    // Create owned vectors, optionally reversed
    let (sx, sy, sz): (Vec<f64>, Vec<f64>, Vec<f64>) = if reverse {
        (
            sx.iter().rev().copied().collect(),
            sy.iter().rev().copied().collect(),
            sz.iter().rev().copied().collect(),
        )
    } else {
        (sx.to_vec(), sy.to_vec(), sz.to_vec())
    };

    let n = sx.len();

    // Compute arc length (cumulative distance)
    let mut s = vec![0.0];
    for i in 1..n {
        let dx = sx[i] - sx[i - 1];
        let dy = sy[i] - sy[i - 1];
        let dz = sz[i] - sz[i - 1];
        let ds = (dx * dx + dy * dy + dz * dz).sqrt();
        s.push(s[i - 1] + ds);
    }

    let total_length = s[n - 1];
    if total_length < 1e-12 {
        return None;
    }

    // Determine number of output points
    let n_points = (total_length * factor).round() as usize;
    let n_points = n_points.max(min_points).max(2);

    // Create uniform arc length values
    let s_uniform: Vec<f64> = (0..n_points)
        .map(|i| total_length * i as f64 / (n_points - 1) as f64)
        .collect();

    // Interpolate coordinates at uniform arc lengths
    let xi = interp_1d(&s_uniform, &s, &sx);
    let yi = interp_1d(&s_uniform, &s, &sy);
    let zi = interp_1d(&s_uniform, &s, &sz);

    // Compute derivatives (differences)
    let dxi: Vec<f64> = xi.windows(2).map(|w| w[1] - w[0]).collect();
    let dyi: Vec<f64> = yi.windows(2).map(|w| w[1] - w[0]).collect();
    let dzi: Vec<f64> = zi.windows(2).map(|w| w[1] - w[0]).collect();

    Some(InterpolationResult {
        xi,
        yi,
        zi,
        s_uniform,
        dxi,
        dyi,
        dzi,
    })
}

/// Linear interpolation (similar to numpy.interp)
///
/// # Arguments
/// * `x_new` - New x values to interpolate at
/// * `x` - Known x values (must be monotonically increasing)
/// * `y` - Known y values
///
/// # Returns
/// Interpolated y values at x_new positions
fn interp_1d(x_new: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![y[0]; x_new.len()];
    }

    x_new
        .iter()
        .map(|&xn| {
            // Handle boundary cases
            if xn <= x[0] {
                return y[0];
            }
            if xn >= x[n - 1] {
                return y[n - 1];
            }

            // Find the interval [x[i], x[i+1]] containing xn
            let idx = match x.binary_search_by(|v| v.partial_cmp(&xn).unwrap()) {
                Ok(i) => return y[i],
                Err(i) => i.saturating_sub(1),
            };

            // Linear interpolation
            let x0 = x[idx];
            let x1 = x[idx + 1];
            let y0 = y[idx];
            let y1 = y[idx + 1];

            let t = (xn - x0) / (x1 - x0);
            y0 + t * (y1 - y0)
        })
        .collect()
}

/// Prepare skeleton sequence for 1DCNN input.
///
/// Converts interpolated skeleton to a fixed-length sequence with padding.
///
/// # Arguments
/// * `result` - Interpolation result
/// * `seq_len` - Target sequence length
///
/// # Returns
/// 2D array of shape (3, seq_len) containing [x, y, z] coordinates
pub fn prepare_sequence(result: &InterpolationResult, seq_len: usize) -> Vec<f32> {
    let n = result.xi.len();
    let mut output = vec![0.0f32; 3 * seq_len];

    // Fill with coordinates (truncate or pad with zeros)
    let copy_len = n.min(seq_len);
    for i in 0..copy_len {
        output[i] = result.xi[i] as f32; // Channel 0: X
        output[seq_len + i] = result.yi[i] as f32; // Channel 1: Y
        output[2 * seq_len + i] = result.zi[i] as f32; // Channel 2: Z
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uniform_interpolate() {
        let sx = vec![0.0, 1.0, 2.0, 3.0];
        let sy = vec![0.0, 0.0, 0.0, 0.0];
        let sz = vec![0.0, 0.0, 0.0, 0.0];

        let result = uniform_interpolate_skeleton(&sx, &sy, &sz, 1.0, 5, false);
        assert!(result.is_some());

        let res = result.unwrap();
        assert!(res.xi.len() >= 3);
    }

    #[test]
    fn test_interp_1d() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 2.0, 4.0];
        let x_new = vec![0.5, 1.5];

        let y_new = interp_1d(&x_new, &x, &y);
        assert!((y_new[0] - 1.0).abs() < 1e-10);
        assert!((y_new[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_prepare_sequence() {
        let result = InterpolationResult {
            xi: vec![0.0, 1.0, 2.0],
            yi: vec![0.0, 0.0, 0.0],
            zi: vec![1.0, 1.0, 1.0],
            s_uniform: vec![0.0, 1.0, 2.0],
            dxi: vec![1.0, 1.0],
            dyi: vec![0.0, 0.0],
            dzi: vec![0.0, 0.0],
        };

        let seq = prepare_sequence(&result, 5);
        assert_eq!(seq.len(), 15); // 3 * 5
        assert!((seq[0] - 0.0).abs() < 1e-6); // X[0]
        assert!((seq[1] - 1.0).abs() < 1e-6); // X[1]
    }
}
