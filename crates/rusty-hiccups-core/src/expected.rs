//! Distance-dependent cis expected contact curve and ICE matrix balancing.

use crate::matrix::{BinMetadata, ChromMatrix};

/// 1D cis-diagonal expected balanced contact frequency `E(d)` for `0 <= d <= max_d`.
#[derive(Debug, Clone)]
pub struct ExpectedCurve {
    /// Expected balanced contact frequency at distance `d` bins.
    /// Diagonals `< ignore_diags` or with zero valid pairs have value `0.0`.
    pub values: Vec<f64>,
    /// Number of valid `(i, i + d)` bin pairs on diagonal `d`.
    pub valid_pairs: Vec<u64>,
    /// Sum of balanced contacts on diagonal `d` across valid bin pairs.
    pub balanced_sums: Vec<f64>,
    /// Ignored near-diagonal count (e.g. `2` means `d = 0, 1` are zeroed/masked).
    pub ignore_diags: usize,
}

impl ExpectedCurve {
    /// Compute exact cis-diagonal expected values up to `max_d` bins.
    ///
    /// Uses bitset-accelerated popcount (`O(max_d * n_bins / 64)`) to count exact
    /// valid `(i, i + d)` bin pairs, matching Cooler / `cooltools.expected_cis`
    /// (`balanced.sum / n_valid`).
    pub fn compute(matrix: &ChromMatrix, bins: &BinMetadata, max_d: usize) -> Self {
        let n = matrix.n_bins;
        let max_d = max_d.min(matrix.max_dist_bins).min(n.saturating_sub(1));
        let ignore_diags = bins.ignore_diags;

        let mut balanced_sums = vec![0.0f64; max_d + 1];
        for i in 0..n {
            if !bins.valid[i] {
                continue;
            }
            let wi = bins.weights[i];
            let (cols, counts) = matrix.row(i);
            for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                let j = j_u32 as usize;
                let d = j - i;
                if d > max_d {
                    break;
                }
                if d >= ignore_diags && bins.valid[j] {
                    balanced_sums[d] += c * wi * bins.weights[j];
                }
            }
        }

        let valid_pairs = count_valid_pairs_bitset(&bins.valid, max_d);
        let mut values = vec![0.0f64; max_d + 1];
        for d in ignore_diags..=max_d {
            if valid_pairs[d] > 0 {
                values[d] = balanced_sums[d] / (valid_pairs[d] as f64);
            }
        }

        Self {
            values,
            valid_pairs,
            balanced_sums,
            ignore_diags,
        }
    }

    /// Maximum distance (in bins) covered by this expected curve.
    #[inline]
    pub fn max_dist(&self) -> usize {
        self.values.len().saturating_sub(1)
    }

    /// Expected balanced frequency at distance `d` (`0.0` if `< ignore_diags` or out of range).
    #[inline]
    pub fn get(&self, d: usize) -> f64 {
        if d < self.ignore_diags || d >= self.values.len() {
            0.0
        } else {
            self.values[d]
        }
    }
}

/// Exact count of pairs `(i, i + d)` with `0 <= i < n - d` where both `valid[i]`
/// and `valid[i + d]` are true, computed via 64-bit word shifts and `count_ones`.
fn count_valid_pairs_bitset(valid: &[bool], max_d: usize) -> Vec<u64> {
    let n = valid.len();
    let mut out = vec![0u64; max_d + 1];
    if n == 0 {
        return out;
    }

    let n_words = n.div_ceil(64);
    let mut bits = vec![0u64; n_words];
    for (i, &v) in valid.iter().enumerate() {
        if v {
            bits[i >> 6] |= 1u64 << (i & 63);
        }
    }

    out[0] = bits.iter().map(|w| w.count_ones() as u64).sum();

    for (d, slot) in out.iter_mut().enumerate().skip(1) {
        if d >= n {
            break;
        }
        let word_shift = d >> 6;
        let bit_shift = d & 63;
        let mut count = 0u64;

        if bit_shift == 0 {
            for w in 0..(n_words - word_shift) {
                count += (bits[w] & bits[w + word_shift]).count_ones() as u64;
            }
        } else {
            let inv_shift = 64 - bit_shift;
            let limit = n_words - word_shift;
            for w in 0..limit {
                let lo = bits[w + word_shift] >> bit_shift;
                let hi = if w + word_shift + 1 < n_words {
                    bits[w + word_shift + 1] << inv_shift
                } else {
                    0
                };
                count += (bits[w] & (lo | hi)).count_ones() as u64;
            }
        }
        *slot = count;
    }

    out
}

/// Parameters for Cooler-compatible iterative ICE (Sinkhorn-Knopp) balancing.
///
/// Used when loading `.pairs.gz` or an unbalanced `.cool` file.
#[derive(Debug, Clone, Copy)]
pub struct IceConfig {
    pub ignore_diags: usize,
    pub min_nnz: usize,
    pub min_count: f64,
    pub mad_max: f64,
    pub max_iters: usize,
    pub tol: f64,
}

impl Default for IceConfig {
    fn default() -> Self {
        Self {
            ignore_diags: 2,
            min_nnz: 10,
            min_count: 0.0,
            mad_max: 5.0,
            max_iters: 200,
            tol: 1e-5,
        }
    }
}

/// Perform cis iterative correction (ICE / Sinkhorn-Knopp balancing) on a banded `ChromMatrix`,
/// returning Cooler-convention multiplicative weights (`balanced = raw * w_i * w_j`).
pub fn balance_ice(matrix: &ChromMatrix, cfg: IceConfig) -> BinMetadata {
    let n = matrix.n_bins;
    if n == 0 {
        return BinMetadata::from_weights(Vec::new(), false, cfg.ignore_diags);
    }

    // Step 1: initial marginal counts and nnz per bin (symmetric cis within band, d >= ignore_diags).
    let mut nnz = vec![0usize; n];
    let mut marg = vec![0.0f64; n];
    for i in 0..n {
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            if j - i >= cfg.ignore_diags && c > 0.0 {
                nnz[i] += 1;
                nnz[j] += 1;
                marg[i] += c;
                marg[j] += c;
            }
        }
    }

    // Step 2: filter low-coverage and MAD-outlier bins (matching Cooler's mad_max filter).
    let mut active = vec![false; n];
    let mut log_margs = Vec::with_capacity(n);
    for i in 0..n {
        if nnz[i] >= cfg.min_nnz && marg[i] > cfg.min_count {
            active[i] = true;
            log_margs.push(marg[i].ln());
        }
    }

    if cfg.mad_max > 0.0 && log_margs.len() >= 4 {
        let med = median_in_place(&mut log_margs);
        let mut devs: Vec<f64> = log_margs.iter().map(|&v| (v - med).abs()).collect();
        let mad = median_in_place(&mut devs);
        if mad > 0.0 {
            let cutoff = med - cfg.mad_max * mad;
            for i in 0..n {
                if active[i] && marg[i].ln() < cutoff {
                    active[i] = false;
                }
            }
        }
    }

    // Step 3: Sinkhorn-Knopp iterations.
    let mut bias: Vec<f64> = active
        .iter()
        .map(|&ok| if ok { 1.0 } else { 0.0 })
        .collect();
    let mut s = vec![0.0f64; n];

    for _iter in 0..cfg.max_iters {
        s.fill(0.0);
        for i in 0..n {
            let bi = bias[i];
            if bi == 0.0 {
                continue;
            }
            let (cols, counts) = matrix.row(i);
            for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                let j = j_u32 as usize;
                if j - i >= cfg.ignore_diags {
                    let bj = bias[j];
                    if bj > 0.0 {
                        let v = c * bi * bj;
                        s[i] += v;
                        s[j] += v;
                    }
                }
            }
        }

        // Compute mean marginal over active bins with positive marginal.
        let mut sum_s = 0.0;
        let mut cnt_s = 0usize;
        for i in 0..n {
            if bias[i] > 0.0 {
                if s[i] <= 0.0 {
                    bias[i] = 0.0;
                } else {
                    sum_s += s[i];
                    cnt_s += 1;
                }
            }
        }
        if cnt_s == 0 {
            break;
        }
        let mean_s = sum_s / (cnt_s as f64);

        let mut var_num = 0.0;
        for i in 0..n {
            if bias[i] > 0.0 {
                let norm = s[i] / mean_s;
                let diff = norm - 1.0;
                var_num += diff * diff;
                bias[i] /= norm.sqrt();
            }
        }
        let var = var_num / (cnt_s as f64);
        if var < cfg.tol {
            break;
        }
    }

    // Rescale weights so mean balanced marginal equals 1.0 (Cooler convention).
    s.fill(0.0);
    for i in 0..n {
        let bi = bias[i];
        if bi == 0.0 {
            continue;
        }
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            if j - i >= cfg.ignore_diags {
                let bj = bias[j];
                if bj > 0.0 {
                    let v = c * bi * bj;
                    s[i] += v;
                    s[j] += v;
                }
            }
        }
    }
    let mut sum_s = 0.0;
    let mut cnt_s = 0usize;
    for i in 0..n {
        if bias[i] > 0.0 && s[i] > 0.0 {
            sum_s += s[i];
            cnt_s += 1;
        }
    }
    if cnt_s > 0 {
        let scale = (sum_s / (cnt_s as f64)).sqrt();
        if scale > 0.0 && scale.is_finite() {
            for b in &mut bias {
                if *b > 0.0 {
                    *b /= scale;
                }
            }
        }
    }

    BinMetadata::from_weights(bias, false, cfg.ignore_diags)
}

fn median_in_place(vals: &mut [f64]) -> f64 {
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_valid_pairs_matches_naive() {
        let valid: Vec<bool> = (0..300)
            .map(|i| !(i % 17 == 0 || (50..63).contains(&i) || (190..205).contains(&i)))
            .collect();
        let max_d = 140;
        let fast = count_valid_pairs_bitset(&valid, max_d);
        for d in 0..=max_d {
            let mut naive = 0u64;
            for i in 0..(valid.len() - d) {
                if valid[i] && valid[i + d] {
                    naive += 1;
                }
            }
            assert_eq!(fast[d], naive, "mismatch at d={d}");
        }
    }

    #[test]
    fn expected_curve_matches_manual() {
        let mat = ChromMatrix::from_triplets(
            "chr1".into(),
            60_000,
            10_000,
            6,
            5,
            vec![(0, 2, 10.0), (1, 3, 20.0), (2, 4, 30.0), (0, 3, 5.0)],
        );
        // Bin 1 is masked (NaN).
        let bins = BinMetadata::from_weights(vec![0.5, f64::NAN, 0.2, 0.4, 0.5, 0.5], false, 2);
        let exp = ExpectedCurve::compute(&mat, &bins, 5);
        // d = 2 valid pairs: (0,2), (2,4), (3,5) -> 3 pairs; (1,3) invalid.
        // balanced sums at d = 2: 10*0.5*0.2 + 30*0.2*0.5 = 1.0 + 3.0 = 4.0.
        assert_eq!(exp.valid_pairs[2], 3);
        assert!((exp.values[2] - 4.0 / 3.0).abs() < 1e-12);
        // d = 0, 1 are ignored
        assert_eq!(exp.get(0), 0.0);
        assert_eq!(exp.get(1), 0.0);
    }
}
