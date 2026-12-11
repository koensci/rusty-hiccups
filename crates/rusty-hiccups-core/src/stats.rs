//! Exact Poisson upper-tail survival function, logarithmic λ-chunking,
//! and per-chunk Benjamini–Hochberg FDR correction.
//!
//! Uses direct Lanczos `ln_gamma` + regularized incomplete gamma (`P(a, x)` series
//! and modified Lentz continued fraction `Q(a, x)`) so `poisson_sf(k, lambda)` stays
//! accurate down to `~1e-308` without ever underflowing to `0.0` at `1e-16`.

use std::collections::BTreeMap;

use rayon::prelude::*;

/// Lanczos approximation for `ln(Gamma(z))` (`z > 0`, g = 7, 9 coefficients).
/// Accurate to `< 2e-15` relative error across the full `f64` domain.
#[inline]
pub fn ln_gamma(z: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    // 0.5 * ln(2 * pi)
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

    let z1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z1 + i as f64);
    }
    let t = z1 + G + 0.5;
    HALF_LN_2PI + (z1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized lower incomplete gamma function `P(a, x) = γ(a, x) / Γ(a)` for `a > 0, x >= 0`.
///
/// Uses the strictly positive power series when `x < a + 1` (preventing catastrophic
/// cancellation and `1 - cdf` underflow in the extreme upper tail), and `1 - Q(a, x)` via
/// the modified Lentz continued fraction when `x >= a + 1`.
pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        (1.0 - gamma_q_cf(a, x)).clamp(0.0, 1.0)
    }
}

/// Power series for `P(a, x)` when `x < a + 1`.
fn gamma_p_series(a: f64, x: f64) -> f64 {
    const MAX_ITERS: usize = 10_000;
    const EPS: f64 = 1e-15;

    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..MAX_ITERS {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term <= sum * EPS {
            break;
        }
    }

    let log_prefactor = -x + a * x.ln() - ln_gamma(a);
    let log_val = log_prefactor + sum.ln();
    if log_val >= 0.0 {
        1.0
    } else if log_val < -745.0 {
        // Below smallest subnormal f64 (~4.9e-324)
        0.0
    } else {
        log_val.exp().clamp(0.0, 1.0)
    }
}

/// Modified Lentz continued fraction for `Q(a, x) = 1 - P(a, x)` when `x >= a + 1`.
fn gamma_q_cf(a: f64, x: f64) -> f64 {
    const MAX_ITERS: usize = 10_000;
    const EPS: f64 = 1e-15;
    const TINY: f64 = 1e-300;

    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;

    for i in 1..=MAX_ITERS {
        let i_f = i as f64;
        let an = -i_f * (i_f - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }

    let log_prefactor = -x + a * x.ln() - ln_gamma(a);
    let log_val = log_prefactor + h.ln();
    if log_val >= 0.0 {
        1.0
    } else if log_val < -745.0 {
        0.0
    } else {
        log_val.exp().clamp(0.0, 1.0)
    }
}

/// Exact Poisson upper-tail survival function `P(X > obs) = P(X >= floor(obs) + 1)`
/// for `X ~ Poisson(lambda)`, matching `scipy.stats.poisson.sf(obs, lambda)` and
/// Juicer HiCCUPS without `1 - cdf` underflow below `1e-16`.
#[inline]
pub fn poisson_sf(obs: f64, lambda: f64) -> f64 {
    if !obs.is_finite() || !lambda.is_finite() || lambda < 0.0 {
        return 1.0;
    }
    if obs < 0.0 {
        return 1.0;
    }
    if lambda == 0.0 {
        return 0.0;
    }
    let a = obs.floor() + 1.0;
    regularized_gamma_p(a, lambda)
}

/// Fallible mapping of an expected raw count `E >= 0` to its Juicer HiCCUPS
/// logarithmic λ-chunk index.
///
/// Returns `None` for non-finite (`NaN`, `±inf`) or negative `expected` values so
/// callers never silently route overflowed `+inf` expected counts into λ-chunk `0`.
///
/// - Chunk `0`: `[0, 1]` with upper bound `λ_rv = 1.0`.
/// - Chunk `c >= 1`: `(2^((c - 1)/3), 2^(c/3)]` with upper bound `λ_rv = 2^(c/3)`.
#[inline]
pub fn try_lambda_chunk_index(expected: f64) -> Option<usize> {
    if !expected.is_finite() || expected < 0.0 {
        None
    } else if expected <= 1.0 {
        Some(0)
    } else {
        Some((expected.log2() * 3.0).ceil().max(1.0) as usize)
    }
}

/// Map a finite, non-negative expected raw count `E >= 0` to its Juicer HiCCUPS
/// logarithmic λ-chunk index.
///
/// - Chunk `0`: `[0, 1]` with upper bound `λ_rv = 1.0`.
/// - Chunk `c >= 1`: `(2^((c - 1)/3), 2^(c/3)]` with upper bound `λ_rv = 2^(c/3)`.
///
/// # Preconditions
/// `expected` must be finite and `>= 0.0` (asserted in debug builds). Prefer
/// [`try_lambda_chunk_index`] whenever `expected` may be `NaN`, infinite, or negative.
#[inline]
pub fn lambda_chunk_index(expected: f64) -> usize {
    debug_assert!(
        expected.is_finite() && expected >= 0.0,
        "lambda_chunk_index requires finite expected >= 0.0, got {expected}"
    );
    try_lambda_chunk_index(expected).unwrap_or(0)
}

/// Upper bound `λ_rv` of λ-chunk `chunk_idx`, used as the conservative Poisson mean
/// when scoring every pixel in that chunk.
#[inline]
pub fn lambda_chunk_upper(chunk_idx: usize) -> f64 {
    if chunk_idx == 0 {
        1.0
    } else {
        2.0_f64.powf((chunk_idx as f64) / 3.0)
    }
}

/// Benjamini–Hochberg step-up FDR adjustment.
///
/// Returns `q_values` in the same order as `p_values`, clamped to `[0.0, 1.0]`.
/// Deterministic tie-breaking by original index ensures bit-identical results.
pub fn benjamini_hochberg(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| {
        p_values[a]
            .total_cmp(&p_values[b])
            .then_with(|| a.cmp(&b))
    });

    let m_f = m as f64;
    let mut q_values = vec![1.0f64; m];
    let mut running_min = 1.0f64;

    for rank_rev in (0..m).rev() {
        let idx = order[rank_rev];
        let rank = (rank_rev + 1) as f64;
        let adj = (p_values[idx] * m_f / rank).min(running_min).clamp(0.0, 1.0);
        running_min = adj;
        q_values[idx] = adj;
    }

    q_values
}

/// Score a single background vector (`expected_vals`, `obs_vals`) using exact
/// Juicer HiCCUPS λ-chunking + `poisson_sf` + per-chunk Benjamini–Hochberg FDR.
///
/// Entries where `expected_vals[idx]` is `NaN` or negative receive `(p = 1.0, q = 1.0)`.
/// Parallelized cleanly across λ-chunks with `rayon` while remaining 100% deterministic.
pub fn score_lambda_chunks(obs_vals: &[f64], expected_vals: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = obs_vals.len();
    debug_assert_eq!(n, expected_vals.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut max_chunk = 0usize;
    let mut chunk_ids = Vec::with_capacity(n);
    for &e in expected_vals {
        if let Some(cid) = try_lambda_chunk_index(e) {
            if cid > max_chunk {
                max_chunk = cid;
            }
            chunk_ids.push(cid as i32);
        } else {
            chunk_ids.push(-1);
        }
    }

    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_chunk + 1];
    for (idx, &cid) in chunk_ids.iter().enumerate() {
        if cid >= 0 {
            buckets[cid as usize].push(idx);
        }
    }

    // Compute (p, q) per chunk in parallel.
    let scored_chunks: Vec<(Vec<usize>, Vec<f64>, Vec<f64>)> = buckets
        .into_par_iter()
        .enumerate()
        .filter(|(_, idxs)| !idxs.is_empty())
        .map(|(cid, idxs)| {
            let rv = lambda_chunk_upper(cid);
            let p_vals: Vec<f64> = idxs
                .iter()
                .map(|&idx| poisson_sf(obs_vals[idx], rv))
                .collect();
            let q_vals = benjamini_hochberg(&p_vals);
            (idxs, p_vals, q_vals)
        })
        .collect();

    let mut p_out = vec![1.0f64; n];
    let mut q_out = vec![1.0f64; n];
    for (idxs, p_vals, q_vals) in scored_chunks {
        for ((idx, p), q) in idxs.into_iter().zip(p_vals).zip(q_vals) {
            p_out[idx] = p;
            q_out[idx] = q;
        }
    }

    (p_out, q_out)
}

/// Dense histogram cap for integer-floored observed counts per λ-chunk.
/// Counts `>= HIST_DENSE_LEN` are tracked exactly in a sparse `BTreeMap<u64, u64>`.
const HIST_DENSE_LEN: usize = 4096;

/// Exact streaming histogram of `floor(obs)` counts for a single `(kernel, λ-chunk)` bucket.
#[derive(Debug, Clone, Default)]
pub struct ChunkHist {
    dense: Vec<u64>,
    overflow: BTreeMap<u64, u64>,
    total: u64,
}

impl ChunkHist {
    #[inline]
    pub fn record(&mut self, obs_floor: u64) {
        self.total += 1;
        if (obs_floor as usize) < HIST_DENSE_LEN {
            if self.dense.is_empty() {
                self.dense.resize(HIST_DENSE_LEN, 0);
            }
            self.dense[obs_floor as usize] += 1;
        } else {
            *self.overflow.entry(obs_floor).or_insert(0) += 1;
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        if other.total == 0 {
            return;
        }
        self.total += other.total;
        if !other.dense.is_empty() {
            if self.dense.is_empty() {
                self.dense = other.dense.clone();
            } else {
                for (a, &b) in self.dense.iter_mut().zip(other.dense.iter()) {
                    *a += b;
                }
            }
        }
        for (&k, &v) in &other.overflow {
            *self.overflow.entry(k).or_insert(0) += v;
        }
    }

    /// Compute exact BH-FDR lookup table `(p, q)` for every observed `floor(obs)` in this chunk.
    ///
    /// Mathematically identical to sorting all `M` pixels and applying step-up BH-FDR,
    /// using O(distinct_obs) memory instead of O(M).
    pub fn finalize(&self, chunk_idx: usize) -> ChunkQTable {
        if self.total == 0 {
            return ChunkQTable {
                rv: lambda_chunk_upper(chunk_idx),
                dense_q: Vec::new(),
                overflow_q: BTreeMap::new(),
            };
        }

        let rv = lambda_chunk_upper(chunk_idx);
        let m_f = self.total as f64;

        // Collect all `(obs_floor, count)` in ascending `p` order (== descending `obs_floor` order).
        let mut entries: Vec<(u64, u64)> = Vec::new();
        for (&k, &cnt) in self.overflow.iter().rev() {
            if cnt > 0 {
                entries.push((k, cnt));
            }
        }
        if !self.dense.is_empty() {
            for k in (0..HIST_DENSE_LEN).rev() {
                let cnt = self.dense[k];
                if cnt > 0 {
                    entries.push((k as u64, cnt));
                }
            }
        }

        // Cumulative 1-based maximum rank for each tie group (ascending p / descending obs_floor).
        let mut cum_ranks = Vec::with_capacity(entries.len());
        let mut cum = 0u64;
        for &(_, cnt) in &entries {
            cum += cnt;
            cum_ranks.push(cum);
        }

        // Step-up monotonicity right-to-left (from largest p / smallest obs_floor to smallest p).
        let mut dense_q = if self.dense.is_empty() {
            Vec::new()
        } else {
            vec![1.0f64; HIST_DENSE_LEN]
        };
        let mut overflow_q = BTreeMap::new();
        let mut running_min = 1.0f64;

        for idx in (0..entries.len()).rev() {
            let (obs_floor, _) = entries[idx];
            let rank_hi = cum_ranks[idx] as f64;
            let p = poisson_sf(obs_floor as f64, rv);
            let q = (p * m_f / rank_hi).min(running_min).clamp(0.0, 1.0);
            running_min = q;
            if (obs_floor as usize) < HIST_DENSE_LEN {
                dense_q[obs_floor as usize] = q;
            } else {
                overflow_q.insert(obs_floor, q);
            }
        }

        ChunkQTable {
            rv,
            dense_q,
            overflow_q,
        }
    }
}

/// Finalized exact BH-FDR lookup table for a single `(kernel, λ-chunk)`.
#[derive(Debug, Clone)]
pub struct ChunkQTable {
    pub rv: f64,
    dense_q: Vec<f64>,
    overflow_q: BTreeMap<u64, f64>,
}

impl ChunkQTable {
    #[inline]
    pub fn lookup_p_q(&self, obs_floor: u64) -> (f64, f64) {
        let p = poisson_sf(obs_floor as f64, self.rv);
        let q = if (obs_floor as usize) < self.dense_q.len() {
            self.dense_q[obs_floor as usize]
        } else {
            self.overflow_q.get(&obs_floor).copied().unwrap_or(1.0)
        };
        (p, q)
    }
}

/// Per-slab / chromosome accumulator of 4-background λ-chunk histograms.
#[derive(Debug, Clone, Default)]
pub struct FourKernelHistograms {
    pub chunks: [Vec<ChunkHist>; 4],
}

impl FourKernelHistograms {
    #[inline]
    pub fn record(&mut self, kernel: usize, chunk_idx: usize, obs_floor: u64) {
        let vec = &mut self.chunks[kernel];
        if chunk_idx >= vec.len() {
            vec.resize_with(chunk_idx + 1, ChunkHist::default);
        }
        vec[chunk_idx].record(obs_floor);
    }

    pub fn merge_from(&mut self, other: &Self) {
        for k in 0..4 {
            let dst = &mut self.chunks[k];
            let src = &other.chunks[k];
            if src.len() > dst.len() {
                dst.resize_with(src.len(), ChunkHist::default);
            }
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                d.merge_from(s);
            }
        }
    }

    /// Finalize exact BH-FDR lookup tables for all 4 backgrounds across all λ-chunks.
    pub fn finalize(&self) -> [Vec<ChunkQTable>; 4] {
        std::array::from_fn(|k| {
            self.chunks[k]
                .par_iter()
                .enumerate()
                .map(|(cid, hist)| hist.finalize(cid))
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisson_sf_matches_exact_small_values() {
        // P(X > 0 | lambda = 1) = 1 - e^-1
        let expected_0 = 1.0 - (-1.0_f64).exp();
        assert!((poisson_sf(0.0, 1.0) - expected_0).abs() < 1e-14);

        // P(X > 1 | lambda = 2) = 1 - e^-2 * (1 + 2)
        let expected_1 = 1.0 - (-2.0_f64).exp() * 3.0;
        assert!((poisson_sf(1.0, 2.0) - expected_1).abs() < 1e-14);

        // P(X > 5 | lambda = 10) = 1 - sum_{k=0}^5 e^-10 * 10^k / k!
        let mut cdf = 0.0;
        let mut fact = 1.0;
        for k in 0..=5 {
            if k > 1 {
                fact *= k as f64;
            }
            cdf += (-10.0_f64).exp() * 10.0_f64.powi(k) / fact;
        }
        assert!((poisson_sf(5.0, 10.0) - (1.0 - cdf)).abs() < 1e-14);
    }

    #[test]
    fn poisson_sf_no_underflow_below_1e16() {
        // Extreme upper tail where `1 - cdf` underflows to 0.0:
        // obs = 50, lambda = 1.0 => P(X > 50) = sum_{k>=51} e^-1 / k! ~ 2.38e-67
        let p = poisson_sf(50.0, 1.0);
        assert!(p > 1e-70 && p < 1e-65, "unexpected p={p:e}");

        // Compare against exact 10-term Poisson upper-tail sum e^-1 * sum_{k=51..60} 1 / k!
        let mut exact = 0.0;
        let mut term = (-1.0 - ln_gamma(52.0)).exp();
        for k in 51..61 {
            exact += term;
            term /= (k + 1) as f64;
        }
        assert!(
            ((p - exact) / exact).abs() < 1e-13,
            "got {p:e} vs exact {exact:e}"
        );

        // Deep tail down to ~1e-250
        let p_deep = poisson_sf(200.0, 5.0);
        assert!(p_deep > 0.0 && p_deep < 1e-200, "unexpected p_deep={p_deep:e}");
        // Strictly monotone in obs (essential for multi-scale tie-breaking!)
        assert!(poisson_sf(201.0, 5.0) < p_deep);
    }

    #[test]
    fn lambda_chunk_boundaries_are_half_open() {
        assert_eq!(lambda_chunk_index(0.0), 0);
        assert_eq!(lambda_chunk_index(0.5), 0);
        assert_eq!(lambda_chunk_index(1.0), 0);
        assert_eq!(lambda_chunk_upper(0), 1.0);

        assert_eq!(lambda_chunk_index(1.0001), 1);
        assert!((lambda_chunk_upper(1) - 2.0_f64.powf(1.0 / 3.0)).abs() < 1e-15);

        assert_eq!(lambda_chunk_index(2.0), 3);
        assert!((lambda_chunk_upper(3) - 2.0).abs() < 1e-15);

        assert_eq!(try_lambda_chunk_index(f64::INFINITY), None);
        assert_eq!(try_lambda_chunk_index(f64::NEG_INFINITY), None);
        assert_eq!(try_lambda_chunk_index(f64::NAN), None);
        assert_eq!(try_lambda_chunk_index(-0.1), None);
        assert_eq!(try_lambda_chunk_index(0.0), Some(0));
        assert_eq!(try_lambda_chunk_index(2.0), Some(3));
    }

    #[test]
    fn score_lambda_chunks_ignores_non_finite_expected() {
        let obs = vec![50.0, 50.0, 50.0, 50.0];
        let exp = vec![f64::INFINITY, f64::NAN, -1.0, 1.0];
        let (p, q) = score_lambda_chunks(&obs, &exp);
        // Non-finite / negative entries receive p = 1.0, q = 1.0 and do NOT pollute chunk 0.
        assert_eq!(p[0], 1.0);
        assert_eq!(q[0], 1.0);
        assert_eq!(p[1], 1.0);
        assert_eq!(q[1], 1.0);
        assert_eq!(p[2], 1.0);
        assert_eq!(q[2], 1.0);
        // Entry 3 is the SOLE valid pixel in chunk 0 -> q[3] == p[3] (m = 1, not m = 4!).
        assert!((q[3] - p[3]).abs() < 1e-15);
    }

    #[test]
    fn benjamini_hochberg_matches_manual() {
        let p = [0.001, 0.04, 0.03, 0.5];
        let q = benjamini_hochberg(&p);
        // Sorted: 0.001 (r=1 -> 0.004), 0.03 (r=2 -> 0.06), 0.04 (r=3 -> 0.05333...), 0.5 (r=4 -> 0.5)
        // Step-up min from right: r=4: 0.5, r=3: 0.053333..., r=2: 0.053333..., r=1: 0.004
        assert!((q[0] - 0.004).abs() < 1e-14);
        assert!((q[1] - 0.16 / 3.0).abs() < 1e-14);
        assert!((q[2] - 0.16 / 3.0).abs() < 1e-14);
        assert!((q[3] - 0.5).abs() < 1e-14);
    }

    #[test]
    fn histogram_bh_matches_full_array_scoring_exact() {
        let obs = vec![1.0, 2.0, 5.0, 5.0, 12.0, 20.0, 4500.0, 4500.0, 3.0, 8.0, 15.0];
        let exp = vec![0.3, 0.9, 1.0, 0.5, 0.8, 0.4, 2.5, 2.4, 2.1, 2.6, 0.95];
        let (p_full, q_full) = score_lambda_chunks(&obs, &exp);

        let mut hists = FourKernelHistograms::default();
        for (&o, &e) in obs.iter().zip(exp.iter()) {
            hists.record(0, lambda_chunk_index(e), o.floor() as u64);
        }
        let tables = hists.finalize();

        for idx in 0..obs.len() {
            let cid = lambda_chunk_index(exp[idx]);
            let (p_h, q_h) = tables[0][cid].lookup_p_q(obs[idx].floor() as u64);
            assert!((p_h - p_full[idx]).abs() < 1e-15, "p mismatch at {idx}");
            assert!((q_h - q_full[idx]).abs() < 1e-15, "q mismatch at {idx}");
        }
    }
}
