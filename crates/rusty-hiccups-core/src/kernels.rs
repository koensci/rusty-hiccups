//! Rolling 2D integral-image kernel evaluator for the 4 standard Juicer HiCCUPS
//! neighborhoods: Donut (`D`), Lower-Left (`LL`), Horizontal (`H`), and Vertical (`V`).
//!
//! Exact Rao et al. (2014) / Juicer HiCCUPS / Open2C `cooltools` kernel geometry:
//! - **Peak (`P`)**: `|dr| <= p && |dc| <= p`
//! - **Donut (`D`)**: `|dr| <= w && |dc| <= w` excluding `P` and the 1-bin crosshairs (`dr == 0 || dc == 0`)
//! - **Lower-Left (`LL`)**: `1 <= dr <= w && -w <= dc <= -1` excluding `P`
//! - **Horizontal (`H`)**: 3-bin-tall strip `|dr| <= 1 && p < |dc| <= w`
//! - **Vertical (`V`)**: 3-bin-wide strip `|dc| <= 1 && p < |dr| <= w`
//!
//! Architecture highlights:
//! - **Zero dense N × max_dist allocation:** Processes each chromosome in row slabs
//!   (`SLAB_ROWS = 1024`) using an L2-resident rolling ring buffer of height
//!   `2 * w + 2` (~0.8–3 MB per thread).
//! - **Double-double (`Dd`, ~106-bit precision) rolling 2D summed-area table:**
//!   Eliminates floating-point catastrophic cancellation completely even when
//!   near-diagonal contacts are `10^9×` larger than distal background contacts,
//!   while keeping every rectangle query branchless O(1) (`< 1e-12` vs brute force).
//! - **Exact O(1) / gap-corrected `bE` and per-kernel `nnans`:** Precomputes clean-window
//!   1D lookup tables (~95% of pixels) and applies exact valid-only summation on gap/edge
//!   windows, strictly excluding masked/`NaN`/gap bins from both `bS` and `bE`.
//! - **100% deterministic `rayon` parallelism:** Output is bit-identical across thread counts.

use rayon::prelude::*;

use crate::expected::ExpectedCurve;
use crate::matrix::{BinMetadata, ChromMatrix};
use crate::stats::{
    FourKernelHistograms, lambda_chunk_upper, poisson_sf, try_lambda_chunk_index,
};

/// Number of candidate rows per parallel slab.
const SLAB_ROWS: usize = 1024;

/// Indices for the 4 standard Juicer HiCCUPS background neighborhoods.
pub const KERNEL_DONUT: usize = 0;
pub const KERNEL_LOWER_LEFT: usize = 1;
pub const KERNEL_HORIZONTAL: usize = 2;
pub const KERNEL_VERTICAL: usize = 3;

/// `(p, w)` kernel geometry specification (`1 <= p < w`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KernelSpec {
    /// Peak half-width `p` (center peak region is `(2p + 1) × (2p + 1)`).
    pub p: usize,
    /// Outer neighborhood half-width `w` (outer square is `(2w + 1) × (2w + 1)`).
    pub w: usize,
}

impl KernelSpec {
    /// Create a validated `(p, w)` kernel specification.
    ///
    /// # Panics
    /// Panics if `p == 0` or `p >= w`.
    pub fn new(p: usize, w: usize) -> Self {
        assert!(
            p >= 1 && w > p,
            "Invalid kernel spec: require 1 <= p < w (got p={p}, w={w})"
        );
        Self { p, w }
    }

    /// Standard Juicer HiCCUPS / `cooltools dots` default `(p, w)` preset by resolution (bp).
    pub fn default_for_resolution(resolution: u64) -> Self {
        match resolution {
            0..=7_500 => Self { p: 4, w: 7 },
            7_501..=15_000 => Self { p: 2, w: 5 },
            _ => Self { p: 1, w: 3 },
        }
    }
}

/// Evaluated local background sums for a single nonzero candidate pixel `(i, j)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidatePixel {
    /// Row bin index `i` (`i < j`).
    pub i: u32,
    /// Column bin index `j`.
    pub j: u32,
    /// Raw observed contact count `O(i, j)`.
    pub observed: f64,
    /// Balanced observed contact frequency `cM(i, j) = O * w[i] * w[j]`.
    pub balanced: f64,
    /// Local balanced observed sums `[D, LL, H, V]`.
    pub bs: [f64; 4],
    /// Local expected sums `[D, LL, H, V]`.
    pub be: [f64; 4],
    /// Count of masked / out-of-bounds / below-diagonal pixels inside each kernel `[D, LL, H, V]`.
    pub nnans: [u16; 4],
    /// Locally adjusted expected raw counts `[E_D, E_LL, E_H, E_V]`
    /// where `E_k = (bS_k / bE_k) * E_1d(j - i) / (w[i] * w[j])`.
    pub expected_raw: [f64; 4],
}

/// Configuration for evaluating candidate pixels on a chromosome.
#[derive(Debug, Clone, Copy)]
pub struct KernelEvalConfig {
    pub spec: KernelSpec,
    /// Minimum separation `j - i` (in bins) for candidate pixels.
    pub min_dist_bins: usize,
    /// Maximum separation `j - i` (in bins) for candidate pixels.
    pub max_dist_bins: usize,
}

/// Compensated double-double (`~106`-bit significand) accumulator for cancellation-free
/// 2D summed-area tables.
#[derive(Clone, Copy, Default)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    /// Knuth's exact error-free `TwoSum` transformation (`a + b == s + e`).
    #[inline]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Self { hi: s, lo: e }
    }

    #[inline]
    fn add_f64(self, b: f64) -> Self {
        let s = Self::two_sum(self.hi, b);
        Self::two_sum(s.hi, self.lo + s.lo)
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        let s = Self::two_sum(self.hi, other.hi);
        let t = Self::two_sum(self.lo, other.lo);
        let v = Self::two_sum(s.hi, s.lo + t.hi);
        Self::two_sum(v.hi, v.lo + t.lo)
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        self.add(Self {
            hi: -other.hi,
            lo: -other.lo,
        })
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

/// Precomputed clean-window 1D expected sums and masked-pixel counts `[D, LL, H, V]`
/// indexed by `d = j - i`.
struct CleanExpectedTable {
    be: Vec<[f64; 4]>,
    nnans: Vec<[u16; 4]>,
}

impl CleanExpectedTable {
    fn build(expected: &ExpectedCurve, spec: KernelSpec, max_dist_eval: usize) -> Self {
        let p = spec.p as isize;
        let w = spec.w as isize;
        let ignore_diags = expected.ignore_diags as isize;
        let max_exp_d = expected.max_dist() as isize;
        let mut be = vec![[0.0f64; 4]; max_dist_eval + 1];
        let mut nnans = vec![[0u16; 4]; max_dist_eval + 1];

        for d_usize in 0..=max_dist_eval {
            let d = d_usize as isize;

            let rect_eval = |dr1: isize, dr2: isize, dc1: isize, dc2: isize| -> (f64, u16) {
                let mut sum = 0.0;
                let mut nan_cnt = 0u16;
                for dr in dr1..=dr2 {
                    for dc in dc1..=dc2 {
                        let dist = d + dc - dr;
                        if dist >= ignore_diags && dist <= max_exp_d {
                            let e = expected.get(dist as usize);
                            if e.is_finite() {
                                sum += e;
                            } else {
                                nan_cnt += 1;
                            }
                        } else {
                            nan_cnt += 1;
                        }
                    }
                }
                (sum, nan_cnt)
            };

            let (h1, nh1) = rect_eval(-1, 1, -w, -p - 1);
            let (h2, nh2) = rect_eval(-1, 1, p + 1, w);
            let (v1, nv1) = rect_eval(-w, -p - 1, -1, 1);
            let (v2, nv2) = rect_eval(p + 1, w, -1, 1);

            let (ll1, nll1) = rect_eval(1, p, -w, -p - 1);
            let (ll2, nll2) = rect_eval(p + 1, w, -w, -1);
            let ll = ll1 + ll2;
            let nll = nll1 + nll2;

            let (d1, nd1) = rect_eval(-w, -p - 1, -w, -1);
            let (d2, nd2) = rect_eval(-w, -p - 1, 1, w);
            let (d3, nd3) = rect_eval(-p, -1, -w, -p - 1);
            let (d4, nd4) = rect_eval(-p, -1, p + 1, w);
            let (d5, nd5) = rect_eval(1, p, p + 1, w);
            let (d6, nd6) = rect_eval(p + 1, w, 1, w);

            be[d_usize] = [ll + d1 + d2 + d3 + d4 + d5 + d6, ll, h1 + h2, v1 + v2];
            nnans[d_usize] = [
                nll + nd1 + nd2 + nd3 + nd4 + nd5 + nd6,
                nll,
                nh1 + nh2,
                nv1 + nv2,
            ];
        }

        Self { be, nnans }
    }
}

/// Pre-filter applied during the zero-materialization streaming pass.
///
/// Only pixels passing `nnans <= max_nans_tolerated` (and optional gap mask) are scored
/// into the λ-chunk histograms (matching `cooltools` / Juicer HiCCUPS), and only pixels
/// passing `poisson_sf(obs, rv_k) <= fdr` across all 4 backgrounds are retained in RAM
/// for exact BH-FDR + clustering + post-clustering empirical filtering.
#[derive(Debug, Clone, Copy)]
pub struct StreamFilter<'a> {
    pub fdr: f64,
    /// Maximum masked/NaN/below-diagonal pixels tolerated inside each kernel footprint (default `1`).
    pub max_nans_tolerated: u16,
    /// Optional hard bin-level gap-vicinity exclusion mask (`None` = rely solely on `max_nans_tolerated`).
    pub gap_mask: Option<&'a [bool]>,
}

/// Compact survivor pixel retained from the streaming kernel pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefilteredCandidate {
    pub i: u32,
    pub j: u32,
    pub observed: f64,
    pub balanced: f64,
    pub expected_raw: [f64; 4],
    pub chunk_ids: [u16; 4],
}

/// Output of the zero-materialization streaming kernel evaluation pass.
#[derive(Debug, Clone)]
pub struct StreamingKernelOutput {
    pub total_candidates: usize,
    pub histograms: FourKernelHistograms,
    pub survivors: Vec<PrefilteredCandidate>,
}

/// Streaming, zero-materialization evaluation of all 4 Juicer HiCCUPS kernels across a chromosome.
///
/// Uses per-thread `FourKernelHistograms` (`~2 MB` per thread) and L2-resident `RollingDdSat`
/// slabs (`~1 MB` per thread), retaining only pixels passing `p <= fdr` pre-filter (`q >= p`
/// always in BH-FDR, so this pruning is 100% lossless and leaves fold/orphan filtering for
/// post-clustering centroids, matching Juicer HiCCUPS and `cooltools dots`).
pub fn evaluate_kernels_streaming(
    matrix: &ChromMatrix,
    bins: &BinMetadata,
    expected: &ExpectedCurve,
    cfg: KernelEvalConfig,
    filter: StreamFilter<'_>,
) -> StreamingKernelOutput {
    let n = matrix.n_bins;
    if n == 0 || cfg.min_dist_bins > cfg.max_dist_bins {
        return StreamingKernelOutput {
            total_candidates: 0,
            histograms: FourKernelHistograms::default(),
            survivors: Vec::new(),
        };
    }

    let max_dist_eval = cfg
        .max_dist_bins
        .min(matrix.max_dist_bins)
        .min(n.saturating_sub(1));
    if cfg.min_dist_bins > max_dist_eval {
        return StreamingKernelOutput {
            total_candidates: 0,
            histograms: FourKernelHistograms::default(),
            survivors: Vec::new(),
        };
    }

    let clean_be = CleanExpectedTable::build(expected, cfg.spec, max_dist_eval);
    let n_slabs = n.div_ceil(SLAB_ROWS);

    #[derive(Default)]
    struct ThreadAcc {
        total_candidates: usize,
        histograms: FourKernelHistograms,
        survivors: Vec<PrefilteredCandidate>,
    }

    let mut combined = (0..n_slabs)
        .into_par_iter()
        .fold(ThreadAcc::default, |mut acc, slab_idx| {
            let slab_start = slab_idx * SLAB_ROWS;
            let slab_end = (slab_start + SLAB_ROWS).min(n);
            eval_slab_streaming(
                matrix,
                bins,
                expected,
                &clean_be,
                cfg.spec,
                cfg.min_dist_bins,
                max_dist_eval,
                slab_start,
                slab_end,
                filter,
                &mut acc.total_candidates,
                &mut acc.histograms,
                &mut acc.survivors,
            );
            acc
        })
        .reduce(ThreadAcc::default, |mut a, b| {
            a.total_candidates += b.total_candidates;
            a.histograms.merge_from(&b.histograms);
            a.survivors.extend(b.survivors);
            a
        });

    // Sort survivors deterministically by `(i, j)` ascending regardless of thread scheduling.
    combined
        .survivors
        .sort_unstable_by(|a, b| a.i.cmp(&b.i).then_with(|| a.j.cmp(&b.j)));

    StreamingKernelOutput {
        total_candidates: combined.total_candidates,
        histograms: combined.histograms,
        survivors: combined.survivors,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_slab_streaming(
    matrix: &ChromMatrix,
    bins: &BinMetadata,
    expected: &ExpectedCurve,
    clean_be: &CleanExpectedTable,
    spec: KernelSpec,
    min_dist_bins: usize,
    max_dist_eval: usize,
    slab_start: usize,
    slab_end: usize,
    filter: StreamFilter<'_>,
    total_candidates: &mut usize,
    histograms: &mut FourKernelHistograms,
    survivors: &mut Vec<PrefilteredCandidate>,
) {
    let n = matrix.n_bins;
    let p = spec.p as isize;
    let w = spec.w as isize;
    let w_u = spec.w;

    let mut has_candidates = false;
    for i in slab_start..slab_end {
        if !bins.valid[i] {
            continue;
        }
        let (cols, _) = matrix.row(i);
        if cols.iter().any(|&c| {
            let j = c as usize;
            let d = j - i;
            d >= min_dist_bins && d <= max_dist_eval && bins.valid[j]
        }) {
            has_candidates = true;
            break;
        }
    }
    if !has_candidates {
        return;
    }

    let c_min = (slab_start + min_dist_bins).saturating_sub(w_u);
    let c_max = (slab_end - 1 + max_dist_eval + w_u).min(n.saturating_sub(1));
    if c_min > c_max {
        return;
    }
    let width = c_max - c_min + 1;
    let r_first = slab_start.saturating_sub(w_u);
    let r_last_needed = (slab_end - 1 + w_u).min(n.saturating_sub(1));

    let max_exp_dist = expected.max_dist();
    let mut sat = RollingDdSat::new(c_min, width, w_u, r_first);
    let mut pushed_up_to: Option<usize> = None;

    for i in slab_start..slab_end {
        let target_r = (i + w_u).min(r_last_needed);
        let next_r = match pushed_up_to {
            None => r_first,
            Some(prev) => prev + 1,
        };
        for r in next_r..=target_r {
            sat.push_row(r, matrix, bins, max_exp_dist);
            pushed_up_to = Some(r);
        }

        if !bins.valid[i] {
            continue;
        }
        let row_gap = filter.gap_mask.is_some_and(|m| m[i]);
        if row_gap {
            continue;
        }

        let wi = bins.weights[i];
        let inv_wi = bins.inv_weights[i];
        let i_s = i as isize;
        let row_clean = bins.is_window_clean(i_s - w, i_s + w);

        let (cols, counts) = matrix.row(i);
        for (&j_u32, &obs) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            let d = j - i;
            if d < min_dist_bins {
                continue;
            }
            if d > max_dist_eval {
                break;
            }
            if !bins.valid[j] {
                continue;
            }
            if filter.gap_mask.is_some_and(|m| m[j]) {
                continue;
            }

            let j_s = j as isize;
            let (be, nnans) = if row_clean && bins.is_window_clean(j_s - w, j_s + w) {
                (clean_be.be[d], clean_be.nnans[d])
            } else {
                compute_be_and_nnans_exact(i_s, j_s, p, w, bins, expected)
            };

            // Enforce per-kernel NaN tolerance before histogramming (matching cooltools / Juicer).
            if nnans.iter().any(|&cnt| cnt > filter.max_nans_tolerated) {
                continue;
            }

            let e_1d = expected.get(d);
            let scale = e_1d * inv_wi * bins.inv_weights[j];
            if !scale.is_finite() || scale <= 0.0 || be.iter().any(|&v| !v.is_finite() || v <= 0.0)
            {
                continue;
            }

            // 1. Observed local sums `bS` as sums of disjoint non-negative rectangles.
            // H is 3-bin-tall strip (|dr| <= 1, p < |dc| <= w); V is 3-bin-wide strip (|dc| <= 1, p < |dr| <= w).
            let bs_h = sat.query_rect(i_s - 1, i_s + 1, j_s - w, j_s - p - 1, n)
                + sat.query_rect(i_s - 1, i_s + 1, j_s + p + 1, j_s + w, n);
            let bs_v = sat.query_rect(i_s - w, i_s - p - 1, j_s - 1, j_s + 1, n)
                + sat.query_rect(i_s + p + 1, i_s + w, j_s - 1, j_s + 1, n);
            let bs_ll = sat.query_rect(i_s + 1, i_s + p, j_s - w, j_s - p - 1, n)
                + sat.query_rect(i_s + p + 1, i_s + w, j_s - w, j_s - 1, n);
            let bs_d = bs_ll
                + sat.query_rect(i_s - w, i_s - p - 1, j_s - w, j_s - 1, n)
                + sat.query_rect(i_s - w, i_s - p - 1, j_s + 1, j_s + w, n)
                + sat.query_rect(i_s - p, i_s - 1, j_s - w, j_s - p - 1, n)
                + sat.query_rect(i_s - p, i_s - 1, j_s + p + 1, j_s + w, n)
                + sat.query_rect(i_s + 1, i_s + p, j_s + p + 1, j_s + w, n)
                + sat.query_rect(i_s + p + 1, i_s + w, j_s + 1, j_s + w, n);

            let bs = [bs_d, bs_ll, bs_h, bs_v];

            // Validate all 4 expected_raw values BEFORE recording into histograms so a
            // non-finite (+inf / NaN) overflow is never silently routed into λ-chunk 0.
            let mut expected_raw = [0.0f64; 4];
            let mut chunk_ids_usize = [0usize; 4];
            let mut all_valid = true;
            for k in 0..4 {
                let e_val = (bs[k] / be[k]) * scale;
                let Some(cid) = try_lambda_chunk_index(e_val) else {
                    all_valid = false;
                    break;
                };
                expected_raw[k] = e_val;
                chunk_ids_usize[k] = cid;
            }
            if !all_valid {
                continue;
            }

            let obs_floor = obs.floor().max(0.0) as u64;
            *total_candidates += 1;

            let mut chunk_ids = [0u16; 4];
            for k in 0..4 {
                let cid = chunk_ids_usize[k];
                histograms.record(k, cid, obs_floor);
                chunk_ids[k] = cid.min(u16::MAX as usize) as u16;
            }

            // Lossless pre-filter: since q >= p always in BH-FDR, discard only if p > fdr.
            // Fold-enrichment and orphan filtering happen AFTER clustering (matching Juicer & cooltools).
            let mut p_ok = true;
            for &cid in &chunk_ids {
                if poisson_sf(obs, lambda_chunk_upper(cid as usize)) > filter.fdr {
                    p_ok = false;
                    break;
                }
            }
            if !p_ok {
                continue;
            }

            survivors.push(PrefilteredCandidate {
                i: i as u32,
                j: j_u32,
                observed: obs,
                balanced: obs * wi * bins.weights[j],
                expected_raw,
                chunk_ids,
            });
        }
    }
}

/// Evaluate all nonzero candidate pixels `(i, j)` with `min_dist_bins <= j - i <= max_dist_bins`
/// on valid bin pairs (`bins.valid[i] && bins.valid[j]`).
///
/// Output is guaranteed **100% bit-for-bit deterministic** in ascending `(i, j)` order
/// regardless of Rayon thread count.
pub fn evaluate_kernels(
    matrix: &ChromMatrix,
    bins: &BinMetadata,
    expected: &ExpectedCurve,
    cfg: KernelEvalConfig,
) -> Vec<CandidatePixel> {
    let n = matrix.n_bins;
    if n == 0 || cfg.min_dist_bins > cfg.max_dist_bins {
        return Vec::new();
    }

    let max_dist_eval = cfg
        .max_dist_bins
        .min(matrix.max_dist_bins)
        .min(n.saturating_sub(1));
    if cfg.min_dist_bins > max_dist_eval {
        return Vec::new();
    }

    let clean_be = CleanExpectedTable::build(expected, cfg.spec, max_dist_eval);

    let n_slabs = n.div_ceil(SLAB_ROWS);
    let slab_results: Vec<Vec<CandidatePixel>> = (0..n_slabs)
        .into_par_iter()
        .map(|slab_idx| {
            let slab_start = slab_idx * SLAB_ROWS;
            let slab_end = (slab_start + SLAB_ROWS).min(n);
            eval_slab(
                matrix,
                bins,
                expected,
                &clean_be,
                cfg.spec,
                cfg.min_dist_bins,
                max_dist_eval,
                slab_start,
                slab_end,
            )
        })
        .collect();

    let total: usize = slab_results.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for slab in slab_results {
        out.extend(slab);
    }
    out
}

/// Rolling double-double 2D summed-area table (`ring_len = 2 * w + 2` rows × `width + 1` cols).
struct RollingDdSat {
    c_min: usize,
    width: usize,
    stride: usize,
    ring_len: usize,
    r_first: usize,
    buf: Vec<Dd>,
    row_vals: Vec<f64>,
}

impl RollingDdSat {
    fn new(c_min: usize, width: usize, w: usize, r_first: usize) -> Self {
        let ring_len = 2 * w + 2;
        let stride = width + 1;
        Self {
            c_min,
            width,
            stride,
            ring_len,
            r_first,
            buf: vec![Dd::ZERO; ring_len * stride],
            row_vals: vec![0.0; width],
        }
    }

    /// Push row `r` of balanced valid contacts (strictly `ignore_diags <= c - r <= max_exp_dist`) into the ring.
    fn push_row(&mut self, r: usize, matrix: &ChromMatrix, bins: &BinMetadata, max_exp_dist: usize) {
        self.row_vals.fill(0.0);
        let c_min = self.c_min;
        let c_max_excl = c_min + self.width;
        let c_upper = c_max_excl.min(r.saturating_add(max_exp_dist).saturating_add(1));
        let ignore_diags = bins.ignore_diags;

        if r < matrix.n_bins && bins.valid[r] {
            let wi = bins.weights[r];
            let (cols, counts) = matrix.row(r);
            let start_pos = if cols.is_empty() || (cols[0] as usize) >= c_min {
                0
            } else {
                cols.partition_point(|&c| (c as usize) < c_min)
            };
            for k in start_pos..cols.len() {
                let c = cols[k] as usize;
                if c >= c_upper {
                    break;
                }
                if c >= r + ignore_diags && bins.valid[c] {
                    self.row_vals[c - c_min] = counts[k] * wi * bins.weights[c];
                }
            }
        }

        let dst_base = (r % self.ring_len) * self.stride;
        self.buf[dst_base] = Dd::ZERO;

        if r == self.r_first {
            let mut acc = Dd::ZERO;
            for col_off in 0..self.width {
                let v = self.row_vals[col_off];
                if v != 0.0 {
                    acc = acc.add_f64(v);
                }
                self.buf[dst_base + col_off + 1] = acc;
            }
        } else {
            let prev_base = ((r - 1) % self.ring_len) * self.stride;
            let mut acc = Dd::ZERO;
            for col_off in 0..self.width {
                let v = self.row_vals[col_off];
                if v != 0.0 {
                    acc = acc.add_f64(v);
                }
                let above = self.buf[prev_base + col_off + 1];
                self.buf[dst_base + col_off + 1] = above.add(acc);
            }
        }
    }

    /// Exact branchless O(1) sum of rectangle `[r1, r2] × [c1, c2]` (inclusive signed coords).
    #[inline]
    fn query_rect(&self, r1: isize, r2: isize, c1: isize, c2: isize, n_bins: usize) -> f64 {
        if r2 < 0 || c2 < 0 || r1 > r2 || c1 > c2 {
            return 0.0;
        }
        let r1_u = r1.max(self.r_first as isize) as usize;
        let r2_u = (r2 as usize).min(n_bins.saturating_sub(1));
        if r1_u > r2_u {
            return 0.0;
        }
        let c_max = (self.c_min + self.width).saturating_sub(1);
        let c1_u = c1.max(self.c_min as isize) as usize;
        let c2_u = (c2 as usize).min(c_max).min(n_bins.saturating_sub(1));
        if c1_u > c2_u {
            return 0.0;
        }

        let col_lo = c1_u - self.c_min;
        let col_hi = c2_u - self.c_min + 1;

        let b2 = (r2_u % self.ring_len) * self.stride;
        let bot = self.buf[b2 + col_hi].sub(self.buf[b2 + col_lo]);

        let total = if r1_u == self.r_first {
            bot
        } else {
            let b1 = ((r1_u - 1) % self.ring_len) * self.stride;
            let top = self.buf[b1 + col_hi].sub(self.buf[b1 + col_lo]);
            bot.sub(top)
        };

        total.to_f64().max(0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_slab(
    matrix: &ChromMatrix,
    bins: &BinMetadata,
    expected: &ExpectedCurve,
    clean_be: &CleanExpectedTable,
    spec: KernelSpec,
    min_dist_bins: usize,
    max_dist_eval: usize,
    slab_start: usize,
    slab_end: usize,
) -> Vec<CandidatePixel> {
    let n = matrix.n_bins;
    let p = spec.p as isize;
    let w = spec.w as isize;
    let w_u = spec.w;

    let mut has_candidates = false;
    for i in slab_start..slab_end {
        if !bins.valid[i] {
            continue;
        }
        let (cols, _) = matrix.row(i);
        if cols.iter().any(|&c| {
            let j = c as usize;
            let d = j - i;
            d >= min_dist_bins && d <= max_dist_eval && bins.valid[j]
        }) {
            has_candidates = true;
            break;
        }
    }
    if !has_candidates {
        return Vec::new();
    }

    let c_min = (slab_start + min_dist_bins).saturating_sub(w_u);
    let c_max = (slab_end - 1 + max_dist_eval + w_u).min(n.saturating_sub(1));
    if c_min > c_max {
        return Vec::new();
    }
    let width = c_max - c_min + 1;
    let r_first = slab_start.saturating_sub(w_u);
    let r_last_needed = (slab_end - 1 + w_u).min(n.saturating_sub(1));

    let max_exp_dist = expected.max_dist();
    let mut sat = RollingDdSat::new(c_min, width, w_u, r_first);
    let mut pushed_up_to: Option<usize> = None;

    let mut out = Vec::new();

    for i in slab_start..slab_end {
        let target_r = (i + w_u).min(r_last_needed);
        let next_r = match pushed_up_to {
            None => r_first,
            Some(prev) => prev + 1,
        };
        for r in next_r..=target_r {
            sat.push_row(r, matrix, bins, max_exp_dist);
            pushed_up_to = Some(r);
        }

        if !bins.valid[i] {
            continue;
        }
        let wi = bins.weights[i];
        let inv_wi = bins.inv_weights[i];
        let i_s = i as isize;
        let row_clean = bins.is_window_clean(i_s - w, i_s + w);

        let (cols, counts) = matrix.row(i);
        for (&j_u32, &obs) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            let d = j - i;
            if d < min_dist_bins {
                continue;
            }
            if d > max_dist_eval {
                break;
            }
            if !bins.valid[j] {
                continue;
            }

            let j_s = j as isize;

            let bs_h = sat.query_rect(i_s - 1, i_s + 1, j_s - w, j_s - p - 1, n)
                + sat.query_rect(i_s - 1, i_s + 1, j_s + p + 1, j_s + w, n);
            let bs_v = sat.query_rect(i_s - w, i_s - p - 1, j_s - 1, j_s + 1, n)
                + sat.query_rect(i_s + p + 1, i_s + w, j_s - 1, j_s + 1, n);
            let bs_ll = sat.query_rect(i_s + 1, i_s + p, j_s - w, j_s - p - 1, n)
                + sat.query_rect(i_s + p + 1, i_s + w, j_s - w, j_s - 1, n);
            let bs_d = bs_ll
                + sat.query_rect(i_s - w, i_s - p - 1, j_s - w, j_s - 1, n)
                + sat.query_rect(i_s - w, i_s - p - 1, j_s + 1, j_s + w, n)
                + sat.query_rect(i_s - p, i_s - 1, j_s - w, j_s - p - 1, n)
                + sat.query_rect(i_s - p, i_s - 1, j_s + p + 1, j_s + w, n)
                + sat.query_rect(i_s + 1, i_s + p, j_s + p + 1, j_s + w, n)
                + sat.query_rect(i_s + p + 1, i_s + w, j_s + 1, j_s + w, n);

            let bs = [bs_d, bs_ll, bs_h, bs_v];

            let (be, nnans) = if row_clean && bins.is_window_clean(j_s - w, j_s + w) {
                (clean_be.be[d], clean_be.nnans[d])
            } else {
                compute_be_and_nnans_exact(i_s, j_s, p, w, bins, expected)
            };

            let e_1d = expected.get(d);
            let inv_bias = inv_wi * bins.inv_weights[j];
            let scale = e_1d * inv_bias;
            if !scale.is_finite() {
                continue;
            }
            let mut expected_raw = [f64::NAN; 4];
            let mut has_nonfinite = false;
            if scale > 0.0 {
                for k in 0..4 {
                    if be[k].is_finite() && be[k] > 0.0 {
                        let e_val = (bs[k] / be[k]) * scale;
                        if !e_val.is_finite() {
                            has_nonfinite = true;
                            break;
                        }
                        expected_raw[k] = e_val;
                    }
                }
            }
            if has_nonfinite {
                continue;
            }

            let balanced = obs * wi * bins.weights[j];
            out.push(CandidatePixel {
                i: i as u32,
                j: j_u32,
                observed: obs,
                balanced,
                bs,
                be,
                nnans,
                expected_raw,
            });
        }
    }

    out
}

/// Exact valid-only expected kernel sums and masked-pixel counts for gap- or edge-adjacent pixels.
fn compute_be_and_nnans_exact(
    i: isize,
    j: isize,
    p: isize,
    w: isize,
    bins: &BinMetadata,
    expected: &ExpectedCurve,
) -> ([f64; 4], [u16; 4]) {
    let n = bins.len() as isize;
    let ignore_diags = expected.ignore_diags as isize;
    let max_exp_d = expected.max_dist() as isize;

    let rect_eval = |r1: isize, r2: isize, c1: isize, c2: isize| -> (f64, u16) {
        if r1 > r2 || c1 > c2 {
            return (0.0, 0);
        }
        let mut sum = 0.0;
        let mut nan_cnt = 0u16;
        for r in r1..=r2 {
            let r_ok = r >= 0 && r < n && bins.valid[r as usize];
            if !r_ok {
                nan_cnt += (c2 - c1 + 1) as u16;
                continue;
            }
            for c in c1..=c2 {
                if c >= 0 && c < n && bins.valid[c as usize] {
                    let dist = c - r;
                    if dist >= ignore_diags && dist <= max_exp_d {
                        let e = expected.get(dist as usize);
                        if e.is_finite() {
                            sum += e;
                        } else {
                            nan_cnt += 1;
                        }
                    } else {
                        nan_cnt += 1;
                    }
                } else {
                    nan_cnt += 1;
                }
            }
        }
        (sum, nan_cnt)
    };

    let (h1, nh1) = rect_eval(i - 1, i + 1, j - w, j - p - 1);
    let (h2, nh2) = rect_eval(i - 1, i + 1, j + p + 1, j + w);
    let (v1, nv1) = rect_eval(i - w, i - p - 1, j - 1, j + 1);
    let (v2, nv2) = rect_eval(i + p + 1, i + w, j - 1, j + 1);

    let (ll1, nll1) = rect_eval(i + 1, i + p, j - w, j - p - 1);
    let (ll2, nll2) = rect_eval(i + p + 1, i + w, j - w, j - 1);
    let ll = ll1 + ll2;
    let nll = nll1 + nll2;

    let (d1, nd1) = rect_eval(i - w, i - p - 1, j - w, j - 1);
    let (d2, nd2) = rect_eval(i - w, i - p - 1, j + 1, j + w);
    let (d3, nd3) = rect_eval(i - p, i - 1, j - w, j - p - 1);
    let (d4, nd4) = rect_eval(i - p, i - 1, j + p + 1, j + w);
    let (d5, nd5) = rect_eval(i + 1, i + p, j + p + 1, j + w);
    let (d6, nd6) = rect_eval(i + p + 1, i + w, j + 1, j + w);

    (
        [ll + d1 + d2 + d3 + d4 + d5 + d6, ll, h1 + h2, v1 + v2],
        [
            nll + nd1 + nd2 + nd3 + nd4 + nd5 + nd6,
            nll,
            nh1 + nh2,
            nv1 + nv2,
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Independent brute-force 2D convolution reference matching Rao et al. (2014) / cooltools:
    /// Donut (1-bin crosshairs excluded), Lower-Left, 3-bin Horizontal, 3-bin Vertical.
    fn brute_force_kernels(
        matrix: &ChromMatrix,
        bins: &BinMetadata,
        expected: &ExpectedCurve,
        spec: KernelSpec,
        i: usize,
        j: usize,
    ) -> ([f64; 4], [f64; 4], [u16; 4]) {
        let n = matrix.n_bins as isize;
        let p = spec.p as isize;
        let w = spec.w as isize;
        let i_s = i as isize;
        let j_s = j as isize;
        let max_exp_d = expected.max_dist() as isize;

        let mut bs = [0.0f64; 4];
        let mut be = [0.0f64; 4];
        let mut nnans = [0u16; 4];

        for dr in -w..=w {
            let r = i_s + dr;
            for dc in -w..=w {
                let c = j_s + dc;
                let in_peak = dr.abs() <= p && dc.abs() <= p;
                if in_peak {
                    continue;
                }

                let in_h = dr.abs() <= 1 && dc.abs() > p;
                let in_v = dc.abs() <= 1 && dr.abs() > p;
                let in_d = dr != 0 && dc != 0;
                let in_ll = dr > 0 && dc < 0;

                let is_valid = r >= 0
                    && r < n
                    && c >= 0
                    && c < n
                    && bins.valid[r as usize]
                    && bins.valid[c as usize]
                    && c > r
                    && ((c - r) as usize) >= bins.ignore_diags
                    && (c - r) <= max_exp_d
                    && expected.get((c - r) as usize).is_finite();

                if !is_valid {
                    if in_d {
                        nnans[KERNEL_DONUT] += 1;
                    }
                    if in_ll {
                        nnans[KERNEL_LOWER_LEFT] += 1;
                    }
                    if in_h {
                        nnans[KERNEL_HORIZONTAL] += 1;
                    }
                    if in_v {
                        nnans[KERNEL_VERTICAL] += 1;
                    }
                    continue;
                }

                let raw = matrix.get(r as usize, c as usize);
                let bal = raw * bins.weights[r as usize] * bins.weights[c as usize];
                let exp = expected.get((c - r) as usize);

                if in_d {
                    bs[KERNEL_DONUT] += bal;
                    be[KERNEL_DONUT] += exp;
                }
                if in_ll {
                    bs[KERNEL_LOWER_LEFT] += bal;
                    be[KERNEL_LOWER_LEFT] += exp;
                }
                if in_h {
                    bs[KERNEL_HORIZONTAL] += bal;
                    be[KERNEL_HORIZONTAL] += exp;
                }
                if in_v {
                    bs[KERNEL_VERTICAL] += bal;
                    be[KERNEL_VERTICAL] += exp;
                }
            }
        }

        (bs, be, nnans)
    }

    #[test]
    fn rolling_kernels_match_brute_force_near_diagonal_and_gaps() {
        let n = 160;
        let max_d = 80;
        let mut triplets = Vec::new();
        for i in 0..n {
            for d in 1..=max_d {
                let j = i + d;
                if j >= n {
                    break;
                }
                if (i * 31 + j * 17) % 7 == 0 {
                    let val = if d <= 3 {
                        1e9
                    } else {
                        ((i + j) % 19 + 1) as f64
                    };
                    triplets.push((i, j, val));
                }
            }
        }
        let matrix = ChromMatrix::from_triplets(
            "chrT".into(),
            (n * 1000) as u64,
            1000,
            n,
            max_d,
            triplets,
        );
        let mut raw_w = vec![0.05; n];
        for &g in &[0, 1, 15, 16, 63, 64, 65, 100, 127, 128, 158, 159] {
            raw_w[g] = if g % 2 == 0 { f64::NAN } else { 0.0 };
        }
        let bins = BinMetadata::from_weights(raw_w, false, 2);
        let expected = ExpectedCurve::compute(&matrix, &bins, max_d);

        for spec in [
            KernelSpec::new(1, 3),
            KernelSpec::new(2, 5),
            KernelSpec::new(4, 7),
        ] {
            let cands = evaluate_kernels(
                &matrix,
                &bins,
                &expected,
                KernelEvalConfig {
                    spec,
                    min_dist_bins: spec.w + 1,
                    max_dist_bins: max_d - spec.w,
                },
            );
            assert!(!cands.is_empty());
            for cand in &cands {
                let (ref_bs, ref_be, ref_nnans) = brute_force_kernels(
                    &matrix,
                    &bins,
                    &expected,
                    spec,
                    cand.i as usize,
                    cand.j as usize,
                );
                assert_eq!(cand.nnans, ref_nnans, "nnans mismatch at ({},{})", cand.i, cand.j);
                for k in 0..4 {
                    let tol_bs = 1e-12_f64.max(ref_bs[k].abs() * 1e-12);
                    let tol_be = 1e-12_f64.max(ref_be[k].abs() * 1e-12);
                    assert!(
                        (cand.bs[k] - ref_bs[k]).abs() <= tol_bs,
                        "bS mismatch at ({},{}) k={k} p={} w={}: got {} vs ref {}",
                        cand.i,
                        cand.j,
                        spec.p,
                        spec.w,
                        cand.bs[k],
                        ref_bs[k]
                    );
                    assert!(
                        (cand.be[k] - ref_be[k]).abs() <= tol_be,
                        "bE mismatch at ({},{}) k={k} p={} w={}: got {} vs ref {}",
                        cand.i,
                        cand.j,
                        spec.p,
                        spec.w,
                        cand.be[k],
                        ref_be[k]
                    );
                }
            }
        }
    }

    #[test]
    fn rolling_kernels_across_slab_boundaries() {
        let n = SLAB_ROWS + 90;
        let max_d = 40;
        let mut triplets = Vec::new();
        for i in (SLAB_ROWS - 30)..(SLAB_ROWS + 40) {
            for d in 2..=30 {
                if i + d < n && (i * 13 + d * 7) % 5 == 0 {
                    triplets.push((i, i + d, ((i + d) % 11 + 1) as f64));
                }
            }
        }
        let matrix = ChromMatrix::from_triplets(
            "chrS".into(),
            (n * 1000) as u64,
            1000,
            n,
            max_d,
            triplets,
        );
        let mut raw_w = vec![0.1; n];
        raw_w[SLAB_ROWS - 1] = f64::NAN;
        raw_w[SLAB_ROWS + 3] = 0.0;
        let bins = BinMetadata::from_weights(raw_w, false, 2);
        let expected = ExpectedCurve::compute(&matrix, &bins, max_d);
        let spec = KernelSpec::new(2, 5);

        let cands = evaluate_kernels(
            &matrix,
            &bins,
            &expected,
            KernelEvalConfig {
                spec,
                min_dist_bins: 6,
                max_dist_bins: 25,
            },
        );
        assert!(!cands.is_empty());
        for cand in &cands {
            let (ref_bs, ref_be, ref_nnans) = brute_force_kernels(
                &matrix,
                &bins,
                &expected,
                spec,
                cand.i as usize,
                cand.j as usize,
            );
            assert_eq!(cand.nnans, ref_nnans);
            for k in 0..4 {
                assert!(
                    (cand.bs[k] - ref_bs[k]).abs() <= 1e-12_f64.max(ref_bs[k].abs() * 1e-12),
                    "slab seam bS mismatch at ({},{}) k={k}: {} vs {}",
                    cand.i,
                    cand.j,
                    cand.bs[k],
                    ref_bs[k]
                );
                assert!(
                    (cand.be[k] - ref_be[k]).abs() <= 1e-12_f64.max(ref_be[k].abs() * 1e-12),
                    "slab seam bE mismatch at ({},{}) k={k}: {} vs {}",
                    cand.i,
                    cand.j,
                    cand.be[k],
                    ref_be[k]
                );
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn proptest_rolling_kernels_match_bruteforce(
            n in 24usize..90,
            p in 1usize..=3,
            w_extra in 1usize..=4,
            ignore_diags in 1usize..=3,
            seed in any::<u64>(),
        ) {
            let w = p + w_extra;
            let max_d = (n / 2).max(w + 2).min(n - 1);
            let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut next_u64 = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                state
            };

            let mut raw_w = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next_u64() % 10;
                if r == 0 {
                    raw_w.push(f64::NAN);
                } else if r == 1 {
                    raw_w.push(0.0);
                } else {
                    let frac = ((next_u64() % 1000) as f64 + 10.0) / 1000.0;
                    raw_w.push(frac);
                }
            }
            let bins = BinMetadata::from_weights(raw_w, false, ignore_diags);

            let mut triplets = Vec::new();
            for i in 0..n {
                for d in 1..=max_d {
                    let j = i + d;
                    if j >= n {
                        break;
                    }
                    if next_u64() % 4 == 0 {
                        let cnt = ((next_u64() % 500) + 1) as f64;
                        triplets.push((i, j, cnt));
                    }
                }
            }
            let matrix = ChromMatrix::from_triplets(
                "chrP".into(),
                (n * 1000) as u64,
                1000,
                n,
                max_d,
                triplets,
            );
            let expected = ExpectedCurve::compute(&matrix, &bins, max_d);
            let spec = KernelSpec::new(p, w);

            let cands = evaluate_kernels(
                &matrix,
                &bins,
                &expected,
                KernelEvalConfig {
                    spec,
                    min_dist_bins: (w + 1).min(max_d),
                    max_dist_bins: max_d,
                },
            );

            for cand in &cands {
                let (ref_bs, ref_be, ref_nnans) = brute_force_kernels(
                    &matrix,
                    &bins,
                    &expected,
                    spec,
                    cand.i as usize,
                    cand.j as usize,
                );
                prop_assert_eq!(cand.nnans, ref_nnans);
                for k in 0..4 {
                    let tol_bs = 1e-12_f64.max(ref_bs[k].abs() * 1e-12);
                    let tol_be = 1e-12_f64.max(ref_be[k].abs() * 1e-12);
                    prop_assert!(
                        (cand.bs[k] - ref_bs[k]).abs() <= tol_bs,
                        "bS mismatch at ({},{}) k={k}: got {} vs ref {}",
                        cand.i, cand.j, cand.bs[k], ref_bs[k]
                    );
                    prop_assert!(
                        (cand.be[k] - ref_be[k]).abs() <= tol_be,
                        "bE mismatch at ({},{}) k={k}: got {} vs ref {}",
                        cand.i, cand.j, cand.be[k], ref_be[k]
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_kernels_match_brute_force_outer_band_and_truncated_expected() {
        let n = 120usize;
        let spec = KernelSpec::new(2, 5);
        let max_eval = 40usize;
        // Matrix stores contacts up to max_eval + 2 * w + 5 so both outer-band (d + 2w)
        // AND truncated expected (expected.max_dist() < matrix.max_dist_bins) are exercised.
        let matrix_max_d = max_eval + 2 * spec.w + 5;

        let mut triplets = Vec::new();
        for i in 0..n {
            for d in 1..=matrix_max_d {
                let j = i + d;
                if j >= n {
                    break;
                }
                if (i * 19 + j * 23) % 5 == 0 {
                    let val = ((i + 3 * j) % 29 + 1) as f64;
                    triplets.push((i, j, val));
                }
            }
        }
        let matrix = ChromMatrix::from_triplets(
            "chrO".into(),
            (n * 10_000) as u64,
            10_000,
            n,
            matrix_max_d,
            triplets,
        );
        let mut raw_w = vec![0.04; n];
        for &g in &[0, 12, 57, 99, 119] {
            raw_w[g] = f64::NAN;
        }
        let bins = BinMetadata::from_weights(raw_w, false, 2);

        // Case A: full `max_eval + 2 * w` expected padding -> zero truncation even at d == max_eval.
        let exp_full = ExpectedCurve::compute(&matrix, &bins, max_eval + 2 * spec.w);
        assert_eq!(exp_full.max_dist(), max_eval + 2 * spec.w);

        let stream_full = evaluate_kernels_streaming(
            &matrix,
            &bins,
            &exp_full,
            KernelEvalConfig {
                spec,
                min_dist_bins: spec.w + 1,
                max_dist_bins: max_eval,
            },
            StreamFilter {
                fdr: 1.0,
                max_nans_tolerated: u16::MAX,
                gap_mask: None,
            },
        );
        assert!(
            stream_full
                .survivors
                .iter()
                .any(|s| (s.j - s.i) as usize == max_eval),
            "must include pixels at d == max_eval_bins"
        );
        for s in &stream_full.survivors {
            let i = s.i as usize;
            let j = s.j as usize;
            let d = j - i;
            let (ref_bs, ref_be, _) = brute_force_kernels(&matrix, &bins, &exp_full, spec, i, j);
            let scale = exp_full.get(d) * bins.inv_weights[i] * bins.inv_weights[j];
            for k in 0..4 {
                let ref_e = (ref_bs[k] / ref_be[k]) * scale;
                let tol = 1e-12_f64.max(ref_e.abs() * 1e-12);
                assert!(
                    (s.expected_raw[k] - ref_e).abs() <= tol,
                    "full-band streaming expected_raw mismatch at ({i},{j}) d={d} k={k}: got {} vs ref {}",
                    s.expected_raw[k],
                    ref_e
                );
            }
        }

        // Case B: truncated expected (`expected.max_dist() == max_eval < matrix.max_dist_bins`).
        // RollingDdSat::push_row MUST enforce `c - r <= expected.max_dist()` so bS excludes
        // matrix entries beyond expected.max_dist() just like bE and brute_force_kernels.
        let exp_trunc = ExpectedCurve::compute(&matrix, &bins, max_eval);
        assert!(exp_trunc.max_dist() < matrix.max_dist_bins);

        let cands_trunc = evaluate_kernels(
            &matrix,
            &bins,
            &exp_trunc,
            KernelEvalConfig {
                spec,
                min_dist_bins: spec.w + 1,
                max_dist_bins: max_eval,
            },
        );
        assert!(
            cands_trunc
                .iter()
                .any(|c| (c.j - c.i) as usize == max_eval)
        );
        for cand in &cands_trunc {
            let (ref_bs, ref_be, ref_nnans) = brute_force_kernels(
                &matrix,
                &bins,
                &exp_trunc,
                spec,
                cand.i as usize,
                cand.j as usize,
            );
            assert_eq!(cand.nnans, ref_nnans);
            for k in 0..4 {
                let tol_bs = 1e-12_f64.max(ref_bs[k].abs() * 1e-12);
                let tol_be = 1e-12_f64.max(ref_be[k].abs() * 1e-12);
                assert!(
                    (cand.bs[k] - ref_bs[k]).abs() <= tol_bs,
                    "truncated-expected bS mismatch at ({},{}) k={k}: got {} vs ref {}",
                    cand.i,
                    cand.j,
                    cand.bs[k],
                    ref_bs[k]
                );
                assert!(
                    (cand.be[k] - ref_be[k]).abs() <= tol_be,
                    "truncated-expected bE mismatch at ({},{}) k={k}: got {} vs ref {}",
                    cand.i,
                    cand.j,
                    cand.be[k],
                    ref_be[k]
                );
            }
        }

        let stream_trunc = evaluate_kernels_streaming(
            &matrix,
            &bins,
            &exp_trunc,
            KernelEvalConfig {
                spec,
                min_dist_bins: spec.w + 1,
                max_dist_bins: max_eval,
            },
            StreamFilter {
                fdr: 1.0,
                max_nans_tolerated: u16::MAX,
                gap_mask: None,
            },
        );
        assert!(
            stream_trunc
                .survivors
                .iter()
                .any(|s| (s.j - s.i) as usize == max_eval)
        );
        for s in &stream_trunc.survivors {
            let i = s.i as usize;
            let j = s.j as usize;
            let d = j - i;
            let (ref_bs, ref_be, _) = brute_force_kernels(&matrix, &bins, &exp_trunc, spec, i, j);
            let scale = exp_trunc.get(d) * bins.inv_weights[i] * bins.inv_weights[j];
            for k in 0..4 {
                let ref_e = (ref_bs[k] / ref_be[k]) * scale;
                let tol = 1e-12_f64.max(ref_e.abs() * 1e-12);
                assert!(
                    (s.expected_raw[k] - ref_e).abs() <= tol,
                    "truncated-expected streaming expected_raw mismatch at ({i},{j}) d={d} k={k}: got {} vs ref {}",
                    s.expected_raw[k],
                    ref_e
                );
            }
        }
    }

    #[test]
    fn non_finite_expected_raw_is_skipped_and_never_routed_to_chunk_zero() {
        let n = 40usize;
        let max_d = 25usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            for d in 2..=max_d {
                let j = i + d;
                if j >= n {
                    break;
                }
                triplets.push((i, j, 10.0));
            }
        }
        let matrix = ChromMatrix::from_triplets("chrInf".into(), 400_000, 10_000, n, max_d, triplets);
        // Bin 10 and bin 20 have tiny sub-scale weights so `inv_weights[10] * inv_weights[20]` overflows to `+inf`,
        // while all other bins have normal weights `1.0`.
        let mut raw_w = vec![1.0f64; n];
        raw_w[10] = 1e-200;
        raw_w[20] = 1e-200;
        let bins = BinMetadata::from_weights(raw_w, false, 2);
        let expected = ExpectedCurve::compute(&matrix, &bins, max_d);
        let spec = KernelSpec::new(1, 3);

        let stream = evaluate_kernels_streaming(
            &matrix,
            &bins,
            &expected,
            KernelEvalConfig {
                spec,
                min_dist_bins: 10,
                max_dist_bins: 10,
            },
            StreamFilter {
                fdr: 1.0,
                max_nans_tolerated: 1,
                gap_mask: None,
            },
        );
        // Pixel (10, 20) has `inv_w[10] * inv_w[20] == +inf` and MUST NOT appear in survivors.
        assert!(
            !stream.survivors.iter().any(|s| s.i == 10 && s.j == 20),
            "overflowed pixel (10, 20) must be skipped, not routed into λ-chunk 0"
        );
        // Every surviving pixel must have strictly finite expected_raw.
        for s in &stream.survivors {
            assert!(s.expected_raw.iter().all(|e| e.is_finite() && *e >= 0.0));
        }

        let cands = evaluate_kernels(
            &matrix,
            &bins,
            &expected,
            KernelEvalConfig {
                spec,
                min_dist_bins: 10,
                max_dist_bins: 10,
            },
        );
        assert!(
            !cands.iter().any(|c| c.i == 10 && c.j == 20),
            "evaluate_kernels must also skip pixels with non-finite scale / expected_raw"
        );
    }
}
