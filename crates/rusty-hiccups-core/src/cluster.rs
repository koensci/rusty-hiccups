//! Deterministic Juicer HiCCUPS centroid / greedy radius clustering
//! and post-clustering empirical enrichment + singleton sum-of-q filtering.

use std::collections::HashMap;

use crate::kernels::{KERNEL_DONUT, KERNEL_HORIZONTAL, KERNEL_LOWER_LEFT, KERNEL_VERTICAL};

/// A single FDR-significant pixel passing 4-kernel λ-chunked BH-FDR.
#[derive(Debug, Clone, PartialEq)]
pub struct EnrichedPixel {
    pub i: u32,
    pub j: u32,
    pub observed: f64,
    pub balanced: f64,
    /// Locally adjusted expected raw counts `[D, LL, H, V]`.
    pub expected: [f64; 4],
    /// Fold enrichments `observed / expected` for `[D, LL, H, V]`.
    pub fold: [f64; 4],
    /// Poisson upper-tail p-values `[D, LL, H, V]`.
    pub p_values: [f64; 4],
    /// λ-chunked Benjamini–Hochberg q-values `[D, LL, H, V]`.
    pub q_values: [f64; 4],
    /// Kernel `(p, w)` that produced this winning pixel call.
    pub peak_width: usize,
    pub donut_width: usize,
}

impl EnrichedPixel {
    #[inline]
    pub fn sum_q(&self) -> f64 {
        self.q_values[0] + self.q_values[1] + self.q_values[2] + self.q_values[3]
    }
}

/// A clustered chromatin loop call (standard Juicer HiCCUPS centroid summit).
#[derive(Debug, Clone, PartialEq)]
pub struct LoopCall {
    pub chrom: String,
    pub start1: u64,
    pub end1: u64,
    pub start2: u64,
    pub end2: u64,
    pub bin1: u32,
    pub bin2: u32,
    /// Representative summit pixel statistics.
    pub observed: f64,
    pub balanced: f64,
    /// Locally adjusted expected raw counts `[D, LL, H, V]`.
    pub expected: [f64; 4],
    /// Fold enrichments `[D, LL, H, V]`.
    pub fold: [f64; 4],
    /// q-values `[D, LL, H, V]`.
    pub q_values: [f64; 4],
    /// Cluster centroid genomic coordinates (bp).
    pub centroid1: u64,
    pub centroid2: u64,
    /// Number of FDR-significant pixels merged into this loop cluster.
    pub cluster_size: usize,
    /// Final cluster radius (bp).
    pub cluster_radius_bp: u64,
    /// Kernel `(p, w)` of the representative summit pixel.
    pub peak_width: usize,
    pub donut_width: usize,
}

/// Clustering and post-clustering empirical filter parameters matching Juicer HiCCUPS / `cooltools dots`.
#[derive(Debug, Clone, Copy)]
pub struct ClusterConfig {
    /// Base clustering radius in base pairs (default 20,000 bp at >=5 kb, `4 * res` at <5 kb).
    pub radius_bp: u64,
    /// Hard upper cap on cluster expansion radius from the summit in base pairs
    /// (default `2 * radius_bp`), preventing unbounded snowballing across dense
    /// pericentromeric or rearranged cancer blocks.
    pub max_radius_bp: u64,
    /// Maximum allowed sum of the 4 q-values for singleton (unclustered) pixels (`<= 0.02`).
    pub sum_q_singleton: f64,
    /// Minimum fold enrichment over BOTH Donut and Lower-Left (default `1.75`).
    pub double_fold: f64,
    /// Minimum fold enrichment over EITHER Donut OR Lower-Left (default `2.0`).
    pub single_fold: f64,
    /// Minimum fold enrichment over Horizontal and Vertical backgrounds
    /// (default `1.5`, matching `cooltools dots` `enrichment_factor_vh=1.5`;
    /// set to `0.0` for strict Rao et al. 2014 no-HV-fold behavior).
    pub hv_fold: f64,
    /// Sort pixels by raw observed count when picking cluster summits (default `true`, matching Juicer & `cooltools`).
    pub sort_by_raw: bool,
}

impl ClusterConfig {
    /// Resolution-aware Juicer HiCCUPS / `cooltools dots` clustering and post-filtering defaults.
    pub fn default_for_resolution(resolution: u64) -> Self {
        let radius_bp = if resolution >= 5_000 {
            20_000
        } else {
            (resolution * 4).max(2_000)
        };
        Self {
            radius_bp,
            max_radius_bp: radius_bp.saturating_mul(2),
            sum_q_singleton: 0.02,
            double_fold: 1.75,
            single_fold: 2.0,
            hv_fold: 1.5,
            sort_by_raw: true,
        }
    }
}

#[inline]
fn passes_fold(px: &EnrichedPixel, cfg: ClusterConfig) -> bool {
    let fd = px.fold[KERNEL_DONUT];
    let fll = px.fold[KERNEL_LOWER_LEFT];
    let fh = px.fold[KERNEL_HORIZONTAL];
    let fv = px.fold[KERNEL_VERTICAL];
    fd >= cfg.double_fold
        && fll >= cfg.double_fold
        && (fd >= cfg.single_fold || fll >= cfg.single_fold)
        && fh >= cfg.hv_fold
        && fv >= cfg.hv_fold
}

/// Cluster all 4-kernel FDR-significant pixels on a chromosome using Juicer HiCCUPS greedy
/// centroid radius clustering, then apply post-clustering empirical fold-enrichment and
/// singleton `sum_q` filtering (matching Rao et al. 2014 & `cooltools.cluster_filtering_hiccups`).
///
/// Only pixels passing empirical fold-enrichment thresholds (`passes_fold`) may initiate a
/// cluster as a summit, ensuring a stripe-adjacent pixel failing optional `hv_fold` (or `D`/`LL`
/// fold) cannot swallow and erase an adjacent valid loop pixel, while valid summits still absorb
/// flanking FDR-significant neighbors for accurate cluster sizing and orphan filtering.
///
/// Uses a spatial hash grid of cell size `ceil(radius_bins)` for fast neighbor lookups,
/// with 100% deterministic ordering.
pub fn cluster_enriched_pixels(
    chrom: &str,
    chrom_len_bp: u64,
    resolution: u64,
    pixels: &[EnrichedPixel],
    cfg: ClusterConfig,
) -> Vec<LoopCall> {
    if pixels.is_empty() {
        return Vec::new();
    }

    let r_bins = ((cfg.radius_bp as f64) / (resolution as f64)).max(1.0);
    let max_rad_bins = ((cfg.max_radius_bp as f64) / (resolution as f64)).max(r_bins);
    let max_rad_sq = max_rad_bins * max_rad_bins;
    let cell_size = r_bins.ceil().max(1.0) as i64;

    // Sort pixel indices deterministically by descending signal (raw observed or balanced),
    // tie-broken by descending secondary signal then ascending `(i, j)`.
    let mut order: Vec<usize> = (0..pixels.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let (sa, sb, ta, tb) = if cfg.sort_by_raw {
            (
                pixels[a].observed,
                pixels[b].observed,
                pixels[a].balanced,
                pixels[b].balanced,
            )
        } else {
            (
                pixels[a].balanced,
                pixels[b].balanced,
                pixels[a].observed,
                pixels[b].observed,
            )
        };
        sb.total_cmp(&sa)
            .then_with(|| tb.total_cmp(&ta))
            .then_with(|| pixels[a].i.cmp(&pixels[b].i))
            .then_with(|| pixels[a].j.cmp(&pixels[b].j))
    });

    // Build spatial hash grid for fast ball queries.
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(pixels.len());
    for (idx, px) in pixels.iter().enumerate() {
        let gx = (px.i as i64) / cell_size;
        let gy = (px.j as i64) / cell_size;
        grid.entry((gx, gy)).or_default().push(idx);
    }

    let mut assigned = vec![false; pixels.len()];
    let mut calls = Vec::new();
    let mut members: Vec<usize> = Vec::new();

    for &seed_idx in &order {
        if assigned[seed_idx] {
            continue;
        }
        let seed = &pixels[seed_idx];
        if !passes_fold(seed, cfg) {
            continue;
        }
        assigned[seed_idx] = true;
        members.clear();
        members.push(seed_idx);

        let seed_i = seed.i as f64;
        let seed_j = seed.j as f64;
        let mut cen_i = seed_i;
        let mut cen_j = seed_j;
        let mut rad = r_bins;
        let mut last_max_d = 0.0f64;

        // Iteratively expand ball around updated centroid (Juicer HiCCUPS centroid clustering),
        // bounded strictly within `max_rad_bins` of the summit so dense pericentromeric or
        // rearranged cancer blocks cannot snowball across megabases.
        loop {
            let eff_rad = rad.min(max_rad_bins);
            let rad_sq = eff_rad * eff_rad;
            let gx_min = ((cen_i - eff_rad).floor() as i64).div_euclid(cell_size);
            let gx_max = ((cen_i + eff_rad).ceil() as i64).div_euclid(cell_size);
            let gy_min = ((cen_j - eff_rad).floor() as i64).div_euclid(cell_size);
            let gy_max = ((cen_j + eff_rad).ceil() as i64).div_euclid(cell_size);

            let prev_len = members.len();
            for gx in gx_min..=gx_max {
                for gy in gy_min..=gy_max {
                    if let Some(bucket) = grid.get(&(gx, gy)) {
                        for &cand_idx in bucket {
                            if assigned[cand_idx] {
                                continue;
                            }
                            let cpx = &pixels[cand_idx];
                            let di = (cpx.i as f64) - cen_i;
                            let dj = (cpx.j as f64) - cen_j;
                            let sdi = (cpx.i as f64) - seed_i;
                            let sdj = (cpx.j as f64) - seed_j;
                            if di * di + dj * dj <= rad_sq && sdi * sdi + sdj * sdj <= max_rad_sq {
                                assigned[cand_idx] = true;
                                members.push(cand_idx);
                            }
                        }
                    }
                }
            }

            if members.len() == prev_len {
                break;
            }

            // Recompute centroid deterministically (sort members by index before summing).
            members.sort_unstable();
            let mut sum_i = 0.0;
            let mut sum_j = 0.0;
            for &m_idx in &members {
                sum_i += pixels[m_idx].i as f64;
                sum_j += pixels[m_idx].j as f64;
            }
            let cnt = members.len() as f64;
            cen_i = sum_i / cnt;
            cen_j = sum_j / cnt;

            let mut max_d = 0.0f64;
            for &m_idx in &members {
                let di = (pixels[m_idx].i as f64) - cen_i;
                let dj = (pixels[m_idx].j as f64) - cen_j;
                let dist = (di * di + dj * dj).sqrt();
                if dist > max_d {
                    max_d = dist;
                }
            }
            last_max_d = max_d;
            rad = (max_d + r_bins).min(max_rad_bins);
        }

        let cluster_size = members.len();
        if cluster_size == 1 && seed.sum_q() > cfg.sum_q_singleton {
            continue;
        }

        let start1 = (seed.i as u64) * resolution;
        let end1 = (start1 + resolution).min(chrom_len_bp);
        let start2 = (seed.j as u64) * resolution;
        let end2 = (start2 + resolution).min(chrom_len_bp);
        let centroid1 = (cen_i * (resolution as f64)).round() as u64;
        let centroid2 = (cen_j * (resolution as f64)).round() as u64;
        let cluster_radius_bp = if cluster_size == 1 {
            0
        } else {
            (last_max_d * (resolution as f64)).round() as u64
        };

        calls.push(LoopCall {
            chrom: chrom.to_string(),
            start1,
            end1,
            start2,
            end2,
            bin1: seed.i,
            bin2: seed.j,
            observed: seed.observed,
            balanced: seed.balanced,
            expected: seed.expected,
            fold: seed.fold,
            q_values: seed.q_values,
            centroid1,
            centroid2,
            cluster_size,
            cluster_radius_bp,
            peak_width: seed.peak_width,
            donut_width: seed.donut_width,
        });
    }

    // Final deterministic coordinate sort.
    calls.sort_unstable_by(|a, b| a.bin1.cmp(&b.bin1).then_with(|| a.bin2.cmp(&b.bin2)));
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_pixel(i: u32, j: u32, bal: f64, q: f64, fold: f64) -> EnrichedPixel {
        EnrichedPixel {
            i,
            j,
            observed: bal * 100.0,
            balanced: bal,
            expected: [10.0; 4],
            fold: [fold; 4],
            p_values: [q * 0.1; 4],
            q_values: [q; 4],
            peak_width: 2,
            donut_width: 5,
        }
    }

    #[test]
    fn clusters_all_fdr_pixels_then_filters_centroids_and_singletons() {
        let pixels = vec![
            // Summit passes fold (3.0) with sum_q = 0.20 (> 0.02), flanked by an FDR neighbor with 1.6x fold:
            // Because clustering runs BEFORE fold filtering, cluster_size == 2 so summit is NOT an orphan and survives!
            mk_pixel(50, 100, 1.0, 0.05, 3.0),
            mk_pixel(51, 100, 0.8, 0.05, 1.6),
            // Strong singleton (sum_q = 0.004 <= 0.02, fold = 3.0) -> kept
            mk_pixel(200, 300, 0.9, 0.001, 3.0),
            // Weak singleton (sum_q = 0.08 > 0.02) -> filtered out
            mk_pixel(400, 500, 0.5, 0.02, 3.0),
            // Cluster whose summit fails fold (1.6 < 1.75) -> filtered out post-clustering
            mk_pixel(600, 700, 0.9, 0.001, 1.6),
            mk_pixel(601, 700, 0.8, 0.001, 1.6),
        ];

        let cfg = ClusterConfig {
            radius_bp: 20_000,
            max_radius_bp: 40_000,
            sum_q_singleton: 0.02,
            double_fold: 1.75,
            single_fold: 2.0,
            hv_fold: 1.5,
            sort_by_raw: true,
        };
        let calls = cluster_enriched_pixels("chr1", 10_000_000, 10_000, &pixels, cfg);
        assert_eq!(calls.len(), 2);
        assert_eq!(
            (calls[0].bin1, calls[0].bin2, calls[0].cluster_size),
            (50, 100, 2)
        );
        assert_eq!(
            (calls[1].bin1, calls[1].bin2, calls[1].cluster_size),
            (200, 300, 1)
        );
    }

    #[test]
    fn cluster_radius_bp_exact_when_max_radius_equals_radius() {
        // Two pixels 2 bins apart (20 kb at 10 kb resolution) with max_radius_bp == radius_bp == 20_000.
        // Centroid is halfway between (50, 100) and (52, 100) -> (51.0, 100.0); true radius is 1.0 bin = 10_000 bp.
        let pixels = vec![
            mk_pixel(50, 100, 1.0, 0.001, 3.0),
            mk_pixel(52, 100, 0.8, 0.001, 3.0),
        ];
        let cfg = ClusterConfig {
            radius_bp: 20_000,
            max_radius_bp: 20_000,
            sum_q_singleton: 0.02,
            double_fold: 1.75,
            single_fold: 2.0,
            hv_fold: 1.5,
            sort_by_raw: true,
        };
        let calls = cluster_enriched_pixels("chr1", 10_000_000, 10_000, &pixels, cfg);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].cluster_size, 2);
        assert_eq!(
            calls[0].cluster_radius_bp, 10_000,
            "cluster_radius_bp must report true Euclidean radius even when max_radius_bp == radius_bp"
        );
    }

    #[test]
    fn stripe_pixel_failing_hv_fold_does_not_erase_valid_neighbor() {
        // Higher-observed stripe-adjacent pixel fails optional hv_fold=1.5 (H=1.2),
        // while its immediate neighbor (1 bin away) passes all fold thresholds.
        let stripe_px = EnrichedPixel {
            i: 50,
            j: 100,
            observed: 200.0,
            balanced: 2.0,
            expected: [50.0, 50.0, 166.0, 50.0],
            fold: [4.0, 4.0, 1.2, 4.0],
            p_values: [1e-10; 4],
            q_values: [1e-8; 4],
            peak_width: 2,
            donut_width: 5,
        };
        let valid_px = EnrichedPixel {
            i: 51,
            j: 100,
            observed: 150.0,
            balanced: 1.5,
            expected: [40.0; 4],
            fold: [3.75, 3.75, 2.5, 2.5],
            p_values: [1e-9; 4],
            q_values: [1e-7; 4],
            peak_width: 2,
            donut_width: 5,
        };

        let cfg = ClusterConfig {
            radius_bp: 20_000,
            max_radius_bp: 40_000,
            sum_q_singleton: 0.02,
            double_fold: 1.75,
            single_fold: 2.0,
            hv_fold: 1.5,
            sort_by_raw: true,
        };
        let calls = cluster_enriched_pixels("chr1", 10_000_000, 10_000, &[stripe_px, valid_px], cfg);
        assert_eq!(calls.len(), 1, "valid neighbor must not be swallowed/erased");
        assert_eq!((calls[0].bin1, calls[0].bin2), (51, 100));
        assert_eq!(calls[0].cluster_size, 2);

        // And verify default_for_resolution uses hv_fold = 1.5 (matching cooltools dots).
        assert_eq!(ClusterConfig::default_for_resolution(10_000).hv_fold, 1.5);
    }
}
