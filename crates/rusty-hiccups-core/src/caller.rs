//! End-to-end standard 4-kernel Juicer HiCCUPS loop caller pipeline.
//!
//! Combines:
//! 1. Distance-dependent expected curve `E(d)`
//! 2. Rolling 2D integral-image `bS` + exact gap-masked `bE` & `nnans` for all 4 kernels (`D, LL, H, V`)
//! 3. Exact `poisson_sf` + streaming histogram logarithmic λ-chunked BH-FDR across all 4 backgrounds
//! 4. Multi-scale `(p, w)` merging, deterministic Juicer centroid clustering, and post-clustering
//!    empirical fold-enrichment (`1.75 / 2.0 / 1.5`) + singleton orphan `sum_q <= 0.02` filtering
//! 5. Standard BEDPE formatting

use std::collections::HashMap;
use std::io::{self, Write};

use tracing::info;

use crate::cluster::{ClusterConfig, EnrichedPixel, LoopCall, cluster_enriched_pixels};
use crate::expected::ExpectedCurve;
use crate::kernels::{
    KERNEL_DONUT, KERNEL_HORIZONTAL, KERNEL_LOWER_LEFT, KERNEL_VERTICAL, KernelEvalConfig,
    KernelSpec, StreamFilter, evaluate_kernels_streaming,
};
use crate::matrix::ChromData;

/// Configuration for the 4-kernel Juicer HiCCUPS caller.
#[derive(Debug, Clone)]
pub struct HiccupsConfig {
    /// One or more `(p, w)` kernel specs evaluated at the working resolution.
    pub kernels: Vec<KernelSpec>,
    /// Maximum genomic interaction distance in bp (default `2_000_000` at <=2 kb, `10_000_000` at >=5 kb).
    pub max_dist_bp: u64,
    /// Minimum genomic interaction distance in bp (if `None`, defaults to `(w + 1) * resolution`).
    pub min_dist_bp: Option<u64>,
    /// Per-background Benjamini–Hochberg FDR threshold (default `0.1`).
    pub fdr: f64,
    /// Maximum masked/NaN/below-diagonal pixels tolerated in each kernel footprint (default `1`, matching `cooltools`/Juicer).
    pub max_nans_tolerated: u16,
    /// Optional strict gap-vicinity exclusion radius in bins (default `None`: use `max_nans_tolerated`).
    pub gap_radius_bins: Option<usize>,
    /// Clustering and post-clustering empirical fold/orphan filtering configuration.
    pub cluster: ClusterConfig,
}

impl HiccupsConfig {
    /// Standard Juicer HiCCUPS / `cooltools dots` defaults scaled cleanly to `resolution` (bp).
    pub fn default_for_resolution(resolution: u64) -> Self {
        let max_dist_bp = if resolution <= 2_000 {
            2_000_000
        } else {
            10_000_000
        };
        Self {
            kernels: vec![KernelSpec::default_for_resolution(resolution)],
            max_dist_bp,
            min_dist_bp: None,
            fdr: 0.1,
            max_nans_tolerated: 1,
            gap_radius_bins: None,
            cluster: ClusterConfig::default_for_resolution(resolution),
        }
    }

    /// Maximum `w` across all configured `(p, w)` scales.
    pub fn max_w(&self) -> usize {
        self.kernels.iter().map(|k| k.w).max().unwrap_or(5)
    }

    /// Minimum `w` across all configured `(p, w)` scales.
    pub fn min_w(&self) -> usize {
        self.kernels.iter().map(|k| k.w).min().unwrap_or(5)
    }

    /// Required banded CSR loading distance in bins (includes `+ max_w` padding for outer kernel edges).
    pub fn required_load_dist_bins(&self, resolution: u64) -> usize {
        let max_eval = (self.max_dist_bp / resolution.max(1)) as usize;
        max_eval + self.max_w() + 1
    }
}

/// Summary statistics for a single chromosome's loop calling run.
#[derive(Debug, Clone)]
pub struct ChromCallResult {
    pub chrom: String,
    pub candidate_pixels: usize,
    pub enriched_pixels: usize,
    pub loops: Vec<LoopCall>,
}

/// Run the full 4-kernel Juicer HiCCUPS loop caller on a single chromosome.
///
/// 100% deterministic across Rayon thread counts.
pub fn call_loops_chrom(data: &ChromData, cfg: &HiccupsConfig) -> ChromCallResult {
    let matrix = &data.matrix;
    let bins = &data.bins;
    let res = matrix.resolution;
    let max_eval_bins = (cfg.max_dist_bp / res.max(1)) as usize;
    let max_exp_bins = (max_eval_bins + cfg.max_w()).min(matrix.max_dist_bins);

    let expected = ExpectedCurve::compute(matrix, bins, max_exp_bins);
    let gap_mask = cfg.gap_radius_bins.map(|r| bins.gap_vicinity_mask(r));

    let mut merged: HashMap<(u32, u32), EnrichedPixel> = HashMap::new();
    let mut total_candidates = 0usize;

    for &spec in &cfg.kernels {
        let min_dist_bins = cfg
            .min_dist_bp
            .map(|bp| (bp / res.max(1)) as usize)
            .unwrap_or(spec.w + 1)
            .max(bins.ignore_diags);

        let stream = evaluate_kernels_streaming(
            matrix,
            bins,
            &expected,
            KernelEvalConfig {
                spec,
                min_dist_bins,
                max_dist_bins: max_eval_bins,
            },
            StreamFilter {
                fdr: cfg.fdr,
                max_nans_tolerated: cfg.max_nans_tolerated,
                gap_mask: gap_mask.as_deref(),
            },
        );
        total_candidates += stream.total_candidates;
        if stream.survivors.is_empty() {
            continue;
        }

        let q_tables = stream.histograms.finalize();

        for cand in &stream.survivors {
            let obs_floor = cand.observed.floor().max(0.0) as u64;
            let mut p_vals = [1.0f64; 4];
            let mut q_vals = [1.0f64; 4];
            let mut pass_fdr = true;
            for k in 0..4 {
                let cid = cand.chunk_ids[k] as usize;
                let (pk, qk) = q_tables[k][cid].lookup_p_q(obs_floor);
                p_vals[k] = pk;
                q_vals[k] = qk;
                if qk > cfg.fdr {
                    pass_fdr = false;
                    break;
                }
            }
            if !pass_fdr {
                continue;
            }

            let e = cand.expected_raw;
            let fold = [
                fold_enrichment(cand.observed, e[KERNEL_DONUT]),
                fold_enrichment(cand.observed, e[KERNEL_LOWER_LEFT]),
                fold_enrichment(cand.observed, e[KERNEL_HORIZONTAL]),
                fold_enrichment(cand.observed, e[KERNEL_VERTICAL]),
            ];

            let px = EnrichedPixel {
                i: cand.i,
                j: cand.j,
                observed: cand.observed,
                balanced: cand.balanced,
                expected: e,
                fold,
                p_values: p_vals,
                q_values: q_vals,
                peak_width: spec.p,
                donut_width: spec.w,
            };

            let key = (cand.i, cand.j);
            match merged.get_mut(&key) {
                None => {
                    merged.insert(key, px);
                }
                Some(existing) => {
                    let better = px.sum_q() < existing.sum_q()
                        || (px.sum_q() == existing.sum_q()
                            && (px.peak_width, px.donut_width)
                                < (existing.peak_width, existing.donut_width));
                    if better {
                        *existing = px;
                    }
                }
            }
        }
    }

    let mut enriched: Vec<EnrichedPixel> = merged.into_values().collect();
    enriched.sort_unstable_by(|a, b| a.i.cmp(&b.i).then_with(|| a.j.cmp(&b.j)));

    let loops = cluster_enriched_pixels(
        &matrix.chrom,
        matrix.chrom_len_bp,
        res,
        &enriched,
        cfg.cluster,
    );

    info!(
        chrom = %matrix.chrom,
        candidates = total_candidates,
        enriched = enriched.len(),
        loops = loops.len(),
        "Completed chromosome loop calling"
    );

    ChromCallResult {
        chrom: matrix.chrom.clone(),
        candidate_pixels: total_candidates,
        enriched_pixels: enriched.len(),
        loops,
    }
}

#[inline]
fn fold_enrichment(obs: f64, expected: f64) -> f64 {
    if expected > 0.0 {
        obs / expected
    } else if obs > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

/// Write standard Juicer-compatible BEDPE header and loop records.
pub fn write_bedpe<W: Write>(mut writer: W, loops: &[LoopCall]) -> io::Result<()> {
    writeln!(
        writer,
        "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\tscore\tstrand1\tstrand2\t\
         observed\tbalanced\texpected_donut\texpected_ll\texpected_h\texpected_v\t\
         fold_donut\tfold_ll\tfold_h\tfold_v\t\
         fdr_donut\tfdr_ll\tfdr_h\tfdr_v\t\
         centroid1\tcentroid2\tcluster_size\tcluster_radius"
    )?;

    for (idx, lp) in loops.iter().enumerate() {
        writeln!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}\tloop_{}\t{}\t.\t.\t\
             {}\t{}\t{}\t{}\t{}\t{}\t\
             {}\t{}\t{}\t{}\t\
             {:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t\
             {}\t{}\t{}\t{}",
            lp.chrom,
            lp.start1,
            lp.end1,
            lp.chrom,
            lp.start2,
            lp.end2,
            idx + 1,
            fmt_num(lp.balanced),
            fmt_num(lp.observed),
            fmt_num(lp.balanced),
            fmt_num(lp.expected[KERNEL_DONUT]),
            fmt_num(lp.expected[KERNEL_LOWER_LEFT]),
            fmt_num(lp.expected[KERNEL_HORIZONTAL]),
            fmt_num(lp.expected[KERNEL_VERTICAL]),
            fmt_num(lp.fold[KERNEL_DONUT]),
            fmt_num(lp.fold[KERNEL_LOWER_LEFT]),
            fmt_num(lp.fold[KERNEL_HORIZONTAL]),
            fmt_num(lp.fold[KERNEL_VERTICAL]),
            lp.q_values[KERNEL_DONUT],
            lp.q_values[KERNEL_LOWER_LEFT],
            lp.q_values[KERNEL_HORIZONTAL],
            lp.q_values[KERNEL_VERTICAL],
            lp.centroid1,
            lp.centroid2,
            lp.cluster_size,
            lp.cluster_radius_bp,
        )?;
    }

    Ok(())
}

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let av = v.abs();
    if av == 0.0 {
        "0".to_string()
    } else if !(1e-4..1e7).contains(&av) {
        format!("{v:.6e}")
    } else if (v - v.round()).abs() < 1e-9 && av < 1e7 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v:.6}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{BinMetadata, ChromMatrix};

    #[test]
    fn planted_loop_recovery_and_thread_determinism() {
        let n = 120usize;
        let max_d = 60usize;
        let res = 10_000u64;
        let loop_i = 40usize;
        let loop_j = 70usize;

        let mut triplets = Vec::new();
        for i in 0..n {
            for d in 2..=max_d {
                let j = i + d;
                if j >= n {
                    break;
                }
                let mut cnt = (200.0 / (d as f64)).round().max(2.0);
                let di = (i as isize - loop_i as isize).abs();
                let dj = (j as isize - loop_j as isize).abs();
                if di == 0 && dj == 0 {
                    cnt *= 12.0;
                } else if di <= 1 && dj <= 1 {
                    cnt *= 5.0;
                }
                triplets.push((i, j, cnt));
            }
        }

        let matrix = ChromMatrix::from_triplets(
            "chr1".into(),
            (n as u64) * res,
            res,
            n,
            max_d,
            triplets,
        );
        let bins = BinMetadata::from_weights(vec![0.02; n], false, 2);
        let data = ChromData { matrix, bins };
        let cfg = HiccupsConfig {
            kernels: vec![KernelSpec::new(2, 5)],
            max_dist_bp: 500_000,
            min_dist_bp: Some(60_000),
            fdr: 0.05,
            max_nans_tolerated: 1,
            gap_radius_bins: None,
            cluster: ClusterConfig {
                radius_bp: 20_000,
                max_radius_bp: 40_000,
                sum_q_singleton: 0.02,
                double_fold: 1.75,
                single_fold: 2.0,
                hv_fold: 1.5,
                sort_by_raw: true,
            },
        };

        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let res1 = pool1.install(|| call_loops_chrom(&data, &cfg));

        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let res4 = pool4.install(|| call_loops_chrom(&data, &cfg));

        assert_eq!(
            res1.loops.len(),
            1,
            "expected exactly 1 planted loop, got {:?}",
            res1.loops
        );
        assert_eq!(
            (res1.loops[0].bin1, res1.loops[0].bin2),
            (loop_i as u32, loop_j as u32)
        );
        assert_eq!(
            res1.loops, res4.loops,
            "output must be bit-identical across thread counts"
        );
    }
}
