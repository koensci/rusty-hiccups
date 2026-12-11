//! End-to-end standard 4-kernel Juicer HiCCUPS loop caller pipeline.
//!
//! Combines:
//! 1. Distance-dependent expected curve `E(d)`
//! 2. Rolling 2D integral-image `bS` + exact gap-masked `bE` & `nnans` for all 4 kernels (`D, LL, H, V`)
//! 3. Exact `poisson_sf` + streaming histogram logarithmic λ-chunked BH-FDR across all 4 backgrounds
//! 4. Multi-scale `(p, w)` merging, deterministic Juicer centroid clustering, and post-clustering
//!    empirical fold-enrichment (`1.75 / 2.0`, optional `--hv-fold`) + singleton orphan `sum_q <= 0.02` filtering
//! 5. Standard BEDPE formatting

use std::collections::HashMap;
use std::io::{self, Write};

use tracing::info;

use crate::cluster::{ClusterConfig, EnrichedPixel, LoopCall, cluster_enriched_pixels};
use crate::expected::ExpectedCurve;
use crate::kernels::{
    KERNEL_DONUT, KERNEL_HORIZONTAL, KERNEL_LOWER_LEFT, KERNEL_VERTICAL, KernelEvalConfig,
    KernelSpec, PrefilteredCandidate, StreamFilter, evaluate_kernels_streaming,
};
use crate::matrix::ChromData;
use crate::stats::{ChunkQTable, FourKernelHistograms};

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

    /// Required banded CSR loading distance in bins (includes `+ 2 * max_w` padding for
    /// outer upper-right kernel corners at `(i - w, j + w)`).
    pub fn required_load_dist_bins(&self, resolution: u64) -> usize {
        let max_eval = (self.max_dist_bp / resolution.max(1)) as usize;
        max_eval + 2 * self.max_w()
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

/// Per-scale output from Phase 1 chromosome scanning.
#[derive(Debug, Clone)]
pub struct ScaleScanOutput {
    pub spec: KernelSpec,
    pub total_candidates: usize,
    pub histograms: FourKernelHistograms,
    pub survivors: Vec<PrefilteredCandidate>,
}

/// Phase 1 output from [`scan_chrom`] for a single chromosome.
///
/// Holds only compact λ-chunk histograms and `p <= fdr` survivors so the chromosome's
/// `ChromMatrix` can be dropped immediately before loading the next chromosome.
#[derive(Debug, Clone)]
pub struct ChromScanResult {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub resolution: u64,
    pub candidate_pixels: usize,
    pub scales: Vec<ScaleScanOutput>,
}

/// Compact per-chromosome survivors retained after merging histograms into [`GenomeLoopCaller`].
#[derive(Debug, Clone)]
struct ChromSurvivors {
    chrom: String,
    chrom_len_bp: u64,
    resolution: u64,
    candidate_pixels: usize,
    scale_survivors: Vec<(KernelSpec, Vec<PrefilteredCandidate>)>,
}

/// Phase 1: scan a single chromosome, accumulating exact 4-kernel λ-chunk histograms and
/// lossless `p <= fdr` prefiltered survivors for every configured `(p, w)` scale.
///
/// The caller may drop `data` (`ChromMatrix`) immediately after this function returns.
/// 100% deterministic across Rayon thread counts.
pub fn scan_chrom(data: &ChromData, cfg: &HiccupsConfig) -> ChromScanResult {
    let matrix = &data.matrix;
    let bins = &data.bins;
    let res = matrix.resolution;
    let max_eval_bins = (cfg.max_dist_bp / res.max(1)) as usize;
    let max_exp_bins = (max_eval_bins + 2 * cfg.max_w()).min(matrix.max_dist_bins);

    let expected = ExpectedCurve::compute(matrix, bins, max_exp_bins);
    let gap_mask = cfg.gap_radius_bins.map(|r| bins.gap_vicinity_mask(r));

    let mut total_candidates = 0usize;
    let mut scales = Vec::with_capacity(cfg.kernels.len());

    for &spec in &cfg.kernels {
        let min_dist_bins = cfg
            .min_dist_bp
            .map(|bp| bp.div_ceil(res.max(1)) as usize)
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
        scales.push(ScaleScanOutput {
            spec,
            total_candidates: stream.total_candidates,
            histograms: stream.histograms,
            survivors: stream.survivors,
        });
    }

    info!(
        chrom = %matrix.chrom,
        candidates = total_candidates,
        survivors = scales.iter().map(|s| s.survivors.len()).sum::<usize>(),
        "Completed Phase 1 chromosome kernel scan"
    );

    ChromScanResult {
        chrom: matrix.chrom.clone(),
        chrom_len_bp: matrix.chrom_len_bp,
        resolution: res,
        candidate_pixels: total_candidates,
        scales,
    }
}

/// Two-phase genome-wide loop caller performing exact cross-chromosome λ-chunk BH-FDR
/// while keeping peak RAM bounded by a single chromosome's sparse CSR matrix.
///
/// - **Phase 1 ([`GenomeLoopCaller::add_chrom`]):** scans each chromosome, merges its
///   `FourKernelHistograms` immediately into the genome-wide totals (O(1) histogram memory),
///   and retains only compact `p <= fdr` survivors. Drop each chromosome's `ChromData` right after.
/// - **Phase 2 ([`GenomeLoopCaller::finalize`]):** finalizes exact genome-wide BH-FDR q-tables
///   across all scanned chromosomes, assigns exact genome-wide q-values to every chromosome's
///   survivors, merges multi-scale calls, and clusters per chromosome.
#[derive(Debug, Clone)]
pub struct GenomeLoopCaller {
    cfg: HiccupsConfig,
    scale_histograms: Vec<FourKernelHistograms>,
    chroms: Vec<ChromSurvivors>,
}

impl GenomeLoopCaller {
    /// Create a new genome-wide loop caller for the given configuration.
    pub fn new(cfg: HiccupsConfig) -> Self {
        let n_scales = cfg.kernels.len();
        Self {
            cfg,
            scale_histograms: vec![FourKernelHistograms::default(); n_scales],
            chroms: Vec::new(),
        }
    }

    /// Phase 1: scan a single chromosome, merge its histograms into the genome-wide totals,
    /// and retain only its compact `p <= fdr` survivors.
    pub fn add_chrom(&mut self, data: &ChromData) {
        let scan = scan_chrom(data, &self.cfg);
        self.add_scan(scan);
    }

    /// Incorporate an already-completed [`ChromScanResult`] into the genome-wide accumulator.
    pub fn add_scan(&mut self, scan: ChromScanResult) {
        debug_assert_eq!(scan.scales.len(), self.scale_histograms.len());
        let mut scale_survivors = Vec::with_capacity(scan.scales.len());
        for (idx, scale) in scan.scales.into_iter().enumerate() {
            self.scale_histograms[idx].merge_from(&scale.histograms);
            scale_survivors.push((scale.spec, scale.survivors));
        }
        self.chroms.push(ChromSurvivors {
            chrom: scan.chrom,
            chrom_len_bp: scan.chrom_len_bp,
            resolution: scan.resolution,
            candidate_pixels: scan.candidate_pixels,
            scale_survivors,
        });
    }

    /// Phase 2: finalize genome-wide λ-chunk BH-FDR q-tables across all chromosomes,
    /// assign exact genome-wide q-values, and cluster loops per chromosome.
    ///
    /// Returns results in the exact order chromosomes were added. 100% deterministic across `-t`.
    pub fn finalize(self) -> Vec<ChromCallResult> {
        let q_tables_by_scale: Vec<[Vec<ChunkQTable>; 4]> = self
            .scale_histograms
            .iter()
            .map(FourKernelHistograms::finalize)
            .collect();

        self.chroms
            .into_iter()
            .map(|cs| finalize_chrom_survivors(&cs, &q_tables_by_scale, &self.cfg))
            .collect()
    }
}

/// Phase 2 helper: assign exact genome-wide q-values from finalized `q_tables_by_scale`,
/// merge multi-scale calls per pixel, and cluster into final [`LoopCall`]s for one chromosome.
fn finalize_chrom_survivors(
    cs: &ChromSurvivors,
    q_tables_by_scale: &[[Vec<ChunkQTable>; 4]],
    cfg: &HiccupsConfig,
) -> ChromCallResult {
    let mut merged: HashMap<(u32, u32), EnrichedPixel> = HashMap::new();

    for (scale_idx, (spec, survivors)) in cs.scale_survivors.iter().enumerate() {
        if survivors.is_empty() {
            continue;
        }
        let q_tables = &q_tables_by_scale[scale_idx];

        for cand in survivors {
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
        &cs.chrom,
        cs.chrom_len_bp,
        cs.resolution,
        &enriched,
        cfg.cluster,
    );

    info!(
        chrom = %cs.chrom,
        candidates = cs.candidate_pixels,
        enriched = enriched.len(),
        loops = loops.len(),
        "Completed chromosome loop calling"
    );

    ChromCallResult {
        chrom: cs.chrom.clone(),
        candidate_pixels: cs.candidate_pixels,
        enriched_pixels: enriched.len(),
        loops,
    }
}

/// Run the full 4-kernel Juicer HiCCUPS loop caller on a single chromosome.
///
/// For multi-chromosome datasets, prefer [`GenomeLoopCaller`] so λ-chunk Benjamini–Hochberg
/// FDR is computed genome-wide across all target chromosomes.
///
/// 100% deterministic across Rayon thread counts.
pub fn call_loops_chrom(data: &ChromData, cfg: &HiccupsConfig) -> ChromCallResult {
    let mut caller = GenomeLoopCaller::new(cfg.clone());
    caller.add_chrom(data);
    caller
        .finalize()
        .into_iter()
        .next()
        .expect("single chromosome added must produce one result")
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

    #[test]
    fn genome_wide_fdr_matches_pooled_scoring_and_is_thread_deterministic() {
        use crate::kernels::evaluate_kernels;
        use crate::stats::score_lambda_chunks;

        let res = 10_000u64;
        let spec = KernelSpec::new(2, 5);
        let max_eval = 45usize;
        let load_d = max_eval + 2 * spec.w;

        let make_chrom = |name: &str, n: usize, loop_pos: Option<(usize, usize)>, mult: f64| {
            let mut triplets = Vec::new();
            for i in 0..n {
                for d in 2..=load_d {
                    let j = i + d;
                    if j >= n {
                        break;
                    }
                    let mut cnt = (160.0 / (d as f64)).round().max(3.0);
                    if let Some((li, lj)) = loop_pos {
                        let di = (i as isize - li as isize).abs();
                        let dj = (j as isize - lj as isize).abs();
                        if di == 0 && dj == 0 {
                            cnt *= mult;
                        } else if di <= 1 && dj <= 1 {
                            cnt *= 4.0;
                        }
                    }
                    triplets.push((i, j, cnt));
                }
            }
            let matrix = ChromMatrix::from_triplets(
                name.into(),
                (n as u64) * res,
                res,
                n,
                load_d,
                triplets,
            );
            let bins = BinMetadata::from_weights(vec![0.02; n], false, 2);
            ChromData { matrix, bins }
        };

        // chr1 has a planted loop; chr2 is pure background (no loop), adding many null tests
        // to the shared genome-wide λ-chunk histograms.
        let chr1 = make_chrom("chr1", 100, Some((30, 55)), 9.0);
        let chr2 = make_chrom("chr2", 140, None, 1.0);

        let cfg = HiccupsConfig {
            kernels: vec![spec],
            max_dist_bp: (max_eval as u64) * res,
            min_dist_bp: Some(60_000),
            fdr: 0.1,
            max_nans_tolerated: 1,
            gap_radius_bins: None,
            cluster: ClusterConfig::default_for_resolution(res),
        };
        assert_eq!(cfg.required_load_dist_bins(res), max_eval + 2 * spec.w);

        // Run genome-wide caller with 1 thread and 4 threads.
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let gw1 = pool1.install(|| {
            let mut caller = GenomeLoopCaller::new(cfg.clone());
            caller.add_chrom(&chr1);
            caller.add_chrom(&chr2);
            caller.finalize()
        });
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let gw4 = pool4.install(|| {
            let mut caller = GenomeLoopCaller::new(cfg.clone());
            caller.add_chrom(&chr1);
            caller.add_chrom(&chr2);
            caller.finalize()
        });
        assert_eq!(gw1.len(), 2);
        assert_eq!(gw1[0].loops, gw4[0].loops);
        assert_eq!(gw1[1].loops, gw4[1].loops);
        assert_eq!(gw1[0].loops.len(), 1);
        assert!(gw1[1].loops.is_empty());

        // Verify exact numerical equivalence to pooling ALL valid candidates from chr1 + chr2
        // into one flat array and running `score_lambda_chunks`.
        let mut all_obs = Vec::new();
        let mut all_exp: [Vec<f64>; 4] = Default::default();
        let mut target_idx = None;
        for (cidx, data) in [&chr1, &chr2].iter().enumerate() {
            let exp = ExpectedCurve::compute(&data.matrix, &data.bins, load_d);
            let cands = evaluate_kernels(
                &data.matrix,
                &data.bins,
                &exp,
                KernelEvalConfig {
                    spec,
                    min_dist_bins: 6,
                    max_dist_bins: max_eval,
                },
            );
            for cand in cands {
                if cand.nnans.iter().any(|&n| n > cfg.max_nans_tolerated) {
                    continue;
                }
                if cand.expected_raw.iter().any(|e| !e.is_finite() || *e < 0.0) {
                    continue;
                }
                if cidx == 0 && cand.i == 30 && cand.j == 55 {
                    target_idx = Some(all_obs.len());
                }
                all_obs.push(cand.observed);
                for k in 0..4 {
                    all_exp[k].push(cand.expected_raw[k]);
                }
            }
        }
        let target_idx = target_idx.expect("planted loop pixel must be evaluated");

        let lp = &gw1[0].loops[0];
        assert_eq!((lp.bin1, lp.bin2), (30, 55));
        for k in 0..4 {
            let (_, q_pooled) = score_lambda_chunks(&all_obs, &all_exp[k]);
            assert!(
                (lp.q_values[k] - q_pooled[target_idx]).abs() <= 1e-14,
                "genome-wide q_value[{k}] mismatch: got {:e} vs pooled {:e}",
                lp.q_values[k],
                q_pooled[target_idx]
            );
        }

        // Confirm genome-wide q-values actually reflect chr2's extra tests (larger than chr1-only q-values).
        let single_chr1 = call_loops_chrom(&chr1, &cfg);
        assert_eq!(single_chr1.loops.len(), 1);
        assert!(
            (0..4).any(|k| lp.q_values[k] > single_chr1.loops[0].q_values[k]),
            "genome-wide BH-FDR across chr1+chr2 must increase q-values relative to chr1-only"
        );
    }

    #[test]
    fn min_dist_bp_uses_div_ceil() {
        let res = 10_000u64;
        // 60_001 bp at 10 kb resolution -> div_ceil = 7 bins (NOT 6 bins!).
        let n = 40usize;
        let max_d = 20usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            for d in 2..=max_d {
                let j = i + d;
                if j < n {
                    triplets.push((i, j, 5.0));
                }
            }
        }
        let matrix = ChromMatrix::from_triplets("chr1".into(), 400_000, res, n, max_d, triplets);
        let bins = BinMetadata::from_weights(vec![0.1; n], false, 2);
        let data = ChromData { matrix, bins };
        let cfg_exact = HiccupsConfig {
            kernels: vec![KernelSpec::new(1, 3)],
            max_dist_bp: 120_000,
            min_dist_bp: Some(80_000), // 8 bins
            fdr: 1.0,
            max_nans_tolerated: 1,
            gap_radius_bins: None,
            cluster: ClusterConfig::default_for_resolution(res),
        };
        let cfg_ceil = HiccupsConfig {
            min_dist_bp: Some(80_001), // 9 bins via div_ceil
            ..cfg_exact.clone()
        };
        let s_exact = scan_chrom(&data, &cfg_exact);
        let s_ceil = scan_chrom(&data, &cfg_ceil);
        assert!(
            s_exact.scales[0].survivors.iter().any(|s| s.j - s.i == 8),
            "80_000 bp must include d == 8"
        );
        assert!(
            s_ceil.scales[0].survivors.iter().all(|s| s.j - s.i >= 9),
            "80_001 bp must exclude d == 8 via div_ceil"
        );
    }
}
