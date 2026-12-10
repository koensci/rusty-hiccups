use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;
use rusty_hiccups_core::caller::{HiccupsConfig, call_loops_chrom, write_bedpe};
use rusty_hiccups_core::cluster::{ClusterConfig, EnrichedPixel, cluster_enriched_pixels};
use rusty_hiccups_core::expected::IceConfig;
use rusty_hiccups_core::io::{CoolerLoadOptions, CoolerReader, PairsLoadOptions, load_pairs_file};
use rusty_hiccups_core::kernels::KernelSpec;
use rusty_hiccups_core::matrix::{BinMetadata, ChromData, ChromMatrix};

#[test]
fn end_to_end_pairs_gz_recovers_planted_loop_and_emits_bedpe() {
    let dir = tempfile::tempdir().unwrap();
    let pairs_path = dir.path().join("synthetic.pairs.gz");
    let res = 10_000u64;
    let n_bins = 80usize;
    let loop_i = 25usize;
    let loop_j = 45usize;

    {
        let f = File::create(&pairs_path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        writeln!(gz, "## pairs format v1.0").unwrap();
        writeln!(gz, "#chromsize: chr1 {}", (n_bins as u64) * res).unwrap();
        writeln!(gz, "#columns: readID chr1 pos1 chr2 pos2 strand1 strand2").unwrap();

        let mut rid = 0u64;
        for i in 0..n_bins {
            for d in 2..=35 {
                let j = i + d;
                if j >= n_bins {
                    break;
                }
                let base = (120.0 / (d as f64)).round().max(2.0) as usize;
                let di = (i as isize - loop_i as isize).abs();
                let dj = (j as isize - loop_j as isize).abs();
                let mult = if di == 0 && dj == 0 {
                    14
                } else if di <= 1 && dj <= 1 {
                    5
                } else {
                    1
                };
                let p1 = (i as u64) * res + 500;
                let p2 = (j as u64) * res + 500;
                for _ in 0..(base * mult) {
                    rid += 1;
                    writeln!(gz, "r{rid}\tchr1\t{p1}\tchr1\t{p2}\t+\t-").unwrap();
                }
            }
        }
        gz.finish().unwrap();
    }

    let chroms = load_pairs_file(
        &pairs_path,
        &PairsLoadOptions {
            resolution: res,
            max_dist_bins: 35,
            chrom_filter: vec![],
            chrom_sizes: HashMap::new(),
            ice: IceConfig {
                ignore_diags: 2,
                min_nnz: 1,
                ..IceConfig::default()
            },
        },
    )
    .unwrap();
    assert_eq!(chroms.len(), 1);

    let cfg = HiccupsConfig {
        kernels: vec![KernelSpec::new(2, 5)],
        max_dist_bp: 300_000,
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

    let result = call_loops_chrom(&chroms[0], &cfg);
    assert_eq!(result.loops.len(), 1, "expected 1 loop, got {:?}", result.loops);
    assert_eq!(
        (result.loops[0].bin1, result.loops[0].bin2),
        (loop_i as u32, loop_j as u32)
    );

    let mut bedpe = Vec::new();
    write_bedpe(&mut bedpe, &result.loops).unwrap();
    let text = String::from_utf8(bedpe).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("chrom1\tstart1\tend1\tchrom2\tstart2\tend2"));
    assert!(lines[1].starts_with("chr1\t250000\t260000\tchr1\t450000\t460000"));
}

#[test]
fn real_mcool_streaming_and_determinism_if_present() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/HFF_MicroC.mcool");
    if !path.exists() {
        return;
    }

    let uri = format!("{}::resolutions/10000", path.display());
    let reader = CoolerReader::open(&uri, None).unwrap();
    assert_eq!(reader.resolution(), 10_000);
    assert!(reader.chroms().iter().any(|c| c.name == "chr17"));

    let cfg = HiccupsConfig::default_for_resolution(10_000);
    let data = reader
        .load_chrom(
            "chr17",
            &CoolerLoadOptions {
                max_dist_bins: cfg.required_load_dist_bins(10_000),
                ..CoolerLoadOptions::default()
            },
        )
        .unwrap();

    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let r1 = pool1.install(|| call_loops_chrom(&data, &cfg));

    let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let r4 = pool4.install(|| call_loops_chrom(&data, &cfg));

    assert!(r1.loops.len() > 100);
    assert_eq!(r1.loops, r4.loops);
}

#[test]
fn degenerate_chromosomes_all_nan_empty_and_tiny_do_not_panic() {
    let cfg = HiccupsConfig::default_for_resolution(10_000);

    // 1. All-NaN weights chromosome (e.g. chrY in female cell line)
    let mat_y = ChromMatrix::from_triplets(
        "chrY".into(),
        500_000,
        10_000,
        50,
        40,
        vec![(5, 15, 100.0), (10, 20, 50.0)],
    );
    let bins_y = BinMetadata::from_weights(vec![f64::NAN; 50], false, 2);
    let res_y = call_loops_chrom(&ChromData { matrix: mat_y, bins: bins_y }, &cfg);
    assert!(res_y.loops.is_empty());

    // 2. Zero-pixel chromosome
    let mat_empty = ChromMatrix::from_triplets("chrUn".into(), 500_000, 10_000, 50, 40, vec![]);
    let bins_empty = BinMetadata::from_weights(vec![1.0; 50], false, 2);
    let res_empty = call_loops_chrom(&ChromData { matrix: mat_empty, bins: bins_empty }, &cfg);
    assert!(res_empty.loops.is_empty());

    // 3. Tiny chromosome (e.g. chrM = 16 kb = 2 bins < 2*w)
    let mat_m = ChromMatrix::from_triplets("chrM".into(), 16_569, 10_000, 2, 1, vec![(0, 1, 500.0)]);
    let bins_m = BinMetadata::from_weights(vec![1.0; 2], false, 2);
    let res_m = call_loops_chrom(&ChromData { matrix: mat_m, bins: bins_m }, &cfg);
    assert!(res_m.loops.is_empty());

    // Empty BEDPE output still emits a valid header line only
    let mut buf = Vec::new();
    write_bedpe(&mut buf, &res_m.loops).unwrap();
    let s = String::from_utf8(buf).unwrap();
    assert_eq!(s.lines().count(), 1);
    assert!(s.starts_with("chrom1\tstart1\tend1"));
}

#[test]
fn dense_rearranged_sheet_never_snowballs_past_max_cluster_radius() {
    // 25x25 contiguous sheet of enriched pixels (250 kb x 250 kb at 10 kb):
    // without max_radius_bp, expanding-ball clustering snowballs across the entire sheet.
    let mut pixels = Vec::new();
    for di in 0..25u32 {
        for dj in 0..25u32 {
            let obs = 500.0 - (di as f64) * 2.0 - (dj as f64) * 1.5;
            pixels.push(EnrichedPixel {
                i: 100 + di,
                j: 200 + dj,
                observed: obs,
                balanced: obs * 0.01,
                expected: [20.0; 4],
                fold: [obs / 20.0; 4],
                p_values: [1e-50; 4],
                q_values: [1e-45; 4],
                peak_width: 2,
                donut_width: 5,
            });
        }
    }

    let cfg = ClusterConfig {
        radius_bp: 20_000,
        max_radius_bp: 40_000,
        sum_q_singleton: 0.02,
        double_fold: 1.75,
        single_fold: 2.0,
        hv_fold: 1.5,
        sort_by_raw: true,
    };
    let calls = cluster_enriched_pixels("chr9", 10_000_000, 10_000, &pixels, cfg);
    assert!(calls.len() > 5, "sheet should be tiled into bounded clusters, got {}", calls.len());
    for c in &calls {
        assert!(
            c.cluster_radius_bp <= cfg.max_radius_bp,
            "cluster snowballed past max_radius_bp: {} > {}",
            c.cluster_radius_bp,
            cfg.max_radius_bp
        );
    }
}

#[test]
fn extreme_counts_overflow_histogram_and_multiscale_merge_deterministic() {
    let n = 100usize;
    let max_d = 50usize;
    let res = 10_000u64;
    let loop_i = 30usize;
    let loop_j = 55usize;

    let mut triplets = Vec::new();
    for i in 0..n {
        for d in 2..=max_d {
            let j = i + d;
            if j >= n {
                break;
            }
            // Background ~200, planted loop > 5000 (triggers ChunkHist BTreeMap overflow > 4096)
            let mut cnt = (400.0 / (d as f64)).round().max(5.0);
            if i == loop_i && j == loop_j {
                cnt = 6500.0;
            } else if (i as isize - loop_i as isize).abs() <= 1
                && (j as isize - loop_j as isize).abs() <= 1
            {
                cnt = 500.0;
            }
            triplets.push((i, j, cnt));
        }
    }

    // Exercise divisive_weights = true as well (inverted into multiplicative weights)
    let matrix = ChromMatrix::from_triplets("chr1".into(), (n as u64) * res, res, n, max_d, triplets);
    let bins = BinMetadata::from_weights(vec![50.0; n], true, 2);
    let data = ChromData { matrix, bins };

    let mut cfg = HiccupsConfig::default_for_resolution(res);
    cfg.kernels = vec![KernelSpec::new(2, 5), KernelSpec::new(4, 7)];
    cfg.max_dist_bp = 400_000;
    cfg.fdr = 0.05;

    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let r1 = pool1.install(|| call_loops_chrom(&data, &cfg));
    let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let r4 = pool4.install(|| call_loops_chrom(&data, &cfg));

    assert_eq!(r1.loops, r4.loops);
    assert_eq!(r1.loops.len(), 1);
    assert_eq!((r1.loops[0].bin1, r1.loops[0].bin2), (loop_i as u32, loop_j as u32));
    assert!(r1.loops[0].q_values.iter().all(|q| q.is_finite() && *q >= 0.0));
}

#[test]
fn pairs_handles_unsorted_reversed_trans_custom_columns_and_external_chromsizes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("quirky.pairs");
    {
        let mut f = File::create(&path).unwrap();
        // Custom column order (chr1/pos1/chr2/pos2 swapped to indices 0..3), no #chromsize header
        writeln!(f, "## pairs format v1.0").unwrap();
        writeln!(f, "#columns: chr1 pos1 chr2 pos2 readID").unwrap();
        writeln!(f).unwrap();
        // Trans contact (ignored)
        writeln!(f, "chr1\t5000\tchr2\t5000\tr_trans").unwrap();
        // Same-bin contact (ignored)
        writeln!(f, "chr1\t5000\tchr1\t6000\tr_self").unwrap();
        // Unsorted and reversed cis contacts (pos1 > pos2)
        for rep in 0..4 {
            writeln!(f, "chr1\t35000\tchr1\t5000\tr_rev_{rep}").unwrap();
            writeln!(f, "chr1\t5000\tchr1\t25000\tr_fwd_{rep}").unwrap();
            writeln!(f, "chr1\t15000\tchr1\t35000\tr_mid_{rep}").unwrap();
        }
    }

    let mut chrom_sizes = HashMap::new();
    chrom_sizes.insert("chr1".to_string(), 50_000u64);

    let chroms = load_pairs_file(
        &path,
        &PairsLoadOptions {
            resolution: 10_000,
            max_dist_bins: 10,
            chrom_filter: vec!["chr1".to_string()],
            chrom_sizes,
            ice: IceConfig {
                ignore_diags: 1,
                min_nnz: 1,
                ..IceConfig::default()
            },
        },
    )
    .unwrap();

    assert_eq!(chroms.len(), 1);
    assert_eq!(chroms[0].matrix.chrom, "chr1");
    assert_eq!(chroms[0].matrix.get(0, 3), 4.0);
    assert_eq!(chroms[0].matrix.get(0, 2), 4.0);
    assert_eq!(chroms[0].matrix.get(1, 3), 4.0);
}
