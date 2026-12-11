#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use rusty_hiccups_core::caller::{GenomeLoopCaller, HiccupsConfig, write_bedpe};
use rusty_hiccups_core::cluster::{ClusterConfig, LoopCall};
use rusty_hiccups_core::expected::IceConfig;
use rusty_hiccups_core::io::{
    CoolerLoadOptions, CoolerReader, PairsLoadOptions, load_pairs_file, read_chrom_sizes,
};
use rusty_hiccups_core::kernels::KernelSpec;
use tracing::info;
use tracing_subscriber::EnvFilter;

/// Threshold preset for quick migration from Juicer HiCCUPS or `cooltools dots`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Preset {
    /// Default: Juicer FDR (`0.1`) + `cooltools` HV-fold guard (`1.5`) + bounded centroid clustering (`2 * radius`).
    Default,
    /// Strict Rao et al. 2014 / Juicer HiCCUPS thresholds (`--fdr 0.1 --hv-fold 0.0`, uncapped centroid expansion).
    Juicer,
    /// `cooltools dots` CLI threshold defaults (`--fdr 0.02 --hv-fold 1.5`; keeps deterministic Juicer centroid clustering rather than `sklearn.cluster.Birch`).
    Cooltools,
}

/// Pure-Rust, CPU-only, ultra-fast, low-memory 4-kernel Juicer HiCCUPS loop caller
/// for Micro-C, RCMC, and Hi-C (`.mcool`, `.cool`, and `.pairs` / `.pairs.gz`).
#[derive(Debug, Parser)]
#[command(name = "rusty-hiccups", version, about)]
struct Cli {
    /// Input contact file: `.mcool`, `.mcool::resolutions/<bp>`, `.cool`, `.pairs`, or `.pairs.gz`.
    input: String,

    /// Output BEDPE file path (use `-` for stdout).
    #[arg(short = 'o', long = "output", default_value = "-")]
    output: String,

    /// Bin resolution in base pairs (required for `.pairs`/`.pairs.gz` or `.mcool` without `::resolutions/<bp>`).
    #[arg(short = 'r', long = "resolution")]
    resolution: Option<u64>,

    /// Chromosomes to process (comma-separated or repeated `-c` flag; default = all chromosomes in file).
    #[arg(short = 'c', long = "chroms", value_delimiter = ',')]
    chroms: Vec<String>,

    /// Peak half-width(s) `p` (paired with `--ww`; defaults to Juicer preset for resolution).
    #[arg(long = "pw", value_delimiter = ',')]
    pw: Vec<usize>,

    /// Outer donut half-width(s) `w` (paired with `--pw`; defaults to Juicer preset for resolution).
    #[arg(long = "ww", value_delimiter = ',')]
    ww: Vec<usize>,

    /// Maximum genomic interaction distance in base pairs (default: 2 Mb at <=2 kb, 10 Mb at >=5 kb).
    #[arg(long = "max-dist")]
    max_dist: Option<u64>,

    /// Minimum genomic interaction distance in base pairs (default: `(w + 1) * resolution`).
    #[arg(long = "min-dist")]
    min_dist: Option<u64>,

    /// Threshold preset (`default`, `juicer`, or `cooltools`); explicit flags override preset values.
    #[arg(long = "preset", value_enum, default_value_t = Preset::Default)]
    preset: Preset,

    /// Per-background Benjamini–Hochberg FDR threshold (default: 0.1, or 0.02 under `--preset cooltools`).
    #[arg(long = "fdr")]
    fdr: Option<f64>,

    /// Minimum fold enrichment over BOTH Donut and Lower-Left backgrounds (default: 1.75).
    #[arg(long = "double-fold", default_value_t = 1.75)]
    double_fold: f64,

    /// Minimum fold enrichment over EITHER Donut or Lower-Left background (default: 2.0).
    #[arg(long = "single-fold", default_value_t = 2.0)]
    single_fold: f64,

    /// Minimum fold enrichment over Horizontal and Vertical backgrounds (default: 1.5, or 0.0 under `--preset juicer`).
    #[arg(long = "hv-fold")]
    hv_fold: Option<f64>,

    /// Maximum sum of the 4 q-values for singleton (unclustered) pixels (default: 0.02).
    #[arg(long = "sum-q", default_value_t = 0.02)]
    sum_q: f64,

    /// Centroid clustering radius in base pairs (default: 20000 at >=5 kb, 4 * resolution at <5 kb).
    #[arg(long = "cluster-radius")]
    cluster_radius: Option<u64>,

    /// Hard cap on cluster expansion radius from the summit in base pairs (default: `2 * cluster_radius`).
    #[arg(long = "max-cluster-radius")]
    max_cluster_radius: Option<u64>,

    /// Maximum masked/NaN pixels tolerated inside each kernel footprint (default: 1, matching cooltools/Juicer).
    #[arg(long = "max-nans-tolerated", default_value_t = 1)]
    max_nans_tolerated: u16,

    /// Optional strict gap-vicinity exclusion radius in bins (overrides/supplements `--max-nans-tolerated`).
    #[arg(long = "gap-radius")]
    gap_radius: Option<usize>,

    /// Name of Cooler balancing weight column under `bins/` (default: `weight`).
    #[arg(long = "weight-name", default_value = "weight")]
    weight_name: String,

    /// Optional two-column `.chrom.sizes` file (for `.pairs`/`.pairs.gz` lacking `#chromsize:` headers).
    #[arg(long = "chrom-sizes")]
    chrom_sizes: Option<PathBuf>,

    /// Sort candidate summits by balanced contact frequency instead of raw counts during clustering.
    #[arg(long = "sort-by-balanced")]
    sort_by_balanced: bool,

    /// Number of worker threads (default: all available logical CPUs).
    #[arg(short = 't', long = "threads")]
    threads: Option<usize>,

    /// Increase log verbosity (`-v` for info, `-vv` for debug).
    #[arg(short = 'v', long = "verbose", action = clap::ArgAction::Count)]
    verbose: u8,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let default_level = match cli.verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .init();

    if let Some(n_threads) = cli.threads {
        if n_threads == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build_global()
            .context("failed to configure Rayon thread pool")?;
    }

    let t0 = Instant::now();
    let is_pairs = is_pairs_input(&cli.input);

    let all_loops: Vec<LoopCall> = if is_pairs {
        run_pairs(&cli)?
    } else {
        run_cooler(&cli)?
    };

    if cli.output == "-" {
        let stdout = io::stdout();
        let mut writer = BufWriter::new(stdout.lock());
        write_bedpe(&mut writer, &all_loops)?;
        writer.flush()?;
    } else {
        let f = File::create(&cli.output)
            .with_context(|| format!("failed to create output file '{}'", cli.output))?;
        let mut writer = BufWriter::new(f);
        write_bedpe(&mut writer, &all_loops)?;
        writer.flush()?;
    }

    info!(
        total_loops = all_loops.len(),
        elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
        "Finished rusty-hiccups"
    );
    Ok(())
}

fn is_pairs_input(input: &str) -> bool {
    let lower = input.to_ascii_lowercase();
    !lower.contains("::")
        && (lower.ends_with(".pairs")
            || lower.ends_with(".pairs.gz")
            || lower.ends_with(".pairs.bgz"))
}

fn build_config(cli: &Cli, resolution: u64) -> Result<HiccupsConfig> {
    let (preset_fdr, preset_hv_fold, uncapped_cluster) = match cli.preset {
        Preset::Default => (0.1, 1.5, false),
        Preset::Juicer => (0.1, 0.0, true),
        Preset::Cooltools => (0.02, 1.5, false),
    };
    let fdr = cli.fdr.unwrap_or(preset_fdr);
    let hv_fold = cli.hv_fold.unwrap_or(preset_hv_fold);

    if !fdr.is_finite() || fdr <= 0.0 || fdr > 1.0 {
        bail!("--fdr must be finite and in (0, 1] (got {fdr})");
    }
    for (flag, val) in [
        ("--double-fold", cli.double_fold),
        ("--single-fold", cli.single_fold),
        ("--hv-fold", hv_fold),
        ("--sum-q", cli.sum_q),
    ] {
        if !val.is_finite() || val < 0.0 {
            bail!("{flag} must be finite and >= 0 (got {val})");
        }
    }

    let mut cfg = HiccupsConfig::default_for_resolution(resolution);

    if !cli.pw.is_empty() || !cli.ww.is_empty() {
        if cli.pw.len() != cli.ww.len() {
            bail!(
                "--pw (len {}) and --ww (len {}) must have the same number of entries",
                cli.pw.len(),
                cli.ww.len()
            );
        }
        let mut kernels = Vec::with_capacity(cli.pw.len());
        for (&p, &w) in cli.pw.iter().zip(cli.ww.iter()) {
            if p == 0 || w <= p {
                bail!("Invalid kernel pair (p={p}, w={w}): require 1 <= p < w");
            }
            kernels.push(KernelSpec::new(p, w));
        }
        cfg.kernels = kernels;
    }

    if let Some(max_d) = cli.max_dist {
        cfg.max_dist_bp = max_d;
    }
    cfg.min_dist_bp = cli.min_dist;
    cfg.fdr = fdr;
    cfg.max_nans_tolerated = cli.max_nans_tolerated;
    cfg.gap_radius_bins = cli.gap_radius;

    let mut cluster = ClusterConfig::default_for_resolution(resolution);
    if let Some(rad) = cli.cluster_radius {
        cluster.radius_bp = rad;
        cluster.max_radius_bp = rad.saturating_mul(2);
    }
    if uncapped_cluster {
        cluster.max_radius_bp = cfg.max_dist_bp.max(cluster.radius_bp);
    }
    if let Some(max_rad) = cli.max_cluster_radius {
        cluster.max_radius_bp = max_rad.max(cluster.radius_bp);
    }
    cluster.sum_q_singleton = cli.sum_q;
    cluster.double_fold = cli.double_fold;
    cluster.single_fold = cli.single_fold;
    cluster.hv_fold = hv_fold;
    cluster.sort_by_raw = !cli.sort_by_balanced;
    cfg.cluster = cluster;

    Ok(cfg)
}

fn run_cooler(cli: &Cli) -> Result<Vec<LoopCall>> {
    let reader = CoolerReader::open(&cli.input, cli.resolution)
        .with_context(|| format!("failed to open Cooler '{}'", cli.input))?;
    let resolution = reader.resolution();
    let cfg = build_config(cli, resolution)?;

    let target_chroms: Vec<String> = if cli.chroms.is_empty() {
        reader.chroms().iter().map(|c| c.name.clone()).collect()
    } else {
        let available: HashSet<&str> = reader.chroms().iter().map(|c| c.name.as_str()).collect();
        let missing: Vec<&str> = cli
            .chroms
            .iter()
            .map(String::as_str)
            .filter(|c| !available.contains(c))
            .collect();
        if !missing.is_empty() {
            let avail_list: Vec<&str> = reader.chroms().iter().map(|c| c.name.as_str()).collect();
            bail!(
                "Chromosome(s) not found in Cooler: {} (available: {})",
                missing.join(", "),
                avail_list.join(", ")
            );
        }
        let mut seen = HashSet::new();
        cli.chroms
            .iter()
            .filter(|c| seen.insert(c.as_str()))
            .cloned()
            .collect()
    };

    let load_opts = CoolerLoadOptions {
        weight_name: cli.weight_name.clone(),
        max_dist_bins: cfg.required_load_dist_bins(resolution),
        default_ignore_diags: 2,
        balance_if_missing: true,
    };

    // Phase 1: stream one chromosome at a time so peak RSS stays bounded by a single CSR,
    // merging each chromosome's λ-chunk histograms into genome-wide totals and dropping
    // the chromosome's matrix immediately before loading the next one.
    let mut caller = GenomeLoopCaller::new(cfg);
    for chrom in &target_chroms {
        let tc = Instant::now();
        let data = reader
            .load_chrom(chrom, &load_opts)
            .with_context(|| format!("failed to load chromosome '{chrom}'"))?;
        info!(
            chrom = %chrom,
            n_bins = data.matrix.n_bins,
            nnz = data.matrix.nnz(),
            csr_mb = format_args!("{:.1}", data.matrix.memory_bytes() as f64 / (1024.0 * 1024.0)),
            load_secs = format_args!("{:.3}", tc.elapsed().as_secs_f64()),
            "Loaded chromosome banded CSR"
        );
        caller.add_chrom(&data);
    }

    // Phase 2: finalize exact genome-wide BH-FDR across all target chromosomes and cluster.
    let mut all_loops = Vec::new();
    for res in caller.finalize() {
        all_loops.extend(res.loops);
    }

    Ok(all_loops)
}

fn run_pairs(cli: &Cli) -> Result<Vec<LoopCall>> {
    let resolution = cli
        .resolution
        .context("--resolution <bp> is required for .pairs / .pairs.gz inputs")?;
    let cfg = build_config(cli, resolution)?;

    let chrom_sizes = match &cli.chrom_sizes {
        Some(p) => read_chrom_sizes(p)
            .with_context(|| format!("failed to read chrom sizes '{}'", p.display()))?,
        None => HashMap::new(),
    };

    let opts = PairsLoadOptions {
        resolution,
        max_dist_bins: cfg.required_load_dist_bins(resolution),
        chrom_filter: cli.chroms.clone(),
        chrom_sizes,
        ice: IceConfig::default(),
    };

    let path = PathBuf::from(&cli.input);
    let chrom_data = load_pairs_file(&path, &opts)
        .with_context(|| format!("failed to load pairs file '{}'", path.display()))?;

    let mut caller = GenomeLoopCaller::new(cfg);
    for data in chrom_data {
        caller.add_chrom(&data);
    }

    let mut all_loops = Vec::new();
    for res in caller.finalize() {
        all_loops.extend(res.loops);
    }
    Ok(all_loops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_apply_expected_thresholds_and_allow_explicit_overrides() {
        let cli_def = Cli::parse_from(["rusty-hiccups", "in.cool"]);
        let cfg_def = build_config(&cli_def, 10_000).unwrap();
        assert_eq!(cfg_def.fdr, 0.1);
        assert_eq!(cfg_def.cluster.hv_fold, 1.5);
        assert_eq!(cfg_def.cluster.max_radius_bp, 40_000);

        let cli_juicer = Cli::parse_from(["rusty-hiccups", "--preset", "juicer", "in.cool"]);
        let cfg_juicer = build_config(&cli_juicer, 10_000).unwrap();
        assert_eq!(cfg_juicer.fdr, 0.1);
        assert_eq!(cfg_juicer.cluster.hv_fold, 0.0);
        assert_eq!(cfg_juicer.cluster.max_radius_bp, 10_000_000);

        let cli_ct = Cli::parse_from(["rusty-hiccups", "--preset", "cooltools", "in.cool"]);
        let cfg_ct = build_config(&cli_ct, 10_000).unwrap();
        assert_eq!(cfg_ct.fdr, 0.02);
        assert_eq!(cfg_ct.cluster.hv_fold, 1.5);
        assert_eq!(cfg_ct.cluster.max_radius_bp, 40_000);

        let cli_ovr = Cli::parse_from([
            "rusty-hiccups",
            "--preset",
            "cooltools",
            "--fdr",
            "0.1",
            "--hv-fold",
            "0.0",
            "--max-cluster-radius",
            "60000",
            "in.cool",
        ]);
        let cfg_ovr = build_config(&cli_ovr, 10_000).unwrap();
        assert_eq!(cfg_ovr.fdr, 0.1);
        assert_eq!(cfg_ovr.cluster.hv_fold, 0.0);
        assert_eq!(cfg_ovr.cluster.max_radius_bp, 60_000);
    }
}
