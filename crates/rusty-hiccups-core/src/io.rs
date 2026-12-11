//! I/O readers for `.mcool` / `.cool` (Cooler HDF5) and streaming `.pairs` / `.pairs.gz`.
//!
//! Uses pure-Rust `hdf5-pure` (`File::open_streaming` + hyperslab region reads) by default,
//! streaming per-chromosome pixels in bounded chunks so peak RSS stays well below 2 GB
//! even on multi-billion-read 1 kb `.mcool` files.

use std::collections::HashMap;
use std::fs::File as StdFile;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use flate2::read::MultiGzDecoder;
use thiserror::Error;
use tracing::{debug, info, warn};

use crate::expected::{IceConfig, balance_ice};
use crate::matrix::{BinMetadata, ChromData, ChromMatrix};

/// Number of pixel rows read per streaming HDF5 hyperslab chunk (~12 MB transient buffer).
const PIXEL_READ_CHUNK: u64 = 500_000;

/// Incremental reservation step for sparse CSR pixel arrays to avoid 2× `Vec` doubling
/// and simultaneous `shrink_to_fit()` copies on 40M+ pixel 1 kb chromosomes.
const CSR_GROW_STEP: usize = 4_000_000;

/// Errors returned while reading Cooler or pairs inputs.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),

    #[cfg(feature = "hdf5-pure")]
    #[error("HDF5 error: {0}")]
    Hdf5Pure(#[from] hdf5_pure::Error),

    #[cfg(feature = "hdf5-c")]
    #[error("HDF5 C error: {0}")]
    Hdf5C(#[from] hdf5_metno::Error),

    #[error("Invalid Cooler URI or missing resolution: {0}")]
    InvalidCoolerUri(String),

    #[error("Chromosome '{0}' not found in dataset")]
    ChromNotFound(String),

    #[error("Malformed input data: {0}")]
    Malformed(String),

    #[error("No HDF5 backend feature enabled (enable `hdf5-pure` or `hdf5-c`)")]
    NoHdf5Backend,
}

/// Chromosome metadata parsed from a Cooler or pairs header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromInfo {
    pub name: String,
    pub length: u64,
    pub bin_start: usize,
    pub bin_end: usize,
}

impl ChromInfo {
    #[inline]
    pub fn n_bins(&self) -> usize {
        self.bin_end.saturating_sub(self.bin_start)
    }
}

/// Parsed Cooler URI (`path` + optional internal HDF5 group path).
#[derive(Debug, Clone)]
pub struct CoolerUri {
    pub path: PathBuf,
    pub group: String,
}

impl CoolerUri {
    /// Parse `"path/to/file.mcool::resolutions/10000"`, `"path/to/file.cool"`,
    /// or `"path/to/file.mcool"` with an optional `resolution` override.
    pub fn parse(uri: &str, resolution: Option<u64>) -> Result<Self, IoError> {
        if resolution == Some(0) {
            return Err(IoError::InvalidCoolerUri(
                "Requested resolution must be > 0".into(),
            ));
        }
        if let Some((path_part, group_part)) = uri.split_once("::") {
            let group = group_part.trim_matches('/').to_string();
            Ok(Self {
                path: PathBuf::from(path_part),
                group,
            })
        } else if let Some(res) = resolution {
            Ok(Self {
                path: PathBuf::from(uri),
                group: format!("resolutions/{res}"),
            })
        } else {
            Ok(Self {
                path: PathBuf::from(uri),
                group: String::new(),
            })
        }
    }
}

/// Options controlling how a chromosome is loaded from Cooler.
#[derive(Debug, Clone)]
pub struct CoolerLoadOptions {
    /// Name of balancing weight column under `bins/` (default `"weight"`).
    pub weight_name: String,
    /// Maximum cis interaction distance to load, in **bins** (`max_dist_bins`).
    pub max_dist_bins: usize,
    /// Fallback `ignore_diags` if the weight dataset does not declare an `ignore_diags` attribute.
    pub default_ignore_diags: usize,
    /// If true, compute ICE balancing on the fly when the weight column is missing.
    pub balance_if_missing: bool,
}

impl Default for CoolerLoadOptions {
    fn default() -> Self {
        Self {
            weight_name: "weight".to_string(),
            max_dist_bins: 2_000,
            default_ignore_diags: 2,
            balance_if_missing: true,
        }
    }
}

/// Open handle to a Cooler (`.cool` or `.mcool`) dataset.
pub struct CoolerReader {
    uri: CoolerUri,
    resolution: u64,
    chroms: Vec<ChromInfo>,
    #[cfg(feature = "hdf5-pure")]
    file: hdf5_pure::File,
    #[cfg(feature = "hdf5-pure")]
    ds_bin1_off: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_b1: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_b2: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_cnt: hdf5_pure::Dataset,
    #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
    file: hdf5_metno::File,
}

impl CoolerReader {
    /// Open a `.cool` or `.mcool` URI using streaming HDF5 access (no whole-file buffering).
    pub fn open(uri: &str, resolution: Option<u64>) -> Result<Self, IoError> {
        let mut parsed = CoolerUri::parse(uri, resolution)?;

        #[cfg(feature = "hdf5-pure")]
        {
            let file = hdf5_pure::File::open_streaming(&parsed.path)?;

            // Auto-detect single-resolution `.cool` vs `.mcool` if no group was given.
            if parsed.group.is_empty() {
                let root = file.root();
                let groups = root.groups()?;
                if groups.iter().any(|g| g == "chroms") {
                    // Single-resolution `.cool` at root.
                } else if groups.iter().any(|g| g == "resolutions") {
                    let avail = file.group("resolutions")?.groups()?;
                    return Err(IoError::InvalidCoolerUri(format!(
                        "{} is an .mcool file; pass --resolution <bp> or URI `::resolutions/<bp>` (available: {})",
                        parsed.path.display(),
                        avail.join(", ")
                    )));
                } else {
                    return Err(IoError::InvalidCoolerUri(format!(
                        "{} does not contain Cooler `chroms` or `resolutions` groups",
                        parsed.path.display()
                    )));
                }
            } else {
                // If user passed `--resolution` on a single-resolution `.cool`, fall back to root if `resolutions/<res>` is absent.
                if file.group(&parsed.group).is_err() {
                    let root_groups = file.root().groups()?;
                    if root_groups.iter().any(|g| g == "chroms") {
                        parsed.group.clear();
                    } else {
                        let avail = file
                            .group("resolutions")
                            .and_then(|g| g.groups())
                            .unwrap_or_default();
                        return Err(IoError::InvalidCoolerUri(format!(
                            "Group '{}' not found in {} (available resolutions: {})",
                            parsed.group,
                            parsed.path.display(),
                            avail.join(", ")
                        )));
                    }
                }
            }

            let base_group = if parsed.group.is_empty() {
                file.root()
            } else {
                file.group(&parsed.group)?
            };

            let res_bp = read_cooler_resolution_pure(&base_group, resolution)?;
            let chroms = read_cooler_chroms_pure(&base_group)?;
            let ds_bin1_off = base_group.dataset("indexes/bin1_offset")?;
            let ds_b1 = base_group.dataset("pixels/bin1_id")?;
            let ds_b2 = base_group.dataset("pixels/bin2_id")?;
            let ds_cnt = base_group.dataset("pixels/count")?;

            info!(
                path = %parsed.path.display(),
                group = %if parsed.group.is_empty() { "/" } else { &parsed.group },
                resolution = res_bp,
                n_chroms = chroms.len(),
                "Opened Cooler via hdf5-pure streaming reader"
            );

            Ok(Self {
                uri: parsed,
                resolution: res_bp,
                chroms,
                file,
                ds_bin1_off,
                ds_b1,
                ds_b2,
                ds_cnt,
            })
        }

        #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
        {
            let file = hdf5_metno::File::open(&parsed.path)?;
            if parsed.group.is_empty() && file.group("chroms").is_err() {
                return Err(IoError::InvalidCoolerUri(format!(
                    "{} requires --resolution or `::resolutions/<bp>`",
                    parsed.path.display()
                )));
            } else if !parsed.group.is_empty() && file.group(&parsed.group).is_err() {
                if file.group("chroms").is_ok() {
                    parsed.group.clear();
                } else {
                    return Err(IoError::InvalidCoolerUri(format!(
                        "Group '{}' not found in {}",
                        parsed.group,
                        parsed.path.display()
                    )));
                }
            }
            let grp_path = if parsed.group.is_empty() {
                "/"
            } else {
                parsed.group.as_str()
            };
            let base_group = file.group(grp_path)?;
            let res_bp = read_cooler_resolution_c(&base_group, resolution)?;
            let chroms = read_cooler_chroms_c(&base_group)?;

            info!(
                path = %parsed.path.display(),
                group = %grp_path,
                resolution = res_bp,
                n_chroms = chroms.len(),
                "Opened Cooler via hdf5-c reader"
            );

            Ok(Self {
                uri: parsed,
                resolution: res_bp,
                chroms,
                file,
            })
        }

        #[cfg(not(any(feature = "hdf5-pure", feature = "hdf5-c")))]
        {
            let _ = parsed;
            Err(IoError::NoHdf5Backend)
        }
    }

    /// Resolution (bin size) in base pairs.
    #[inline]
    pub fn resolution(&self) -> u64 {
        self.resolution
    }

    /// Chromosomes present in this Cooler group.
    #[inline]
    pub fn chroms(&self) -> &[ChromInfo] {
        &self.chroms
    }

    /// Underlying parsed URI.
    #[inline]
    pub fn uri(&self) -> &CoolerUri {
        &self.uri
    }

    /// Load a single chromosome's banded cis contacts (`1 <= j - i <= max_dist_bins`)
    /// and balancing weights via streaming hyperslab reads.
    pub fn load_chrom(&self, chrom_name: &str, opts: &CoolerLoadOptions) -> Result<ChromData, IoError> {
        let info = self
            .chroms
            .iter()
            .find(|c| c.name == chrom_name)
            .ok_or_else(|| IoError::ChromNotFound(chrom_name.to_string()))?;

        #[cfg(feature = "hdf5-pure")]
        {
            self.load_chrom_pure(info, opts)
        }

        #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
        {
            self.load_chrom_c(info, opts)
        }

        #[cfg(not(any(feature = "hdf5-pure", feature = "hdf5-c")))]
        {
            let _ = (info, opts);
            Err(IoError::NoHdf5Backend)
        }
    }

    #[cfg(feature = "hdf5-pure")]
    fn load_chrom_pure(
        &self,
        info: &ChromInfo,
        opts: &CoolerLoadOptions,
    ) -> Result<ChromData, IoError> {
        let grp = if self.uri.group.is_empty() {
            self.file.root()
        } else {
            self.file.group(&self.uri.group)?
        };

        let n_bins = info.n_bins();
        if n_bins == 0 {
            let matrix = ChromMatrix::from_csr(
                info.name.clone(),
                info.length,
                self.resolution,
                0,
                opts.max_dist_bins,
                vec![0usize],
                Vec::new(),
                Vec::new(),
            );
            let bins = BinMetadata::from_weights(Vec::new(), false, opts.default_ignore_diags);
            return Ok(ChromData { matrix, bins });
        }
        let bin_start = info.bin_start as u64;
        let bin_end = info.bin_end as u64;

        // Read `indexes/bin1_offset` slice for this chromosome to find exact pixel slice bounds.
        let offsets = self
            .ds_bin1_off
            .read_i64_region(&[bin_start], &[(n_bins as u64) + 1])?;
        if offsets.len() != n_bins + 1 || offsets[0] < 0 || offsets[n_bins] < offsets[0] {
            return Err(IoError::Malformed(format!(
                "Invalid indexes/bin1_offset for '{}': len={} (expected {}), range=[{:?}, {:?}]",
                info.name,
                offsets.len(),
                n_bins + 1,
                offsets.first(),
                offsets.last()
            )));
        }
        let pix_start = offsets[0] as u64;
        let pix_end = offsets[n_bins] as u64;
        let total_pix = pix_end.saturating_sub(pix_start);

        debug!(
            chrom = %info.name,
            n_bins,
            pix_start,
            pix_end,
            total_pix,
            max_dist_bins = opts.max_dist_bins,
            "Streaming chromosome pixels from Cooler"
        );

        let ds_b1 = &self.ds_b1;
        let ds_b2 = &self.ds_b2;
        let ds_cnt = &self.ds_cnt;

        // Stream in bounded chunks directly into CSR arrays with linear growth steps
        // (avoids 2× Vec doubling and simultaneous `shrink_to_fit()` peak copies).
        let init_cap = (total_pix as usize).min(CSR_GROW_STEP);
        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx: Vec<u32> = Vec::with_capacity(init_cap);
        let mut counts: Vec<f64> = Vec::with_capacity(init_cap);
        let mut is_sorted = true;
        let mut last_row: usize = 0;
        let mut last_col: u32 = 0;
        let mut has_prev = false;

        let max_d = opts.max_dist_bins as u64;
        let mut cursor = pix_start;
        while cursor < pix_end {
            let chunk_len = (pix_end - cursor).min(PIXEL_READ_CHUNK);
            let b1_chunk = ds_b1.read_i64_region(&[cursor], &[chunk_len])?;
            let b2_chunk = ds_b2.read_i64_region(&[cursor], &[chunk_len])?;
            let cnt_chunk = ds_cnt.read_f64_region(&[cursor], &[chunk_len])?;

            for k in 0..(chunk_len as usize) {
                let raw_b1 = b1_chunk[k];
                let raw_b2 = b2_chunk[k];
                if raw_b1 < 0 || raw_b2 < 0 {
                    continue;
                }
                let u1 = raw_b1 as u64;
                let u2 = raw_b2 as u64;
                // Strictly cis upper-triangular within [1, max_dist_bins].
                if u1 < bin_start || u1 >= bin_end || u2 <= u1 || u2 >= bin_end {
                    continue;
                }
                let d = u2 - u1;
                if d > max_d {
                    continue;
                }
                let val = cnt_chunk[k];
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }

                let local_r = (u1 - bin_start) as usize;
                let local_c = (u2 - bin_start) as u32;
                if has_prev
                    && (local_r < last_row || (local_r == last_row && local_c <= last_col))
                {
                    is_sorted = false;
                }
                has_prev = true;
                last_row = local_r;
                last_col = local_c;

                if col_idx.len() == col_idx.capacity() {
                    let rem_est = (pix_end - cursor) as usize;
                    let step = rem_est.clamp(65_536, CSR_GROW_STEP);
                    col_idx.reserve_exact(step);
                    counts.reserve_exact(step);
                }

                row_ptr[local_r + 1] += 1;
                col_idx.push(local_c);
                counts.push(val);
            }

            cursor += chunk_len;
        }

        let matrix = if is_sorted {
            for r in 0..n_bins {
                row_ptr[r + 1] += row_ptr[r];
            }
            ChromMatrix::from_csr(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                opts.max_dist_bins,
                row_ptr,
                col_idx,
                counts,
            )
        } else {
            // Defensive fallback if an unconventional Cooler file had unsorted pixels.
            // Drop the first-pass CSR buffers before allocating triplets to avoid doubling peak RAM.
            let est_cap = col_idx.len();
            drop(row_ptr);
            drop(col_idx);
            drop(counts);
            let mut triplets = Vec::with_capacity(est_cap);
            let mut cursor2 = pix_start;
            while cursor2 < pix_end {
                let chunk_len = (pix_end - cursor2).min(PIXEL_READ_CHUNK);
                let b1_chunk = ds_b1.read_i64_region(&[cursor2], &[chunk_len])?;
                let b2_chunk = ds_b2.read_i64_region(&[cursor2], &[chunk_len])?;
                let cnt_chunk = ds_cnt.read_f64_region(&[cursor2], &[chunk_len])?;
                for k in 0..(chunk_len as usize) {
                    let raw_b1 = b1_chunk[k];
                    let raw_b2 = b2_chunk[k];
                    if raw_b1 < 0 || raw_b2 < 0 {
                        continue;
                    }
                    let u1 = raw_b1 as u64;
                    let u2 = raw_b2 as u64;
                    if u1 >= bin_start && u1 < bin_end && u2 > u1 && u2 < bin_end {
                        let d = u2 - u1;
                        if d <= max_d && cnt_chunk[k].is_finite() && cnt_chunk[k] > 0.0 {
                            triplets.push((
                                (u1 - bin_start) as usize,
                                (u2 - bin_start) as usize,
                                cnt_chunk[k],
                            ));
                        }
                    }
                }
                cursor2 += chunk_len;
            }
            ChromMatrix::from_triplets(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                opts.max_dist_bins,
                triplets,
            )
        };

        // Load balancing weights (slice for this chromosome).
        let weight_path = format!("bins/{}", opts.weight_name);
        let bins = match grp.dataset(&weight_path) {
            Ok(ds_w) => {
                let attrs = ds_w.attrs().unwrap_or_default();
                let divisive = attrs
                    .get("divisive_weights")
                    .is_some_and(attr_is_truthy_pure);
                let ignore_diags = attrs
                    .get("ignore_diags")
                    .and_then(attr_as_usize_pure)
                    .unwrap_or(opts.default_ignore_diags);
                let raw_weights = ds_w.read_f64_region(&[bin_start], &[n_bins as u64])?;
                let loaded = BinMetadata::from_weights(raw_weights, divisive, ignore_diags);
                if !loaded.valid.iter().any(|&v| v) && matrix.nnz() > 0 && opts.balance_if_missing {
                    warn!(
                        chrom = %info.name,
                        weight = %opts.weight_name,
                        "Weight column has no finite positive weights; falling back to cis ICE balancing"
                    );
                    balance_ice(
                        &matrix,
                        IceConfig {
                            ignore_diags,
                            ..IceConfig::default()
                        },
                    )
                } else {
                    loaded
                }
            }
            Err(_) if opts.balance_if_missing => {
                info!(
                    chrom = %info.name,
                    weight = %opts.weight_name,
                    "Weight column absent; running cis ICE balancing"
                );
                balance_ice(
                    &matrix,
                    IceConfig {
                        ignore_diags: opts.default_ignore_diags,
                        ..IceConfig::default()
                    },
                )
            }
            Err(e) => return Err(IoError::Hdf5Pure(e)),
        };

        Ok(ChromData { matrix, bins })
    }

    #[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
    fn load_chrom_c(
        &self,
        info: &ChromInfo,
        opts: &CoolerLoadOptions,
    ) -> Result<ChromData, IoError> {
        let grp_path = if self.uri.group.is_empty() {
            "/"
        } else {
            self.uri.group.as_str()
        };
        let grp = self.file.group(grp_path)?;
        let n_bins = info.n_bins();
        if n_bins == 0 {
            let matrix = ChromMatrix::from_csr(
                info.name.clone(),
                info.length,
                self.resolution,
                0,
                opts.max_dist_bins,
                vec![0usize],
                Vec::new(),
                Vec::new(),
            );
            let bins = BinMetadata::from_weights(Vec::new(), false, opts.default_ignore_diags);
            return Ok(ChromData { matrix, bins });
        }
        let bin_start = info.bin_start;
        let bin_end = info.bin_end;

        let ds_off = grp.dataset("indexes/bin1_offset")?;
        let offsets: Vec<i64> = ds_off.read_slice_1d(bin_start..=bin_end)?.to_vec();
        if offsets.len() != n_bins + 1 || offsets[0] < 0 || offsets[n_bins] < offsets[0] {
            return Err(IoError::Malformed(format!(
                "Invalid indexes/bin1_offset for '{}': len={} (expected {}), range=[{:?}, {:?}]",
                info.name,
                offsets.len(),
                n_bins + 1,
                offsets.first(),
                offsets.last()
            )));
        }
        let pix_start = offsets[0] as usize;
        let pix_end = offsets[n_bins] as usize;
        let total_pix = pix_end.saturating_sub(pix_start);

        debug!(
            chrom = %info.name,
            n_bins,
            pix_start,
            pix_end,
            total_pix,
            max_dist_bins = opts.max_dist_bins,
            "Streaming chromosome pixels from Cooler via hdf5-c"
        );

        let ds_b1 = grp.dataset("pixels/bin1_id")?;
        let ds_b2 = grp.dataset("pixels/bin2_id")?;
        let ds_cnt = grp.dataset("pixels/count")?;

        // Stream directly into CSR arrays with linear growth steps (matching hdf5-pure).
        let init_cap = total_pix.min(CSR_GROW_STEP);
        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx: Vec<u32> = Vec::with_capacity(init_cap);
        let mut counts: Vec<f64> = Vec::with_capacity(init_cap);
        let mut is_sorted = true;
        let mut last_row: usize = 0;
        let mut last_col: u32 = 0;
        let mut has_prev = false;

        let mut cursor = pix_start;
        while cursor < pix_end {
            let end = (cursor + PIXEL_READ_CHUNK as usize).min(pix_end);
            let b1_chunk: Vec<i64> = ds_b1.read_slice_1d(cursor..end)?.to_vec();
            let b2_chunk: Vec<i64> = ds_b2.read_slice_1d(cursor..end)?.to_vec();
            let cnt_chunk: Vec<f64> = ds_cnt.read_slice_1d(cursor..end)?.to_vec();
            for k in 0..b1_chunk.len() {
                let raw_b1 = b1_chunk[k];
                let raw_b2 = b2_chunk[k];
                if raw_b1 < 0 || raw_b2 < 0 {
                    continue;
                }
                let u1 = raw_b1 as usize;
                let u2 = raw_b2 as usize;
                if u1 < bin_start || u1 >= bin_end || u2 <= u1 || u2 >= bin_end {
                    continue;
                }
                if u2 - u1 > opts.max_dist_bins {
                    continue;
                }
                let val = cnt_chunk[k];
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }

                let local_r = u1 - bin_start;
                let local_c = (u2 - bin_start) as u32;
                if has_prev
                    && (local_r < last_row || (local_r == last_row && local_c <= last_col))
                {
                    is_sorted = false;
                }
                has_prev = true;
                last_row = local_r;
                last_col = local_c;

                if col_idx.len() == col_idx.capacity() {
                    let rem_est = pix_end - cursor;
                    let step = rem_est.clamp(65_536, CSR_GROW_STEP);
                    col_idx.reserve_exact(step);
                    counts.reserve_exact(step);
                }

                row_ptr[local_r + 1] += 1;
                col_idx.push(local_c);
                counts.push(val);
            }
            cursor = end;
        }

        let matrix = if is_sorted {
            for r in 0..n_bins {
                row_ptr[r + 1] += row_ptr[r];
            }
            ChromMatrix::from_csr(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                opts.max_dist_bins,
                row_ptr,
                col_idx,
                counts,
            )
        } else {
            let est_cap = col_idx.len();
            drop(row_ptr);
            drop(col_idx);
            drop(counts);
            let mut triplets = Vec::with_capacity(est_cap);
            let mut cursor2 = pix_start;
            while cursor2 < pix_end {
                let end = (cursor2 + PIXEL_READ_CHUNK as usize).min(pix_end);
                let b1_chunk: Vec<i64> = ds_b1.read_slice_1d(cursor2..end)?.to_vec();
                let b2_chunk: Vec<i64> = ds_b2.read_slice_1d(cursor2..end)?.to_vec();
                let cnt_chunk: Vec<f64> = ds_cnt.read_slice_1d(cursor2..end)?.to_vec();
                for k in 0..b1_chunk.len() {
                    let raw_b1 = b1_chunk[k];
                    let raw_b2 = b2_chunk[k];
                    if raw_b1 < 0 || raw_b2 < 0 {
                        continue;
                    }
                    let u1 = raw_b1 as usize;
                    let u2 = raw_b2 as usize;
                    if u1 >= bin_start
                        && u1 < bin_end
                        && u2 > u1
                        && u2 < bin_end
                        && (u2 - u1) <= opts.max_dist_bins
                        && cnt_chunk[k].is_finite()
                        && cnt_chunk[k] > 0.0
                    {
                        triplets.push((u1 - bin_start, u2 - bin_start, cnt_chunk[k]));
                    }
                }
                cursor2 = end;
            }
            ChromMatrix::from_triplets(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                opts.max_dist_bins,
                triplets,
            )
        };

        let weight_path = format!("bins/{}", opts.weight_name);
        let bins = match grp.dataset(&weight_path) {
            Ok(ds_w) => {
                let raw_weights: Vec<f64> = ds_w.read_slice_1d(bin_start..bin_end)?.to_vec();
                let divisive = attr_is_truthy_c(&ds_w, "divisive_weights");
                let ignore_diags = attr_as_usize_c(&ds_w, "ignore_diags")
                    .unwrap_or(opts.default_ignore_diags);
                let loaded = BinMetadata::from_weights(raw_weights, divisive, ignore_diags);
                if !loaded.valid.iter().any(|&v| v) && matrix.nnz() > 0 && opts.balance_if_missing {
                    warn!(
                        chrom = %info.name,
                        weight = %opts.weight_name,
                        "Weight column has no finite positive weights; falling back to cis ICE balancing"
                    );
                    balance_ice(
                        &matrix,
                        IceConfig {
                            ignore_diags,
                            ..IceConfig::default()
                        },
                    )
                } else {
                    loaded
                }
            }
            Err(_) if opts.balance_if_missing => {
                info!(
                    chrom = %info.name,
                    weight = %opts.weight_name,
                    "Weight column absent; running cis ICE balancing"
                );
                balance_ice(
                    &matrix,
                    IceConfig {
                        ignore_diags: opts.default_ignore_diags,
                        ..IceConfig::default()
                    },
                )
            }
            Err(e) => return Err(IoError::Hdf5C(e)),
        };

        Ok(ChromData { matrix, bins })
    }
}

#[cfg(feature = "hdf5-pure")]
fn read_cooler_resolution_pure(
    grp: &hdf5_pure::Group,
    requested_res: Option<u64>,
) -> Result<u64, IoError> {
    let mut file_res = grp
        .attrs()
        .ok()
        .and_then(|attrs| attrs.get("bin-size").and_then(attr_as_u64_pure))
        .filter(|&v| v > 0);

    if file_res.is_none()
        && let (Ok(ds_start), Ok(ds_end)) = (grp.dataset("bins/start"), grp.dataset("bins/end"))
        && let (Ok(starts), Ok(ends)) = (
            ds_start.read_i64_region(&[0], &[1]),
            ds_end.read_i64_region(&[0], &[1]),
        )
        && !starts.is_empty()
        && !ends.is_empty()
        && ends[0] > starts[0]
    {
        file_res = Some((ends[0] - starts[0]) as u64);
    }

    match (file_res, requested_res) {
        (Some(actual), Some(req)) if actual != req => Err(IoError::InvalidCoolerUri(format!(
            "Requested resolution {req} bp disagrees with Cooler bin-size {actual} bp"
        ))),
        (Some(actual), _) => Ok(actual),
        (None, Some(req)) if req > 0 => Ok(req),
        _ => Err(IoError::InvalidCoolerUri(
            "Could not determine bin-size from Cooler metadata".into(),
        )),
    }
}

#[cfg(feature = "hdf5-pure")]
fn read_cooler_chroms_pure(grp: &hdf5_pure::Group) -> Result<Vec<ChromInfo>, IoError> {
    let names = grp.dataset("chroms/name")?.read_string()?;
    let lengths = grp.dataset("chroms/length")?.read_i64()?;
    let offsets = grp.dataset("indexes/chrom_offset")?.read_i64()?;

    if names.len() != lengths.len() || offsets.len() != names.len() + 1 {
        return Err(IoError::Malformed(format!(
            "Cooler chrom metadata length mismatch: names={}, lengths={}, chrom_offset={}",
            names.len(),
            lengths.len(),
            offsets.len()
        )));
    }

    let mut out = Vec::with_capacity(names.len());
    for i in 0..names.len() {
        let clean_name = names[i].trim_end_matches('\0').to_string();
        if offsets[i] < 0 || offsets[i + 1] < offsets[i] {
            return Err(IoError::Malformed(format!(
                "Invalid chrom_offset for '{}': [{}, {})",
                clean_name,
                offsets[i],
                offsets[i + 1]
            )));
        }
        out.push(ChromInfo {
            name: clean_name,
            length: lengths[i].max(0) as u64,
            bin_start: offsets[i] as usize,
            bin_end: offsets[i + 1] as usize,
        });
    }
    Ok(out)
}

#[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
fn read_cooler_resolution_c(
    grp: &hdf5_metno::Group,
    requested_res: Option<u64>,
) -> Result<u64, IoError> {
    let mut file_res = grp
        .attr("bin-size")
        .ok()
        .and_then(|a| {
            a.read_scalar::<i64>()
                .ok()
                .and_then(|v| u64::try_from(v).ok())
                .or_else(|| a.read_scalar::<u64>().ok())
        })
        .filter(|&v| v > 0);

    if file_res.is_none()
        && let (Ok(ds_start), Ok(ds_end)) = (grp.dataset("bins/start"), grp.dataset("bins/end"))
        && let (Ok(starts), Ok(ends)) = (
            ds_start.read_slice_1d::<i64, _>(0..1),
            ds_end.read_slice_1d::<i64, _>(0..1),
        )
        && !starts.is_empty()
        && !ends.is_empty()
        && ends[0] > starts[0]
    {
        file_res = Some((ends[0] - starts[0]) as u64);
    }

    match (file_res, requested_res) {
        (Some(actual), Some(req)) if actual != req => Err(IoError::InvalidCoolerUri(format!(
            "Requested resolution {req} bp disagrees with Cooler bin-size {actual} bp"
        ))),
        (Some(actual), _) => Ok(actual),
        (None, Some(req)) if req > 0 => Ok(req),
        _ => Err(IoError::InvalidCoolerUri(
            "Could not determine bin-size from Cooler metadata".into(),
        )),
    }
}

#[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
fn read_cooler_chrom_names_c(ds: &hdf5_metno::Dataset) -> Result<Vec<String>, IoError> {
    use hdf5_metno::types::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode};
    if let Ok(v) = ds.read_1d::<VarLenUnicode>() {
        return Ok(v
            .into_iter()
            .map(|s| s.as_str().trim_end_matches('\0').to_string())
            .collect());
    }
    if let Ok(v) = ds.read_1d::<VarLenAscii>() {
        return Ok(v
            .into_iter()
            .map(|s| s.as_str().trim_end_matches('\0').to_string())
            .collect());
    }
    if let Ok(v) = ds.read_1d::<FixedUnicode<64>>() {
        return Ok(v
            .into_iter()
            .map(|s| s.as_str().trim_end_matches('\0').to_string())
            .collect());
    }
    if let Ok(v) = ds.read_1d::<FixedAscii<64>>() {
        return Ok(v
            .into_iter()
            .map(|s| s.as_str().trim_end_matches('\0').to_string())
            .collect());
    }
    if let Ok(v) = ds.read_1d::<FixedUnicode<256>>() {
        return Ok(v
            .into_iter()
            .map(|s| s.as_str().trim_end_matches('\0').to_string())
            .collect());
    }
    let v = ds.read_1d::<FixedAscii<256>>()?;
    Ok(v.into_iter()
        .map(|s| s.as_str().trim_end_matches('\0').to_string())
        .collect())
}

#[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
fn read_cooler_chroms_c(grp: &hdf5_metno::Group) -> Result<Vec<ChromInfo>, IoError> {
    let names = read_cooler_chrom_names_c(&grp.dataset("chroms/name")?)?;
    let lengths: Vec<i64> = grp.dataset("chroms/length")?.read_1d()?.to_vec();
    let offsets: Vec<i64> = grp.dataset("indexes/chrom_offset")?.read_1d()?.to_vec();

    if names.len() != lengths.len() || offsets.len() != names.len() + 1 {
        return Err(IoError::Malformed(format!(
            "Cooler chrom metadata length mismatch: names={}, lengths={}, chrom_offset={}",
            names.len(),
            lengths.len(),
            offsets.len()
        )));
    }

    let mut out = Vec::with_capacity(names.len());
    for (i, clean_name) in names.into_iter().enumerate() {
        if offsets[i] < 0 || offsets[i + 1] < offsets[i] {
            return Err(IoError::Malformed(format!(
                "Invalid chrom_offset for '{}': [{}, {})",
                clean_name,
                offsets[i],
                offsets[i + 1]
            )));
        }
        out.push(ChromInfo {
            name: clean_name,
            length: lengths[i].max(0) as u64,
            bin_start: offsets[i] as usize,
            bin_end: offsets[i + 1] as usize,
        });
    }
    Ok(out)
}

#[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
fn attr_as_usize_c(ds: &hdf5_metno::Dataset, name: &str) -> Option<usize> {
    let attr = ds.attr(name).ok()?;
    attr.read_scalar::<i64>()
        .ok()
        .and_then(|v| usize::try_from(v).ok())
        .or_else(|| {
            attr.read_scalar::<u64>()
                .ok()
                .and_then(|v| usize::try_from(v).ok())
        })
}

#[cfg(all(feature = "hdf5-c", not(feature = "hdf5-pure")))]
fn attr_is_truthy_c(ds: &hdf5_metno::Dataset, name: &str) -> bool {
    let Ok(attr) = ds.attr(name) else {
        return false;
    };
    if let Ok(b) = attr.read_scalar::<bool>() {
        return b;
    }
    if let Ok(v) = attr.read_scalar::<i64>() {
        return v != 0;
    }
    if let Ok(v) = attr.read_scalar::<u64>() {
        return v != 0;
    }
    use hdf5_metno::types::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode};
    let s = attr
        .read_scalar::<VarLenUnicode>()
        .map(|x| x.as_str().to_string())
        .or_else(|_| {
            attr.read_scalar::<VarLenAscii>()
                .map(|x| x.as_str().to_string())
        })
        .or_else(|_| {
            attr.read_scalar::<FixedUnicode<32>>()
                .map(|x| x.as_str().to_string())
        })
        .or_else(|_| {
            attr.read_scalar::<FixedAscii<32>>()
                .map(|x| x.as_str().to_string())
        });
    if let Ok(s) = s {
        return matches!(
            s.trim_end_matches('\0').trim().to_ascii_lowercase().as_str(),
            "true" | "1" | "yes"
        );
    }
    false
}

#[cfg(feature = "hdf5-pure")]
fn attr_as_u64_pure(val: &hdf5_pure::AttrValue) -> Option<u64> {
    use hdf5_pure::AttrValue;
    match *val {
        AttrValue::U8(v) => Some(u64::from(v)),
        AttrValue::U16(v) => Some(u64::from(v)),
        AttrValue::U32(v) => Some(u64::from(v)),
        AttrValue::U64(v) => Some(v),
        AttrValue::I8(v) => u64::try_from(v).ok(),
        AttrValue::I16(v) => u64::try_from(v).ok(),
        AttrValue::I32(v) => u64::try_from(v).ok(),
        AttrValue::I64(v) => u64::try_from(v).ok(),
        _ => None,
    }
}

#[cfg(feature = "hdf5-pure")]
fn attr_as_usize_pure(val: &hdf5_pure::AttrValue) -> Option<usize> {
    attr_as_u64_pure(val).and_then(|v| usize::try_from(v).ok())
}

#[cfg(feature = "hdf5-pure")]
fn attr_is_truthy_pure(val: &hdf5_pure::AttrValue) -> bool {
    if let Some(n) = attr_as_u64_pure(val) {
        return n != 0;
    }
    match val {
        hdf5_pure::AttrValue::String(s) | hdf5_pure::AttrValue::AsciiString(s) => {
            matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
        }
        _ => false,
    }
}

/// Options for streaming a 4DN `.pairs` or `.pairs.gz` file into per-chromosome banded matrices.
#[derive(Debug, Clone)]
pub struct PairsLoadOptions {
    pub resolution: u64,
    pub max_dist_bins: usize,
    /// Optional subset of chromosomes to retain (empty = all chromosomes).
    pub chrom_filter: Vec<String>,
    /// Optional explicit chromosome sizes (overridden or supplemented by `#chromsize:` header lines).
    pub chrom_sizes: HashMap<String, u64>,
    pub ice: IceConfig,
}

/// Read chromosome sizes from a standard two-column tab-separated `.chrom.sizes` file.
pub fn read_chrom_sizes(path: &Path) -> Result<HashMap<String, u64>, IoError> {
    let f = StdFile::open(path)?;
    let reader = BufReader::new(f);
    let mut map = HashMap::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        if let (Some(chr), Some(len_str)) = (parts.next(), parts.next())
            && let Ok(len) = len_str.parse::<u64>()
        {
            map.insert(chr.to_string(), len);
        }
    }
    Ok(map)
}

/// Stream a 4DN `.pairs` or `.pairs.gz` contact file directly into per-chromosome
/// banded sparse CSR matrices and ICE balancing weights.
///
/// Standard 4DN columns are: `readID chr1 pos1 chr2 pos2 strand1 strand2 ...`
/// (1-based genomic coordinates; `#columns:` header is respected if present).
pub fn load_pairs_file(path: &Path, opts: &PairsLoadOptions) -> Result<Vec<ChromData>, IoError> {
    let file = StdFile::open(path)?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));

    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::with_capacity(
            1 << 20,
            MultiGzDecoder::new(file),
        ))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, file))
    };

    let mut chrom_sizes = opts.chrom_sizes.clone();
    let mut header_chrom_order: Vec<String> = Vec::new();
    let mut data_chrom_order: Vec<String> = Vec::new();
    let mut col_chr1 = 1usize;
    let mut col_pos1 = 2usize;
    let mut col_chr2 = 3usize;
    let mut col_pos2 = 4usize;

    let filter_set: Option<std::collections::HashSet<&str>> = if opts.chrom_filter.is_empty() {
        None
    } else {
        Some(opts.chrom_filter.iter().map(String::as_str).collect())
    };

    // On-the-fly per-chromosome cis pixel aggregation (bounded by distinct pixels, not raw reads).
    let mut counts_by_chrom: HashMap<String, HashMap<(u32, u32), u32>> = HashMap::new();
    let mut max_pos_by_chrom: HashMap<String, u64> = HashMap::new();

    let res = opts.resolution;
    if res == 0 {
        return Err(IoError::Malformed("resolution must be > 0".into()));
    }

    let mut line_buf = String::new();
    while reader.read_line(&mut line_buf)? > 0 {
        let line = line_buf.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            line_buf.clear();
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            if let Some(cs) = rest.strip_prefix("chromsize:") {
                let mut parts = cs.split_whitespace();
                if let (Some(chr), Some(len_s)) = (parts.next(), parts.next())
                    && let Ok(len) = len_s.parse::<u64>()
                {
                    if !header_chrom_order.iter().any(|x| x == chr) {
                        header_chrom_order.push(chr.to_string());
                    }
                    chrom_sizes.insert(chr.to_string(), len);
                }
            } else if let Some(cols) = rest.strip_prefix("columns:") {
                for (idx, name) in cols.split_whitespace().enumerate() {
                    match name {
                        "chr1" | "chrom1" => col_chr1 = idx,
                        "pos1" => col_pos1 = idx,
                        "chr2" | "chrom2" => col_chr2 = idx,
                        "pos2" => col_pos2 = idx,
                        _ => {}
                    }
                }
            }
            line_buf.clear();
            continue;
        }

        let max_col = col_chr1.max(col_pos1).max(col_chr2).max(col_pos2);
        let mut fields = line.split('\t');
        let mut c1 = "";
        let mut p1_s = "";
        let mut c2 = "";
        let mut p2_s = "";
        let mut ok = true;
        for idx in 0..=max_col {
            let Some(tok) = fields.next() else {
                ok = false;
                break;
            };
            if idx == col_chr1 {
                c1 = tok;
            } else if idx == col_pos1 {
                p1_s = tok;
            } else if idx == col_chr2 {
                c2 = tok;
            } else if idx == col_pos2 {
                p2_s = tok;
            }
        }
        if !ok || c1 != c2 {
            line_buf.clear();
            continue;
        }
        if let Some(ref allow) = filter_set
            && !allow.contains(c1)
        {
            line_buf.clear();
            continue;
        }
        let Ok(p1) = p1_s.parse::<u64>() else {
            line_buf.clear();
            continue;
        };
        let Ok(p2) = p2_s.parse::<u64>() else {
            line_buf.clear();
            continue;
        };
        // 4DN pairs are 1-based; convert cleanly to 0-based bin index.
        let b1 = (p1.saturating_sub(1) / res) as usize;
        let b2 = (p2.saturating_sub(1) / res) as usize;
        if b1 == b2 {
            line_buf.clear();
            continue;
        }
        let (i, j) = if b1 < b2 { (b1, b2) } else { (b2, b1) };
        if j - i > opts.max_dist_bins {
            line_buf.clear();
            continue;
        }
        let (Ok(i_u32), Ok(j_u32)) = (u32::try_from(i), u32::try_from(j)) else {
            line_buf.clear();
            continue;
        };

        let max_p = p1.max(p2);
        if let Some(m) = max_pos_by_chrom.get_mut(c1) {
            if max_p > *m {
                *m = max_p;
            }
        } else {
            max_pos_by_chrom.insert(c1.to_string(), max_p);
        }

        if let Some(pixel_map) = counts_by_chrom.get_mut(c1) {
            let entry = pixel_map.entry((i_u32, j_u32)).or_insert(0);
            *entry = entry.saturating_add(1);
        } else {
            data_chrom_order.push(c1.to_string());
            let mut pixel_map = HashMap::new();
            pixel_map.insert((i_u32, j_u32), 1u32);
            counts_by_chrom.insert(c1.to_string(), pixel_map);
        }

        line_buf.clear();
    }

    // Deterministic chromosome ordering:
    // 1. `#chromsize:` header order first
    // 2. remaining `opts.chrom_sizes` keys in lexicographically sorted order
    // 3. any data-only chromosomes not in headers or `opts.chrom_sizes`, in first-seen order
    let mut chrom_order = header_chrom_order;
    let mut extra_chroms: Vec<&String> = opts
        .chrom_sizes
        .keys()
        .filter(|chr| !chrom_order.iter().any(|x| x == *chr))
        .collect();
    extra_chroms.sort();
    for chr in extra_chroms {
        chrom_order.push(chr.clone());
    }
    for chr in data_chrom_order {
        if !chrom_order.iter().any(|x| x == &chr) {
            chrom_order.push(chr);
        }
    }

    let mut results = Vec::new();
    for chrom in chrom_order {
        if let Some(ref allow) = filter_set
            && !allow.contains(chrom.as_str())
        {
            continue;
        }
        let Some(pixel_map) = counts_by_chrom.remove(&chrom) else {
            continue;
        };
        let len_bp = chrom_sizes
            .get(&chrom)
            .copied()
            .or_else(|| max_pos_by_chrom.get(&chrom).copied())
            .unwrap_or(0);
        if len_bp == 0 {
            continue;
        }
        let n_bins = len_bp.div_ceil(res) as usize;
        let trips = pixel_map
            .into_iter()
            .map(|((i, j), cnt)| (i as usize, j as usize, f64::from(cnt)));
        let matrix = ChromMatrix::from_triplets(
            chrom,
            len_bp,
            res,
            n_bins,
            opts.max_dist_bins,
            trips,
        );
        let bins = balance_ice(&matrix, opts.ice);
        results.push(ChromData { matrix, bins });
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn pairs_gz_roundtrip_loads_and_balances() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.pairs.gz");
        {
            let f = StdFile::create(&path).unwrap();
            let mut gz = GzEncoder::new(f, Compression::default());
            writeln!(gz, "## pairs format v1.0").unwrap();
            writeln!(gz, "#chromsize: chr1 100000").unwrap();
            writeln!(gz, "#columns: readID chr1 pos1 chr2 pos2 strand1 strand2").unwrap();
            // Create dense enough contacts across 10 bins (10kb) so ICE succeeds.
            let mut id = 0usize;
            for i in 0..10u64 {
                for j in (i + 1)..10u64 {
                    for _ in 0..5 {
                        id += 1;
                        writeln!(
                            gz,
                            "r{id}\tchr1\t{}\tchr1\t{}\t+\t-",
                            i * 10_000 + 500,
                            j * 10_000 + 500
                        )
                        .unwrap();
                    }
                }
            }
            gz.finish().unwrap();
        }

        let opts = PairsLoadOptions {
            resolution: 10_000,
            max_dist_bins: 10,
            chrom_filter: vec![],
            chrom_sizes: HashMap::new(),
            ice: IceConfig {
                min_nnz: 1,
                ignore_diags: 1,
                ..IceConfig::default()
            },
        };
        let chroms = load_pairs_file(&path, &opts).unwrap();
        assert_eq!(chroms.len(), 1);
        assert_eq!(chroms[0].matrix.chrom, "chr1");
        assert_eq!(chroms[0].matrix.n_bins, 10);
        assert_eq!(chroms[0].matrix.get(0, 1), 5.0);
        assert!(chroms[0].bins.valid.iter().all(|&v| v));
    }

    #[test]
    fn cooler_uri_parse_variants() {
        let u1 = CoolerUri::parse("/tmp/test.mcool::/resolutions/10000/", None).unwrap();
        assert_eq!(u1.path, PathBuf::from("/tmp/test.mcool"));
        assert_eq!(u1.group, "resolutions/10000");

        let u2 = CoolerUri::parse("/tmp/test.mcool", Some(5000)).unwrap();
        assert_eq!(u2.path, PathBuf::from("/tmp/test.mcool"));
        assert_eq!(u2.group, "resolutions/5000");

        let u3 = CoolerUri::parse("/tmp/single.cool", None).unwrap();
        assert_eq!(u3.path, PathBuf::from("/tmp/single.cool"));
        assert!(u3.group.is_empty());

        assert!(CoolerUri::parse("/tmp/test.mcool", Some(0)).is_err());
    }

    #[test]
    fn pairs_on_the_fly_aggregation_and_deterministic_chrom_sizes_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi_chrom.pairs");
        {
            let mut f = StdFile::create(&path).unwrap();
            writeln!(f, "## pairs format v1.0").unwrap();
            writeln!(f, "#columns: readID chr1 pos1 chr2 pos2 strand1 strand2").unwrap();
            // Intentionally write chromosomes in unsorted order (chrC, chrA, chrB) with
            // duplicate reads at the same pixel (including reversed orientations) + out-of-band reads.
            for rep in 0..7 {
                writeln!(f, "rC{rep}\tchrC\t500\tchrC\t20500\t+\t-").unwrap();
                writeln!(f, "rA{rep}\tchrA\t20500\tchrA\t500\t+\t-").unwrap();
                writeln!(f, "rB{rep}\tchrB\t10500\tchrB\t30500\t+\t-").unwrap();
            }
            // Additional reversed reads on chrC (0, 2) -> total count must equal 10.
            for rep in 0..3 {
                writeln!(f, "rCrev{rep}\tchrC\t25000\tchrC\t1000\t-\t+").unwrap();
            }
            // Out-of-band read on chrC (d = 5 > max_dist_bins = 3) -> must be ignored.
            writeln!(f, "rCfar\tchrC\t500\tchrC\t50500\t+\t-").unwrap();
        }

        let mut chrom_sizes = HashMap::new();
        chrom_sizes.insert("chrC".to_string(), 60_000);
        chrom_sizes.insert("chrB".to_string(), 60_000);
        chrom_sizes.insert("chrA".to_string(), 60_000);

        let opts = PairsLoadOptions {
            resolution: 10_000,
            max_dist_bins: 3,
            chrom_filter: vec![],
            chrom_sizes,
            ice: IceConfig {
                min_nnz: 1,
                ignore_diags: 1,
                ..IceConfig::default()
            },
        };

        let chroms = load_pairs_file(&path, &opts).unwrap();
        let names: Vec<&str> = chroms.iter().map(|c| c.matrix.chrom.as_str()).collect();
        // No `#chromsize:` header -> must follow deterministic sorted `opts.chrom_sizes` order!
        assert_eq!(names, vec!["chrA", "chrB", "chrC"]);
        assert_eq!(chroms[0].matrix.get(0, 2), 7.0);
        assert_eq!(chroms[1].matrix.get(1, 3), 7.0);
        assert_eq!(chroms[2].matrix.get(0, 2), 10.0);
        assert_eq!(chroms[2].matrix.get(0, 5), 0.0);
    }
}
