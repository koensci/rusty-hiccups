//! Sparse upper-triangular banded CSR contact storage and bin metadata.
//!
//! Designed strictly with a zero-dense-matrix policy: only nonzero cis contacts
//! within `1 <= j - i <= max_dist_bins` are retained per chromosome, decoupled
//! from balancing weights (`BinMetadata`) so alternative callers can reuse the
//! exact same contact slab.

use std::fmt;

/// Per-chromosome bin balancing weights and O(1) validity queries.
#[derive(Debug, Clone)]
pub struct BinMetadata {
    /// Multiplicative Cooler balancing weights (`balanced = raw * w[i] * w[j]`).
    /// Invalid / masked bins store `0.0`.
    pub weights: Vec<f64>,
    /// Inverse weights (`1.0 / w[i]`) for valid bins, `0.0` for invalid bins.
    pub inv_weights: Vec<f64>,
    /// `true` iff bin `i` is valid (`weight.is_finite() && weight > 0.0`).
    pub valid: Vec<bool>,
    /// Prefix sum of invalid bins (`bad_prefix.len() == n_bins + 1`).
    /// Number of invalid bins in `[lo, hi]` inclusive is `bad_prefix[hi + 1] - bad_prefix[lo]`.
    pub bad_prefix: Vec<u32>,
    /// Number of near-diagonal offsets ignored during balancing (typically 2: d = 0, 1).
    pub ignore_diags: usize,
}

impl BinMetadata {
    /// Construct bin metadata from Cooler weights.
    ///
    /// If `divisive_weights` is true (e.g. legacy KR vectors stored as divisors),
    /// weights are inverted into multiplicative Cooler convention (`balanced = raw * w_i * w_j`).
    pub fn from_weights(raw_weights: Vec<f64>, divisive_weights: bool, ignore_diags: usize) -> Self {
        let n = raw_weights.len();
        let mut weights = Vec::with_capacity(n);
        let mut inv_weights = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);
        let mut bad_prefix = Vec::with_capacity(n + 1);
        bad_prefix.push(0u32);
        let mut bad_count = 0u32;

        for w_raw in raw_weights {
            let is_ok = w_raw.is_finite() && w_raw > 0.0;
            if is_ok {
                let w = if divisive_weights { 1.0 / w_raw } else { w_raw };
                let inv = if divisive_weights { w_raw } else { 1.0 / w_raw };
                weights.push(w);
                inv_weights.push(inv);
                valid.push(true);
            } else {
                weights.push(0.0);
                inv_weights.push(0.0);
                valid.push(false);
                bad_count += 1;
            }
            bad_prefix.push(bad_count);
        }

        Self {
            weights,
            inv_weights,
            valid,
            bad_prefix,
            ignore_diags,
        }
    }

    /// Number of genomic bins on this chromosome.
    #[inline]
    pub fn len(&self) -> usize {
        self.valid.len()
    }

    /// Returns `true` if the chromosome has zero bins.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.valid.is_empty()
    }

    /// Returns `true` iff `[lo, hi]` (inclusive) lies completely inside `0..n_bins`
    /// and contains zero invalid/masked bins.
    #[inline]
    pub fn is_window_clean(&self, lo: isize, hi: isize) -> bool {
        if lo < 0 || hi < lo {
            return false;
        }
        let lo_u = lo as usize;
        let hi_u = hi as usize;
        if hi_u >= self.valid.len() {
            return false;
        }
        self.bad_prefix[hi_u + 1] == self.bad_prefix[lo_u]
    }

    /// Count of invalid bins inside `[lo, hi]` inclusive (clamped to `0..n_bins`).
    #[inline]
    pub fn bad_count_in(&self, lo: usize, hi: usize) -> u32 {
        if lo > hi || lo >= self.valid.len() {
            return 0;
        }
        let hi_clamped = hi.min(self.valid.len() - 1);
        self.bad_prefix[hi_clamped + 1] - self.bad_prefix[lo]
    }

    /// Returns a boolean mask marking bins within `±radius` of any invalid/gap bin.
    pub fn gap_vicinity_mask(&self, radius: usize) -> Vec<bool> {
        let n = self.valid.len();
        let mut bad = vec![false; n];
        for (i, slot) in bad.iter_mut().enumerate() {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(n.saturating_sub(1));
            if self.bad_prefix[hi + 1] > self.bad_prefix[lo] {
                *slot = true;
            }
        }
        bad
    }
}

/// Sparse upper-triangular banded CSR contact matrix for a single chromosome.
///
/// Stores only raw nonzero cis contacts `(i, j)` with `1 <= j - i <= max_dist_bins`,
/// sorted by ascending `j` within each row `i`.
#[derive(Clone)]
pub struct ChromMatrix {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub resolution: u64,
    pub n_bins: usize,
    pub max_dist_bins: usize,
    /// CSR row offsets, length `n_bins + 1`.
    pub row_ptr: Vec<usize>,
    /// Column bin indices (`u32` supports chromosomes up to 4B bins), strictly `> row`.
    pub col_idx: Vec<u32>,
    /// Raw contact counts corresponding to each `(row, col_idx)` entry.
    pub counts: Vec<f64>,
}

impl fmt::Debug for ChromMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChromMatrix")
            .field("chrom", &self.chrom)
            .field("n_bins", &self.n_bins)
            .field("resolution", &self.resolution)
            .field("max_dist_bins", &self.max_dist_bins)
            .field("nnz", &self.col_idx.len())
            .finish()
    }
}

impl ChromMatrix {
    /// Construct a `ChromMatrix` from pre-built CSR arrays.
    ///
    /// # Panics
    /// Panics if CSR invariants (`row_ptr.len() == n_bins + 1`, `col_idx.len() == counts.len()`)
    /// are violated.
    #[allow(clippy::too_many_arguments)]
    pub fn from_csr(
        chrom: String,
        chrom_len_bp: u64,
        resolution: u64,
        n_bins: usize,
        max_dist_bins: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<u32>,
        counts: Vec<f64>,
    ) -> Self {
        assert_eq!(row_ptr.len(), n_bins + 1, "CSR row_ptr length mismatch");
        assert_eq!(
            col_idx.len(),
            counts.len(),
            "CSR col_idx/counts length mismatch"
        );
        assert_eq!(
            *row_ptr.last().unwrap_or(&0),
            col_idx.len(),
            "CSR final row_ptr must equal nnz"
        );
        Self {
            chrom,
            chrom_len_bp,
            resolution,
            n_bins,
            max_dist_bins,
            row_ptr,
            col_idx,
            counts,
        }
    }

    /// Construct a banded CSR matrix from unsorted `(i, j, count)` triplets.
    ///
    /// Automatically folds `(i, j)` to upper triangle (`i < j`), sums duplicates,
    /// and discards entries with `j == i`, `j - i > max_dist_bins`, `count <= 0`,
    /// or out-of-bounds indices.
    pub fn from_triplets(
        chrom: String,
        chrom_len_bp: u64,
        resolution: u64,
        n_bins: usize,
        max_dist_bins: usize,
        triplets: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Self {
        let mut entries: Vec<(u32, u32, f64)> = Vec::new();
        for (a, b, c) in triplets {
            if !c.is_finite() || c <= 0.0 || a >= n_bins || b >= n_bins || a == b {
                continue;
            }
            let (i, j) = if a < b { (a, b) } else { (b, a) };
            if j - i <= max_dist_bins {
                entries.push((i as u32, j as u32, c));
            }
        }

        entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx = Vec::with_capacity(entries.len());
        let mut counts = Vec::with_capacity(entries.len());

        let mut idx = 0usize;
        while idx < entries.len() {
            let (i, j, mut sum) = entries[idx];
            idx += 1;
            while idx < entries.len() && entries[idx].0 == i && entries[idx].1 == j {
                sum += entries[idx].2;
                idx += 1;
            }
            if sum > 0.0 {
                row_ptr[i as usize + 1] += 1;
                col_idx.push(j);
                counts.push(sum);
            }
        }

        for r in 0..n_bins {
            row_ptr[r + 1] += row_ptr[r];
        }

        Self::from_csr(
            chrom,
            chrom_len_bp,
            resolution,
            n_bins,
            max_dist_bins,
            row_ptr,
            col_idx,
            counts,
        )
    }

    /// Number of stored nonzero upper-triangular pixels.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Column indices and raw counts for row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let start = self.row_ptr[i];
        let end = self.row_ptr[i + 1];
        (&self.col_idx[start..end], &self.counts[start..end])
    }

    /// Look up raw count at `(i, j)` with `i < j`. Returns `0.0` if absent.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i >= j || j >= self.n_bins || j - i > self.max_dist_bins {
            return 0.0;
        }
        let (cols, vals) = self.row(i);
        match cols.binary_search(&(j as u32)) {
            Ok(pos) => vals[pos],
            Err(_) => 0.0,
        }
    }

    /// Approximate heap memory footprint of the sparse CSR arrays in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.row_ptr.len() * size_of::<usize>()
            + self.col_idx.len() * size_of::<u32>()
            + self.counts.len() * size_of::<f64>()
    }
}

/// Combined per-chromosome sparse contacts and bin metadata.
#[derive(Debug, Clone)]
pub struct ChromData {
    pub matrix: ChromMatrix,
    pub bins: BinMetadata,
}
