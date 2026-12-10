# rusty-hiccups

Pure-Rust, CPU-only, ultra-fast, low-memory chromatin loop caller implementing the **standard 4-kernel Juicer HiCCUPS** algorithm (`Donut`, `Lower-Left`, `Horizontal`, `Vertical` + logarithmic λ-chunked Poisson BH-FDR + centroid clustering) directly on `.mcool`/`.cool` and `.pairs`/`.pairs.gz`.

## Architecture

- **`crates/rusty-hiccups-core`** (100% safe Rust, `#![forbid(unsafe_code)]`):
  - `matrix`: Sparse upper-triangular banded CSR per chromosome (`1 <= j - i <= max_dist_bins`), decoupled from `BinMetadata` (`weight`, `valid`, O(1) bad-bin prefix queries).
  - `io`: Streaming pure-Rust HDF5 `.mcool`/`.cool` reader (`hdf5-pure`, `File::open_streaming` + cached dataset handles + bounded hyperslab chunk reads, optional `hdf5-c` feature flag via `hdf5-metno`) and zero-dependency streaming 4DN `.pairs` / `.pairs.gz` reader with cis ICE balancing.
  - `expected`: Bitset-accelerated exact cis-diagonal expected curve $E(d)$ matching Cooler / `cooltools.expected_cis`.
  - `kernels`: Slab-partitioned rolling 2D double-double summed-area table (`~1–3 MB` L2-resident scratch per thread, zero floating-point cancellation) for `bS`, paired with an O(1) clean-window 1D lookup + exact gap-masked fallback (`--max-nans-tolerated`, default `1`) for `bE`.
  - `stats`: Direct Lanczos `ln_gamma` + regularized incomplete gamma `poisson_sf` (accurate down to `~1e-308`, no `1 - cdf` underflow) and exact streaming histogram λ-chunked Benjamini–Hochberg FDR (`O(distinct_obs)` memory instead of materializing all candidate pixels).
  - `cluster` & `caller`: Deterministic Juicer centroid radius clustering with bounded expansion (`--max-cluster-radius`, default `2 * radius_bp` to prevent snowballing on dense rearranged/pericentromeric blocks), post-clustering fold/singleton filtering, and BEDPE output.
- **`crates/rusty-hiccups-cli`** (`#![forbid(unsafe_code)]`):
  - Thin `clap` CLI processing one chromosome at a time while saturating all `-t` Rayon threads across intra-chromosome slabs and λ-chunks with 100% bit-for-bit determinism.

## Install & Usage

```bash
# Install from crates.io
cargo install rusty-hiccups

# Or build from source
cargo build --release --bin rusty-hiccups

# Call loops on a 10 kb .mcool resolution
rusty-hiccups input.mcool::resolutions/10000 -t 8 -v -o loops_10kb.bedpe

# Call loops on a single-resolution .cool with a custom weight column
rusty-hiccups sample.1kb.cool --weight-name obj_weight -t 8 -o loops_1kb.bedpe

# Call loops at 1 kb on a single chromosome with custom (p, w) and cluster cap
rusty-hiccups input.mcool -r 1000 -c chr2 --pw 4 --ww 7 --max-cluster-radius 16000 -t 8 -o loops_1kb.bedpe

# Call loops directly from a 4DN .pairs.gz contact file (bins + ICE balances automatically)
rusty-hiccups contacts.pairs.gz -r 5000 -t 8 -o loops_5kb.bedpe
```

## Benchmarks (Apple Silicon, `-t 8`)

### `HFF_MicroC.mcool` (`chr2`, 242 Mb)

| Resolution | Caller | Wall Time | Peak RSS | Loops | Parity vs `cooltools dots` |
|---|---|---:|---:|---:|---|
| 10 kb | **`rusty-hiccups`** | **0.79 s** | **498 MB** | 2,134 | **95.3% / 96.5%** (±20 kb, Jaccard **0.921**); **2,000 exact pixel matches** |
| 10 kb | `cooltools` 0.7.1 (`expected-cis` + `dots`) | 11.62 s | 3.40 GB | 2,118 | Reference |
| 1 kb (40.3M px) | **`rusty-hiccups`** | **3.10 s** | **1.34 GB** | 1,550 | **37.7× faster**, **2.6× less peak RAM** |
| 1 kb (40.3M px) | `cooltools` 0.7.1 (`expected-cis` + `dots`) | 116.97 s | 3.52 GB | 1,593 | Reference |

Across all 2,000 exact-matched 10 kb `chr2` loops between `rusty-hiccups` and `cooltools dots`, all 4 local expected backgrounds (`Donut`, `Lower-Left`, `Horizontal`, `Vertical`) correlate at **Pearson $r = 1.000000000000$**, and all 4 $-\log_{10}(q)$ values correlate at **Pearson $r \ge 0.9999998$**. Output is 100% bit-for-bit identical across `-t 1` and `-t 8`.

### Whole-Genome Human Micro-C (ENCODE A673, 1.68B contacts, 24 chroms)

| Resolution | Caller | Wall Time | Peak RSS | Loops | Notes |
|---|---|---:|---:|---:|---|
| 10 kb | **`rusty-hiccups`** | **13.05 s** | **1.53 GB** | 40,552 | **8.3× faster**, **2.8× less RAM**; max cluster radius `20 kb` |
| 10 kb | `cooltools` 0.7.1 (`expected-cis` + `dots`) | 107.96 s | 4.29 GB | 38,308 | Reference |
| 5 kb | **`rusty-hiccups`** | **18.71 s** | **2.58 GB** | 41,610 | **16.3× faster**, **1.9× less RAM**; **34,410 exact pixel matches** (93.4% recall ±20 kb, Jaccard **0.811**) |
| 5 kb | `cooltools` 0.7.1 (`expected-cis` + `dots`) | 304.42 s | 4.80 GB | 38,782 | Reference (`13.1 s` expected + `289.8 s` dots) |
| 1 kb | **`rusty-hiccups`** | **28.44 s** | **3.59 GB** | 43,648 | `chr1` in **3.03 s** (`1.92 s` I/O + `1.11 s` compute) |
| 1 kb | `cooltools` 0.7.1 (`expected-cis` + `dots`) | >786.5 s (failed) | 5.57 GB | — | Errored after pass 1 (`13m 07s`) on default `n_lambda_bins=40` (`la_exp > 8192.0`) |
| 500 bp (`--max-dist 1000000`) | **`rusty-hiccups`** | **33.22 s** | **3.70 GB** | 22,607 | Whole genome `< 35 s`, `< 4 GB` |
