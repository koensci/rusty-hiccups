# rusty-hiccups

Pure-Rust, CPU-only, ultra-fast, low-memory chromatin loop caller implementing the **standard 4-kernel Juicer HiCCUPS** algorithm (`Donut`, `Lower-Left`, `Horizontal`, `Vertical` + logarithmic λ-chunked Poisson BH-FDR + centroid clustering) directly on `.mcool`/`.cool` and `.pairs`/`.pairs.gz`.

## Architecture

- **`crates/rusty-hiccups-core`** (100% safe Rust, `#![forbid(unsafe_code)]`):
  - `matrix`: Sparse upper-triangular banded CSR per chromosome (`1 <= j - i <= max_dist_bins`), padded by `2 * max_w` so outer kernel footprints at the boundary of `--max-dist` remain exact, decoupled from `BinMetadata` (`weight`, `valid`, O(1) bad-bin prefix queries).
  - `io`: Streaming pure-Rust HDF5 `.mcool`/`.cool` reader (`hdf5-pure`, `File::open_streaming` + cached dataset handles + bounded hyperslab chunk reads, optional `hdf5-c` feature flag via `hdf5-metno`) and zero-dependency streaming 4DN `.pairs` / `.pairs.gz` reader with on-the-fly cis contact aggregation and ICE balancing.
  - `expected`: Bitset-accelerated exact cis-diagonal expected curve $E(d)$ matching Cooler / `cooltools.expected_cis`.
  - `kernels`: Slab-partitioned rolling 2D double-double summed-area table (`~1–3 MB` L2-resident scratch per thread, zero floating-point cancellation) for `bS`, paired with an O(1) clean-window 1D lookup + exact gap-masked fallback (`--max-nans-tolerated`, default `1`) for `bE`.
  - `stats`: Direct Lanczos `ln_gamma` + regularized incomplete gamma `poisson_sf` (accurate down to `~1e-308`, no `1 - cdf` underflow) and two-phase **genome-wide pooled** streaming histogram λ-chunked Benjamini–Hochberg FDR (`O(distinct_obs)` memory while keeping only one chromosome CSR slab in RAM at a time).
  - `cluster` & `caller`: Deterministic Juicer centroid radius clustering with fold-enrichment seed guarding (`--double-fold 1.75`, `--single-fold 2.0`, `--hv-fold 1.5` matching `cooltools dots`, or `--hv-fold 0` for strict Rao et al. 2014 no-HV-fold), bounded expansion (`--max-cluster-radius`, default `2 * radius_bp` to prevent snowballing on dense rearranged/pericentromeric blocks), singleton `sum_q <= 0.02` filtering, and BEDPE output.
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
rusty-hiccups input.mcool -r 1000 -c chr2 --pw 5 --ww 10 --max-cluster-radius 8000 -t 8 -o loops_1kb.bedpe

# Call loops directly from a 4DN .pairs.gz contact file (bins + ICE balances automatically)
rusty-hiccups contacts.pairs.gz -r 5000 -t 8 -o loops_5kb.bedpe

# Use threshold presets for Juicer HiCCUPS (`--fdr 0.1 --hv-fold 0.0`, uncapped clustering)
# or `cooltools dots` CLI defaults (`--fdr 0.02 --hv-fold 1.5`); explicit flags override presets
rusty-hiccups input.mcool::resolutions/10000 --preset juicer -t 8 -o loops_juicer.bedpe
rusty-hiccups input.mcool::resolutions/10000 --preset cooltools -t 8 -o loops_cooltools.bedpe
```

## Differences vs. `cooltools dots` & Juicer HiCCUPS

Across exact-matched pixels, all four local expected backgrounds (`Donut`, `Lower-Left`, `Horizontal`, `Vertical`) correlate with `cooltools dots` at Pearson **$r = 1.000000000000$**. When loop counts differ (~5–8% more calls than `cooltools dots` at matched `--fdr 0.1`), it comes from four intentional design choices:

| Behavior | `rusty-hiccups` (`--preset default`) | `cooltools dots` CLI | Juicer HiCCUPS (Rao et al. 2014) |
|---|---|---|---|
| Default `--fdr` | `0.1` (`0.02` with `--preset cooltools`) | `0.02` | `0.1` |
| Horizontal/Vertical fold (`--hv-fold`) | `1.5` (`0.0` with `--preset juicer`) | `1.5` | None (`0.0`) |
| Clustering algorithm | Deterministic highest-count-first Juicer centroid ball expansion | `sklearn.cluster.Birch` (insertion-order dependent) | Highest-count-first centroid ball expansion |
| Fold filter vs. clustering order | **Fold-guarded seeding:** only fold-passing pixels may seed a cluster (prevents stripe-adjacent pixels from erasing valid neighboring summits) | Post-clustering only (stripe pixel with higher count can win cluster and then fail `hv_fold`, dropping the loop) | Post-clustering (no `hv_fold`) |
| Cluster expansion radius cap | `--max-cluster-radius = 2 * radius` (`40 kb` at `5–10 kb`; uncapped under `--preset juicer`) | Uncapped `Birch` CF-tree | Uncapped |
| λ-chunk ceiling | Unbounded `2^(k/3)` | Default `40`/`45` (overflows on deep maps unless `--num-lambda-bins 50`) | Fixed lookup |
| `< 4 kb` resolutions & boundaries | Native `500 bp – 2 kb` presets; `2 * max_w` outer-band padding; 106-bit double-double SATs | CLI rejects `< 4 kb` (Python API required) | Multi-scale `5/10/25 kb` |

*Note: `--preset cooltools` matches `cooltools dots`'s statistical threshold defaults (`--fdr 0.02 --hv-fold 1.5`), but deliberately keeps deterministic fold-guarded centroid clustering rather than re-implementing `sklearn.cluster.Birch`.*

## Benchmarks (Apple Silicon, `-t 8` / `-p 8`, `--fdr 0.1`)

All `cooltools` 0.7.1 reference runs use matched `--fdr 0.1` (note: `cooltools dots` CLI defaults to `--fdr 0.02`) and `--num-lambda-bins 50` (note: `cooltools` default `40`/`45` overflows on deep high-resolution maps where local expected counts exceed `2^(40/3) = 10,321` / `8,192`). Wall times include both `cooltools expected-cis` and `cooltools dots`; peak RSS is measured via `/usr/bin/time -l`.

### `HFF_MicroC.mcool` (`chr2`, 242 Mb)

| Resolution | Caller | Wall Time | Peak RSS | Loops | Exact Matches | Parity vs `cooltools` (P / R / J) |
|---|---|---:|---:|---:|---:|---|
| 10 kb | **`rusty-hiccups`** | **0.87 s** | **431 MB** | 2,281 | **2,032** | **91.2% / 98.6% / J = 0.897** (±20 kb); **34.1× faster**, **8.1× less RAM** |
| 10 kb | `cooltools` 0.7.1 CLI (`expected-cis` + `dots`) | 29.61 s | 3.40 GB | 2,118 | — | Reference (`--max-loci-separation 10000000 --clustering-radius 20000 --num-lambda-bins 50 --fdr 0.1`) |
| 1 kb (`p=5, w=10`) | **`rusty-hiccups`** | **2.85 s** | **1.31 GB** | 2,024 | **1,746** | **91.1% / 92.6% / J = 0.848** (±5 kb); **94.1× faster**, **2.7× less RAM** |
| 1 kb (`p=5, w=10`) | `cooltools` 0.7.1 Python API* | 268.01 s | 3.52 GB | 1,986 | — | Reference (`tile_size=1000000`, `n_lambda_bins=50`, `lambda_bin_fdr=0.1`) |

*\*`cooltools dots` CLI rejects `< 4 kb` resolutions (`recommend_kernels` raises `ValueError`); `1 kb` parity was measured using `cooltools.dots()` via the Python API with matched `get_kernel(10, 5, ...)` kernels.*

Output is **100% bit-for-bit identical** (SHA-256 verified) across `-t 1` and `-t 8`. Note that `rusty-hiccups` calls slightly more loops than `cooltools` (`2,281` vs `2,118` on `chr2 10 kb`) in part because its clustering guards against stripe-adjacent pixels that fail `--hv-fold` swallowing valid neighboring loop summits, rescuing fold-passing calls without sacrificing recall (`98.6%`).

### Whole-Genome Human Micro-C (ENCODE A673, 1.68B contacts, 24 chroms, `--weight-name obj_weight`)

| Resolution | Caller | Wall Time | Peak RSS | Loops | Exact Matches | Parity vs `cooltools` (P / R / J) / Notes |
|---|---|---:|---:|---:|---:|---|
| 10 kb | **`rusty-hiccups`** | **13.71 s** | **1.98 GB** | 40,435 | **35,197** | **91.0% / 96.9% / J = 0.877** (±20 kb); **7.7× faster**, **2.2× less RAM** |
| 10 kb | `cooltools` 0.7.1 CLI (`expected-cis` + `dots`) | 105.30 s | 4.30 GB | 38,308 | — | Reference (`--clr-weight-name obj_weight --fdr 0.1 --num-lambda-bins 50`) |
| 5 kb | **`rusty-hiccups`** | **18.38 s** | **2.98 GB** | 42,037 | **35,175** | **87.4% / 95.3% / J = 0.834** (±20 kb); **17.4× faster**, **1.5× less RAM** |
| 5 kb | `cooltools` 0.7.1 CLI (`expected-cis` + `dots`) | 319.56 s | 4.46 GB | 38,782 | — | Reference (`--clr-weight-name obj_weight --fdr 0.1 --num-lambda-bins 50`) |
| 2 kb (`--max-dist 2000000`) | **`rusty-hiccups`** | **25.60 s** | **3.79 GB** | 45,536 | — | `cooltools dots` CLI unsupported (`< 4 kb`) |
| 1 kb (`--max-dist 2000000`) | **`rusty-hiccups`** | **28.82 s** | **4.64 GB** | 40,638 | — | Whole human genome at 1 kb in `< 30 s` |

## Reproducible Commands

```bash
# HFF chr2 10 kb parity
rusty-hiccups HFF_MicroC.mcool::resolutions/10000 -c chr2 --fdr 0.1 --max-dist 10000000 --cluster-radius 20000 -t 8 -o rh_10kb.bedpe
cooltools expected-cis HFF_MicroC.mcool::resolutions/10000 --view chr2_view.tsv -p 8 -o ct_exp.tsv
cooltools dots HFF_MicroC.mcool::resolutions/10000 ct_exp.tsv --view chr2_view.tsv -p 8 \
  --fdr 0.1 --max-loci-separation 10000000 --tile-size 6000000 --clustering-radius 20000 --num-lambda-bins 50 -o ct_10kb.tsv

# Whole-genome ENCODE A673 5 kb parity
rusty-hiccups ENCFF446XQA.pairs.5kb.cool --weight-name obj_weight --fdr 0.1 --max-dist 10000000 --cluster-radius 20000 -t 8 -o a673_5kb.bedpe
```

## License

MIT
