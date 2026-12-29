# Changelog

All notable changes to `DeepMD.jl` will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

First public release of `DeepMD.jl` (formerly developed as `DeepMDMolly.jl`).

### Added
- **Pure-Julia DeePMD inference** from deepmd-kit `.dp` files and TensorFlow frozen
  `.pb` models (including compressed/tabulated models) with no Python runtime dependency.
- **Supported descriptors and models:** `se_e2_a` (one-side and two-side), `se_e2_r`,
  `se_e3`, `se_e3_tebd`, DPA-1 (`dpa1` / `se_atten` / `se_atten_v2`), `hybrid`,
  message-passing DPA-2 (`dpa2`, including three-body blocks) and DPA-3 (`dpa3`,
  including dynamic neighbor selection, sequential updates, exponential switch, and
  charge/spin embeddings), electronic-configuration type embeddings (`use_econf_tebd`),
  frame and atomic parameters (`fparam`, `aparam`, `default_fparam`, `case_embd`), type
  exclusions, DP+ZBL (`use_srtab`), `linear_ener`, and `pairtab`.
- **Native model compression** via `compress(tree; min_nbor_dist, ...)` writing
  deepmd-kit-compatible tabulated `.dp` files, including DPA-2 compression.
- **Hand-written derivatives and multithreading:** analytical pullbacks for energy,
  forces, virials, and per-atom virials across chunked CPU worker tasks with reusable
  per-task `Workspace` buffers and safe single-threaded BLAS coordination.
- **Ecosystem integration:** `AtomsCalculators` / `AtomsBase` interface (`DeepPotential`,
  `evaluate`, `load_model`, `read_dp`, `write_dp`, `read_pb`, `compress`) and `Molly.jl`
  extension (`DeepMDMollyExt`) with unit conversion, virials for barostats, and
  neighbor-list reuse with skin distance.
- **GPU inference** via `device` (e.g., `CuArray`) and `precision=Float32` without
  adding a CUDA dependency to core `DeepMD.jl`.
- **Companion CPU training package (`lib/DeepMDTraining`, unregistered):** dense
  `se_e2_a` fine-tuning and scratch initialization (`SeE2ASpec`, `initialize`),
  DeePMD NPY datasets (`DeepMDDataset`, `refresh!`), `ExponentialDecay` and `EFLoss`
  schedules, `fit` callbacks, exact resumable HDF5 checkpoints, and `.dp` export.
- **Benchmarks and documentation:** Documenter docs (tutorials, guides, public API, and
  internals) plus reproducible Ar/Kr and 192-atom liquid water training benchmarks.
