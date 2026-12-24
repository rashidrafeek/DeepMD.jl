# Liquid water scratch training on CPU

This benchmark trains Float64 `se_e2_a` models from scratch on deepmd-kit's
standard liquid water example (`examples/water/se_e2_a`: 64 H₂O molecules, 192
atoms per frame, 320 training frames in `data_0..2` and 80 validation frames in
`data_3`). Compared with the synthetic 64-atom Ar/Kr benchmark
([TRAINING_BENCHMARK.md](TRAINING_BENCHMARK.md)), water has 3× as many atoms,
larger neighbor lists (`sel = [46, 92]` vs `[24, 24]`), and a much larger
network (`embedding = [25, 50, 100]`, `axis_neuron = 16`, `fitting = [240, 240, 240]`).

Two complementary experiments were run on an Intel Xeon E5-2640 v4 (Broadwell,
two 10-core sockets), one pinned CPU core and one Julia/BLAS/PyTorch thread per
run:

1. **50,000-update accuracy & learning-curve comparison (seeds 1 and 2)** —
   DeepMDMolly `4244918` (prior to the water-frame, padding-collapse and
   `model_pullback` optimizations) vs `deepmd-kit 3.0.1` (PyTorch `2.4.1`, CPU).
   Julia matches deepmd-kit's energy and force RMSEs and learning curves across
   all 50,000 updates.
2. **Paired 1,500-update timing, compile and memory benchmark on `bf88782`** —
   DeepMDMolly `bf88782` followed immediately by `deepmd-kit 3.0.1` on the same
   idle core (Socket 0, CPU 2). DeepMDMolly `bf88782` is **1.19× faster per
   update** (`0.392 s/update` vs `0.465 s/update`), **1.63× faster than
   `4244918`**, finishes even the 1,500-update wall time faster including
   compilation (`698 s` vs `733 s`), and uses **2.10× more peak RSS** (`2.18 GiB`
   vs `1.03 GiB`).

## Matched recipe

Both implementations use deepmd-kit's `examples/water/se_e2_a/input.json`
compressed to `steps` updates (50,000 for accuracy; 1,500 for paired timing):

- **Model:** `type_map = ["O", "H"]`, `rcut = 6.0` Å, `rcut_smth = 0.5` Å,
  `sel = [46, 92]`, `embedding = [25, 50, 100]` (`type_one_side = true`,
  `resnet_dt = false`), `axis_neuron = 16`, `fitting = [240, 240, 240]`
  (`fitting_resnet_dt = true`), `precision = Float64`.
- **Optimization:** batch size 1, Adam with deepmd-kit's `exp` schedule
  (`start = 1e-3`, `stop = 3.51e-8`, `decay_steps = 5000`), and loss prefactors
  interpolated by `lr / start_lr` from `0.02 / 1000` to `1 / 1` for energy /
  forces (`virial = 0`, `intensive = false`).
- **Julia equivalent:** `SeE2ASpec`, `ExponentialDecay`, and
  `EFLoss(energy=0.02 => 1, forces=1000 => 1, intensive=false)`.
- **Seeding:** seed `s` sets deepmd-kit's descriptor, fitting and training
  seeds; in Julia it seeds weight initialization (`Xoshiro(s)`) and shuffling
  (`Xoshiro(s + 1)`).
- **Scoring:** every checkpoint (both Julia and converted deepmd-kit `.dp`
  files) is scored on all 80 validation frames in `data_3` using Julia's
  `metrics`, reporting unweighted energy RMSE (eV/atom) and force RMSE (eV/Å).

Remaining differences match those documented for Ar/Kr: random streams,
statistics from the full training split (Julia) vs `data_stat_nbatch`
(deepmd-kit), and epoch shuffling (Julia) vs sampling with replacement
(deepmd-kit). Water has no virial labels, so `metrics.virial` is `NaN`
(`counts = (80, 80, 0)`).

## Accuracy (50,000 updates, seeds 1–2)

Final held-out validation RMSE on `data_3` after 50,000 updates:

| Seed | Implementation | Energy (eV/atom) | Force (eV/Å) |
|---:|---|---:|---:|
| 1 | DeepMDMolly | 6.32e-4 | 6.87e-2 |
| 2 | DeepMDMolly | 6.86e-4 | 6.48e-2 |
| **mean ± sd** | **DeepMDMolly** | **6.59e-4 ± 0.38e-4** | **6.68e-2 ± 0.28e-2** |
| 1 | deepmd-kit 3.0.1 | 6.30e-4 | 6.85e-2 |
| 2 | deepmd-kit 3.0.1 | 6.65e-4 | 6.82e-2 |
| **mean ± sd** | **deepmd-kit 3.0.1** | **6.47e-4 ± 0.25e-4** | **6.83e-2 ± 0.02e-2** |

Both implementations converge to the same energy (~`6.5e-4` eV/atom) and force
(~`6.7–6.8e-2` eV/Å) errors within seed-to-seed variation.

### Independent export verification

Both 50,000-update Julia-exported `trained.dp` models were loaded back into
`deepmd-kit 3.0.1` (PyTorch backend, CPU) and evaluated on all 80 frames of
`data_3`:

| Seed | Julia energy (eV/atom) | deepmd-kit energy | \|ΔE\| | Julia force (eV/Å) | deepmd-kit force | \|ΔF\| |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.32425845338671e-4 | 6.324258453383052e-4 | 3.7e-16 | 6.870561216232735e-2 | 6.870561216232747e-2 | 1.2e-16 |
| 2 | 6.855982890630069e-4 | 6.855982890642506e-4 | 1.2e-15 | 6.480368486009236e-2 | 6.480368486009236e-2 | 0 |

*(Note on schema versions: `DeepMDMollyTraining` writes the `deepmd-kit 3.2` `.dp`
schema — `Layer @version 2` with `trainable` and `Fitting @version 4`. Because
`heisenberg` has `deepmd-kit 3.0.1`, those four keys were downgraded in memory
to `Layer @version 1` and `Fitting @version 2` to deserialize into PyTorch
`2.4.1`.)*

On the paired 1,500-update `bf88782` run, reloading `trained.dp` matched the
checkpoint `trained.h5` bit for bit on all 80 validation frames
(`energy = 0.0038600029256818684`, `forces = 0.28702322653930784`,
`virial = NaN`, `counts = (80, 80, 0)`).

## Learning curves

Validation RMSE on `data_3`, mean ± standard deviation over seeds 1–2 (every
2,500 updates):

| Updates | Julia energy (eV/atom) | deepmd-kit energy (eV/atom) | Julia force (eV/Å) | deepmd-kit force (eV/Å) |
|---:|---:|---:|---:|---:|
| 2,500 | 3.92e-3 ± 1.3e-3 | 2.65e-2 ± 2.9e-4 | 0.1068 ± 0.0058 | 0.1236 ± 0.0021 |
| 5,000 | 1.42e-2 ± 1.7e-2 | 2.41e-2 ± 2.2e-2 | 0.1020 ± 0.0154 | 0.0984 ± 0.0152 |
| 7,500 | 6.63e-3 ± 4.9e-3 | 4.42e-3 ± 3.6e-3 | 0.0787 ± 0.0002 | 0.0802 ± 0.0018 |
| 10,000 | 1.42e-2 ± 7.8e-3 | 2.37e-3 ± 1.6e-3 | 0.0736 ± 0.0013 | 0.0767 ± 0.0011 |
| 12,500 | 2.06e-3 ± 1.1e-3 | 3.80e-3 ± 3.6e-4 | 0.0703 ± 0.0028 | 0.0729 ± 0.0013 |
| 15,000 | 4.95e-3 ± 1.9e-3 | 4.85e-3 ± 3.0e-3 | 0.0686 ± 0.0024 | 0.0727 ± 0.0008 |
| 17,500 | 1.79e-3 ± 8.8e-4 | 3.09e-3 ± 2.0e-4 | 0.0682 ± 0.0031 | 0.0699 ± 0.0001 |
| 20,000 | 1.31e-3 ± 1.0e-5 | 4.02e-3 ± 1.3e-4 | 0.0678 ± 0.0034 | 0.0697 ± 0.0001 |
| 22,500 | 1.73e-3 ± 1.0e-3 | 1.29e-3 ± 3.0e-4 | 0.0673 ± 0.0024 | 0.0688 ± 0.0003 |
| 25,000 | 1.12e-3 ± 6.3e-4 | 1.52e-3 ± 1.3e-3 | 0.0669 ± 0.0027 | 0.0686 ± 0.0003 |
| 27,500 | 1.03e-3 ± 3.9e-4 | 2.27e-3 ± 1.8e-3 | 0.0668 ± 0.0028 | 0.0684 ± 0.0002 |
| 30,000 | 7.59e-4 ± 2.1e-4 | 1.02e-3 ± 2.9e-4 | 0.0669 ± 0.0027 | 0.0684 ± 0.0002 |
| 32,500 | 1.32e-3 ± 3.4e-4 | 6.78e-4 ± 1.5e-5 | 0.0668 ± 0.0028 | 0.0684 ± 0.0002 |
| 35,000 | 1.08e-3 ± 2.3e-4 | 6.66e-4 ± 3.3e-5 | 0.0668 ± 0.0028 | 0.0684 ± 0.0002 |
| 37,500 | 6.25e-4 ± 4.1e-5 | 6.45e-4 ± 1.7e-5 | 0.0668 ± 0.0028 | 0.0683 ± 0.0002 |
| 40,000 | 7.53e-4 ± 1.3e-4 | 8.19e-4 ± 1.8e-4 | 0.0668 ± 0.0028 | 0.0683 ± 0.0002 |
| 42,500 | 7.05e-4 ± 8.0e-5 | 7.23e-4 ± 7.9e-5 | 0.0668 ± 0.0028 | 0.0683 ± 0.0002 |
| 45,000 | 6.98e-4 ± 6.1e-5 | 6.53e-4 ± 3.1e-6 | 0.0668 ± 0.0028 | 0.0683 ± 0.0002 |
| 47,500 | 6.10e-4 ± 2.8e-5 | 6.48e-4 ± 2.5e-5 | 0.0668 ± 0.0028 | 0.0683 ± 0.0002 |
| 50,000 | 6.59e-4 ± 3.8e-5 | 6.47e-4 ± 2.5e-5 | 0.0668 ± 0.0028 | 0.0683 ± 0.0002 |

At initialization (step 0), DeepMDMolly starts at `0.454` / `0.659` eV/atom and
`0.818` / `0.817` eV/Å (seeds 1 / 2). Forces decrease smoothly together throughout
the run and plateau around step 30,000; energy spikes between steps 5,000 and
15,000 occur in both implementations while the force prefactor still dominates.

## Time, compilation and memory

All runs below used an Intel Xeon E5-2640 v4 (`broadwell`) with Julia 1.13.0,
one Julia thread, one OpenBLAS/OMP/PyTorch thread (`NUM_WORKERS=0`), and CPU-only
execution (`CUDA_VISIBLE_DEVICES=`).

### Paired 1,500-update benchmark (current HEAD `bf88782`)

Run sequentially on the same idle core (Socket 0, CPU 2; seed 1, validation every
500 updates, `callback`-based checkpointing without rescanning `train`):

| Metric | DeepMDMolly `bf88782` | deepmd-kit 3.0.1 (PyTorch 2.4.1, CPU) |
|---|---:|---:|
| Initialization / data prep | 9.28 s | ~31 s (neighbor stats + packing) |
| First update (compilation) | 24.03 s | 1.37 s |
| Updates 1–500 (499 steps) | 196.66 s (0.3941 s/upd) | 230.98 s (0.4629 s/upd) |
| Updates 500–1,000 | 196.45 s (0.3929 s/upd) | 232.85 s (0.4657 s/upd) |
| Updates 1,000–1,500 | 195.62 s (0.3912 s/upd) | 232.36 s (0.4647 s/upd) |
| **Steady rate (500–1,500)** | **0.3921 s/upd (2.55 upd/s)** | **0.4652 s/upd (2.15 upd/s)** |
| Process wall time (1,500 upd) | **698.0 s** (11.6 min) | **733.2 s** (12.2 min) |
| Peak RSS | **2.18 GiB** (2,282,340 KiB) | **1.03 GiB** (1,084,432 KiB) |
| Projected 50,000-update wall time | **~5.45 h** | **~6.47 h** |

*(As noted in [TRAINING_BENCHMARK.md](TRAINING_BENCHMARK.md), deepmd-kit's logged
`average training time: 0.3101 s/batch` divides only the last two 500-step
intervals by all 1,500 batches and overstates the rate. The steady rates above
use the logged per-interval wall times.)*

### Progression across optimizations (single Broadwell core)

| Revision | Key change | First update (s) | Steady s/update | Updates/s | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|
| `4244918` (50k run) | Dual-number BLAS + workspaces | 30.3 | 0.6387\* | 1.57 | 2.50–2.51 |
| `61c17d6` (3k run) | Barrier + `model_parameter_pullback` + split GEMM | 35.0 | 0.5482 | 1.82 | 2.45 |
| **`bf88782` (paired 1.5k)** | **Padding collapse + `model_pullback` pass 1 + `need_input=false`** | **24.0** | **0.3921** | **2.55** | **2.18** |
| deepmd-kit 3.0.1 (paired 1.5k) | PyTorch 2.4.1, CPU, `NUM_WORKERS=0` | 1.4 | 0.4652 | 2.15 | 1.03 |

\*Non-contention mean over the 18 clean 2,500-update intervals (excluding steps
27,500–32,500, when a short test run shared Socket 0 and temporarily slowed
updates to `0.660–0.690 s/update`).

### Full 50,000-update run resources (Dec 18, pre-optimization `4244918`)

The four 50k runs ran concurrently on separate pinned cores (Julia on Socket 0
cores 2 and 3; deepmd-kit on Socket 1 cores 12 and 13):

| Run | Process wall time | Peak RSS (GiB) | Steady s/update |
|---|---:|---:|---:|
| DeepMDMolly `4244918`, seed 1 | 32,359.9 s (8.99 h) | 2.50 | 0.6369\* |
| DeepMDMolly `4244918`, seed 2 | 32,584.5 s (9.05 h) | 2.51 | 0.6405\* |
| deepmd-kit 3.0.1, seed 1 | 23,534.9 s (6.54 h) | 1.03 | 0.4700 |
| deepmd-kit 3.0.1, seed 2 | 24,026.2 s (6.67 h) | 1.03 | 0.4798 |

\*Mean excluding steps 27,500–32,500 (including contention, full `1→50,000`
averages were `0.6403` and `0.6448 s/update`).

### Remaining gaps

- **Peak memory:** DeepMDMolly uses `2.18 GiB` vs deepmd-kit's `1.03 GiB` (2.10×),
  largely from Julia's runtime, compiled code images, and dual-number workspace
  buffers.
- **Compilation latency:** A cold first update takes `24.0 s` (and package
  precompilation ~5.5 min on a single Broadwell core), though for realistic
  training runs of thousands to tens of thousands of updates this is quickly
  amortized—by update ~500 on water, DeepMDMolly already catches up to
  deepmd-kit's total wall time (which spends ~31 s computing neighbor stats).
- **Hardware scope:** These results are CPU-only, single-threaded, `Float64`.
  GPU training is not yet implemented in `DeepMDMollyTraining`.

## Reproduce

Obtain deepmd-kit's `examples/water/se_e2_a/input.json` and `examples/water/data`
(e.g. via `dev/benchmarks/water/prepare.py`, which populates
`dev/benchmarks/water/work/`). Then from the repository root with one Julia/BLAS
thread and one PyTorch thread:

```sh
data=dev/benchmarks/water/work/data
recipe=dev/benchmarks/water/work/input_upstream.json
out=dev/benchmarks/water/work/training_benchmark
mkdir -p "$out"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
       DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1 \
       NUM_WORKERS=0 BLAS_THREADS=1

# 50,000-update accuracy comparison (seeds 1 and 2; use 1500 and 500 for quick paired timing)
steps=50000
every=2500
for seed in 1 2; do
    /usr/bin/time -f 'elapsed_seconds=%e\npeak_rss_kib=%M' -o "$out/julia_seed$seed/resources.txt" \
        julia --startup-file=no --threads=1 --project=lib/DeepMDMollyTraining \
        dev/benchmarks/training_water.jl train "$data" "$steps" "$out/julia_seed$seed" "$seed" "$every"

    python dev/benchmarks/training_water_deepmd.py config "$recipe" "$data" "$steps" "$seed" "$every" "$out/deepmd_seed$seed"
    (cd "$out/deepmd_seed$seed" && CUDA_VISIBLE_DEVICES= /usr/bin/time -f 'elapsed_seconds=%e\npeak_rss_kib=%M' -o resources.txt \
        dp --pt train input.json)
    python dev/benchmarks/training_water_deepmd.py convert "$out/deepmd_seed$seed"
    julia --startup-file=no --threads=1 --project=lib/DeepMDMollyTraining \
        dev/benchmarks/training_water.jl score "$data" "$out/deepmd_seed$seed"
done
```

`training_water.jl` uses `fit`'s `callback` keyword to log validation metrics
without rescanning the training dataset, saves `trained.h5` and `trained.dp`, and
asserts with `isequal` that reloading `trained.dp` reproduces the final
validation metrics exactly.
