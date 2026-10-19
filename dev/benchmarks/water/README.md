# Water benchmark

Force evaluation time for deepmd-kit's se_e2_a water example, plain and compressed, in
DeepMDMolly and in deepmd-kit's Python interface. Everything comes from deepmd-kit's
repository at v3.2.0, so the numbers can be reproduced:

- **Model:** `examples/water/se_e2_a/input.json`. Cutoff 6 Å, 46 O and 92 H neighbors,
  embedding 25-50-100 (`type_one_side`), fitting 240-240-240. Trained for 1000 steps on
  the example's data with the TensorFlow backend, frozen, then compressed with
  `dp compress` (default settings). The short training only gives realistic weights; the
  evaluation time doesn't depend on accuracy.
- **Structures:** the first frame of the example's validation data (64 water molecules,
  192 atoms, 12.4 Å cubic box), and copies of it replicated 2 and 4 times along each
  axis (1536 and 12288 atoms).

Each evaluation computes energy, forces and virial, including the neighbor search. The
tables give the median of 10 evaluations.

## Results

From [results/2026-10-19-6000730](results/2026-10-19-6000730), made by `run.py`: AMD
Ryzen 5 5625U (6 cores, 12 hardware threads) under WSL2; DeepMDMolly 6000730 on Julia
1.13.1, with BLAS on one thread; deepmd-kit 3.2.0 with TensorFlow 2.21.0. Times in ms.
deepmd-kit's best multithreaded setting is the fastest of 6 TensorFlow threads (with
`OMP_NUM_THREADS=1`), 6 TensorFlow and 6 OpenMP threads, and its defaults (all 12
hardware threads). deepmd-kit's plain model with 12288 atoms needed more memory than was
free, so its times there (\*) are from the run of 2026-10-15, with the same models and
versions (see `--reuse` below).

Plain model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 199 | 112 | 104 | 77 (6 TensorFlow threads) |
| 1536 | 1078 | 576 | 1334 | 821 (6 TensorFlow threads) |
| 12288 | 7746 | 3891 | 12742\* | 7128\* (defaults) |

Compressed model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 37 | 14 | 39 | 36 (6 TensorFlow threads) |
| 1536 | 292 | 137 | 346 | 266 (6 TensorFlow threads) |
| 12288 | 2066 | 934 | 4834 | 3022 (6 TensorFlow threads) |

DeepMDMolly's results match deepmd-kit's: |ΔE| ≤ 3e-10 eV, |ΔF| ≤ 6e-13 eV/Å and
|ΔW| ≤ 3e-9 eV.

- **Plain model:** from 1536 atoms on, DeepMDMolly is faster: 1.24 times on one thread
  and 1.43 times multithreaded for 1536 atoms, 1.64 and 1.83 times for 12288. For 192
  atoms it is 1.5 to 1.9 times slower.
- **Compressed model:** DeepMDMolly is faster at every size, 1.04 to 2.3 times on one
  thread and 1.9 to 3.2 times multithreaded. deepmd-kit's one-thread time for 12288 atoms
  varied in this run (fastest 3964 ms); on 2026-10-15 it was 3531 ms, which would make
  that ratio 1.7. Like deepmd-kit's compressed kernel, DeepMDMolly evaluates the tables
  inside the descriptor's contraction, so the embedding outputs are never stored.
- **Threads:** DeepMDMolly gains 1.8 to 2.7 times on 6 cores. Garbage collection takes
  8-58% of its time, the most with threads and small systems.
- **Previous run:** [results/2026-10-15-8b4781e](results/2026-10-15-8b4781e), with
  DeepMDMolly 8b4781e, which stored the compressed models' embedding outputs and had a
  much slower neighbor search (half of a compressed evaluation); compressed models took
  87/740/6278 ms on one thread and 38/422/2964 ms on six.

## Running

```bash
python run.py
```

`run.py` needs a Python with deepmd-kit 3.2.0 and its TensorFlow backend (conda-forge's
`deepmd-kit` package has both), and Julia with this repository's environment. It takes
about 25 minutes on a 6-core laptop:

1. `prepare.py` fetches the example from deepmd-kit's GitHub repository at v3.2.0 (a 4 MB
   sparse clone), trains, freezes and compresses the model, and writes the structures with
   deepmd-kit's energy, forces and virial. This takes about 5 minutes and is skipped if
   `work/` already has the models.
2. `bench.jl` times DeepMDMolly on 1 thread and on one thread per core (`--cores` to change).
3. `bench_deepmd.py` times deepmd-kit on 1 thread, with one TensorFlow thread per core, with
   as many TensorFlow and OpenMP threads, and with its defaults.
4. The results go to `results/<date>-<commit>/`:
   - `results.csv`: one row per code, thread setting, model and structure, with the median
     and fastest times, garbage collection time or cores busy, and DeepMDMolly's largest
     differences from deepmd-kit's energy, forces and virial;
   - `tables.md`: the tables above, made from `results.csv` (`python report.py
     results/<run>/results.csv` makes them again);
   - `environment.txt`: the machine, the Julia and Python package versions, the deepmd-kit
     commit and the models' checksums;
   - `Manifest.toml`: the Julia packages used;
   - `code.diff`: uncommitted changes to DeepMDMolly's `src/`, `ext/` and `Project.toml`, if
     any. Otherwise the commit in the directory name is the code that was timed.

deepmd-kit needs more than 5 GB of memory for the plain model with 12288 atoms. Without
that much free, its times for that case can be taken from an earlier run with the same
models and versions (`environment.txt` lists both) instead of timed:

```bash
python run.py --reuse results/2026-10-15-8b4781e/results.csv --reuse-case water_se_e2_a:12288
```

The reused rows keep their date in `results.csv`, `tables.md` marks them, and
`environment.txt` says where they came from.

To repeat a run, check out its commit, copy its `Manifest.toml` to the repository root, use
the Python packages in its `environment.txt`, and run `run.py`. `work/` (about 100 MB, mostly
training checkpoints) is not committed, since `prepare.py` makes it again: two trainings on
this machine gave identical models, with the same checksums in `environment.txt`. On other
hardware or versions the weights may differ slightly, which doesn't change the evaluation
time.

The scripts also run alone, e.g.

```bash
julia --project=../../.. -t 6 bench.jl
OMP_NUM_THREADS=1 DP_INTRA_OP_PARALLELISM_THREADS=6 DP_INTER_OP_PARALLELISM_THREADS=1 python bench_deepmd.py
```

`bench.jl` first checks DeepMDMolly's energy, forces and virial against deepmd-kit's.
