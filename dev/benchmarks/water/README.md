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

From [results/2026-10-15-8b4781e](results/2026-10-15-8b4781e), made by `run.py`: AMD
Ryzen 5 5625U (6 cores, 12 hardware threads) under WSL2; DeepMDMolly 8b4781e on Julia
1.13.1, with BLAS on one thread; deepmd-kit 3.2.0 with TensorFlow 2.21.0. Times in ms.
deepmd-kit's best multithreaded setting is the fastest of 6 TensorFlow threads (with
`OMP_NUM_THREADS=1`), 6 TensorFlow and 6 OpenMP threads, and its defaults (all 12
hardware threads).

Plain model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 218 | 112 | 101 | 74 (6 TensorFlow threads) |
| 1536 | 1499 | 711 | 1306 | 777 (defaults) |
| 12288 | 10091 | 5027 | 12742 | 7128 (defaults) |

Compressed model:

| Atoms | DeepMDMolly, 1 thread | DeepMDMolly, 6 threads | deepmd-kit, 1 thread | deepmd-kit, best multithreaded |
|---|---|---|---|---|
| 192 | 87 | 38 | 44 | 36 (6 TensorFlow threads) |
| 1536 | 740 | 422 | 312 | 270 (6 TensorFlow threads) |
| 12288 | 6278 | 2964 | 3531 | 2937 (6 TensorFlow threads) |

DeepMDMolly's results match deepmd-kit's: |ΔE| ≤ 3e-10 eV, |ΔF| ≤ 6e-13 eV/Å and
|ΔW| ≤ 3e-9 eV.

- **Plain model:** for 12288 atoms DeepMDMolly is faster, 1.26 times on one thread and
  1.42 times multithreaded. For 1536 atoms the two are close (DeepMDMolly 1.15 times
  slower on one thread, 1.09 times faster multithreaded); for 192 atoms it is 1.5 to
  2.2 times slower.
- **Compressed model:** DeepMDMolly is slower: 1.8 to 2.4 times on one thread, and
  level to 1.6 times multithreaded. deepmd-kit's compressed kernel combines the table lookup
  with the descriptor's contraction, so the embedding outputs are never stored; DeepMDMolly
  8b4781e evaluated the tables into the full embedding matrix and then contracted it.
  Later versions combine the two as deepmd-kit does.
- **Threads:** DeepMDMolly gains 1.75 to 2.3 times on 6 cores. Garbage collection takes
  16-56% of its time, the most with threads and small systems.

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
