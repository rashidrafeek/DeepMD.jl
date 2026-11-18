"""Training data for a small trained fixture model: a binary Lennard-Jones liquid.

Ar and Kr with Lorentz-Berthelot mixing, switched smoothly to zero between 5 and 6 Å,
sampled by Langevin dynamics at several temperatures and densities. Writes energies,
forces and virials in deepmd-kit's `deepmd/npy` format under `data/train` and
`data/valid`.

Units: Å, eV, amu; the time unit is Å sqrt(amu / eV) ≈ 10.18 fs.

Run with any Python that has NumPy:
    python generate_data.py
"""

import argparse
from pathlib import Path

import numpy as np

TYPE_MAP = ["Ar", "Kr"]
MASS = np.array([39.948, 83.798])
SIGMA = np.array([3.405, 3.65])
EPSILON = np.array([0.0104, 0.0141])
R_ON, R_CUT = 5.0, 6.0
KB = 8.617333262e-5          # eV / K
FS = 1 / 10.180505           # one femtosecond in model time units

N_PER_TYPE = 32
DENSITY = 0.0175             # atoms / Å^3
TEMPERATURES = [60.0, 100.0, 140.0, 180.0]
BOX_SCALES = [0.97, 1.0, 1.04]
HELD_OUT_TRAJECTORIES = {(100.0, 1.04), (180.0, 0.97)}
DT = 4 * FS
FRICTION = 1 / (500 * FS)
EQUILIBRATION, FRAMES, STRIDE = 2000, 50, 40


def switch(r):
    """Quintic switch from 1 at R_ON to 0 at R_CUT, and its derivative."""
    u = np.clip((r - R_ON) / (R_CUT - R_ON), 0, 1)
    s = 1 + u**3 * (-10 + 15 * u - 6 * u**2)
    ds = -30 * u**2 * (u - 1) ** 2 / (R_CUT - R_ON)
    return s, ds


def lj(x, types, box):
    """Energy, forces and virial (W = Σ r ⊗ f) in a cubic box larger than 2 R_CUT."""
    d = x[None, :, :] - x[:, None, :]           # d[i, j] = x_j - x_i
    d -= box * np.round(d / box)
    r = np.linalg.norm(d, axis=-1)
    iu = np.triu_indices(len(x), 1)
    d, r = d[iu], r[iu]
    ti, tj = types[iu[0]], types[iu[1]]
    sig = (SIGMA[ti] + SIGMA[tj]) / 2
    eps = np.sqrt(EPSILON[ti] * EPSILON[tj])
    inside = r < R_CUT
    d, r, sig, eps = d[inside], r[inside], sig[inside], eps[inside]
    i, j = iu[0][inside], iu[1][inside]
    sr6 = (sig / r) ** 6
    u = 4 * eps * (sr6**2 - sr6)
    du = 4 * eps * (-12 * sr6**2 + 6 * sr6) / r
    s, ds = switch(r)
    energy = np.sum(u * s)
    dudr = du * s + u * ds
    fj = -(dudr / r)[:, None] * d               # force on j from the pair
    forces = np.zeros_like(x)
    np.add.at(forces, j, fj)
    np.add.at(forces, i, -fj)
    virial = np.einsum("pa,pb->ab", d, fj)
    return energy, forces, virial


def langevin_run(rng, types, box, temperature):
    n = len(types)
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.array([(a, b, c) for a in range(side) for b in range(side) for c in range(side)])[:n]
    x = (grid + 0.5) * box / side + rng.normal(scale=0.05, size=(n, 3))
    m = MASS[types][:, None]
    v = rng.normal(size=(n, 3)) * np.sqrt(KB * temperature / m)
    _, f, _ = lj(x, types, box)
    c1 = np.exp(-FRICTION * DT)
    c2 = np.sqrt((1 - c1**2) * KB * temperature / m)
    frames = []
    for step in range(EQUILIBRATION + FRAMES * STRIDE):
        # BAOAB splitting.
        v += 0.5 * DT * f / m
        x += 0.5 * DT * v
        v = c1 * v + c2 * rng.normal(size=v.shape)
        x += 0.5 * DT * v
        e, f, w = lj(x, types, box)
        v += 0.5 * DT * f / m
        if step >= EQUILIBRATION and (step - EQUILIBRATION) % STRIDE == 0:
            frames.append((x % box, e, f, w))
    return frames


def write_system(path, types, box_list, frames):
    path.mkdir(parents=True, exist_ok=True)
    np.savetxt(path / "type.raw", types, fmt="%d")
    (path / "type_map.raw").write_text("\n".join(TYPE_MAP) + "\n")
    s = path / "set.000"
    s.mkdir(exist_ok=True)
    np.save(s / "coord.npy", np.array([f[0].ravel() for f in frames]))
    np.save(s / "box.npy", np.array([(np.eye(3) * b).ravel() for b in box_list]))
    np.save(s / "energy.npy", np.array([f[1] for f in frames]))
    np.save(s / "force.npy", np.array([f[2].ravel() for f in frames]))
    np.save(s / "virial.npy", np.array([f[3].ravel() for f in frames]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--trajectory-holdout", action="store_true",
                        help="also write a split holding out two complete trajectories")
    args = parser.parse_args()
    rng = np.random.default_rng(2024)
    types = np.repeat(np.arange(2), N_PER_TYPE)
    rng.shuffle(types)
    box0 = (len(types) / DENSITY) ** (1 / 3)
    frames, boxes, held_out = [], [], []
    for temperature in TEMPERATURES:
        for scale in BOX_SCALES:
            box = box0 * scale
            assert box > 2 * R_CUT
            run = langevin_run(rng, types, box, temperature)
            frames += run
            boxes += [box] * len(run)
            held_out += [(temperature, scale) in HELD_OUT_TRAJECTORIES] * len(run)
            print(f"T = {temperature:5.0f} K, box = {box:.2f} Å: "
                  f"<E>/N = {np.mean([f[1] for f in run]) / len(types):+.4f} eV")
    order = rng.permutation(len(frames))
    n_valid = len(frames) // 10
    def write_split(out, train, valid):
        for name, idx in (("train", train), ("valid", valid)):
            write_system(out / name, types, [boxes[i] for i in idx], [frames[i] for i in idx])

    write_split(args.output, order[n_valid:], order[:n_valid])
    if args.trajectory_holdout:
        mask = np.asarray(held_out)
        write_split(args.output / "trajectory", np.flatnonzero(~mask), np.flatnonzero(mask))
    # Largest neighbor counts within R_CUT, to choose sel.
    worst = np.zeros(2, dtype=int)
    for (x, *_), box in zip(frames, boxes):
        d = x[None, :, :] - x[:, None, :]
        d -= box * np.round(d / box)
        near = (np.linalg.norm(d, axis=-1) < R_CUT) & ~np.eye(len(x), dtype=bool)
        for t in range(2):
            worst[t] = max(worst[t], near[:, types == t].sum(axis=1).max())
    print(f"{len(frames)} frames; most neighbors of each type within {R_CUT} Å: {worst}")


if __name__ == "__main__":
    main()
