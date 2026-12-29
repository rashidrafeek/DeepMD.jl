# Molecular dynamics with Molly

Molecular dynamics (MD) follows atoms through time by integrating Newton's equations of
motion with the forces from a potential. [Molly](https://github.com/JuliaMolSim/Molly.jl)
is a molecular simulation package written in Julia, and a [`DeepPotential`](@ref) can be
used in it like any other interaction. This tutorial simulates a liquid argon-krypton
mixture at constant temperature, at constant energy, and at constant pressure.

It assumes Molly is installed (`Pkg.add("Molly")`); see [Installation](@ref).

## Load the packages and the model

DeepMD's Molly support is loaded when both packages are. Molly also makes the
`u"..."` unit syntax (from Unitful) and the `SVector` static vectors (from StaticArrays)
available.

```@example md
using Molly
using DeepMD

pot = DeepPotential(pkgdir(DeepMD, "test", "fixtures", "models", "lj_binary.dp"))
```

As in [Getting started](@ref), this is a small model trained on liquid argon and krypton
that comes with DeepMD's tests.

!!! note "Name clashes with AtomsBase"
    Molly and AtomsBase both export a type called `Atom`. If you load both with `using`,
    write `Molly.Atom` or `AtomsBase.Atom` to say which one you mean.

## Build the system

Molly works in nanometers, kJ/mol and g/mol by default. DeepMD converts positions
to Å and the model's energies and forces from eV to the system's units, so you can use
any units Molly supports.

We place 64 atoms on a 4 × 4 × 4 grid in a periodic cubic box with sides of 1.54 nm,
alternating argon and krypton:

```@example md
L = 1.54u"nm"
boundary = CubicBoundary(L)

grid = vec([SVector(i, j, k) for i in 0:3, j in 0:3, k in 0:3])   # 64 grid points
coords = [(g .+ 0.5) .* (L / 4) for g in grid]
elements = [iseven(sum(g)) ? "Ar" : "Kr" for g in grid]
nothing # hide
```

Each atom needs a mass, and DeepMD needs each atom's element, which Molly keeps in
`AtomData`. The elements must be in the model's type map. We also give each atom a
random velocity drawn for a temperature of 100 K:

```@example md
using Random: Xoshiro
rng = Xoshiro(42)

masses = Dict("Ar" => 39.948u"g/mol", "Kr" => 83.798u"g/mol")
atoms = [Atom(index=i, mass=masses[e]) for (i, e) in enumerate(elements)]
atoms_data = [AtomData(element=e) for e in elements]
velocities = [random_velocity(atom.mass, 100u"K"; rng) for atom in atoms]
nothing # hide
```

Now the system. The potential goes in `general_inters`, Molly's slot for interactions
that compute the forces on all atoms at once. *Loggers* record quantities during the
simulation, here every 20 steps:

```@example md
sys = System(;
    atoms, coords, boundary, velocities, atoms_data,
    general_inters=(pot,),
    loggers=(
        temperature=TemperatureLogger(20),
        pressure=ScalarPressureLogger(20),
    ),
)
```

Molly doesn't need a neighbor finder for the potential: DeepMD finds the neighbors
itself, including all periodic images within the cutoff.

Molly's functions now give the energy and forces in the system's units:

```@example md
potential_energy(sys)
```

```@example md
forces(sys)[1]
```

The forces on the grid are zero to rounding, as each atom's surroundings are symmetric.

## Constant temperature

A Langevin integrator adds friction and random kicks that keep the system at a given
temperature (the NVT ensemble). A time step of 2 fs suits these heavy atoms. We run
2000 steps, 4 ps:

```@example md
thermostat = Langevin(dt=0.002u"ps", temperature=100u"K", friction=2.0u"ps^-1")
simulate!(sys, thermostat, 2_000; rng)
nothing # hide
```

The temperature over the last few logged steps, and its mean over the second half of the
run, once the system has settled:

```@example md
T = values(sys.loggers.temperature)
T[end-4:end]
```

```@example md
sum(T[51:end]) / length(T[51:end])
```

The temperature fluctuates around 100 K; the fluctuations are large because the system
is small. The pressure, from the virial that DeepMD provides:

```@example md
P = values(sys.loggers.pressure)
P_mean = sum(P[51:end]) / length(P[51:end])
```

## Constant energy

Without a thermostat, Newton's equations conserve the total energy (the NVE ensemble).
This makes a good check of a simulation's accuracy. We continue with the velocity Verlet
integrator, logging the total energy instead. `System(sys; ...)` makes a new system from
`sys` with some fields replaced; it shares the coordinates and velocities with `sys`, so
the simulation continues from where the last one ended:

```@example md
nve = System(sys; loggers=(energy=TotalEnergyLogger(10),))
simulate!(nve, VelocityVerlet(dt=0.002u"ps"), 1_000)

E = values(nve.loggers.energy)
extrema(E)
```

The total energy stays nearly constant: its changes are tiny next to the kinetic energy
of the atoms,

```@example md
kinetic_energy(nve)
```

## Constant pressure

A barostat lets the box change size to keep the pressure at a target (the NPT ensemble).
Barostats need the virial, which DeepMD computes along with the forces. Here we use
the stochastic cell rescaling barostat, `CRescaleBarostat`, inside the Langevin
integrator.

The test model was trained only at densities close to that of our box. To keep the box
near them, we target the mean pressure measured above; with a model trained for your
conditions, you would set the pressure you want to study, such as `1.0u"bar"`.

```@example md
barostat = CRescaleBarostat(P_mean, 0.5u"ps"; compressibility=2e-4u"bar^-1")
npt = Langevin(dt=0.002u"ps", temperature=100u"K", friction=2.0u"ps^-1",
               coupling=(barostat,))

npt_sys = System(sys; loggers=(volume=VolumeLogger(20),))
simulate!(npt_sys, npt, 2_000; rng)

V = values(npt_sys.loggers.volume)
extrema(V)
```

The box started at ``1.54^3 \approx 3.65`` nm³, and the barostat now changes its size to
keep the pressure near the target. A system of 64 atoms fluctuates strongly, so its
volume can wander by several percent; larger systems are much steadier.

## Saving a trajectory

To look at a simulation in a viewer such as VMD or OVITO, give the system a
`TrajectoryWriter` among its loggers. It writes the coordinates every given number of
steps, here every 100 steps to a PDB file:

```julia
sys = System(;
    atoms, coords, boundary, velocities, atoms_data,
    general_inters=(pot,),
    loggers=(writer=TrajectoryWriter(100, "trajectory.pdb"),),
)
simulate!(sys, thermostat, 10_000; rng)
```

## Tips

- Start Julia with several threads (for example `julia -t 6`); DeepMD evaluates the
  model in parallel. See [Performance](@ref).
- The potential reuses its list of candidate neighbors until an atom has moved more than
  half of the *skin*, 1 Å by default, or the box has changed. Set it with
  `DeepPotential(path; skin=...)`, in Å.
- Within a step, Molly may ask for the energy after computing the forces, for loggers
  and barostats. DeepMD then reuses the energy it computed with the forces, so
  logging the energy every step costs little.
- Models with frame or atomic parameters, or a total charge and spin, take them when the
  potential is created: `DeepPotential(path; fparam=[...], aparam=..., charge_spin=(0, 1))`.
  See [Evaluating with arrays](@ref).
- If your `AtomData` element strings differ from the model's type map, map them with
  `DeepPotential(path; species=Dict(:Ow => "O"))`.
- A GPU-backed `DeepPotential(path; device=CuArray, precision=Float32)` works directly in
  Molly; see [GPUs](@ref).
- Molly has many more simulators, loggers and analysis tools; see
  [Molly's documentation](https://juliamolsim.github.io/Molly.jl/stable/).
