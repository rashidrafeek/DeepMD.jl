# DeepMD (native Julia) against DeepMDPython.jl (deepmd-kit through Python) along a Molly
# trajectory of the trained Lennard-Jones fixture model.
#
# The trajectory is run with DeepMD; every logged frame is then evaluated by both
# packages, DeepMDPython.jl with `model.pth`, a PyTorch version of
# `test/fixtures/models/lj_binary.dp`. See README.md for the setup.

using DeepMD
import DeepMDPython
using Molly
using AtomsBase
import AtomsCalculators
using HDF5
using Printf
using StaticArrays
using Unitful

const FIXTURES = joinpath(@__DIR__, "..", "..", "test", "fixtures")
const MASSES = Dict("Ar" => 39.948u"g/mol", "Kr" => 83.798u"g/mol")

function lj_system(pot; temperature=120u"K")
    frame = h5open(f -> read(f["frame_0"]), joinpath(FIXTURES, "lj_reference.h5"))
    x, cell, types = frame["coord"], frame["cell"], frame["atype"] .+ 1
    elements = ["Ar", "Kr"][types]
    coords = [SVector{3}(x[:, i]) .* 0.1u"nm" for i in axes(x, 2)]
    boundary = CubicBoundary(SVector{3}(cell[1, 1], cell[2, 2], cell[3, 3]) .* 0.1u"nm")
    atoms = [Molly.Atom(index=i, mass=MASSES[e]) for (i, e) in enumerate(elements)]
    velocities = [random_velocity(a.mass, temperature) for a in atoms]
    return System(; atoms, coords, boundary, velocities, general_inters=(pot,),
                  atoms_data=[AtomData(element=e) for e in elements],
                  loggers=(coords=CoordinatesLogger(50),))
end

function atomsbase_system(sys, coords)
    atoms = [AtomsBase.Atom(Symbol(ad.element), uconvert.(u"Å", c)) for (ad, c) in zip(sys.atoms_data, coords)]
    return periodic_system(atoms, Tuple(uconvert.(u"Å", v) for v in AtomsBase.cell_vectors(sys.boundary)))
end

function main(pth)
    native = DeepMD.DeepPotential(joinpath(FIXTURES, "models", "lj_binary.dp"))
    python = DeepMDPython.DeepPotential(pth)
    sys = lj_system(native)
    simulate!(sys, Langevin(; dt=0.002u"ps", temperature=120u"K", friction=1.0u"ps^-1"), 2000)
    frames = values(sys.loggers.coords)
    worst = (energy=0.0, forces=0.0, virial=0.0)
    for (k, coords) in enumerate(frames)
        ab = atomsbase_system(sys, coords)
        a = AtomsCalculators.energy_forces_virial(ab, native)
        b = AtomsCalculators.energy_forces_virial(ab, python)
        de = abs(ustrip(u"eV", a.energy - b.energy))
        df = maximum(maximum(abs, ustrip.(u"eV/Å", fa - fb)) for (fa, fb) in zip(a.forces, b.forces))
        # DeepMDPython.jl returns deepmd-kit's f ⊗ r virial; DeepMD returns r ⊗ f.
        dv = maximum(abs, ustrip.(u"eV", a.virial - transpose(b.virial)))
        worst = (energy=max(worst.energy, de), forces=max(worst.forces, df), virial=max(worst.virial, dv))
        k % 10 == 1 && @printf("frame %3d: E = %.6f eV, |ΔE| = %.1e eV, max |ΔF| = %.1e eV/Å, max |ΔW| = %.1e eV\n",
                               k, ustrip(u"eV", a.energy), de, df, dv)
    end
    @printf("%d frames: max |ΔE| = %.1e eV, max |ΔF| = %.1e eV/Å, max |ΔW| = %.1e eV\n",
            length(frames), worst.energy, worst.forces, worst.virial)
end

main(ARGS[1])
