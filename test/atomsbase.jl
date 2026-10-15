# The AtomsCalculators interface on AtomsBase systems.

using AtomsBase
using AtomsCalculators
using AtomsCalculators.Testing: test_energy_forces_virial
using StaticArrays
using Unitful

const SYMBOLS = [:O, :H, :C]

function fixture_system(config; unit=u"Å")
    (; x, cell, types) = fixture_config(config)
    atoms = [Atom(SYMBOLS[t], uconvert.(unit, SVector{3}(x[:, i]) .* u"Å")) for (i, t) in enumerate(types)]
    cell === nothing && return isolated_system(atoms)
    box = tuple((uconvert.(unit, SVector{3}(cell[:, k]) .* u"Å") for k in 1:3)...)
    return periodic_system(atoms, box)
end

@testset "AtomsCalculators" begin
    pot = DeepPotential(model_path("se_e2_a"))
    for config in ("triclinic", "cluster")
        sys = fixture_system(config)
        ref = fixture_reference("se_e2_a", config)
        test_energy_forces_virial(sys, pot)
        e = AtomsCalculators.potential_energy(sys, pot)
        @test unit(e) == u"eV"
        @test ustrip(e) ≈ ref.energy atol = 1e-10
        f = AtomsCalculators.forces(sys, pot)
        @test f isa Vector{<:SVector{3}}
        @test ustrip.(u"eV/Å", reduce(hcat, f)) ≈ ref.forces atol = 1e-10
        v = AtomsCalculators.virial(sys, pot)
        @test ustrip.(u"eV", v) ≈ ref.virial atol = 1e-10
        efv = AtomsCalculators.energy_forces_virial(sys, pot)
        @test efv.energy ≈ e
        @test efv.forces == f
        @test efv.virial == v
        buf = fill(SVector(1.0, 2.0, 3.0)u"eV/Å", length(sys))
        AtomsCalculators.forces!(buf, sys, pot)   # adds to the buffer
        @test buf == f .+ Ref(SVector(1.0, 2.0, 3.0)u"eV/Å")
        @test AtomsCalculators.calculate(AtomsCalculators.Energy(), sys, pot).energy ≈ e
        # Other length units are converted.
        sys_nm = fixture_system(config; unit=u"nm")
        @test AtomsCalculators.potential_energy(sys_nm, pot) ≈ e
    end
    # Species outside the type map, and mixed periodicity, are rejected.
    atoms = [Atom(:Fe, [0.0, 0, 0]u"Å"), Atom(:O, [1.5, 0, 0]u"Å")]
    @test_throws ArgumentError AtomsCalculators.potential_energy(isolated_system(atoms), pot)
    box = ([5.0, 0, 0]u"Å", [0, 5.0, 0]u"Å", [0, 0, 5.0]u"Å")
    slab = FlexibleSystem([Atom(:O, [0.0, 0, 0]u"Å"), Atom(:H, [1.0, 0, 0]u"Å")];
                          cell_vectors=box, periodicity=(true, true, false))
    @test_throws ArgumentError AtomsCalculators.potential_energy(slab, pot)
end
