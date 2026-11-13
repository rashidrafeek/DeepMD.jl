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
    # The low-level interface evaluates with the parameters and state it is given.
    sys = fixture_system("triclinic")
    e = AtomsCalculators.potential_energy(sys, pot)
    ps, st = AtomsCalculators.get_parameters(pot), AtomsCalculators.get_state(pot)
    @test ps === pot.ps && st === pot.st
    shifted = merge(st, (; out_bias=st.out_bias .+ 0.5))
    r = AtomsCalculators.calculate(AtomsCalculators.Energy(), sys, pot, ps, shifted)
    @test r.energy ≈ e + 0.5u"eV" * length(sys)
    @test r.state === shifted
    @test AtomsCalculators.calculate(AtomsCalculators.Energy(), sys, pot).state === pot.st
    @test AtomsCalculators.calculate(AtomsCalculators.Energy(), sys, pot, nothing, shifted).energy ≈ r.energy
    both = AtomsCalculators.calculate((AtomsCalculators.Energy(), AtomsCalculators.Forces()), sys, pot, ps, shifted)
    @test both.energy ≈ r.energy
    @test reduce(hcat, both.forces) ≈ reduce(hcat, AtomsCalculators.forces(sys, pot))
    @test AtomsCalculators.potential_energy(sys, pot) ≈ e   # the potential is unchanged
    # set_state! returns a new potential.
    pot2 = AtomsCalculators.set_state!(pot, shifted)
    @test AtomsCalculators.potential_energy(sys, pot2) ≈ r.energy
    @test AtomsCalculators.potential_energy(sys, AtomsCalculators.set_parameters!(pot2, ps)) ≈ r.energy
    # Species outside the type map, and mixed periodicity, are rejected.
    atoms = [Atom(:Fe, [0.0, 0, 0]u"Å"), Atom(:O, [1.5, 0, 0]u"Å")]
    @test_throws ArgumentError AtomsCalculators.potential_energy(isolated_system(atoms), pot)
    box = ([5.0, 0, 0]u"Å", [0, 5.0, 0]u"Å", [0, 0, 5.0]u"Å")
    slab = FlexibleSystem([Atom(:O, [0.0, 0, 0]u"Å"), Atom(:H, [1.0, 0, 0]u"Å")];
                          cell_vectors=box, periodicity=(true, true, false))
    @test_throws ArgumentError AtomsCalculators.potential_energy(slab, pot)
    # A backend whose package is not loaded is rejected when the potential is built.
    @test_throws "using Enzyme" DeepPotential(model_path("se_e2_a"); backend=AutoEnzyme())
    # Views of CPU arrays are not device arrays.
    @test !DeepMDMolly.on_device(view(zeros(3, 4, 5), :, 1:2, :))
    @test !DeepMDMolly.on_device(reshape(view(zeros(3, 4), :, 1:2), 2, 3))
    # The potential is the last argument.
    (; x, cell, types) = fixture_config("cluster")
    @test_throws "last argument" evaluate(pot, x, cell, types)
end

# Atoms map to the type map by atom name, symbol and element, or through `species`.
@testset "species" begin
    pot = DeepPotential(model_path("se_e2_a"))
    (; x, cell, types) = fixture_config("cluster")
    e = evaluate(x, cell, types, pot).energy
    named(i, t) = Atom(ChemicalSpecies(SYMBOLS[t]; atom_name=Symbol(SYMBOLS[t], :W)), SVector{3}(x[:, i])u"Å")
    sys_named = isolated_system([named(i, t) for (i, t) in enumerate(types)])
    @test ustrip(AtomsCalculators.potential_energy(sys_named, pot)) ≈ e      # OW is an O
    deuterated = [Atom(t == 2 ? :D : SYMBOLS[t], SVector{3}(x[:, i])u"Å") for (i, t) in enumerate(types)]
    @test ustrip(AtomsCalculators.potential_energy(isolated_system(deuterated), pot)) ≈ e
    # A mapping applies to the most specific name it covers: here OW atoms count as H.
    swapped = DeepPotential(model_path("se_e2_a"); species=Dict(:OW => "H", "HW" => "O"))
    e_swapped = evaluate(x, cell, replace(types, 1 => 2, 2 => 1), pot).energy
    @test ustrip(AtomsCalculators.potential_energy(sys_named, swapped)) ≈ e_swapped
    @test_throws "not in the type map" DeepPotential(model_path("se_e2_a"); species=Dict(:D => "D"))
    @test_throws "species keyword" AtomsCalculators.potential_energy(
        isolated_system([Atom(:Fe, [0.0, 0, 0]u"Å")]), pot)
end

# The total charge and spin multiplicity come from the system's properties, unless given.
@testset "charge and multiplicity of AtomsBase systems" begin
    pot = DeepPotential(model_path("dpa3_charge_spin"))
    (; x, cell, types) = fixture_config("cluster")
    atoms = [Atom(SYMBOLS[t], SVector{3}(x[:, i])u"Å") for (i, t) in enumerate(types)]
    e_ion = evaluate(x, cell, types, pot; charge_spin=(1, 2)).energy
    e_neutral = evaluate(x, cell, types, pot; charge_spin=(0, 1)).energy
    ion = isolated_system(atoms; charge=1.0 * AtomsBase.UnitfulAtomic.e_au, multiplicity=2)
    @test ustrip(AtomsCalculators.potential_energy(ion, pot)) ≈ e_ion
    @test ustrip(AtomsCalculators.potential_energy(ion, pot; charge_spin=(0, 1))) ≈ e_neutral
    @test evaluate(ion, pot).energy ≈ e_ion
    @test evaluate(isolated_system(atoms), pot).energy ≈ evaluate(x, cell, types, pot).energy
    # Models without a charge and spin embedding ignore the properties.
    plain = DeepPotential(model_path("se_e2_a"))
    @test evaluate(ion, plain).energy ≈ evaluate(x, cell, types, plain).energy
end
