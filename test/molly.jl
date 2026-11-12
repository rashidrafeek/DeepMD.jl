# DeepPotential as a Molly general interaction: units, virials, and simulations with a
# trained model.

# Molly also exports `Atom` and `total_energy`, which the earlier test files take from
# AtomsBase and DeepMDMolly; on Julia 1.10, `using Molly` would warn about the clash.
import Molly
using Molly: AtomData, CRescaleBarostat, CubicBoundary, Langevin, MonteCarloBarostat,
             ScalarPressureLogger, System, TotalEnergyLogger, TriclinicBoundary,
             VelocityVerlet, forces, kinetic_energy, mass, potential_energy, pressure,
             random_velocity, simulate!, temperature, volume
using Statistics: mean
using StaticArrays
using Unitful

const ELEMENTS = ["O", "H", "C"]
const MASSES = [15.999, 1.008, 12.011]

# A Molly system for a fixture structure, in nm and kJ/mol, or unitless in the same units.
function molly_system(config, pot; units::Bool=true, energy_units=u"kJ * mol^-1",
                      force_units=u"kJ * mol^-1 * nm^-1")
    (; x, cell, types) = fixture_config(config)
    nm = units ? u"nm" : 1
    coords = [SVector{3}(x[:, i]) .* (0.1 * nm) for i in axes(x, 2)]
    boundary = if cell === nothing
        CubicBoundary(Inf * nm)
    elseif isdiag(cell)
        CubicBoundary(SVector{3}(diag(cell)) .* (0.1 * nm))
    else
        TriclinicBoundary(SVector{3}([SVector{3}(cell[:, k]) .* (0.1 * nm) for k in 1:3]))
    end
    mass_unit = !units ? 1 : dimension(energy_units) == dimension(u"kJ/mol") ? u"g/mol" : u"u"
    atoms = [Molly.Atom(index=i, mass=MASSES[t] * mass_unit) for (i, t) in enumerate(types)]
    atoms_data = [AtomData(element=ELEMENTS[t]) for t in types]
    return System(; atoms, coords, boundary, atoms_data, general_inters=(pot,),
                  energy_units=units ? energy_units : NoUnits,
                  force_units=units ? force_units : NoUnits)
end

kj(e) = e * 96.48533212331002        # eV -> kJ/mol
kj_nm(f) = f * 964.8533212331002     # eV/Å -> kJ/mol/nm

@testset "Molly units and virial" begin
    pot = DeepPotential(model_path("se_e2_a"))
    for config in ("triclinic", "small_cubic", "cluster")
        ref = fixture_reference("se_e2_a", config)
        sys = molly_system(config, pot)
        F = forces(sys)
        @test unit(F[1][1]) == u"kJ * mol^-1 * nm^-1"
        @test ustrip.(reduce(hcat, F)) ≈ kj_nm.(ref.forces) atol = 1e-8
        @test ustrip(u"kJ/mol", potential_energy(sys)) ≈ kj(ref.energy) atol = 1e-8
        if fixture_config(config).cell !== nothing
            @test ustrip.(u"kJ/mol", Molly.virial(sys)) ≈ kj.(ref.virial) atol = 1e-8
        end
        # Unitless systems use nm and kJ/mol.
        sys_nu = molly_system(config, pot; units=false)
        @test reduce(hcat, forces(sys_nu)) ≈ kj_nm.(ref.forces) atol = 1e-8
        @test potential_energy(sys_nu) ≈ kj(ref.energy) atol = 1e-8
        # Per-particle energy units.
        sys_ev = molly_system(config, pot; energy_units=u"eV", force_units=u"eV/nm")
        @test ustrip(u"eV", potential_energy(sys_ev)) ≈ ref.energy atol = 1e-10
        @test ustrip.(u"eV/Å", reduce(hcat, forces(sys_ev))) ≈ ref.forces atol = 1e-10
    end
    # Elements must be given and be in the type map.
    sys = molly_system("cluster", pot)
    bad = System(sys; atoms_data=[AtomData(element="Fe") for _ in 1:length(sys)])
    @test_throws ArgumentError potential_energy(bad)
end

# Within a step, Molly asks for the energy of the structure whose forces it has just
# computed. That energy is reused, but not in other steps or outside a simulation (step 0).
@testset "Molly energy reuse within a step" begin
    pot = DeepPotential(model_path("se_e2_a"))
    sys = molly_system("small_cubic", pot)
    fs = Molly.zero_forces(sys)
    E(step_n; s=sys) = ustrip(u"kJ/mol", AtomsCalculators.potential_energy(s, pot; step_n))
    AtomsCalculators.forces!(fs, sys, pot; step_n=3)
    E0 = E(3)
    @test E0 ≈ kj(fixture_reference("se_e2_a", "small_cubic").energy) atol = 1e-8
    pot.st.out_bias .+= 0.5
    shift = kj(0.5 * length(sys))
    @test E(3) == E0
    @test E(4) ≈ E0 + shift
    @test E(0) ≈ E0 + shift
    # Translated: the same energy, but another structure.
    moved = System(sys; coords=[c .+ SVector(0.001, 0, 0)u"nm" for c in sys.coords])
    @test E(3; s=moved) ≈ E0 + shift
    AtomsCalculators.forces!(fs, sys, pot)   # step 0: forgets step 3's energy
    @test E(3) ≈ E0 + shift
end

# DPA-1's, DPA-2's and DPA-3's forces use hand-written derivatives too, so they work with
# Molly loaded.
@testset "Molly with $name" for name in ("dpa1", "se_atten_v2", "dpa2", "dpa3_compress")
    ref = fixture_reference(name, "triclinic")
    sys = molly_system("triclinic", DeepPotential(model_path(name)))
    @test ustrip.(reduce(hcat, forces(sys))) ≈ kj_nm.(ref.forces) atol = 1e-8
    @test ustrip(u"kJ/mol", potential_energy(sys)) ≈ kj(ref.energy) atol = 1e-8
    @test ustrip.(u"kJ/mol", Molly.virial(sys)) ≈ kj.(ref.virial) atol = 1e-8
end

# Simulations with the trained binary Lennard-Jones model (see fixtures/lj/README.md).

const LJ_MASSES = Dict("Ar" => 39.948u"g/mol", "Kr" => 83.798u"g/mol")

function lj_system(pot; temperature=100u"K", rng=Xoshiro(7), loggers=())
    frame = h5open(f -> read(f["frame_0"]), joinpath(FIXTURES, "lj_reference.h5"))
    x, cell = frame["coord"], frame["cell"]
    elements = ["Ar", "Kr"][frame["atype"] .+ 1]
    atoms = [Molly.Atom(index=i, mass=LJ_MASSES[e]) for (i, e) in enumerate(elements)]
    return System(; atoms, coords=[SVector{3}(x[:, i]) .* 0.1u"nm" for i in axes(x, 2)],
                  boundary=CubicBoundary(SVector{3}(diag(cell)) .* 0.1u"nm"),
                  velocities=[random_velocity(a.mass, temperature; rng) for a in atoms],
                  atoms_data=[AtomData(element=e) for e in elements], general_inters=(pot,),
                  loggers)
end

@testset "Molly simulations" begin
    pot = DeepPotential(joinpath(FIXTURES, "models", "lj_binary.dp"))
    # The fixture frames reproduce deepmd-kit's PyTorch predictions.
    h5open(joinpath(FIXTURES, "lj_reference.h5")) do f
        for k in 0:2
            g = f["frame_$k"]
            r = evaluate(read(g["coord"]), read(g["cell"]), read(g["atype"]) .+ 1, pot)
            @test r.energy ≈ read(g["energy"]) atol = 1e-10
            @test r.forces ≈ read(g["force"]) atol = 1e-10
            @test r.virial ≈ read(g["virial"]) atol = 1e-10
        end
    end

    # NVE: total energy is conserved.
    sys = lj_system(pot; loggers=(energy=TotalEnergyLogger(10),))
    simulate!(sys, VelocityVerlet(dt=0.002u"ps"), 1000)
    E = ustrip.(u"kJ/mol", values(sys.loggers.energy))
    KE = ustrip(u"kJ/mol", kinetic_energy(sys))
    @test all(isfinite, E)
    @test maximum(abs, E .- E[1]) < 1e-3 * KE
    @test DeepMDMolly.neighbor_rebuilds(pot) > 1    # candidates were rebuilt as atoms moved

    # NPT with the stochastic cell rescale barostat, which uses the virial. The target is
    # the system's own mean pressure, keeping the box near the training densities.
    sys = lj_system(pot; temperature=120u"K", loggers=(pressure=ScalarPressureLogger(5),))
    thermostat = Langevin(dt=0.002u"ps", temperature=120u"K", friction=2.0u"ps^-1")
    simulate!(sys, thermostat, 500)
    P0 = mean(values(sys.loggers.pressure)[20:end])
    V0 = volume(sys.boundary)
    barostat = CRescaleBarostat(P0, 0.5u"ps"; compressibility=2e-4u"bar^-1")
    npt = Langevin(dt=0.002u"ps", temperature=120u"K", friction=2.0u"ps^-1", coupling=(barostat,))
    volumes = typeof(V0)[]
    for _ in 1:10
        simulate!(sys, npt, 100)
        push!(volumes, volume(sys.boundary))
    end
    @test all(isfinite, ustrip.(volumes))
    @test !all(v -> v ≈ V0, volumes)                 # the box moved
    @test all(v -> 0.85 < v / V0 < 1.15, volumes)

    # Monte Carlo barostat: energies only, with the box changing between evaluations.
    sys = lj_system(pot; temperature=120u"K")
    mc = MonteCarloBarostat(P0, 120u"K", sys.boundary; n_steps=10)
    simulate!(sys, Langevin(dt=0.002u"ps", temperature=120u"K", friction=2.0u"ps^-1",
                            coupling=(mc,)), 300)
    @test 0.85 < volume(sys.boundary) / V0 < 1.15
    # After all those cell changes, evaluation agrees with a fresh potential.
    fresh = DeepPotential(joinpath(FIXTURES, "models", "lj_binary.dp"))
    @test ustrip.(reduce(hcat, forces(sys))) ≈ ustrip.(reduce(hcat, forces(System(sys; general_inters=(fresh,)))))
end
