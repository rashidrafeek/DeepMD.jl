# Agreement with deepmd-kit's PyTorch backend on the generated fixtures.

@testset "fixtures: $name" for name in SUPPORTED_MODELS
    pot = DeepPotential(model_path(name))
    @testset "$config" for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = fixture_reference(name, config)
        r = evaluate(pot, x, cell, types; atomic=true)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.forces ≈ ref.forces atol = 1e-10
        @test r.virial ≈ ref.virial atol = 1e-10
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        @test r.atom_virial ≈ ref.atom_virial atol = 1e-10
        # Energy-only and non-atomic paths agree with the full one.
        e_only = evaluate(pot, x, cell, types; forces=false, atomic=true)
        @test e_only.energy ≈ r.energy
        @test e_only.atom_energy ≈ r.atom_energy
        plain = evaluate(pot, x, cell, types)
        @test plain.forces == r.forces
        @test plain.virial ≈ r.virial
    end
end

# Single precision against the double-precision references, for one model of each kind.
# Near the cutoff the switch function must keep its precision: there it once rounded to
# zero, which turned DPA-1's direction derivatives into errors of thousands of eV/Å. The
# dpa2 fixture model is ill-conditioned: rounding the coordinates of dense_overflow to
# single precision changes its forces by 3e-3 eV/Å, in double precision.
const SINGLE_PRECISION_MODELS = ["se_e2_a", "se_e2_r", "se_e3", "dpa1", "se_e3_tebd", "dpa1_zbl", "dpa2", "dpa3"]

@testset "single precision: $name" for name in SINGLE_PRECISION_MODELS
    pot = DeepPotential(model_path(name); precision=Float32)
    tol = name == "dpa2" ? 3e-3 : 1e-4
    @testset "$config" for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = fixture_reference(name, config)
        r = evaluate(pot, x, cell, types)
        @test r.energy isa Float32
        @test r.energy ≈ ref.energy atol = tol * max(1, abs(ref.energy))
        @test maxdiff(r.forces, ref.forces) <= tol * max(1, maximum(abs, ref.forces; init=0))
        @test maxdiff(r.virial, ref.virial) <= tol * max(1, maximum(abs, ref.virial))
    end
end

# Zygote with the frame and atomic parameters; dpa1_default_fparam's default takes the same
# code.
@testset "fixtures: $name" for name in PARAMETER_MODELS
    pot = DeepPotential(model_path(name))
    zygote = EXTENDED || name == "se_e2_a_fparam" ? DeepPotential(model_path(name); backend=AutoZygote()) : nothing
    @testset "$config" for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = fixture_reference(name, config)
        r = evaluate(pot, x, cell, types; atomic=true, ref.fparam, ref.aparam)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.forces ≈ ref.forces atol = 1e-10
        @test r.virial ≈ ref.virial atol = 1e-10
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        @test r.atom_virial ≈ ref.atom_virial atol = 1e-10
        @test evaluate(pot, x, cell, types; forces=false, ref.fparam, ref.aparam).energy ≈ r.energy
        zygote === nothing && continue
        rz = evaluate(zygote, x, cell, types; ref.fparam, ref.aparam)
        @test rz.energy ≈ r.energy rtol = 1e-12
        @test rz.forces ≈ r.forces atol = 1e-12
    end
end

@testset "fixtures: $name" for name in CHARGE_SPIN_MODELS
    pot = DeepPotential(model_path(name))
    @testset "$config" for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = fixture_reference(name, config)
        @test (ref.charge_spin === nothing) == (config == "triclinic")
        r = evaluate(pot, x, cell, types; atomic=true, ref.charge_spin)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.forces ≈ ref.forces atol = 1e-10
        @test r.virial ≈ ref.virial atol = 1e-10
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        @test r.atom_virial ≈ ref.atom_virial atol = 1e-10
        @test evaluate(pot, x, cell, types; forces=false, ref.charge_spin).energy ≈ r.energy
    end
end

# Energies against deepmd-kit's NumPy backend, forces against finite differences (and in
# test/pullbacks.jl against the generic code's energies).
@testset "fixtures: $name (energies)" for name in ENERGY_ONLY_MODELS
    pot = DeepPotential(model_path(name); skin=0.0)
    @testset "$config" for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = fixture_reference(name, config)
        r = evaluate(pot, x, cell, types; atomic=true)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        config in ("triclinic", "cluster") || continue
        h = 1e-5
        E(x) = evaluate(pot, x, cell, types; forces=false).energy
        for (a, i) in ((2, 3), (1, 8), (3, 12))
            xp, xm = copy(x), copy(x)
            xp[a, i] += h
            xm[a, i] -= h
            @test r.forces[a, i] ≈ -(E(xp) - E(xm)) / 2h atol = 1e-8
        end
    end
end

@testset "frame and atomic parameters" begin
    (; x, cell, types) = fixture_config("triclinic")
    ref = fixture_reference("se_e2_a_fparam", "triclinic")
    n = size(x, 2)
    pot = DeepPotential(model_path("se_e2_a_fparam"))
    @test size(ref.aparam) == (3, n)
    e = evaluate(pot, x, cell, types; ref.fparam, ref.aparam).energy
    # Given to the potential, as Molly needs; aparam also flattened as deepmd-kit takes it.
    @test evaluate(DeepPotential(model_path("se_e2_a_fparam"); ref.fparam, ref.aparam), x, cell, types).energy == e
    @test evaluate(pot, x, cell, types; ref.fparam, aparam=vec(ref.aparam)).energy == e
    @test evaluate(pot, x, cell, types; fparam=ref.fparam .+ 0.1, ref.aparam).energy != e
    @test_throws "pass fparam" evaluate(pot, x, cell, types; ref.aparam)
    @test_throws "pass aparam" evaluate(pot, x, cell, types; ref.fparam)
    @test_throws DimensionMismatch evaluate(pot, x, cell, types; fparam=[1.0], ref.aparam)
    @test_throws DimensionMismatch evaluate(pot, x, cell, types; ref.fparam, aparam=ref.aparam[:, 2:end])
    @test_throws "no frame parameters" evaluate(DeepPotential(model_path("se_e2_a")), x, cell, types; fparam=[1.0])
    # The default frame parameters, unless others are given.
    pot = DeepPotential(model_path("dpa1_default_fparam"))
    @test pot.model.fitting.default_fparam == [0.3, -0.2]
    e = evaluate(pot, x, cell, types).energy
    @test evaluate(pot, x, cell, types; fparam=[0.3, -0.2]).energy == e
    @test evaluate(pot, x, cell, types; fparam=[0.0, 0.0]).energy != e
end

@testset "charge and spin" begin
    (; x, cell, types) = fixture_config("small_cubic")
    pot = DeepPotential(model_path("dpa3_charge_spin"))
    @test DeepMDMolly.charge_spin_embedding(pot.model).default == (0, 1)
    e = evaluate(pot, x, cell, types).energy
    @test evaluate(pot, x, cell, types; charge_spin=(0, 1)).energy == e
    @test evaluate(pot, x, cell, types; charge_spin=[0.0, 1.0]).energy == e
    e_ion = evaluate(pot, x, cell, types; charge_spin=(1, 2)).energy
    @test e_ion != e
    # Given to the potential, as Molly needs.
    @test evaluate(DeepPotential(model_path("dpa3_charge_spin"); charge_spin=(1, 2)), x, cell, types).energy == e_ion
    @test_throws "charge must be an integer in [-100, 100)" evaluate(pot, x, cell, types; charge_spin=(100, 1))
    @test_throws "charge must be an integer" evaluate(pot, x, cell, types; charge_spin=(0.5, 1))
    @test_throws "multiplicity must be an integer in [0, 100)" evaluate(pot, x, cell, types; charge_spin=(0, -1))
    @test_throws DimensionMismatch evaluate(pot, x, cell, types; charge_spin=[0])
    @test_throws "no charge and spin" evaluate(DeepPotential(model_path("dpa3")), x, cell, types; charge_spin=(0, 1))
end

@testset "unsupported models fail cleanly" begin
    tree = read_dp(model_path("se_e2_a"))["model"]
    tree["descriptor"]["type"] = "dpa4"
    @test_throws "descriptor \"dpa4\" is not supported" DeepMDMolly.build_model(tree, Float64)
    # Only deepmd-kit's TensorFlow backend implements tot_ener_zero, but a .dp file
    # converted from such a model keeps the flag.
    tree = read_dp(model_path("se_e2_a"))["model"]
    tree["fitting"]["tot_ener_zero"] = true
    @test_throws "tot_ener_zero" DeepMDMolly.build_model(tree, Float64)
end

@testset "model loading" begin
    model, ps, st = load_model(model_path("se_e2_a"))
    @test model.type_map == ["O", "H", "C"]
    @test DeepMDMolly.cutoff(model) == 4.0
    @test repr(DeepPotential(model_path("se_e2_a"))) == "DeepPotential(DescrptSeA, type_map=[\"O\", \"H\", \"C\"], rcut=4.0)"
    @test DeepMDMolly.neighbor_specs(model) == (DeepMDMolly.NeighborSpec(4.0, [16, 28, 10], false),)
    @test size(st.descriptor.davg) == (4, 54, 3)
    @test length(ps.descriptor.embeddings) == 3
    @test length(load_model(model_path("se_e2_a_two_side"))[2].descriptor.embeddings) == 9
    # atom_ener [1.0, None, -0.5] removes the vacuum contribution of O and C; with mixed
    # types, any atom_ener removes it for all types.
    @test model.fitting.vacuum == [false, false, false]
    @test load_model(model_path("se_e2_a_atom_ener"))[1].fitting.vacuum == [true, false, true]
    @test load_model(model_path("dpa1_atom_ener"))[1].fitting.vacuum == [true, true, true]
    # Float32 evaluation stays close to Float64.
    (; x, cell, types) = fixture_config("large_cubic")
    pot32 = DeepPotential(model_path("se_e2_a"); precision=Float32)
    ref = fixture_reference("se_e2_a", "large_cubic")
    r32 = evaluate(pot32, x, cell, types)
    @test r32.energy isa Float32
    @test r32.energy ≈ ref.energy rtol = 1e-5
    @test r32.forces ≈ ref.forces rtol = 1e-3
    tree = read_dp(model_path("se_e2_a"))
    @test tree["model"]["descriptor"]["type"] == "se_e2_a"
    @test size(tree["model"]["fitting"]["nets"]["networks"][1]["layers"][1]["@variables"]["w"]) == (32, 128)
    # write_dp round trip.
    path = write_dp(joinpath(mktempdir(), "copy.dp"), tree)
    r = evaluate(DeepPotential(path), x, cell, types)
    @test r.energy == ref.energy || r.energy ≈ ref.energy
    @test r.forces ≈ ref.forces atol = 1e-10
    @test read_dp(path)["model"]["descriptor"]["sel"] == [16, 28, 10]
end
