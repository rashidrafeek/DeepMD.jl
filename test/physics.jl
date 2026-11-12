# Forces and virials as derivatives of the energy, and the symmetries of the model.

energy_at(pot, x, cell, types) = evaluate(x, cell, types, pot; forces=false).energy

@testset "derivatives: $name" for name in SUPPORTED_MODELS
    pot = DeepPotential(model_path(name); skin=0.0)
    (; x, cell, types) = fixture_config("triclinic")
    r = evaluate(x, cell, types, pot)
    h = 1e-5
    for (a, i) in ((1, 1), (2, 7), (3, 19))
        xp, xm = copy(x), copy(x)
        xp[a, i] += h
        xm[a, i] -= h
        fd = -(energy_at(pot, xp, cell, types) - energy_at(pot, xm, cell, types)) / 2h
        @test r.forces[a, i] ≈ fd atol = 1e-8
    end
    # Under a strain x -> (I + ε) x of positions and cell, W = -(∂E/∂ε)ᵀ. The central
    # differences with steps h and h/2 are combined to cancel their h² errors (dpa2's third
    # derivative along these strains is about 1e4 eV).
    function strain_difference(h)
        W = zeros(3, 3)
        for a in 1:3, b in 1:3
            ε = zeros(3, 3)
            ε[a, b] = h
            Ep = energy_at(pot, (I + ε) * x, (I + ε) * cell, types)
            Em = energy_at(pot, (I - ε) * x, (I - ε) * cell, types)
            W[b, a] = -(Ep - Em) / 2h
        end
        return W
    end
    W_fd = (4 .* strain_difference(h / 2) .- strain_difference(h)) ./ 3
    # The difference quotient's error grows with the energy, hundreds of eV with a ZBL table.
    @test r.virial ≈ W_fd atol = 1e-8 rtol = 1e-8
end

# "force derivatives" (test/pullbacks.jl) compares every model's gradient with Zygote's;
# this checks the forces, virials and per-atom values computed from it, so by default one
# model for each way they are computed: atom and pair exclusions and linear models. The
# extended tests add a message-passing model, whose per-atom virials take three more
# gradients (Zygote takes about 2 minutes to compile it).
const AD_BACKEND_MODELS = EXTENDED ? [setdiff(SUPPORTED_MODELS, MESSAGE_PASSING_MODELS); "dpa3_compress"] :
                          ["se_e2_a", "se_e2_a_exclude", "dpa1_exclude", "dpa1_zbl"]

@testset "AD backends agree with the built-in derivatives" begin
    (; x, cell, types) = fixture_config("triclinic")
    for name in AD_BACKEND_MODELS
        r = evaluate(x, cell, types, DeepPotential(model_path(name)); atomic=true)
        rz = evaluate(x, cell, types, DeepPotential(model_path(name); backend=AutoZygote()); atomic=true)
        @test rz.energy ≈ r.energy rtol = 1e-12
        @test rz.forces ≈ r.forces atol = 1e-12
        @test rz.virial ≈ r.virial atol = 1e-12
        @test rz.atom_energy ≈ r.atom_energy atol = 1e-12
        @test rz.atom_virial ≈ r.atom_virial atol = 1e-12
    end
end

# A type with sel 0 has no neighbor slots: the se_e2_a fixtures without C's section.
@testset "sel 0 for a type: $name" for name in ("se_e2_a", "se_e2_a_two_side")
    tree = read_dp(model_path(name))["model"]
    d = tree["descriptor"]
    kept = 1:sum(d["sel"][1:2])
    d["sel"] = [d["sel"][1:2]; 0]
    for k in ("davg", "dstd")
        d["@variables"][k] = d["@variables"][k][:, kept, :]
    end
    model, ps, st = DeepMDMolly.build_model(tree, Float64)
    (; x, cell, types) = fixture_config("triclinic")
    @test 3 in types
    r = evaluate(x, cell, types, DeepPotential(model, ps, st); atomic=true)
    @test evaluate(x, cell, types, DeepPotential(model, ps, st); forces=false).energy ≈ r.energy rtol = 1e-12
    @test sum(r.atom_energy) ≈ r.energy rtol = 1e-12
    rz = evaluate(x, cell, types, DeepPotential(model, ps, st; backend=AutoZygote()))
    @test rz.forces ≈ r.forces atol = 1e-12
    @test rz.virial ≈ r.virial atol = 1e-12
end

@testset "invariances" begin
    pot = DeepPotential(model_path("se_e2_a"); skin=0.0)
    (; x, cell, types) = fixture_config("triclinic")
    r = evaluate(x, cell, types, pot; atomic=true)
    @test sum(r.forces; dims=2) ≈ zeros(3, 1) atol = 1e-10
    @test r.virial ≈ r.virial' atol = 1e-10
    @test dropdims(sum(r.atom_virial; dims=3); dims=3) ≈ r.virial atol = 1e-10
    # Rotation of positions and cell.
    θ = 0.7
    Q = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1] * [1 0 0; 0 cos(1.1) -sin(1.1); 0 sin(1.1) cos(1.1)]
    rq = evaluate(Q * x, Q * cell, types, pot)
    @test rq.energy ≈ r.energy rtol = 1e-12
    @test rq.forces ≈ Q * r.forces atol = 1e-10
    @test rq.virial ≈ Q * r.virial * Q' atol = 1e-10
    # Translation, and periodic images of atoms.
    rt = evaluate(x .+ [0.3, -1.7, 2.2], cell, types, pot)
    @test rt.energy ≈ r.energy rtol = 1e-12
    @test rt.forces ≈ r.forces atol = 1e-10
    ri = evaluate(x .+ cell * rand(Xoshiro(4), -2:2, 3, size(x, 2)), cell, types, pot)
    @test ri.energy ≈ r.energy rtol = 1e-12
    @test ri.forces ≈ r.forces atol = 1e-10
    # Permutation of atoms.
    p = randperm(Xoshiro(3), size(x, 2))
    rp = evaluate(x[:, p], cell, types[p], pot; atomic=true)
    @test rp.energy ≈ r.energy rtol = 1e-12
    @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    @test rp.atom_energy ≈ r.atom_energy[p] atol = 1e-12
    @test rp.atom_virial ≈ r.atom_virial[:, :, p] atol = 1e-10
    # Errors.
    @test_throws ArgumentError evaluate(x, cell, fill(4, size(x, 2)), pot)
    @test_throws DimensionMismatch evaluate(x, cell, types[1:end-1], pot)
end

# Displacements are computed from Float64 positions whatever the model's precision, so a
# Float32 model gives the same results wherever the structure sits. (Converting positions
# first gave force errors of 1e-5 eV/Å at 1000 Å for DPA-1.)
@testset "single precision far from the origin: $name" for name in ("se_e2_a", "dpa1")
    (; x, cell, types) = fixture_config("triclinic")
    pot = DeepPotential(model_path(name); precision=Float32)
    near = evaluate(x, cell, types, pot)
    for offset in (1e3, 1e5)
        far = evaluate(x .+ offset, cell, types, pot)
        @test far.energy ≈ near.energy rtol = 1e-6
        @test maxdiff(far.forces, near.forces) <= 1e-6 * maximum(abs, near.forces)
    end
end

@testset "bad inputs" begin
    pot = DeepPotential(model_path("se_e2_a"))
    (; x, cell, types) = fixture_config("triclinic")
    @test_throws "no atoms" evaluate(zeros(3, 0), cell, Int[], pot)
    @test_throws "finite" evaluate(fill(NaN, size(x)), cell, types, pot)
    @test_throws "finite" evaluate(x, fill(Inf, 3, 3), types, pot)
    @test_throws "singular" evaluate(x, [1.0 0 1; 0 1 0; 0 0 0], types, pot)
    @test_throws DimensionMismatch evaluate(x[1:2, :], cell, types, pot)
    @test_throws DimensionMismatch evaluate(x, cell[1:2, :], types, pot)
    # Model files: a missing one, PyTorch and text graphs, unknown extensions, and files
    # that are not deepmd-kit's.
    dir = mktempdir()
    @test_throws "no model file" DeepPotential(joinpath(dir, "missing.dp"))
    for (file, message) in (("model.pth", "convert-backend"), ("model.pt", "convert-backend"),
                            ("model.pbtxt", "text format"), ("model.xyz", "extension"),
                            ("model.dp", "not HDF5"))
        write(joinpath(dir, file), "not a model")
        @test_throws message DeepPotential(joinpath(dir, file))
    end
    h5open(f -> f["data"] = [1.0], joinpath(dir, "other.dp"), "w")
    @test_throws "no model description" DeepPotential(joinpath(dir, "other.dp"))
end

# Every part of a linear model receives the same frame parameters, so parts that take
# different ones are rejected when the model is built.
@testset "linear models: parts with other inputs" begin
    tree = read_dp(model_path("dpa1_linear"))["model"]
    plain = read_dp(model_path("se_e2_a"))["model"]
    with_fparam = read_dp(model_path("se_e2_a_fparam"))["model"]
    @test plain["type_map"] == with_fparam["type_map"] == tree["type_map"]
    DeepMDMolly.build_model(merge(tree, Dict("models" => [plain, plain])), Float64)   # builds
    @test_throws "different frame or atomic parameters" DeepMDMolly.build_model(
        merge(tree, Dict("models" => [plain, with_fparam])), Float64)
end

# deepmd-kit's per-atom virials of message-passing models depend on the positions wrapped
# into the cell, which moving an atom by a lattice vector leaves alone.
@testset "message passing: invariances, $name" for name in ("dpa2", "dpa3")
    (; x, cell, types) = fixture_config("small_cubic")
    n = size(x, 2)
    θ = 0.7
    Q = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
    pot = DeepPotential(model_path(name); skin=0.0)
    r = evaluate(x, cell, types, pot; atomic=true)
    rq = evaluate(Q * x, Q * cell, types, pot)
    @test rq.energy ≈ r.energy rtol = 1e-12
    @test rq.forces ≈ Q * r.forces atol = 1e-10
    @test rq.virial ≈ Q * r.virial * Q' atol = 1e-10
    p = [1; 1 .+ randperm(Xoshiro(3), n - 1)]
    rp = evaluate(x[:, p], cell, types[p], pot; atomic=true)
    @test rp.energy ≈ r.energy rtol = 1e-12
    @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    @test rp.atom_virial ≈ r.atom_virial[:, :, p] atol = 1e-10
    xs = copy(x)
    xs[:, 2] .+= cell[:, 1] .- 2 .* cell[:, 3]
    rs = evaluate(xs, cell, types, pot; atomic=true)
    @test rs.forces ≈ r.forces atol = 1e-10
    @test rs.atom_virial ≈ r.atom_virial atol = 1e-10
end

@testset "DPA-1 invariances and the first atom" begin
    (; x, cell, types) = fixture_config("small_cubic")
    n = size(x, 2)
    θ = 0.9
    Q = [cos(θ) 0 sin(θ); 0 1 0; -sin(θ) 0 cos(θ)]
    for name in ("dpa1", "se_atten_v2")
        pot = DeepPotential(model_path(name); skin=0.0)
        r = evaluate(x, cell, types, pot)
        rq = evaluate(Q * x, Q * cell, types, pot)
        @test rq.energy ≈ r.energy rtol = 1e-12
        @test rq.forces ≈ Q * r.forces atol = 1e-10
        rt = evaluate(x .+ [1.3, 0.2, -0.6], cell, types, pot)
        @test rt.energy ≈ r.energy rtol = 1e-12
        # Permutations that keep the first atom first.
        p = [1; 1 .+ randperm(Xoshiro(2), n - 1)]
        rp = evaluate(x[:, p], cell, types[p], pot)
        @test rp.energy ≈ r.energy rtol = 1e-12
        @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    end
    # In concat mode the empty neighbor slots carry the first atom's type, as in deepmd-kit,
    # so the energy depends on which atom comes first. deepmd-kit 3.2.0's energies (PyTorch
    # backend) with the first atom of each type moved to the front:
    pot = DeepPotential(model_path("dpa1"))
    for (t, e) in zip(1:3, (13.538390747486105, 13.496364666642599, 13.48873854939286))
        i = findfirst(==(t), types)
        p = [i; setdiff(1:n, i)]
        @test evaluate(x[:, p], cell, types[p], pot; forces=false).energy ≈ e atol = 1e-10
    end
end
