# TensorFlow frozen models (se_e2_a, se_e2_r and se_e3 plain and compressed, hybrid,
# se_atten, with exclusions, parameters or DP+ZBL) against deepmd-kit's TensorFlow backend.

using ADTypes: AutoForwardDiff

const TF_REFERENCES = joinpath(FIXTURES, "tf_reference.h5")
const TF_MODELS = ["se_e2_a_tf", "se_e2_a_tf_compressed", "se_e2_a_tf_one_side", "se_e2_a_tf_one_side_compressed",
                   "se_atten_tf", "se_atten_tf_one_side", "se_e2_a_tf_adjusted_sel", "se_atten_tf_adjusted_sel",
                   "se_e2_r_tf", "se_e2_r_tf_compressed", "se_e2_r_tf_one_side", "se_e2_r_tf_one_side_compressed",
                   "se_e3_tf", "se_e3_tf_compressed", "hybrid_tf", "se_e2_a_tf_exclude", "se_e2_r_tf_exclude",
                   "se_e2_a_tf_fparam", "se_e2_a_tf_zbl"]
tf_model_path(name) = joinpath(FIXTURES, "models", "$name.pb")

function tf_config(name)
    h5open(TF_REFERENCES) do f
        g = f["configs/$name"]
        (; x=read(g["coord"]), cell=haskey(g, "cell") ? read(g["cell"]) : nothing,
           types=read(g["atype"]) .+ 1)
    end
end

tf_configs() = h5open(f -> sort(keys(f["configs"])), TF_REFERENCES)

# With the frame and atomic parameters of the evaluation, if the model takes any.
function tf_reference(model, config)
    h5open(TF_REFERENCES) do f
        g = f["models/$model/$config"]
        (; energy=read(g["energy"]), forces=read(g["force"]), virial=read(g["virial"]),
           atom_energy=vec(read(g["atom_energy"])), atom_virial=read(g["atom_virial"]),
           fparam=haskey(g, "fparam") ? read(g["fparam"]) : nothing,
           aparam=haskey(g, "aparam") ? read(g["aparam"]) : nothing)
    end
end

@testset "TensorFlow models: $name" for name in TF_MODELS
    pot = DeepPotential(tf_model_path(name))
    @test DeepMDMolly.type_map(pot) == ["Ar", "Kr"]
    model = pot.model
    if endswith(name, "_zbl")
        @test model isa DeepMDMolly.LinearModel
        @test model.models[2] isa DeepMDMolly.PairTabModel
        # The pair table takes the descriptor's neighbors.
        @test allequal(DeepMDMolly.neighbor_specs(model))
    elseif startswith(name, "se_atten")
        @test model.descriptor isa DeepMDMolly.DescrptDPA1
        @test model.descriptor.zero_padding
    elseif startswith(name, "hybrid")
        @test model.descriptor isa DeepMDMolly.DescrptHybrid
        # Each descriptor has its own list.
        @test [spec.rcut for spec in DeepMDMolly.neighbor_specs(model)] == [6.0, 4.0]
        @test all(spec -> spec.per_type, DeepMDMolly.neighbor_specs(model))
    else
        compressed = endswith(name, "compressed")
        @test eltype(model.descriptor.embeddings) <: (compressed ? DeepMDMolly.TabulatedNet : DeepMDMolly.DPNet)
        # In crowded, TensorFlow's neighbor selection by type matters.
        @test only(DeepMDMolly.neighbor_specs(model)).per_type
    end
    # cluster, lj_frame and close_pair have a pair within 0.005 Å of the cutoff. There the
    # switch function keeps only about half its digits, rounding differently in deepmd-kit's
    # C++ (which evaluates it in another order); with attn_dotr, that gives se_atten force
    # differences of about 2e-11 eV/Å and virial differences of 1e-10 eV.
    vtol = startswith(name, "se_atten") ? 1e-9 : 1e-10
    @testset "$config" for config in tf_configs()
        (; x, cell, types) = tf_config(config)
        ref = tf_reference(name, config)
        r = evaluate(pot, x, cell, types; atomic=true, ref.fparam, ref.aparam)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.forces ≈ ref.forces atol = 1e-10
        @test r.virial ≈ ref.virial atol = vtol
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        if endswith(name, "_zbl")
            # TensorFlow splits each pair's virial from the table between its two atoms;
            # here, as for the network, it goes to the neighbor.
            @test dropdims(sum(r.atom_virial; dims=3); dims=3) ≈ r.virial atol = 1e-10
        else
            @test r.atom_virial ≈ ref.atom_virial atol = vtol
        end
        @test evaluate(pot, x, cell, types; forces=false, ref.fparam, ref.aparam).energy ≈ r.energy
    end
end

# Trained on from their frozen models with a larger sel, these models are still divided by
# the original number of neighbor slots.
@testset "TensorFlow models: adjusted sel" begin
    se_a = DeepPotential(tf_model_path("se_e2_a_tf_adjusted_sel")).model.descriptor
    @test (se_a.sel, se_a.original_nnei) == ([36, 28], 48)
    atten = DeepPotential(tf_model_path("se_atten_tf_adjusted_sel")).model.descriptor
    @test (atten.nnei, atten.original_nnei) == (40, 24)
    @test !haskey(read_pb(tf_model_path("se_e2_a_tf"))["model"]["descriptor"], "original_sel")
end

# The paths where two model trees differ.
function tree_differences(a, b, path="")
    a isa AbstractDict && b isa AbstractDict &&
        return mapreduce(k -> haskey(a, k) && haskey(b, k) ? tree_differences(a[k], b[k], "$path/$k") : ["$path/$k"],
                         vcat, sort!(collect(union(keys(a), keys(b)))); init=String[])
    a isa AbstractArray{<:Number} && b isa AbstractArray{<:Number} && return a == b ? String[] : [path]
    a isa AbstractVector && b isa AbstractVector && length(a) == length(b) &&
        return mapreduce(i -> tree_differences(a[i], b[i], "$path[$i]"), vcat, eachindex(a); init=String[])
    return isequal(a, b) ? String[] : [path]
end

# Written with write_dp, read_pb's trees match deepmd-kit's own conversions of the graphs
# to .dp, so deepmd-kit reads them. Only the first fitting layers' residual flags differ:
# deepmd-kit sets them, but TensorFlow never adds those layers' input, which with 32
# inputs and 16 outputs makes no difference here. deepmd-kit uses each layer's own flag.
@testset "TensorFlow models: deepmd-kit's .dp format, $name" for name in ("se_e2_a_tf", "se_e2_a_tf_one_side")
    ours = read_dp(write_dp(joinpath(mktempdir(), "$name.dp"), read_pb(tf_model_path(name))))
    theirs = read_dp(model_path(name))
    @test tree_differences(ours["model"], theirs["model"], "model") ==
          ["model/fitting/nets/networks[$t]/layers[1]/resnet" for t in 1:2]
    @test isempty(tree_differences(ours["model_def_script"], theirs["model_def_script"]))
    @test ours["@variables"] == theirs["@variables"]
end

@testset "TensorFlow models: conversion" begin
    (; x, cell, types) = tf_config("lj_frame")
    for name in ("se_e2_a_tf", "se_e2_a_tf_compressed", "se_e2_a_tf_adjusted_sel")
        path = write_dp(joinpath(mktempdir(), "$name.dp"), read_pb(tf_model_path(name)))
        converted = DeepPotential(path)
        @test evaluate(converted, x, cell, types).forces ≈ tf_reference(name, "lj_frame").forces atol = 1e-10
        # As a .dp file, the model selects neighbors as deepmd-kit's other backends do.
        @test !only(DeepMDMolly.neighbor_specs(converted.model)).per_type
    end
    # Compression changes the model only by the tables' interpolation error.
    plain = evaluate(DeepPotential(tf_model_path("se_e2_a_tf")), x, cell, types)
    compressed = evaluate(DeepPotential(tf_model_path("se_e2_a_tf_compressed")), x, cell, types)
    @test compressed.energy ≈ plain.energy rtol = 1e-6
    @test compressed.forces ≈ plain.forces rtol = 1e-3
    @test_throws ArgumentError read_pb(model_path("se_e2_a"))   # an HDF5 file, not a graph
end

# With tot_ener_zero, deepmd-kit subtracts the mean atomic energy; this is not supported.
@testset "TensorFlow models: tot_ener_zero" begin
    g = DeepMDMolly.TFGraph(tf_model_path("se_e2_a_tf"))
    script = DeepMDMolly.constant(g, "train_attr/training_script")
    model = DeepMDMolly.JSON.parse(script; dicttype=Dict{String, Any})["model"]
    @test DeepMDMolly.tf_model_tree(g, model) isa Dict
    model["fitting_net"]["tot_ener_zero"] = true
    @test_throws "tot_ener_zero" DeepMDMolly.tf_model_tree(g, model)
end

# TensorFlow's se_atten gives empty neighbor slots a zero type embedding, so unlike DPA-1
# from .dp files, its energy does not depend on which atom comes first.
@testset "TensorFlow se_atten: atom order and derivatives" for name in ("se_atten_tf", "se_atten_tf_one_side")
    model, ps, st = load_model(tf_model_path(name))
    pot = DeepPotential(model, ps, st; skin=0.0)
    (; x, cell, types) = tf_config("lj_frame")
    n = size(x, 2)
    r = evaluate(pot, x, cell, types)
    for t in 1:2
        i = findfirst(==(t), types)
        p = [i; setdiff(randperm(Xoshiro(3), n), i)]
        rp = evaluate(pot, x[:, p], cell, types[p])
        @test rp.energy ≈ r.energy rtol = 1e-12
        @test rp.forces ≈ r.forces[:, p] atol = 1e-10
    end
    # The hand-written force derivatives against Zygote on the generic code. They differ by
    # up to 1.5e-12 (cluster): for a neighbor 0.003 Å inside the cutoff, the squared
    # direction norm is below TensorFlow's floor, so the switch function's derivative
    # enters directly, and Zygote's, taken through the expanded polynomial, loses digits
    # that the hand-written one, in factored form, keeps.
    for config in tf_configs()
        (; x, cell, types) = tf_config(config)
        nb, order, ctx = DeepMDMolly.prepare(pot, x, cell, types)
        e, back = DeepMDMolly.model_pullback(model, nb.D, ctx, ps, st)
        Gz = only(Zygote.gradient(D -> DeepMDMolly.total_energy(D, model, ps, st, ctx), view(nb.D, :, :, :)))
        @test back(ones(length(e))) ≈ Gz rtol = 1e-11
    end
end

@testset "compressed models: derivatives" begin
    # close_pair reaches the tables' extrapolation range and small_triclinic beyond its end.
    for name in ("se_e2_a_tf_compressed", "se_e2_a_tf_one_side_compressed", "se_e2_r_tf_compressed", "se_e3_tf_compressed"),
        config in ("close_pair", "small_triclinic")
        pot = DeepPotential(tf_model_path(name); skin=0.0)
        (; x, cell, types) = tf_config(config)
        r = evaluate(pot, x, cell, types)
        h = 1e-6
        # The close pair is atoms 1 and 2.
        for i in (config == "close_pair" ? (1:4) : axes(x, 2)), a in 1:3
            xp, xm = copy(x), copy(x)
            xp[a, i] += h
            xm[a, i] -= h
            fd = -(energy_at(pot, xp, cell, types) - energy_at(pot, xm, cell, types)) / 2h
            @test r.forces[a, i] ≈ fd atol = 1e-6
        end
    end
    # The generic code paths, under Zygote and ForwardDiff.
    (; x, cell, types) = tf_config("small_triclinic")
    path = tf_model_path("se_e2_a_tf_compressed")
    r = evaluate(DeepPotential(path), x, cell, types)
    for backend in (AutoZygote(), AutoForwardDiff())
        rb = evaluate(DeepPotential(path; backend), x, cell, types)
        @test rb.energy ≈ r.energy rtol = 1e-12
        @test rb.forces ≈ r.forces atol = 1e-10
    end
    r32 = evaluate(DeepPotential(path; precision=Float32), x, cell, types)
    @test r32.energy isa Float32
    @test r32.energy ≈ r.energy rtol = 1e-5
    @test r32.forces ≈ r.forces rtol = 1e-3
end

# The hand-written derivatives against Zygote on the generic code, for the other kinds of
# model. close_pair has a pair within DP+ZBL's switching range.
@testset "TensorFlow models: Zygote, $name" for name in ("se_e2_r_tf", "se_e2_r_tf_compressed", "se_e3_tf_compressed",
                                                          "hybrid_tf", "se_e2_a_tf_exclude", "se_e2_r_tf_exclude",
                                                          "se_e2_a_tf_fparam", "se_e2_a_tf_zbl")
    (; x, cell, types) = tf_config("close_pair")
    ref = tf_reference(name, "close_pair")
    r = evaluate(DeepPotential(tf_model_path(name)), x, cell, types; ref.fparam, ref.aparam)
    rz = evaluate(DeepPotential(tf_model_path(name); backend=AutoZygote()), x, cell, types; ref.fparam, ref.aparam)
    @test rz.energy ≈ r.energy rtol = 1e-12
    @test rz.forces ≈ r.forces atol = 1e-10
    @test rz.virial ≈ r.virial atol = 1e-10
end

# The table lookup fused with se_e2_a's contraction against the two done separately, for
# inputs below the table, in both its parts and beyond its end.
@testset "compressed models: fused contraction" begin
    net = first(DeepPotential(tf_model_path("se_e2_a_tf_compressed")).model.descriptor.embeddings)
    rng = Xoshiro(7)
    ng, nslot, nat = DeepMDMolly.out_dims(net), 12, 5
    R = randn(rng, 4, nslot, nat)
    R[1, :, :] = reshape(shuffle(rng, range(net.lower - 0.5, net.xmax + 0.5; length=nslot * nat)), nslot, nat)
    unfused(R) = NNlib.batched_mul(reshape(DeepMDMolly.tabulate(net, reshape(R[1:1, :, :], 1, :)), ng, nslot, nat),
                                   NNlib.batched_transpose(R))
    @test DeepMDMolly.tabulated_contract(net, R) ≈ unfused(R)
    ΔT = randn(rng, ng, 4, nat)
    ΔR = only(Zygote.gradient(R -> sum(ΔT .* unfused(R)), R))
    @test DeepMDMolly.tabulated_contract_pullback(net, R, ΔT) ≈ ΔR
    @test only(Zygote.gradient(R -> sum(ΔT .* DeepMDMolly.tabulated_contract(net, R)), R)) ≈ ΔR
    # Slots with a zero mask are skipped.
    mask = rand(rng, (0.0, 1.0), nslot, nat)
    @test DeepMDMolly.tabulated_contract_pullback(net, R, ΔT, mask) ≈ ΔR .* reshape(mask, 1, nslot, nat)
end
