# TensorFlow frozen models, plain and compressed, against deepmd-kit's TensorFlow backend.

using ADTypes: AutoForwardDiff

const TF_REFERENCES = joinpath(FIXTURES, "tf_reference.h5")
const TF_MODELS = ["se_e2_a_tf", "se_e2_a_tf_compressed", "se_e2_a_tf_one_side", "se_e2_a_tf_one_side_compressed"]
tf_model_path(name) = joinpath(FIXTURES, "models", "$name.pb")

function tf_config(name)
    h5open(TF_REFERENCES) do f
        g = f["configs/$name"]
        (; x=read(g["coord"]), cell=haskey(g, "cell") ? read(g["cell"]) : nothing,
           types=read(g["atype"]) .+ 1)
    end
end

tf_configs() = h5open(f -> sort(keys(f["configs"])), TF_REFERENCES)

function tf_reference(model, config)
    h5open(TF_REFERENCES) do f
        g = f["models/$model/$config"]
        (; energy=read(g["energy"]), forces=read(g["force"]), virial=read(g["virial"]),
           atom_energy=vec(read(g["atom_energy"])), atom_virial=read(g["atom_virial"]))
    end
end

@testset "TensorFlow models: $name" for name in TF_MODELS
    pot = DeepPotential(tf_model_path(name))
    @test DeepMDMolly.type_map(pot) == ["Ar", "Kr"]
    compressed = endswith(name, "compressed")
    @test eltype(pot.model.descriptor.embeddings) <: (compressed ? DeepMDMolly.TabulatedNet : DeepMDMolly.DPNet)
    @testset "$config" for config in tf_configs()
        (; x, cell, types) = tf_config(config)
        ref = tf_reference(name, config)
        r = evaluate(pot, x, cell, types; atomic=true)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.forces ≈ ref.forces atol = 1e-10
        @test r.virial ≈ ref.virial atol = 1e-10
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        @test r.atom_virial ≈ ref.atom_virial atol = 1e-10
        @test evaluate(pot, x, cell, types; forces=false).energy ≈ r.energy
    end
end

@testset "TensorFlow models: conversion" begin
    (; x, cell, types) = tf_config("lj_frame")
    for name in ("se_e2_a_tf", "se_e2_a_tf_compressed")
        path = write_dp(joinpath(mktempdir(), "$name.dp"), read_pb(tf_model_path(name)))
        @test evaluate(DeepPotential(path), x, cell, types).forces ≈ tf_reference(name, "lj_frame").forces atol = 1e-10
    end
    # Compression changes the model only by the tables' interpolation error.
    plain = evaluate(DeepPotential(tf_model_path("se_e2_a_tf")), x, cell, types)
    compressed = evaluate(DeepPotential(tf_model_path("se_e2_a_tf_compressed")), x, cell, types)
    @test compressed.energy ≈ plain.energy rtol = 1e-6
    @test compressed.forces ≈ plain.forces rtol = 1e-3
    @test_throws ArgumentError read_pb(model_path("se_e2_a"))   # an HDF5 file, not a graph
end

@testset "compressed models: derivatives" begin
    # close_pair reaches the tables' extrapolation range and small_triclinic beyond its end.
    for name in ("se_e2_a_tf_compressed", "se_e2_a_tf_one_side_compressed"), config in ("close_pair", "small_triclinic")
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
