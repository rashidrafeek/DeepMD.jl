# Compressed models (deepmd-kit's model compression): the package's `compress` and
# deepmd-kit's own compressed .dp files against deepmd-kit's PyTorch backend's compressed
# models (fixtures/compressed/generate.py).

using ADTypes: AutoForwardDiff

const COMPRESSED_REFERENCES = joinpath(FIXTURES, "compressed_reference.h5")
const COMPRESSED_MODELS = ["se_e2_a_cmp", "se_e2_a_two_side_cmp", "se_e2_r_cmp", "dpa1_cmp", "se_atten_v2_cmp",
                           "dpa2_cmp", "dpa2_one_side_cmp"]
# Also compressed by deepmd-kit's NumPy backend (models/<name>_dp_compressed.dp).
const NUMPY_COMPRESSED = ["se_e2_a_cmp", "se_e2_a_two_side_cmp", "se_e2_r_cmp", "dpa1_cmp", "se_atten_v2_cmp"]

function compressed_reference(model, config)
    h5open(COMPRESSED_REFERENCES) do f
        g = f["models/$model/$config"]
        (; energy=read(g["energy"]), energy_uncompressed=read(g["energy_uncompressed"]), forces=read(g["force"]),
           virial=read(g["virial"]), atom_energy=vec(read(g["atom_energy"])), atom_virial=read(g["atom_virial"]))
    end
end

compression_settings() = h5open(f -> (; step=read_attribute(f, "step"), extrapolate=read_attribute(f, "extrapolate")),
                                COMPRESSED_REFERENCES)

# The embedding networks a descriptor evaluates, tabulated or not.
embedding_nets(d::DeepMDMolly.DescrptSeA) = d.embeddings
embedding_nets(d::DeepMDMolly.DescrptSeR) = d.embeddings
embedding_nets(d::DeepMDMolly.DescrptDPA1) = [d.embedding]
embedding_nets(d::DeepMDMolly.DescrptDPA2) = [d.repinit.embedding]

@testset "compressed models: $name" for name in COMPRESSED_MODELS
    (; step, extrapolate) = compression_settings()
    tree = read_dp(model_path(name))
    # The file records the closest neighbor distance as deepmd-kit's PyTorch models do.
    compressed = compress(tree; step, extrapolate)
    @test compressed["min_nbor_dist"] == 1.0
    @test !haskey(tree["model"]["descriptor"], "compress")   # a copy
    pots = ["compress" => DeepPotential(compressed)]
    name in NUMPY_COMPRESSED && push!(pots, "deepmd-kit" => DeepPotential(model_path("$(name)_dp_compressed")))
    geo = name != "se_atten_v2_cmp"   # attention layers: only the type embedding is precomputed
    for (label, pot) in pots
        @test all(net -> net isa DeepMDMolly.TabulatedNet, embedding_nets(pot.model.descriptor)) == geo
    end
    plain = DeepPotential(tree)
    # deepmd-kit 3.2's PyTorch backend tabulates gelu networks with √(2/π) in single
    # precision (dpmodel's gelu under torch), so its tables are off by about 1e-8; ours
    # follow the network.
    tol = name == "dpa2_one_side_cmp" ? 1e-7 : 1e-10
    @testset "$label, $config" for (label, pot) in pots, config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = compressed_reference(name, config)
        r = evaluate(x, cell, types, pot; atomic=true)
        @test r.energy ≈ ref.energy atol = tol
        @test r.forces ≈ ref.forces atol = tol
        @test r.virial ≈ ref.virial atol = tol
        @test r.atom_energy ≈ ref.atom_energy atol = tol
        @test r.atom_virial ≈ ref.atom_virial atol = tol
        e = evaluate(x, cell, types, plain; forces=false).energy
        @test e ≈ ref.energy_uncompressed atol = 1e-10
        # The tables' error, as deepmd-kit's (where its tables are right).
        tol == 1e-10 || @test abs(r.energy - e) < 1e-9
    end
end

@testset "compressed models: tables as deepmd-kit's" begin
    (; step, extrapolate) = compression_settings()
    for name in NUMPY_COMPRESSED
        ours = compress(read_dp(model_path(name)); step, extrapolate)["model"]["descriptor"]["compress"]
        theirs = read_dp(model_path("$(name)_dp_compressed"))["model"]["descriptor"]["compress"]
        @test get(ours, "geo_compress", true) == get(theirs, "geo_compress", true)
        a, b = ours["@variables"], theirs["@variables"]
        @test keys(a) == keys(b)
        haskey(a, "type_embd_data") && @test a["type_embd_data"] ≈ b["type_embd_data"] rtol = 1e-12
        haskey(a, "compress_info") || continue
        @test a["compress_info"] == b["compress_info"]
        for (x, y) in zip(a["compress_data"], b["compress_data"])
            @test size(x) == size(y)
            # The highest coefficients come from differences of nearly equal values,
            # divided by up to step^5.
            @test maxdiff(x, y) <= 1e-9 * maximum(abs, y)
        end
    end
end

@testset "compressed models: files" begin
    (; step, extrapolate) = compression_settings()
    (; x, cell, types) = fixture_config("small_cubic")
    for name in ("se_e2_a_cmp", "dpa2_cmp")
        compressed = compress(read_dp(model_path(name)); step, extrapolate)
        path = joinpath(mktempdir(), "$name.dp")
        write_dp(path, compressed)
        a = evaluate(x, cell, types, DeepPotential(path))
        b = evaluate(x, cell, types, DeepPotential(compressed))
        @test a.energy == b.energy
        @test a.forces == b.forces
        @test_throws "already compressed" compress(read_dp(path))
    end
    tree = read_dp(model_path("se_e2_a_cmp"))
    delete!(tree["@variables"], "min_nbor_dist")
    @test_throws "min_nbor_dist" compress(tree)
    @test compress(tree; min_nbor_dist=0.8)["min_nbor_dist"] == 0.8
    @test_throws "strip" compress(read_dp(model_path("dpa1")); min_nbor_dist=1.0)     # concat mode
    @test_throws "cannot compress" compress(read_dp(model_path("dpa3")); min_nbor_dist=1.0)
    @test_throws "already compressed" compress(read_pb(tf_model_path("se_e2_a_tf_compressed")); min_nbor_dist=1.0)
    @test_throws "already compressed" compress(read_pb(tf_model_path("se_e2_r_tf_compressed")); min_nbor_dist=1.0)
    @test_throws "already compressed" compress(read_pb(tf_model_path("se_e3_tf_compressed")); min_nbor_dist=1.0)
    @test_throws "smaller than rcut" compress(tree; min_nbor_dist=4.0)
    @test_throws "smaller than rcut" compress(tree; min_nbor_dist=5.0)
end

# The generic path (dual numbers through the tables) agrees with the hand-written one.
@testset "compressed models: derivatives, $name" for name in ("dpa1_cmp", "dpa2_one_side_cmp")
    (; step, extrapolate) = compression_settings()
    compressed = compress(read_dp(model_path(name)); step, extrapolate)
    (; x, cell, types) = fixture_config("cluster")
    a = evaluate(x, cell, types, DeepPotential(compressed))
    b = evaluate(x, cell, types, DeepPotential(compressed; backend=AutoForwardDiff()))
    @test b.energy ≈ a.energy rtol = 1e-12
    @test b.forces ≈ a.forces atol = 1e-10
end
