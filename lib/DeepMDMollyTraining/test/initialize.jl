@testset "scratch initialization" begin
    x = [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1]
    f = TrainingFrame(x, nothing, [1, 2, 1, 2]; energy=2.0)
    spec = SeE2ASpec(type_map=["Ar", "Kr"], sel=[4, 4],
                     embedding=[4, 8], axis_neuron=2, fitting=[8, 8])
    a = initialize(spec, [f]; rng=Xoshiro(42), energy_offsets=[2, -1])
    b = initialize(spec, [f]; rng=Xoshiro(42), energy_offsets=[2, -1])
    @test a.ps == b.ps
    @test a.st == b.st
    using_task_rng = initialize(spec, [f]; rng=Random.default_rng(), energy_offsets=[2, -1])
    @test using_task_rng.rng isa Xoshiro
    @test a.st.out_bias == [2, -1]
    @test all(iszero, a.st.fitting.bias_atom_e)
    @test all(iszero, a.st.descriptor.davg[2:4, :, :])
    @test all(>=(0.01), a.st.descriptor.dstd)
    @test a.st.descriptor.dstd[2, :, :] == a.st.descriptor.dstd[3, :, :]
    @test a.st.descriptor.dstd[3, :, :] == a.st.descriptor.dstd[4, :, :]
    @test !a.tree["training_initialization"]["neighbor_truncation"]
    expected_min_dist = minimum(norm(x[:, i] - x[:, j]) for i in 1:4, j in 1:4 if i < j)
    @test a.tree["min_nbor_dist"] ≈ expected_min_dist
    @test a.tree["training_initialization"]["min_nbor_dist"] ≈ expected_min_dist
    isolated = TrainingFrame([0.0 20.0; 0.0 0.0; 0.0 0.0], nothing, [1, 2]; energy=1.0)
    iso_run = initialize(spec, [isolated]; energy_offsets=[0, 0])
    @test !haskey(iso_run.tree, "min_nbor_dist")
    @test iso_run.tree["training_initialization"]["min_nbor_dist"] === nothing
    # Full rank recovers known species energies from changing compositions.
    f1 = TrainingFrame(x, nothing, [1, 1, 1, 1]; energy=8.0)
    f2 = TrainingFrame(x, nothing, [1, 1, 1, 2]; energy=5.0)
    full = initialize(spec, [f1, f2]; rng=Xoshiro(2))
    @test full.st.out_bias ≈ [2, -1]
    deficient = @test_logs (:warn, r"underdetermined") initialize(spec, [f])
    @test deficient.st.out_bias ≈ [0.5, 0.5]
    repeated = @test_logs (:warn, r"underdetermined") initialize(spec, fill(f, 540))
    @test repeated.tree["training_initialization"]["composition_rank"] == 1
    @test repeated.st.out_bias ≈ [0.5, 0.5]
    empty_species = initialize(spec, [f1]; energy_offsets=[2, -1])
    @test all(==(0.1), empty_species.st.descriptor.dstd[:, :, 2])
    truncated = SeE2ASpec(type_map=["Ar", "Kr"], sel=[1, 1],
                          embedding=[4, 8], axis_neuron=2, fitting=[8, 8])
    capped = @test_logs (:warn, r"capacity") initialize(truncated, [f]; energy_offsets=[0, 0])
    @test capped.tree["training_initialization"]["neighbor_truncation"]
    @test_throws ArgumentError SeE2ASpec(type_map=["Ar"], sel=[-1])
    @test_throws ArgumentError SeE2ASpec(type_map=["Ar"], sel=[4], activation="not_an_activation")
    @test_throws ArgumentError initialize(spec, [f]; energy_offsets=[1])
    # Non-default activations train and match finite differences.
    for act in ("gelu", "silu")
        act_spec = SeE2ASpec(type_map=["Ar", "Kr"], sel=[4, 4], embedding=[4, 8],
                             axis_neuron=2, fitting=[8, 8], activation=act)
        act_run = initialize(act_spec, [f]; rng=Xoshiro(13), energy_offsets=[0, 0])
        @test act_run.tree["model"]["descriptor"]["activation_function"] == act
        @test act_run.tree["model"]["fitting"]["activation_function"] == act
        act_target = labeled(act_run, x, f.types)
        act_altered = deepcopy(act_run)
        act_altered.ps.fitting.nets[1][1].weight .+= 0.02
        loss_act = EFLoss(energy=1, forces=1, virial=0.1)
        l0, g_act = loss_and_gradient(act_altered, act_target, loss_act)
        for block in (:descriptor, :fitting)
            grads = block == :descriptor ? g_act.descriptor.embeddings : g_act.fitting.nets
            idx = argmax(abs.(grads[1][1].weight))
            function obj(delta)
                pert = deepcopy(act_altered)
                ps_b = block == :descriptor ? pert.ps.descriptor.embeddings : pert.ps.fitting.nets
                ps_b[1][1].weight[idx] += delta
                p = evaluate(x, nothing, f.types, DeepPotential(pert.model, pert.ps, pert.st))
                e = Training.component_errors(p, act_target)
                sum(getproperty(loss_act, k) * e[k] for k in keys(e))
            end
            @test (obj(1e-5) - obj(-1e-5)) / 2e-5 ≈ grads[1][1].weight[idx] rtol=1e-4 atol=1e-10
        end
        act_fit = fit(act_altered, [act_target]; steps=15, loss=loss_act, optimizer=Adam(1e-3))
        @test first(loss_and_gradient(act_fit, act_target, loss_act)) < l0
    end
    # A scratch model feeds the same optimizer interface as a warm start.
    target = labeled(a, x, f.types)
    altered = deepcopy(a)
    altered.ps.fitting.nets[1][1].weight .+= 0.02
    start, _ = loss_and_gradient(altered, target)
    trained = fit(altered, [target]; steps=40, optimizer=Adam(1e-4))
    stop, _ = loss_and_gradient(trained, target)
    @test stop < start / 2
    spec32 = SeE2ASpec(type_map=["Ar", "Kr"], sel=[4, 4],
                       embedding=[4, 8], axis_neuron=2, fitting=[8, 8], precision=Float32)
    single = initialize(spec32, [f]; energy_offsets=[0, 0])
    value, gradient = loss_and_gradient(single, target)
    @test isfinite(value)
    @test eltype(gradient.fitting.nets[1][1].weight) == Float32
    single_step = fit(single, [target]; steps=1, optimizer=Adam(1e-5))
    @test eltype(single_step.ps.fitting.nets[1][1].weight) == Float32
    mktempdir() do dir
        path = joinpath(dir, "scratch.dp")
        save_model(path, a)
        pred = evaluate(x, nothing, f.types, DeepPotential(path))
        @test pred.energy ≈ target.energy atol=1e-12
        @test pred.forces ≈ target.forces atol=1e-12
        # Recorded min_nbor_dist lets exported scratch models compress directly.
        compressed_pred = evaluate(x, nothing, f.types, DeepPotential(compress(read_dp(path))))
        @test compressed_pred.energy ≈ pred.energy atol=1e-6
        @test compressed_pred.forces ≈ pred.forces atol=1e-5
        checkpoint = joinpath(dir, "single.h5")
        save_checkpoint(checkpoint, single_step)
        @test eltype(resume(checkpoint).ps.fitting.nets[1][1].weight) == Float32
        converted = warmstart(MODEL; precision=Float32)
        save_model(path, converted)
        exported_tree = read_dp(path)
        @test exported_tree["model"]["descriptor"]["precision"] == "float32"
        @test exported_tree["model"]["fitting"]["nets"]["networks"][1]["layers"][1]["precision"] == "float32"
        reloaded = warmstart(path; precision=Float32)
        @test reloaded.ps == converted.ps
        # Restore the scratch model for the independent Float64 comparison.
        save_model(path, a)
        if haskey(ENV, "DEEPMDMOLLY_TRAINING_PYTHON")
            input, output = joinpath(dir, "input.npz"), joinpath(dir, "output.npz")
            NPZ.npzwrite(input, Dict("coord"=>reshape(vec(x), 1, :), "types"=>f.types .- 1,
                                     "statistics"=>[1]))
            python = ENV["DEEPMDMOLLY_TRAINING_PYTHON"]
            run(`$python $(joinpath(@__DIR__, "compare_deepmd.py")) $path $input $output`)
            ref = NPZ.npzread(output)
            @test pred.energy ≈ only(ref["energy"]) atol=1e-10
            @test pred.forces ≈ permutedims(reshape(ref["force"], :, 3)) atol=1e-10
            @test pred.virial ≈ reshape(vec(ref["virial"]), 3, 3) atol=1e-10
            @test a.st.descriptor.davg ≈ permutedims(ref["mean"], (3, 2, 1)) atol=1e-12
            @test a.st.descriptor.dstd ≈ permutedims(ref["std"], (3, 2, 1)) atol=1e-12
        end
    end
end
