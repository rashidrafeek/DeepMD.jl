@testset "schedules and loss normalization" begin
    initial = warmstart(MODEL)
    x = [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1]
    types = [1, 2, 1, 2]
    n = length(types)
    teacher = deepcopy(initial)
    teacher.ps.fitting.nets[1][1].weight .+= 0.01
    frame = labeled(teacher, x, types)

    # deepmd-kit's exp schedule: staircase decay, the stop rate reached at `steps`.
    s = ExponentialDecay(start=2e-3, stop=1e-5, steps=20_000, decay_steps=500)
    rate = (1e-5 / 2e-3)^(500 / 20_000)
    @test Training.learning_rate(s, 0) == 2e-3
    @test Training.learning_rate(s, 499) == 2e-3
    @test Training.learning_rate(s, 500) ≈ 2e-3 * rate
    @test Training.learning_rate(s, 19_999) ≈ 2e-3 * rate^39
    @test Training.learning_rate(s, 20_000) ≈ 1e-5
    @test Training.learning_rate(s, 40_000) == 1e-5
    smooth = ExponentialDecay(start=2e-3, stop=1e-5, steps=20_000, decay_steps=500, smooth=true)
    @test Training.learning_rate(smooth, 250) ≈ 2e-3 * sqrt(rate)
    @test ExponentialDecay(start=1, stop=0.01, steps=50).decay_steps == 1
    @test ExponentialDecay(start=1, stop=0.01, steps=500).decay_steps == 6
    @test ExponentialDecay(start=1, stop=0.01, steps=5000).decay_steps == 100
    @test ExponentialDecay(start=1, stop=0.01, steps=20_000).decay_steps == 5000
    @test_throws ArgumentError ExponentialDecay(start=0, stop=0, steps=10)
    # A growing rate would extrapolate pair weights below zero (here to energy = -17.8).
    @test_throws "stop must not exceed start" ExponentialDecay(start=1e-3, stop=1e-2, steps=100)
    @test Training.learning_rate(ExponentialDecay(start=1e-3, stop=1e-3, steps=100), 50) == 1e-3
    # deepmd-kit raises stop to 1e-10 to take its logarithm; never above start.
    tiny = ExponentialDecay(start=1e-11, stop=0.0, steps=10, decay_steps=2)
    @test all(Training.learning_rate(tiny, step) == 1e-11 for step in 0:20)
    @test Training.ratio_floor(tiny) == 1
    to_zero = ExponentialDecay(start=1e-3, stop=0.0, steps=10, decay_steps=2)
    @test Training.learning_rate(to_zero, 10) ≈ 1e-10
    @test Training.ratio_floor(to_zero) == 0

    # Pair weights interpolate by lr / start_lr; constant weights are pairs with equal ends.
    pairs = EFLoss(energy=3 => 1, forces=10 => 2, virial=0.5 => 0.1)
    @test Training.loss_weights(pairs) == (energy=3.0, forces=10.0, virial=0.5)
    @test Training.loss_weights(pairs, 0.0) == (energy=1.0, forces=2.0, virial=0.1)
    # Exact at the ends, so a constant learning rate gives exactly the start weights.
    recipe = EFLoss(energy=0.02 => 2, forces=1000 => 1, virial=0.02 => 1)
    @test Training.loss_weights(recipe, 1.0) === (energy=0.02, forces=1000.0, virial=0.02)
    @test Training.loss_weights(recipe, 0.0) === (energy=2.0, forces=1.0, virial=1.0)
    mid = EFLoss(energy=2, forces=6, virial=0.3)
    lp, gp = loss_and_gradient(initial, frame, pairs; ratio=0.5)
    lm, gm = loss_and_gradient(initial, frame, mid)
    @test lp ≈ lm
    @test gp.fitting.nets[1][1].weight ≈ gm.fitting.nets[1][1].weight
    @test gp.descriptor.embeddings[2][1].weight ≈ gm.descriptor.embeddings[2][1].weight
    @test Training.loss_terms(EFLoss(energy=0 => 1, forces=0)) == (:energy,)
    @test_throws ArgumentError EFLoss(energy=1 => -1)
    @test_throws "ratio" loss_and_gradient(initial, frame, pairs; ratio=10)
    @test_throws "ratio" loss_and_gradient(initial, frame, pairs; ratio=-0.1)

    # A term that starts at zero is active only if a schedule raises its weight.
    energy = TrainingFrame(x, nothing, types; frame.energy)
    forces = TrainingFrame(x, nothing, types; frame.forces)
    late = EFLoss(energy=0 => 1, forces=1)
    late_only = EFLoss(energy=0 => 1, forces=0)
    @test Training.loss_terms(late, 1.0) == (:forces,)
    @test Training.loss_terms(late, 0.01) == (:energy, :forces)
    # At a fixed rate it stays off: its labels are neither required nor sampled.
    @test fit(initial, [forces]; steps=1, loss=late).step == 1
    @test fit(initial, [forces, energy]; steps=2, loss=late, learning_rate=1e-4).permutation == [1]
    @test_throws "positive weight" fit(initial, [energy]; steps=1, loss=late_only)
    @test_throws "positive weight" fit(initial, [energy]; steps=1, loss=late_only, learning_rate=1e-4)
    # Under a schedule its frames are sampled from the start. Until the first decay their
    # batches are skipped, whatever the shuffle: loss 0, parameters unchanged.
    staircase = ExponentialDecay(start=1e-4, stop=1e-6, steps=8, decay_steps=2)
    waiting = fit(initial, [energy]; steps=2, loss=late_only, learning_rate=staircase)
    @test [h.loss for h in waiting.history] == [0, 0]
    @test waiting.ps == initial.ps
    @test fit(waiting, [energy]; steps=1).history[end].loss > 0
    for seed in 1:4
        mixed = fit(initial, [energy, forces]; steps=4, loss=late, learning_rate=staircase, rng=Xoshiro(seed))
        losses = [h.loss for h in mixed.history]
        @test count(iszero, losses[1:2]) == 1
        @test all(>(0), losses[3:4])
    end
    # Skipped as well after an update, when Adam's momentum would still move the parameters.
    forces_first = Bool[]
    for seed in 1:6
        run1 = fit(initial, [energy, forces]; steps=1, loss=late, learning_rate=staircase, rng=Xoshiro(seed))
        run2 = fit(run1, [energy, forces]; steps=1)
        push!(forces_first, run1.history[end].loss > 0)
        if forces_first[end]
            @test run2.history[end] == (; step=2, loss=0.0)
            @test run2.ps == run1.ps
            @test fit(run2, [energy, forces]; steps=1).ps != run2.ps
        else
            @test run1.ps == initial.ps
            @test run2.ps != run1.ps
        end
    end
    @test any(forces_first) && !all(forces_first)
    value, gradient = loss_and_gradient(initial, energy, late_only)
    @test value == 0 && iszero(gradient.fitting.nets[1][1].weight)
    @test_throws ArgumentError loss_and_gradient(initial, forces, late_only)

    # deepmd-kit's default normalization divides energy and virial errors by N, not N².
    extensive = EFLoss(energy=1, forces=1, virial=0.2, intensive=false)
    scaled = EFLoss(energy=n, forces=1, virial=0.2n)
    le, ge = loss_and_gradient(initial, frame, extensive)
    ls, gs = loss_and_gradient(initial, frame, scaled)
    @test le ≈ ls
    @test ge.fitting.nets[2][1].weight ≈ gs.fitting.nets[2][1].weight
    @test ge.descriptor.embeddings[1][2].weight ≈ gs.descriptor.embeddings[1][2].weight
    lee, gee = loss_and_gradient(initial, TrainingFrame(x, nothing, types; frame.energy),
                                 EFLoss(energy=1, forces=0, intensive=false))
    les, ges = loss_and_gradient(initial, TrainingFrame(x, nothing, types; frame.energy),
                                 EFLoss(energy=n, forces=0))
    @test lee ≈ les
    @test gee.fitting.nets[1][1].weight ≈ ges.fitting.nets[1][1].weight

    # fit sets the rate and weights from completed updates, matching a manual loop.
    frames = [labeled(teacher, x .* f, types) for f in (1.0, 1.02, 1.04)]
    short = ExponentialDecay(start=1e-4, stop=1e-6, steps=8, decay_steps=2)
    loss = EFLoss(energy=0.02 => 2, forces=1000 => 1, virial=0.02 => 1, intensive=false)
    kwargs = (; loss, learning_rate=short, rng=Xoshiro(7))
    scheduled = fit(initial, frames; steps=6, kwargs...)
    manual = deepcopy(initial)
    state = Optimisers.setup(Adam(1e-4), manual.ps)
    order = Int[]
    sampler = Xoshiro(7)
    for step in 0:5
        isempty(order) && append!(order, randperm(sampler, length(frames)))
        r = Training.learning_rate(short, step)
        Optimisers.adjust!(state, r)
        _, g = loss_and_gradient(manual, frames[popfirst!(order)], loss; ratio=r / 1e-4)
        state, manual.ps = Optimisers.update(state, manual.ps, g)
    end
    @test scheduled.ps == manual.ps
    @test scheduled.learning_rate == short
    # An explicit optimizer keeps its other settings; the schedule sets its rate.
    explicit = fit(initial, frames; steps=6, optimizer=Adam(1e-3), kwargs...)
    @test explicit.ps == scheduled.ps
    constant = fit(initial, frames; steps=2, loss, learning_rate=1e-4, rng=Xoshiro(7))
    reference = fit(initial, frames; steps=2, loss=EFLoss(energy=0.02, forces=1000,
        virial=0.02, intensive=false), optimizer=Adam(1e-4), rng=Xoshiro(7))
    @test constant.ps == reference.ps
    @test_throws ArgumentError fit(initial, frames; steps=1, learning_rate=-1.0)
    @test_throws ArgumentError fit(initial, frames; steps=1, learning_rate=:exp)

    # Restart across a decay boundary reproduces the uninterrupted run.
    partial = fit(initial, frames; steps=3, kwargs...)
    @test_throws ArgumentError fit(partial, frames; steps=1, learning_rate=short)
    mktempdir() do dir
        checkpoint = save_checkpoint(joinpath(dir, "scheduled.h5"), partial)
        continued = fit(resume(checkpoint), frames; steps=3)
        @test continued.ps == scheduled.ps
        @test continued.history == scheduled.history
        @test continued.learning_rate == short
    end

    # Separate residual time-step settings for the embedding and fitting networks.
    spec = SeE2ASpec(type_map=["Ar", "Kr"], sel=[4, 4], embedding=[4, 8], axis_neuron=2,
                     fitting=[8, 8], resnet_dt=false, fitting_resnet_dt=true)
    scratch = initialize(spec, [frame]; rng=Xoshiro(1), energy_offsets=[0, 0])
    model = scratch.tree["model"]
    @test !model["descriptor"]["resnet_dt"]
    @test model["fitting"]["resnet_dt"]
    @test !any(l["use_timestep"] for n in model["descriptor"]["embeddings"]["networks"]
               for l in n["layers"])
    @test model["fitting"]["nets"]["networks"][1]["layers"][2]["use_timestep"]
    @test !scratch.tree["model_def_script"]["descriptor"]["resnet_dt"]
    @test scratch.tree["model_def_script"]["fitting_net"]["resnet_dt"]
    @test SeE2ASpec(type_map=["Ar"], sel=[4], resnet_dt=false).fitting_resnet_dt == false

    if haskey(ENV, "DEEPMDMOLLY_TRAINING_PYTHON")
        # deepmd-kit's own schedule and EnergyStdLoss on the same predictions.
        steps = [0, 1, 499, 500, 7_321, 19_999]
        p = evaluate(x, nothing, types, DeepPotential(initial.model, initial.ps, initial.st))
        mktempdir() do dir
            input, output = joinpath(dir, "input.npz"), joinpath(dir, "output.npz")
            row(v) = reshape(vec(v), 1, :)
            # start_lr, stop_lr, decay_steps, num_steps; then start/limit e, f, v.
            NPZ.npzwrite(input, Dict("learning_rate" => [2e-3, 1e-5, 500, 20_000],
                "prefactors" => [0.02, 2, 1000, 1, 0.02, 1], "steps" => steps,
                "energy_pred" => [p.energy;;], "energy_label" => [frame.energy;;],
                "force_pred" => row(p.forces), "force_label" => row(frame.forces),
                "virial_pred" => row(permutedims(p.virial)),
                "virial_label" => row(permutedims(frame.virial))))
            python = ENV["DEEPMDMOLLY_TRAINING_PYTHON"]
            run(`$python $(joinpath(@__DIR__, "compare_schedule.py")) $input $output`)
            ref = NPZ.npzread(output)
            dp = ExponentialDecay(start=2e-3, stop=1e-5, steps=20_000, decay_steps=500)
            for (k, step) in enumerate(steps)
                r = Training.learning_rate(dp, step)
                @test r ≈ ref["rates"][k] rtol=1e-12
                value, _ = loss_and_gradient(initial, frame, loss; ratio=r / 2e-3)
                @test value ≈ ref["losses"][k] rtol=1e-10
            end
        end
    end
end
