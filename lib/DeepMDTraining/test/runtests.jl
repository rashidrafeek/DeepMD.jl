using DeepMDTraining, DeepMD, Optimisers, Random, Test, LinearAlgebra
import HDF5, NPZ
const Training = DeepMDTraining
const ROOT = normpath(joinpath(@__DIR__, "../../.."))
const MODEL = joinpath(ROOT, "test/fixtures/models/lj_binary.dp")

function labeled(run, x, types; cell=nothing)
    p = evaluate(x, cell, types, DeepPotential(run.model, run.ps, run.st))
    TrainingFrame(x, cell, types; p.energy, p.forces, p.virial)
end

@testset "fine-tuning" begin
    initial = warmstart(MODEL)
    x = [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1]
    types = [1, 2, 1, 2]
    teacher = deepcopy(initial)
    teacher.ps.fitting.nets[1][1].weight .+= 0.01
    frame = labeled(teacher, x, types)
    loss = EFLoss(energy=1, forces=1, virial=0.2)
    before, g = loss_and_gradient(initial, frame, loss)
    @test norm(g.descriptor.embeddings[1][1].weight) > 0
    @test norm(g.fitting.nets[1][1].weight) > 0
    for block in (:descriptor, :fitting)
        nets = block == :descriptor ? initial.ps.descriptor.embeddings : initial.ps.fitting.nets
        gradients = block == :descriptor ? g.descriptor.embeddings : g.fitting.nets
        index = argmax(abs.(gradients[1][1].weight))
        function objective(delta)
            perturbed = deepcopy(initial)
            parameters = block == :descriptor ? perturbed.ps.descriptor.embeddings : perturbed.ps.fitting.nets
            parameters[1][1].weight[index] += delta
            p = evaluate(x, nothing, types, DeepPotential(perturbed.model, perturbed.ps, perturbed.st))
            e = Training.component_errors(p, frame)
            sum(getproperty(loss, k) * e[k] for k in keys(e))
        end
        @test (objective(1e-5) - objective(-1e-5)) / 2e-5 ≈ gradients[1][1].weight[index] rtol=1e-4 atol=1e-10
    end
    one = fit(initial, [frame]; steps=1, loss, optimizer=Adam(1e-5))
    @test one.ps.descriptor.embeddings[1][1].weight != initial.ps.descriptor.embeddings[1][1].weight
    @test one.ps.fitting.nets[1][1].weight != initial.ps.fitting.nets[1][1].weight
    trained = fit(initial, [frame]; steps=100, loss, optimizer=Adam(1e-5))
    after, _ = loss_and_gradient(trained, frame, loss)
    @test after < 0.5before
    @test initial.step == 0
    @test trained.step == 100
    validated = fit(trained, [frame]; steps=0, validation=[frame])
    @test haskey(validated.history[end], :validation)
    ar = labeled(teacher, x, ones(Int, 4))
    absent = fit(initial, [ar]; steps=1, optimizer=Adam(1e-5))
    @test absent.ps.fitting.nets[2] == initial.ps.fitting.nets[2]
    @test absent.ps.descriptor.embeddings[2] == initial.ps.descriptor.embeddings[2]
    energy = TrainingFrame(x, nothing, types; frame.energy)
    forces = TrainingFrame(x, nothing, types; frame.forces)
    # Separate denominators preserve each term in a partially labeled batch.
    le, ge = loss_and_gradient(initial, energy, EFLoss(energy=1, forces=0))
    lf, gf = loss_and_gradient(initial, forces, EFLoss(energy=0, forces=1))
    lb, gb = loss_and_gradient(initial, [energy, forces], EFLoss())
    @test lb ≈ le + lf
    @test gb.fitting.nets[1][1].weight ≈ ge.fitting.nets[1][1].weight + gf.fitting.nets[1][1].weight
    @test_throws ArgumentError fit(initial, [energy]; steps=1)
    @test_throws DimensionMismatch TrainingFrame(zeros(2, 4), nothing, types)
    @test_throws ArgumentError EFLoss(energy=-1)
end

@testset "workspace reuse" begin
    initial = warmstart(MODEL)
    teacher = deepcopy(initial)
    teacher.ps.fitting.nets[1][1].weight .+= 0.01
    small = labeled(teacher, [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1], [1, 2, 1, 2])
    x = [0.0 2.1 0.3 2.5 4.6 1.2; 0.0 0.2 2.4 2.8 0.5 4.4; 0.0 0.4 0.3 0.1 2.2 3.1]
    large = labeled(teacher, x, [1, 2, 2, 1, 1, 2]; cell=[7.0 0 0; 0 7.5 0; 0.3 0 8.0])
    full = (; energy=0.7, forces=1.3, virial=0.4)
    energy = (; energy=1.0, forces=0.0, virial=0.0)
    key = :DeepMDTraining_workspaces
    function fresh(frame, weights)
        delete!(task_local_storage(), key)
        Training.frame_gradient(initial, frame, weights)
    end
    reference = Dict((f, w) => fresh(f, w) for f in (small, large), w in (full, energy))
    delete!(task_local_storage(), key)
    # Repeated, interleaved and differently sized frames reuse arrays, never values.
    for (f, w) in ((small, full), (small, full), (large, full), (small, energy),
                   (large, energy), (large, full), (small, full), (large, full))
        @test Training.frame_gradient(initial, f, w) == reference[(f, w)]
    end
    @test length(Training.workspaces().mixed.arrays) > 0
    # Each task has its own workspaces.
    @test fetch(Threads.@spawn Training.frame_gradient(initial, large, full)) == reference[(large, full)]
end

@testset "sparse labels and owned RNG" begin
    initial = warmstart(MODEL)
    x = [0.0 2.0; 0.0 0.0; 0.0 0.0]
    types = [1, 2]
    energy_only = EFLoss(energy=1, forces=0)
    frames = [TrainingFrame(x, nothing, types; energy=-0.8),
              TrainingFrame(x, nothing, types; forces=zeros(3, 2)),
              TrainingFrame(x, nothing, types; energy=-1.0),
              TrainingFrame(x, nothing, types),
              TrainingFrame(x, nothing, types; energy=-1.2)]
    task_rng = Random.default_rng()
    expected_rng = copy(task_rng)
    explicit_rng = copy(expected_rng)
    kwargs = (; loss=energy_only, batchsize=2)
    partial = fit(initial, frames; steps=1, rng=task_rng, kwargs...)
    @test partial.rng isa Xoshiro
    @test sort(partial.permutation) == [1, 3, 5]
    @test partial.cursor == 3
    # An explicit RNG is copied and left unchanged (default_rng() itself advances when
    # Threads.@spawn starts tasks on multiple threads).
    fit(initial, frames; steps=1, rng=explicit_rng, kwargs...)
    @test explicit_rng == expected_rng
    full = fit(initial, frames; steps=5, rng=expected_rng, kwargs...)
    mktempdir() do dir
        checkpoint = save_checkpoint(joinpath(dir, "sparse.h5"), partial)
        rand(task_rng, 12)
        continued = fit(resume(checkpoint), frames; steps=4)
        @test continued.ps == full.ps
        @test continued.history == full.history
        @test continued.permutation == full.permutation
        @test continued.cursor == full.cursor

        # A pre-filtering checkpoint has consumed the first two entries of a full permutation.
        legacy = deepcopy(partial)
        legacy.permutation = [partial.permutation[1], 2, partial.permutation[2:end]..., 4]
        continued = fit(legacy, frames; steps=1)
        @test continued.permutation == partial.permutation
        @test continued.cursor == 4

        legacy.rng = task_rng
        save_checkpoint(checkpoint, legacy)
        @test_throws ArgumentError resume(checkpoint)
    end
    @test_throws ArgumentError fit(initial, frames[[2, 4]]; steps=1, loss=energy_only)
end

include("deployment.jl")
include("initialize.jl")
include("schedules.jl")
