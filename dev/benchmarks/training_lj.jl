# Run under lib/DeepMDMollyTraining's project with Julia and BLAS threads set to 1.
# Args: data root, split (reference or trajectory), update count, output directory,
# then optionally the recipe and a seed.
#   constant (default): Adam 1e-3, weights 1/1/0.1, validation at epoch boundaries.
#   deepmd: test/fixtures/lj/input.json's schedule (exp decay 2e-3 -> 1e-5 every 500
#     updates, prefactors 0.02->2, 1000->1, 0.02->1, deepmd-kit's 1/N normalization,
#     no embedding time steps), validation every 1000 updates.
# Weights use Xoshiro(seed) and shuffling Xoshiro(seed + 1); the default seed is 42.
using DeepMDMolly, DeepMDMollyTraining, LinearAlgebra, Optimisers, Random

4 <= length(ARGS) <= 6 ||
    error("usage: training_lj.jl DATA_ROOT reference|trajectory STEPS OUTPUT_DIR [constant|deepmd [SEED]]")
data_root, split, updates, output_dir = ARGS[1:4]
recipe = length(ARGS) >= 5 ? ARGS[5] : "constant"
seed = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 42
split in ("reference", "trajectory") || error("unknown split $split")
recipe in ("constant", "deepmd") || error("unknown recipe $recipe")
steps = parse(Int, updates)
steps > 0 || error("STEPS must be positive")
BLAS.set_num_threads(1)
mkpath(output_dir)
root = normpath(joinpath(@__DIR__, "../.."))
split_root = split == "trajectory" ? joinpath(data_root, "trajectory") : data_root

spec = SeE2ASpec(type_map=["Ar", "Kr"], rcut=6.0, rcut_smth=1.0, sel=[24, 24],
                embedding=[8, 16, 32], axis_neuron=8, fitting=[32, 32, 32],
                type_one_side=true, resnet_dt=recipe == "constant", fitting_resnet_dt=true,
                std_floor=0.01, precision=Float64)
train = DeepMDDataset(joinpath(split_root, "train"); type_map=spec.type_map)
valid = DeepMDDataset(joinpath(split_root, "valid"); type_map=spec.type_map)
if recipe == "constant"
    training = (; loss=EFLoss(energy=1, forces=1, virial=0.1), optimizer=Adam(1e-3))
    checkpoints = [cld(k, length(train)) * length(train) for k in 1:steps]
else
    training = (; loss=EFLoss(energy=0.02 => 2, forces=1000 => 1, virial=0.02 => 1,
                              intensive=false),
                learning_rate=ExponentialDecay(; start=2e-3, stop=1e-5, steps, decay_steps=500))
    checkpoints = collect(1000:1000:steps)
end
checkpoints = sort!(unique!(push!(filter(<=(steps), checkpoints), steps)))
csv = open(joinpath(output_dir, "metrics.csv"), "w")

function print_metrics(label, step, fit_seconds, run, valid)
    m = metrics(run, valid)
    line = join((label, step, fit_seconds, m.energy, m.forces, m.virial), ',')
    println(line)
    println(csv, line)
    flush(stdout)
    flush(csv)
end

function benchmark(spec, train, valid, training, checkpoints, output_dir)
    init = @timed initialize(spec, train; rng=Xoshiro(seed))
    println("initialization_seconds=", init.time)
    diagnostics = init.value.tree["training_initialization"]
    @assert diagnostics["composition_rank"] == 1
    offsets = diagnostics["energy_offsets"]
    @assert offsets[1] ≈ offsets[2]
    println("composition_rank=1 energy_offsets=", offsets)
    print_metrics("scratch", 0, 0.0, init.value, valid)
    initial_step = @timed fit(init.value, train; steps=1, batchsize=1, rng=Xoshiro(seed + 1),
                              training...)
    run = initial_step.value
    print_metrics("scratch", run.step, initial_step.time, run, valid)
    fit_seconds = initial_step.time
    for next_step in checkpoints
        chunk = @timed fit(run, train; steps=next_step - run.step)
        run = chunk.value
        fit_seconds += chunk.time
        print_metrics("scratch", run.step, fit_seconds, run, valid)
    end
    save_checkpoint(joinpath(output_dir, "trained.h5"), run)
    save_model(joinpath(output_dir, "trained.dp"), run)
    reloaded = warmstart(joinpath(output_dir, "trained.dp"))
    @assert metrics(reloaded, valid) == metrics(run, valid)
    return nothing
end

println("Julia=", VERSION, " CPU=", Sys.CPU_NAME, " Julia threads=", Threads.nthreads(),
        " BLAS threads=", BLAS.get_num_threads(), " split=", split, " recipe=", recipe,
        " seed=", seed, " train=", length(train), " valid=", length(valid))
header = "model,step,cumulative_fit_seconds,energy_eV_per_atom,force_eV_per_A,virial_eV_per_atom"
println(header)
println(csv, header)
if split == "reference"
    reference = warmstart(joinpath(root, "test/fixtures/models/lj_binary.dp"))
    print_metrics("deepmd-kit", 20000, NaN, reference, valid)
end
benchmark(spec, train, valid, training, checkpoints, output_dir)
close(csv)
