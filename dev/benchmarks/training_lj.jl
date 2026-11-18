# Run under lib/DeepMDMollyTraining's project with Julia and BLAS threads set to 1.
# Args: data root, split (reference or trajectory), update count, output directory.
using DeepMDMolly, DeepMDMollyTraining, LinearAlgebra, Optimisers, Random

length(ARGS) == 4 || error("usage: training_lj.jl DATA_ROOT reference|trajectory STEPS OUTPUT_DIR")
data_root, split, updates, output_dir = ARGS
split in ("reference", "trajectory") || error("unknown split $split")
steps = parse(Int, updates)
steps > 0 || error("STEPS must be positive")
BLAS.set_num_threads(1)
mkpath(output_dir)
root = normpath(joinpath(@__DIR__, "../.."))
split_root = split == "trajectory" ? joinpath(data_root, "trajectory") : data_root

spec = SeE2ASpec(type_map=["Ar", "Kr"], rcut=6.0, rcut_smth=1.0, sel=[24, 24],
                embedding=[8, 16, 32], axis_neuron=8, fitting=[32, 32, 32],
                type_one_side=true, resnet_dt=true, std_floor=0.01, precision=Float64)
train = DeepMDDataset(joinpath(split_root, "train"); type_map=spec.type_map)
valid = DeepMDDataset(joinpath(split_root, "valid"); type_map=spec.type_map)
loss = EFLoss(energy=1, forces=1, virial=0.1)
optimizer = Adam(1e-3)

function print_metrics(label, step, fit_seconds, run, valid)
    m = metrics(run, valid)
    println(join((label, step, fit_seconds, m.energy, m.forces, m.virial), ','))
    flush(stdout)
end

function benchmark(spec, train, valid, loss, optimizer, steps, output_dir)
    init = @timed initialize(spec, train; rng=Xoshiro(42))
    println("initialization_seconds=", init.time)
    diagnostics = init.value.tree["training_initialization"]
    @assert diagnostics["composition_rank"] == 1
    offsets = diagnostics["energy_offsets"]
    @assert offsets[1] ≈ offsets[2]
    println("composition_rank=1 energy_offsets=", offsets)
    print_metrics("scratch", 0, 0.0, init.value, valid)
    initial_step = @timed fit(init.value, train; steps=1, batchsize=1, loss, optimizer, rng=Xoshiro(43))
    run = initial_step.value
    print_metrics("scratch", run.step, initial_step.time, run, valid)
    fit_seconds = initial_step.time
    while run.step < steps
        next_step = min(steps, cld(run.step + 1, length(train)) * length(train))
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
        " BLAS threads=", BLAS.get_num_threads(), " split=", split,
        " train=", length(train), " valid=", length(valid))
println("model,step,cumulative_fit_seconds,energy_eV_per_atom,force_eV_per_A,virial_eV_per_atom")
if split == "reference"
    reference = warmstart(joinpath(root, "test/fixtures/models/lj_binary.dp"))
    print_metrics("deepmd-kit", 20000, NaN, reference, valid)
end
benchmark(spec, train, valid, loss, optimizer, steps, output_dir)
