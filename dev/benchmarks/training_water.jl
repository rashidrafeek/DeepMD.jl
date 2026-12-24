# Scratch training on deepmd-kit's water example (examples/water: 64 H2O, 192 atoms,
# training systems data_0..2, validation system data_3), with the recipe of
# examples/water/se_e2_a/input.json compressed to STEPS updates. Run under
# lib/DeepMDMollyTraining's project with one Julia thread; BLAS uses BLAS_THREADS
# threads (environment variable, default 1).
#
#   train DATA STEPS OUTPUT_DIR [SEED [EVERY [CACHE_SETS]]]
#       DATA is examples/water/data. Validation errors on all of data_3 every EVERY
#       updates (default STEPS/20) go to OUTPUT_DIR/metrics.csv with the cumulative
#       `fit` time. Weights use Xoshiro(SEED), shuffling Xoshiro(SEED + 1); default 1.
#       CACHE_SETS (default 4, every set) is the training data's set cache.
#   score DATA RUN_DIR
#       Score RUN_DIR/checkpoints/step_N.dp (deepmd-kit checkpoints converted by
#       training_water_deepmd.py convert) the same way; writes RUN_DIR/metrics.csv.
using DeepMDMolly, DeepMDMollyTraining, LinearAlgebra, Optimisers, Random

const TYPE_MAP = ["O", "H"]
const HEADER = "model,step,cumulative_fit_seconds,energy_eV_per_atom,force_eV_per_A"
validation(data) = DeepMDDataset(joinpath(data, "data_3"); type_map=TYPE_MAP)

function score(data, run_dir)
    valid = validation(data)
    files = filter(f -> occursin(r"^step_\d+\.dp$", f), readdir(joinpath(run_dir, "checkpoints")))
    isempty(files) && error("no converted checkpoints in $run_dir")
    step(f) = parse(Int, match(r"\d+", f).match)
    open(joinpath(run_dir, "metrics.csv"), "w") do io
        println(io, HEADER)
        for f in sort(files; by=step)
            m = metrics(warmstart(joinpath(run_dir, "checkpoints", f)), valid)
            line = join(("deepmd-kit", step(f), NaN, m.energy, m.forces), ',')
            println(line)
            println(io, line)
        end
    end
end

function train(data, steps, output_dir, seed, every, cache_sets)
    BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", "1")))
    mkpath(output_dir)
    train = DeepMDDataset(joinpath.(data, ["data_0", "data_1", "data_2"]); type_map=TYPE_MAP,
                          cache_sets)
    valid = validation(data)
    spec = SeE2ASpec(type_map=TYPE_MAP, rcut=6.0, rcut_smth=0.5, sel=[46, 92],
                     embedding=[25, 50, 100], axis_neuron=16, fitting=[240, 240, 240],
                     type_one_side=true, resnet_dt=false, fitting_resnet_dt=true,
                     precision=Float64)
    training = (; loss=EFLoss(energy=0.02 => 1, forces=1000 => 1, intensive=false),
                learning_rate=ExponentialDecay(; start=1e-3, stop=3.51e-8, steps,
                                               decay_steps=5000))
    println("Julia=", VERSION, " CPU=", Sys.CPU_NAME, " Julia threads=", Threads.nthreads(),
            " BLAS threads=", BLAS.get_num_threads(), " seed=", seed, " steps=", steps,
            " train=", length(train), " valid=", length(valid), " cache_sets=", cache_sets)
    csv = open(joinpath(output_dir, "metrics.csv"), "w")
    println(HEADER)
    println(csv, HEADER)
    function record(step, seconds, run)
        m = metrics(run, valid)
        line = join(("DeepMDMolly", step, seconds, m.energy, m.forces), ',')
        println(line)
        println(csv, line)
        flush(stdout)
        flush(csv)
    end
    init = @timed initialize(spec, train; rng=Xoshiro(seed))
    println("initialization_seconds=", init.time)
    record(0, 0.0, init.value)
    first = @timed fit(init.value, train; steps=1, batchsize=1, rng=Xoshiro(seed + 1), training...)
    run, seconds = first.value, first.time
    record(1, seconds, run)
    if steps > 1
        checkpoints = Set(push!(collect(every:every:steps), steps))
        delete!(checkpoints, 1)
        fit_ns = Ref(UInt64(0))
        t_start = Ref(time_ns())
        run = fit(run, train; steps=steps - 1, callback=r -> begin
            if r.step in checkpoints
                fit_ns[] += time_ns() - t_start[]
                record(r.step, seconds + fit_ns[] / 1e9, r)
                t_start[] = time_ns()
            end
        end)
    end
    close(csv)
    save_checkpoint(joinpath(output_dir, "trained.h5"), run)
    save_model(joinpath(output_dir, "trained.dp"), run)
    reloaded = warmstart(joinpath(output_dir, "trained.dp"))
    @assert isequal(metrics(reloaded, valid), metrics(run, valid))
end

if length(ARGS) >= 4 && ARGS[1] == "train"
    steps = parse(Int, ARGS[3])
    seed = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 1
    every = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : max(1, steps ÷ 20)
    cache_sets = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 4
    train(ARGS[2], steps, ARGS[4], seed, every, cache_sets)
elseif length(ARGS) == 3 && ARGS[1] == "score"
    score(ARGS[2], ARGS[3])
else
    error("usage: training_water.jl train DATA STEPS OUTPUT_DIR [SEED [EVERY [CACHE_SETS]]] | score DATA RUN_DIR")
end
