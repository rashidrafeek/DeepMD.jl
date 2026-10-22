# Multithreaded evaluation must give the single-threaded results. The other tests run on
# however many threads the test process has, often one, so this runs the fixture
# comparison in a separate process with four. The process compiles each model afresh, so
# by default the message-passing models are one DPA-2 and one DPA-3, which share their
# threaded code with the others. They run their layers on chunks of atoms: one or two for
# the smaller structures, 3 to 8 for large_cubic and dense_overflow, so they take only those.
const THREADED_MODELS = EXTENDED ? SUPPORTED_MODELS : [setdiff(SUPPORTED_MODELS, MESSAGE_PASSING_MODELS); "dpa2"; "dpa3"]
const THREADED_CONFIGS = Dict(name => EXTENDED || name ∉ MESSAGE_PASSING_MODELS ? fixture_configs() :
                                      ["large_cubic", "dense_overflow"] for name in THREADED_MODELS)

const THREADED_CHECK = """
using DeepMDMolly, HDF5
fixtures = $(repr(FIXTURES))
worst = 0.0
h5open(joinpath(fixtures, "references.h5")) do f
    for (model, configs) in $(repr(THREADED_CONFIGS)), config in configs
        g = f["configs/\$config"]
        x, types = read(g["coord"]), read(g["atype"]) .+ 1
        cell = haskey(g, "cell") ? read(g["cell"]) : nothing
        pot = DeepPotential(joinpath(fixtures, "models", "\$model.dp"); skin=0.0)
        ref = read(f["models/\$model/\$config/force"])
        for _ in 1:5
            r = evaluate(pot, x, cell, types; atomic=true)
            global worst = max(worst, maximum(abs, r.forces - ref; init=0.0))
        end
    end
end
println(Threads.nthreads(), " ", worst)
"""

@testset "multithreaded evaluation" begin
    cmd = `$(Base.julia_cmd()) --threads=4 --startup-file=no --project=$(Base.active_project()) -e $THREADED_CHECK`
    nthreads, worst = split(readchomp(cmd))
    @test parse(Int, nthreads) == 4
    @test parse(Float64, worst) < 1e-10
end
