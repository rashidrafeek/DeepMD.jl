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
using DeepMD, HDF5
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
            r = evaluate(x, cell, types, pot; atomic=true)
            global worst = max(worst, maximum(abs, r.forces - ref; init=0.0))
        end
    end
end
println(Threads.nthreads(), " ", worst)
"""

const WORKSPACE_CHECK = """
using DeepMD
nchunks = 32
chunks = [k:k for k in 1:nchunks]
counts = zeros(Int, nchunks)
ws_ids = zeros(UInt, nchunks)
task_ids = zeros(UInt, nchunks)
active = Set{UInt}()
lck = ReentrantLock()
arrived = Threads.Atomic{Int}(0)
overlap = Threads.Atomic{Bool}(false)
corrupted = Threads.Atomic{Bool}(false)
missing_ws = Threads.Atomic{Bool}(false)
reused_outer = Threads.Atomic{Bool}(false)
outer_ws = DeepMD.Workspace()
dummy = zeros(Float64, 1)

DeepMD.with_workspace(outer_ws) do
    outer_buf = DeepMD.buffer(Float64, 8)
    fill!(outer_buf, -1.0)
    next_before = outer_ws.next
    t0 = time()
    DeepMD.foreach_chunk(chunks, dummy) do atoms
        k = first(atoms)
        ws = DeepMD.current_workspace()
        if !(ws isa DeepMD.Workspace)
            missing_ws[] = true
            return
        end
        id = objectid(ws)
        id == objectid(outer_ws) && (reused_outer[] = true)
        lock(lck) do
            id in active && (overlap[] = true)
            push!(active, id)
            counts[k] += 1
            ws_ids[k] = id
            task_ids[k] = objectid(current_task())
        end
        buf = DeepMD.buffer(Float64, 64)
        val = Float64(k)
        fill!(buf, val)
        # Hold the first four workers together so any shared workspace overlaps deterministically.
        if Threads.atomic_add!(arrived, 1) < Threads.nthreads()
            while arrived[] < Threads.nthreads() && (time() - t0) < 2.0
                yield()
            end
        else
            yield()
        end
        all(==(val), buf) || (corrupted[] = true)
        lock(lck) do
            delete!(active, id)
        end
    end
    outer_restored = DeepMD.current_workspace() === outer_ws &&
                     outer_ws.next == next_before &&
                     all(==(-1.0), outer_buf)
    single_ws_id = Ref(UInt(0))
    DeepMD.foreach_chunk([1:1], dummy) do _
        ws = DeepMD.current_workspace()
        ws isa DeepMD.Workspace && (single_ws_id[] = objectid(ws))
    end
    single_ok = single_ws_id[] != 0 && single_ws_id[] != objectid(outer_ws) &&
                DeepMD.current_workspace() === outer_ws &&
                outer_ws.next == next_before
    ws_to_tasks = Dict{UInt, Set{UInt}}()
    task_to_ws = Dict{UInt, Set{UInt}}()
    if !missing_ws[]
        for k in 1:nchunks
            push!(get!(ws_to_tasks, ws_ids[k], Set{UInt}()), task_ids[k])
            push!(get!(task_to_ws, task_ids[k], Set{UInt}()), ws_ids[k])
        end
    end
    one_to_one = !missing_ws[] &&
                 all(s -> length(s) == 1, values(ws_to_tasks)) &&
                 all(s -> length(s) == 1, values(task_to_ws))
    nworkers = length(task_to_ws)
    println(join((Threads.nthreads(), all(==(1), counts), !missing_ws[], !overlap[],
                  !corrupted[], !reused_outer[], outer_restored, single_ok, one_to_one,
                  nworkers), " "))
end
"""

@testset "chunked_energies has no boxed captures" begin
    contains_box(x::Core.Box) = true
    contains_box(x::GlobalRef) = x.mod === Core && x.name === :Box
    contains_box(x) = x === Core.Box
    contains_box(ex::Expr) = any(contains_box, ex.args)
    contains_box(ci::Core.CodeInfo) = any(contains_box, ci.code)
    # In Julia, any local shared between chunked_energies and the foreach_chunk closure
    # shows up as Core.Box in the lowered code of chunked_energies.
    lowered = code_lowered(DeepMD.chunked_energies)
    @test !isempty(lowered)
    @test all(ci -> !contains_box(ci), lowered)
end

@testset "multithreaded evaluation" begin
    cmd = `$(Base.julia_cmd()) --threads=4 --startup-file=no --project=$(Base.active_project()) -e $THREADED_CHECK`
    nthreads, worst = split(readchomp(cmd))
    @test parse(Int, nthreads) == 4
    @test parse(Float64, worst) < 1e-10
end

@testset "foreach_chunk workspace isolation" begin
    cmd = `$(Base.julia_cmd()) --threads=4 --startup-file=no --project=$(Base.active_project()) -e $WORKSPACE_CHECK`
    fields = split(readchomp(cmd))
    @test parse(Int, fields[1]) == 4
    @test parse(Bool, fields[2])
    @test parse(Bool, fields[3])
    @test parse(Bool, fields[4])
    @test parse(Bool, fields[5])
    @test parse(Bool, fields[6])
    @test parse(Bool, fields[7])
    @test parse(Bool, fields[8])
    @test parse(Bool, fields[9])
    @test 2 <= parse(Int, fields[10]) <= 4
end
