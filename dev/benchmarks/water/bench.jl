# Time DeepMDMolly on the water benchmark structures (see prepare.py), after checking its
# results against deepmd-kit's. Each evaluation computes energy, forces and virial, with a
# fresh neighbor search (skin = 0), as deepmd-kit's Python interface does; the median of
# 10 (after 2 warm-up evaluations) is reported. Run with threads, e.g.
#   julia --project=../../.. -t 6 bench.jl [workdir [csvfile]]
# BLAS runs on one thread unless BLAS_THREADS is set. With a csvfile, the results are also
# written there (run.py collects these).

using DeepMDMolly, HDF5, LinearAlgebra, Printf, Statistics

BLAS.set_num_threads(parse(Int, get(ENV, "BLAS_THREADS", "1")))
work = abspath(get(ARGS, 1, joinpath(@__DIR__, "work")))
csvfile = get(ARGS, 2, nothing)
nthreads = Threads.nthreads()
@printf("%d Julia threads, %d BLAS threads\n", nthreads, BLAS.get_num_threads())

# The commit of the timed code, marked dirty if src/, ext/ or Project.toml differ from it.
function code_version(dir=pkgdir(DeepMDMolly))
    try
        commit = readchomp(`git -C $dir rev-parse --short HEAD`)
        changed = !isempty(readchomp(`git -C $dir status --porcelain -- src ext Project.toml`))
        return changed ? "$commit-dirty" : commit
    catch
        return "unknown"
    end
end

rows = String[]
h5open(joinpath(work, "structures.h5")) do f
    names = sort(keys(f); by=k -> parse(Int, split(k, "_")[2]))
    for model in ("water_se_e2_a", "water_se_e2_a_compressed")
        pot = DeepPotential(joinpath(work, "$model.pb"); skin=0.0)
        for name in names
            g = f[name]
            # Written by h5py with vectors as rows, so read with vectors as columns.
            x, cell, types = read(g["coord"]), read(g["cell"]), read(g["atype"]) .+ 1
            r = evaluate(x, cell, types, pot)
            ref = g[model]
            ΔE = abs(r.energy - read(ref["energy"]))
            ΔF = maximum(abs, r.forces - read(ref["force"]))
            ΔW = maximum(abs, r.virial - read(ref["virial"]))
            evaluate(x, cell, types, pot)
            # Shift the positions slightly so that no evaluation reuses a cached result.
            stats = [@timed(evaluate(x .+ 1e-6k, cell, types, pot)) for k in 1:10]
            t = [s.time for s in stats]
            ms, fastest, gc = 1000median(t), 1000minimum(t), 100sum(s.gctime for s in stats) / sum(t)
            @printf("%-26s %6d atoms: %8.1f ms (fastest %.1f), GC %2.0f%%; |ΔE| %.0e eV, |ΔF| %.0e eV/Å, |ΔW| %.0e eV\n",
                    model, length(types), ms, fastest, gc, ΔE, ΔF, ΔW)
            push!(rows, join([model, length(types), (@sprintf("%.1f", v) for v in (ms, fastest))...,
                              @sprintf("%.0f", gc), (@sprintf("%.1e", v) for v in (ΔE, ΔF, ΔW))...], ","))
        end
    end
end

if csvfile !== nothing
    setup = join(["DeepMDMolly", code_version(), "Julia $VERSION", nthreads == 1 ? "1 thread" : "$nthreads threads",
                "julia -t $nthreads BLAS_THREADS=$(BLAS.get_num_threads())"], ",")
    open(csvfile, "w") do io
        println(io, "code,version,runtime,threads,settings,model,atoms,median_ms,fastest_ms,gc_percent,",
                "max_abs_dE_eV,max_abs_dF_eV_per_A,max_abs_dW_eV")
        foreach(row -> println(io, setup, ",", row), rows)
    end
end
