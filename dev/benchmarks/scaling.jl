# Time per force evaluation as the system grows, for a fixture model on replicated copies
# of a fixture structure. Run with threads to see the parallel speedup, e.g.
#   julia --project=../.. -t 6 scaling.jl [model] [structure]

using DeepMDMolly, HDF5, LinearAlgebra, Printf, Statistics

const FIXTURES = joinpath(@__DIR__, "..", "..", "test", "fixtures")

function replicate(x, cell, types, n)
    shifts = [cell * [a, b, c] for a in 0:(n - 1), b in 0:(n - 1), c in 0:(n - 1)]
    return reduce(hcat, [x .+ s for s in vec(shifts)]), n * cell, repeat(types, n^3)
end

function main(model="se_e2_a", structure="large_cubic")
    g = h5open(f -> read(f["configs/$structure"]), joinpath(FIXTURES, "references.h5"))
    x0, cell0, types0 = g["coord"], g["cell"], g["atype"] .+ 1
    pot = DeepPotential(joinpath(FIXTURES, "models", "$model.dp"); skin=0.0)
    @printf("%s on %s, %d Julia threads, %d BLAS threads\n", model, structure,
            Threads.nthreads(), BLAS.get_num_threads())
    for n in 1:3
        x, cell, types = replicate(x0, cell0, types0, n)
        evaluate(pot, x, cell, types)
        # Medians include garbage collection, which a real simulation pays too.
        t_e = median(@elapsed(evaluate(pot, x, cell, types; forces=false, atomic=true)) for _ in 1:20)
        t_f = median(@elapsed(evaluate(pot, x, cell, types)) for _ in 1:20)
        @printf("%6d atoms: energy %8.2f ms, forces %8.2f ms (%.1f µs/atom, %.1f× energy)\n",
                size(x, 2), 1e3t_e, 1e3t_f, 1e6t_f / size(x, 2), t_f / t_e)
    end
end

main(ARGS...)
