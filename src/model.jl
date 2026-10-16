# The standard deepmd-kit energy model: descriptor, energy fitting and output bias.

"""
    EnergyModel

A deepmd-kit energy model as a Lux layer. Called as `model((D, ctx), ps, st)`, it returns
the energy of each atom, in model atom order (sorted by type), where `D` holds the padded
displacements (3 × nnei × natoms) and `ctx = (; mask, types, ranges)` comes from
[`PaddedNeighbors`](@ref) and [`AtomOrder`](@ref).

State: the descriptor's and fitting's, plus `out_bias` (one value per type).
"""
struct EnergyModel{Desc, Fit} <: LuxCore.AbstractLuxLayer
    descriptor::Desc
    fitting::Fit
    type_map::Vector{String}
end

ntypes(m::EnergyModel) = length(m.type_map)
neighbor_specs(m::EnergyModel) = neighbor_specs(m.descriptor)
cutoff(m::EnergyModel) = maximum(spec.rcut for spec in neighbor_specs(m))

LuxCore.initialparameters(rng::AbstractRNG, m::EnergyModel) =
    (; descriptor=LuxCore.initialparameters(rng, m.descriptor),
       fitting=LuxCore.initialparameters(rng, m.fitting))
LuxCore.initialstates(rng::AbstractRNG, m::EnergyModel) =
    (; descriptor=LuxCore.initialstates(rng, m.descriptor),
       fitting=LuxCore.initialstates(rng, m.fitting), out_bias=zeros(ntypes(m)))

(m::EnergyModel)((D, ctx), ps, st) = (atomic_energies(m, D, ctx, ps, st), st)

function atomic_energies(m::EnergyModel, D, ctx, ps, st)
    desc = descriptor_forward(m.descriptor, D, ctx, ps.descriptor, st.descriptor)
    e = fitting_energies(m.fitting, desc, ctx, ps.fitting, st.fitting)
    return e .+ per_atom(st.out_bias, ctx.types)
end

# Total energy as a function of the displacements, the function differentiated for forces.
total_energy(D, model, ps, st, ctx) = sum(atomic_energies(model, D, ctx, ps, st))

"""
    model_pullback(model, D, ctx, ps, st) -> (atom_energies, pullback)

Per-atom energies and a pullback `Δe -> ΔD`, chained from the hand-written derivatives of
the descriptor and fitting, with no AD system involved. Defined for CPU arrays.
"""
function model_pullback(m::EnergyModel, D::Array{<:CPUFloat, 3}, ctx, ps, st)
    desc, back_desc = descriptor_pullback(m.descriptor, D, ctx, ps.descriptor, st.descriptor)
    e, back_fit = fitting_pullback(m.fitting, desc, ctx, ps.fitting, st.fitting)
    return e .+ per_atom(st.out_bias, ctx.types), Δe -> back_desc(back_fit(Δe))
end

# Each atom's energy depends only on its own neighbor slots, so the model can be
# evaluated on chunks of atoms independently. Chunks small enough for the activations to
# stay in cache avoid the large temporary arrays that otherwise dominate the run time (in
# allocation and garbage collection), and they run in parallel.

max_width(m::EnergyModel) = max_width(m.descriptor)

"""
    atom_chunks(model, ctx; target_bytes=2^20)

Contiguous ranges of atoms in model order, each within one atom type, sized so a chunk's
widest embedding activation takes about `target_bytes`.
"""
function atom_chunks(m::EnergyModel, ctx; target_bytes::Integer=2^20)
    n = clamp(target_bytes ÷ (8 * size(ctx.mask, 1) * max_width(m)), 4, 1024)
    return [r[i:min(i + n - 1, end)] for r in ctx.ranges for i in 1:n:length(r)]
end

function chunk_context(ctx, atoms)
    t = ctx.types[first(atoms)]
    ranges = [u == t ? (1:length(atoms)) : (1:0) for u in eachindex(ctx.ranges)]
    return (; mask=ctx.mask[:, atoms], types=ctx.types[atoms], ranges,
              neighbor_types=ctx.neighbor_types[:, atoms])
end

"""
    chunked_energies(model, D, ctx, ps, st; gradient=true) -> (atom_energies, ∂E/∂D)

Per-atom energies and, with `gradient`, the gradient of the total energy with respect to
`D`, from the hand-written derivatives, evaluated chunk by chunk on all threads.
"""
function chunked_energies(m::EnergyModel, D::Array{T, 3}, ctx, ps, st;
                          gradient::Bool=true) where {T <: CPUFloat}
    e = Vector{T}(undef, size(D, 3))
    G = gradient ? similar(D) : nothing
    with_one_blas_thread() do
        Threads.@threads :dynamic for atoms in atom_chunks(m, ctx)
            Dc, cctx = D[:, :, atoms], chunk_context(ctx, atoms)
            if gradient
                ec, back = model_pullback(m, Dc, cctx, ps, st)
                G[:, :, atoms] .= back(ones(T, length(atoms)))
            else
                ec = atomic_energies(m, Dc, cctx, ps, st)
            end
            e[atoms] .= ec
        end
    end
    return e, G
end

# With several threads, NNlib's batched_mul sets BLAS to one thread while it runs and then
# restores the count it found. Chunks running it concurrently would change the count under
# each other, which changes results in the last bit and can leave BLAS on one thread for
# good. So the chunks run with BLAS on one thread throughout, and the user's setting is
# restored when the last of any concurrent evaluations finishes.
const BLAS_LOCK = ReentrantLock()
const BLAS_USERS = Ref(0)
const BLAS_THREADS = Ref(1)

function with_one_blas_thread(f)
    Threads.nthreads() > 1 || return f()
    lock(BLAS_LOCK) do
        if BLAS_USERS[] == 0
            BLAS_THREADS[] = BLAS.get_num_threads()
            BLAS.set_num_threads(1)
        end
        BLAS_USERS[] += 1
    end
    try
        return f()
    finally
        lock(BLAS_LOCK) do
            BLAS_USERS[] -= 1
            BLAS_USERS[] == 0 && BLAS.set_num_threads(BLAS_THREADS[])
        end
    end
end

const DESCRIPTOR_BUILDERS = Dict{String, Function}(
    "se_e2_a" => build_se_e2_a,
    "dpa1" => build_dpa1,
    "se_atten" => build_dpa1,
    "se_atten_v2" => build_dpa1,
)

function build_descriptor(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    kind = data["type"]
    haskey(DESCRIPTOR_BUILDERS, kind) ||
        throw(ArgumentError("descriptor \"$kind\" is not supported yet; supported: " *
                            join(sort!(collect(keys(DESCRIPTOR_BUILDERS))), ", ")))
    return DESCRIPTOR_BUILDERS[kind](data, ntypes, T; tensorflow)
end

"""
    load_model(path; precision=Float64) -> (model, ps, st)

Load a deepmd-kit energy model from a `.dp` file or a TensorFlow frozen model (`.pb`,
see [`read_pb`](@ref)). Convert PyTorch models with `dp convert-backend model.pth model.dp`.
Returns the [`EnergyModel`](@ref) layer with its parameters and state, converted to
`precision`.
"""
function load_model(path::AbstractString; precision::Type{T}=Float64) where {T <: AbstractFloat}
    tensorflow = endswith(lowercase(path), ".pb")
    tree = tensorflow ? read_pb(path) : read_dp(path)
    haskey(tree, "model") || throw(ArgumentError("$path has no model"))
    return build_model(tree["model"], T; tensorflow)
end

# `tensorflow`: the tree comes from a TensorFlow graph (read_pb), whose model deepmd-kit
# evaluates slightly differently from the same model in its other backends.
function build_model(data::AbstractDict, ::Type{T}; tensorflow::Bool=false) where {T}
    data["@class"] == "Model" || throw(ArgumentError("expected a Model, got \"$(data["@class"])\""))
    data["type"] == "standard" ||
        throw(ArgumentError("model type \"$(data["type"])\" is not supported yet"))
    for key in ("atom_exclude_types", "pair_exclude_types")
        isempty(get(data, key, [])) || throw(ArgumentError("models with $key are not supported yet"))
    end
    type_map = Vector{String}(data["type_map"])
    nt = length(type_map)
    desc, dps, dst = build_descriptor(data["descriptor"], nt, T; tensorflow)
    fit, fps, fst = build_energy_fitting(data["fitting"], nt, T)
    output_dim(desc) == fit.dim_descrpt ||
        throw(ArgumentError("descriptor width $(output_dim(desc)) does not match fitting input $(fit.dim_descrpt)"))
    # out_bias is stored (nkeys, ntypes, ndim), read as (ndim, ntypes, nkeys); energy is key 1.
    out_bias = Vector{T}(data["@variables"]["out_bias"][1, :, 1])
    model = EnergyModel(desc, fit, type_map)
    return model, (; descriptor=dps, fitting=fps), (; descriptor=dst, fitting=fst, out_bias)
end
