# The standard deepmd-kit energy model: descriptor, energy fitting and output bias.

"""
    AbstractEnergyModel

A model that gives each atom an energy from its padded neighbor slots: the standard
[`EnergyModel`](@ref), a [`PairTabModel`](@ref), or a [`LinearModel`](@ref) of those.
Each has `type_map`, `pair_excluded` and the methods `neighbor_specs`, `atomic_energies`
and `model_pullback`.
"""
abstract type AbstractEnergyModel <: LuxCore.AbstractLuxLayer end

ntypes(m::AbstractEnergyModel) = length(m.type_map)
cutoff(m::AbstractEnergyModel) = maximum(spec.rcut for spec in neighbor_specs(m))
(m::AbstractEnergyModel)((D, ctx), ps, st) = (atomic_energies(m, D, ctx, ps, st), st)

# Total energy as a function of the displacements, the function differentiated for forces.
total_energy(D, model, ps, st, ctx) = sum(atomic_energies(model, D, ctx, ps, st))

"""
    EnergyModel

A deepmd-kit energy model as a Lux layer. Called as `model((D, ctx), ps, st)`, it returns
the energy of each atom, in model atom order (sorted by type), where `D` holds the padded
displacements (3 × nnei × natoms) and `ctx` is a [`ModelContext`](@ref), from
[`PaddedNeighbors`](@ref) and [`AtomOrder`](@ref).

Pairs of types with `pair_excluded[ti, tj]` (deepmd-kit's `pair_exclude_types`) are not
neighbors of each other: their slots are left empty. Atoms of the types with
`atom_excluded[t]` (`atom_exclude_types`) have zero energy, though they are still
neighbors of the others.

State: the descriptor's and fitting's, plus `out_bias` (one value per type).
"""
struct EnergyModel{Desc, Fit} <: AbstractEnergyModel
    descriptor::Desc
    fitting::Fit
    type_map::Vector{String}
    pair_excluded::Matrix{Bool}
    atom_excluded::Vector{Bool}
end

EnergyModel(descriptor, fitting, type_map) =
    EnergyModel(descriptor, fitting, type_map, fill(false, length(type_map), length(type_map)),
                fill(false, length(type_map)))

neighbor_specs(m::EnergyModel) = neighbor_specs(m.descriptor)
message_passing(m::EnergyModel) = message_passing(m.descriptor)
# The fitting that takes the frame and atomic parameters, if any.
parameter_fitting(m::EnergyModel) = m.fitting
# The descriptor's embedding of the structure's charge and spin, if any (DPA-3).
charge_spin_embedding(d) = nothing
charge_spin_embedding(m::EnergyModel) = charge_spin_embedding(m.descriptor)
float_type(::EnergyModel, ps) = eltype(first(first(ps.fitting.nets)).weight)
model_name(m::EnergyModel) = string(nameof(typeof(m.descriptor)))

LuxCore.initialparameters(rng::AbstractRNG, m::EnergyModel) =
    (; descriptor=LuxCore.initialparameters(rng, m.descriptor),
       fitting=LuxCore.initialparameters(rng, m.fitting))
LuxCore.initialstates(rng::AbstractRNG, m::EnergyModel) =
    (; descriptor=LuxCore.initialstates(rng, m.descriptor),
       fitting=LuxCore.initialstates(rng, m.fitting), out_bias=zeros(ntypes(m)))

function atomic_energies(m::EnergyModel, D, ctx, ps, st)
    desc = descriptor_forward(m.descriptor, D, ctx, ps.descriptor, st.descriptor)
    e = fitting_energies(m.fitting, desc, ctx, ps.fitting, st.fitting)
    return exclude_atoms(m.atom_excluded, e .+ per_atom(st.out_bias, ctx.types), ctx.types)
end

"""
    model_pullback(model, D, ctx, ps, st) -> (atom_energies, pullback)

Per-atom energies and a pullback `Δe -> ΔD`, chained from the hand-written derivatives of
the descriptor and fitting, with no AD system involved. Defined for CPU arrays, and for
device arrays where [`device_pullback`](@ref) says so.
"""
function model_pullback(m::EnergyModel, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    desc, back_desc = descriptor_pullback(m.descriptor, D, ctx, ps.descriptor, st.descriptor)
    e, back_fit = fitting_pullback(m.fitting, desc, ctx, ps.fitting, st.fitting)
    e = exclude_atoms(m.atom_excluded, e .+ per_atom(st.out_bias, ctx.types), ctx.types)
    return e, Δe -> back_desc(back_fit(exclude_atoms(m.atom_excluded, Δe, ctx.types)))
end

"""
    model_energies(model, D, ctx, ps, st)

The per-atom energies of [`model_pullback`](@ref) without its pullback, for energy-only
evaluations of message-passing models: their layers run on all threads as for forces, but
what the derivative needs, such as each layer's output, is not kept.
"""
model_energies(m, D, ctx, ps, st) = first(model_pullback(m, D, ctx, ps, st))

function model_energies(m::EnergyModel, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st)
    desc = descriptor_values(m.descriptor, D, ctx, ps.descriptor, st.descriptor)
    e = first(fitting_pullback(m.fitting, desc, ctx, ps.fitting, st.fitting))
    return exclude_atoms(m.atom_excluded, e .+ per_atom(st.out_bias, ctx.types), ctx.types)
end

# The descriptor of `descriptor_pullback`, which message-passing descriptors give without
# keeping what their pullback needs.
descriptor_values(d, D, ctx, ps, st) = first(descriptor_pullback(d, D, ctx, ps, st))

"""
    message_passing(descriptor or model)

Whether an atom's descriptor depends on its neighbors' own neighbors, as in DPA-2 and
DPA-3, whose layers pass features between neighboring atoms. Such models are evaluated on
the whole structure at once, with `ctx.index` (nnei × natoms) giving the atom in each
neighbor slot.
"""
message_passing(d) = false
message_passing(::AbstractEnergyModel) = false

"""
    device_pullback(descriptor or model)

Whether the hand-written derivative also takes device arrays; otherwise forces on devices
come from Zygote, which keeps every intermediate array and so needs far more memory.
"""
device_pullback(d) = false
device_pullback(m::EnergyModel) = device_pullback(m.descriptor)
device_pullback(::AbstractEnergyModel) = false

# Otherwise each atom's energy depends only on its own neighbor slots, so the model can be
# evaluated on chunks of atoms independently. Chunks small enough for the activations to
# stay in cache avoid the large temporary arrays that otherwise dominate the run time (in
# allocation and garbage collection), and they run in parallel.

# Values per atom in the descriptor's widest activation, which sets the chunk size: the
# widest network output (`max_width`) for every neighbor slot, unless the descriptor
# says otherwise.
values_per_atom(d) = sum(nslots, neighbor_specs(d)) * max_width(d)
values_per_atom(m::EnergyModel) = values_per_atom(m.descriptor)

"""
    atom_chunks(model, ctx; target_bytes=2^20)

Contiguous ranges of atoms in model order, each within one atom type, sized so a chunk's
widest embedding activation takes about `target_bytes`.
"""
function atom_chunks(m::AbstractEnergyModel, ctx; target_bytes::Integer=2^20, max_atoms::Integer=1024)
    n = clamp(target_bytes ÷ (8 * values_per_atom(m)), 4, max(4, max_atoms))
    return [r[i:min(i + n - 1, end)] for r in ctx.ranges for i in 1:n:length(r)]
end

"""
    chunked_energies(model, D, ctx, ps, st; gradient=true) -> (atom_energies, ∂E/∂D)

Per-atom energies and, with `gradient`, the gradient of the total energy with respect to
`D`, from the hand-written derivatives, evaluated chunk by chunk on all threads. Models
with message passing take the whole structure, and their descriptors split the work.
"""
function chunked_energies(m::AbstractEnergyModel, D::AbstractArray{T, 3}, ctx, ps, st;
                          gradient::Bool=true) where {T <: CPUFloat}
    ones_like(n) = fill!(similar(D, T, n), one(T))
    if message_passing(m)
        # The forward pass of the derivative splits the work on threads.
        gradient || return model_energies(m, D, ctx, ps, st), nothing
        e_mp, back_mp = model_pullback(m, D, ctx, ps, st)
        return e_mp, back_mp(ones_like(size(D, 3)))
    end
    e = similar(D, T, size(D, 3))
    G = gradient ? similar(D) : nothing
    # Devices take much larger chunks, which they evaluate in parallel.
    chunks = on_device(D) ? atom_chunks(m, ctx; target_bytes=2^28, max_atoms=size(D, 3)) : atom_chunks(m, ctx)
    # Keep names inside the closure distinct from outer locals so Julia doesn't box and
    # share them across worker tasks.
    foreach_chunk(chunks, D) do atoms
        Dc, cctx = D[:, :, atoms], sub_context(ctx; atoms)
        if gradient
            ec, back_chunk = model_pullback(m, Dc, cctx, ps, st)
            G[:, :, atoms] .= back_chunk(ones_like(length(atoms)))
        else
            ec = atomic_energies(m, Dc, cctx, ps, st)
        end
        e[atoms] .= ec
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
    "se_e2_r" => build_se_e2_r,
    "se_r" => build_se_e2_r,
    "se_e3" => build_se_e3,
    "se_at" => build_se_e3,
    "se_a_3be" => build_se_e3,
    "se_e3_tebd" => build_se_e3_tebd,
    "dpa2" => build_dpa2,
    "dpa3" => build_dpa3,
    "hybrid" => build_hybrid,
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
    load_model(tree; precision=Float64) -> (model, ps, st)

Load a deepmd-kit energy model from a `.dp` file or a TensorFlow frozen model (`.pb`,
see [`read_pb`](@ref)). Convert PyTorch models with `dp convert-backend model.pth model.dp`.
A model tree (from [`read_dp`](@ref), or [`compress`](@ref)) is loaded as from a `.dp` file
(so a tree from [`read_pb`](@ref) uses `.dp` neighbor and exclusion rules unless the tree
marks TensorFlow-specific semantics, such as `se_atten` and DP+ZBL).
Returns the model as a Lux layer ([`EnergyModel`](@ref), or for DP+ZBL and other
combinations a [`LinearModel`](@ref)) with its parameters and state, converted to
`precision`.
"""
function load_model(path::AbstractString; precision::Type{T}=Float64) where {T <: AbstractFloat}
    isfile(path) || throw(ArgumentError("no model file at $path"))
    ext = lowercase(splitext(path)[2])
    if ext in (".pth", ".pt")
        throw(ArgumentError("$path is a PyTorch model, which cannot be read directly; convert it with " *
                            "`dp convert-backend $(basename(path)) model.dp` and load the .dp file"))
    elseif ext == ".pbtxt"
        throw(ArgumentError("$path is a TensorFlow graph in text format; only binary frozen graphs " *
                            "(.pb) are supported"))
    elseif !(ext in (".dp", ".pb"))
        throw(ArgumentError("cannot tell the format of $path from its extension; expected a deepmd-kit .dp " *
                            "file or a TensorFlow frozen graph (.pb)"))
    end
    tensorflow = ext == ".pb"
    tree = tensorflow ? read_pb(path) : read_dp(path)
    haskey(tree, "model") || throw(ArgumentError("$path has no model"))
    return build_model(tree["model"], T; tensorflow)
end

function load_model(tree::AbstractDict; precision::Type{T}=Float64) where {T <: AbstractFloat}
    haskey(tree, "model") || throw(ArgumentError("the tree has no model"))
    return build_model(tree["model"], T)
end

# `tensorflow`: the tree comes from a TensorFlow graph (read_pb), whose model deepmd-kit
# evaluates slightly differently from the same model in its other backends.
function build_model(data::AbstractDict, ::Type{T}; tensorflow::Bool=false) where {T}
    data["@class"] == "Model" || throw(ArgumentError("expected a Model, got \"$(data["@class"])\""))
    kind = data["type"]
    kind == "pairtab" && return build_pairtab(data, T; tensorflow)
    kind in ("zbl", "linear", "linear_ener") && return build_linear(data, T; tensorflow)
    kind == "standard" ||
        throw(ArgumentError("model type \"$kind\" is not supported yet; supported: standard, zbl, linear, pairtab"))
    type_map = Vector{String}(data["type_map"])
    nt = length(type_map)
    desc, dps, dst = build_descriptor(data["descriptor"], nt, T; tensorflow)
    fit, fps, fst = build_energy_fitting(data["fitting"], nt, T)
    output_dim(desc) == fit.dim_descrpt ||
        throw(ArgumentError("descriptor width $(output_dim(desc)) does not match fitting input $(fit.dim_descrpt)"))
    # out_bias is stored (nkeys, ntypes, ndim), read as (ndim, ntypes, nkeys); energy is key 1.
    out_bias = Vector{T}(data["@variables"]["out_bias"][1, :, 1])
    model = EnergyModel(desc, fit, type_map, exclusion_matrix(get(data, "pair_exclude_types", []), nt),
                        atom_exclusions(get(data, "atom_exclude_types", []), nt))
    return model, (; descriptor=dps, fitting=fps), (; descriptor=dst, fitting=fst, out_bias)
end
