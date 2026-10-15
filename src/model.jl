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

function (m::EnergyModel)((D, ctx), ps, st)
    desc, _ = m.descriptor((D, ctx), ps.descriptor, st.descriptor)
    e, _ = m.fitting((desc, ctx), ps.fitting, st.fitting)
    bias = ChainRulesCore.ignore_derivatives(() -> st.out_bias[ctx.types])
    return e .+ bias, st
end

# Total energy as a function of the displacements, the function differentiated for forces.
total_energy(D, model, ps, st, ctx) = sum(first(model((D, ctx), ps, st)))

const DESCRIPTOR_BUILDERS = Dict{String, Function}(
    "se_e2_a" => build_se_e2_a,
)

function build_descriptor(data::AbstractDict, ntypes::Integer, ::Type{T}) where {T}
    kind = data["type"]
    haskey(DESCRIPTOR_BUILDERS, kind) ||
        throw(ArgumentError("descriptor \"$kind\" is not supported yet; supported: " *
                            join(sort!(collect(keys(DESCRIPTOR_BUILDERS))), ", ")))
    return DESCRIPTOR_BUILDERS[kind](data, ntypes, T)
end

"""
    load_model(path; precision=Float64) -> (model, ps, st)

Load a deepmd-kit energy model from a `.dp` file (convert other formats with
`dp convert-backend model.pth model.dp`). Returns the [`EnergyModel`](@ref) layer with
its parameters and state, converted to `precision`.
"""
function load_model(path::AbstractString; precision::Type{T}=Float64) where {T <: AbstractFloat}
    tree = read_dp(path)
    haskey(tree, "model") || throw(ArgumentError("$path has no model"))
    return build_model(tree["model"], T)
end

function build_model(data::AbstractDict, ::Type{T}) where {T}
    data["@class"] == "Model" || throw(ArgumentError("expected a Model, got \"$(data["@class"])\""))
    data["type"] == "standard" ||
        throw(ArgumentError("model type \"$(data["type"])\" is not supported yet"))
    for key in ("atom_exclude_types", "pair_exclude_types")
        isempty(get(data, key, [])) || throw(ArgumentError("models with $key are not supported yet"))
    end
    type_map = Vector{String}(data["type_map"])
    nt = length(type_map)
    desc, dps, dst = build_descriptor(data["descriptor"], nt, T)
    fit, fps, fst = build_energy_fitting(data["fitting"], nt, T)
    output_dim(desc) == fit.dim_descrpt ||
        throw(ArgumentError("descriptor width $(output_dim(desc)) does not match fitting input $(fit.dim_descrpt)"))
    # out_bias is stored (nkeys, ntypes, ndim), read as (ndim, ntypes, nkeys); energy is key 1.
    out_bias = Vector{T}(data["@variables"]["out_bias"][1, :, 1])
    model = EnergyModel(desc, fit, type_map)
    return model, (; descriptor=dps, fitting=fps), (; descriptor=dst, fitting=fst, out_bias)
end
