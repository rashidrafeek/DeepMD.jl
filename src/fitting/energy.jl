# Energy fitting, matching the energy case of deepmd-kit's general fitting
# (deepmd/dpmodel/fitting/general_fitting.py).

"""
    EnergyFitting

Maps each atom's descriptor to its energy with one fitting network per atom type, or a
single shared network when `mixed_types`, then adds the per-type `bias_atom_e`.

Parameters: `nets`, one entry per network. State: `bias_atom_e` (one value per type).
"""
struct EnergyFitting{N <: AbstractVector} <: LuxCore.AbstractLuxLayer
    dim_descrpt::Int
    mixed_types::Bool
    ntypes::Int
    nets::N
end

LuxCore.initialparameters(rng::AbstractRNG, f::EnergyFitting) =
    (; nets=map(net -> LuxCore.initialparameters(rng, net), f.nets))
LuxCore.initialstates(::AbstractRNG, f::EnergyFitting) = (; bias_atom_e=zeros(f.ntypes))

(f::EnergyFitting)((desc, ctx), ps, st) = (fitting_energies(f, desc, ctx, ps, st), st)

function fitting_energies(f::EnergyFitting, desc, ctx, ps, st)
    return fitting_forward(f, desc, ctx, ps.nets) .+ per_atom(st.bias_atom_e, ctx.types)
end

function fitting_pullback(f::EnergyFitting, desc::Matrix{<:CPUFloat}, ctx, ps, st)
    e, back = ChainRulesCore.rrule(fitting_forward, f, desc, ctx, ps.nets)
    return e .+ per_atom(st.bias_atom_e, ctx.types), Δ -> back(Δ)[3]
end

# (network, atoms) pairs: atoms are sorted by type, so each type is a contiguous block.
fitting_blocks(f::EnergyFitting, ctx) =
    f.mixed_types ? [(1, 1:size(ctx.mask, 2))] :
    [(t, ctx.ranges[t]) for t in 1:f.ntypes if !isempty(ctx.ranges[t])]

function fitting_forward(f::EnergyFitting, desc, ctx, nets_ps)
    blocks = map(fitting_blocks(f, ctx)) do (t, atoms)
        vec(first(f.nets[t](desc[:, atoms], nets_ps[t], NamedTuple())))
    end
    return reduce(vcat, blocks)
end

# Zygote's version of the above spends far more time on bookkeeping than in the small
# fitting networks.
function ChainRulesCore.rrule(::typeof(fitting_forward), f::EnergyFitting, desc::Matrix{T}, ctx,
                              nets_ps) where {T <: CPUFloat}
    e = zeros(T, size(desc, 2))
    saved = map(fitting_blocks(f, ctx)) do (t, atoms)
        y, back = net_with_pullback(f.nets[t], desc[:, atoms], nets_ps[t])
        e[atoms] .= vec(y)
        (; t, atoms, back)
    end
    function fitting_pullback(Δ)
        Δe = ChainRulesCore.unthunk(Δ)
        Δdesc = zeros(T, size(desc))
        Δnets = Any[ChainRulesCore.ZeroTangent() for _ in nets_ps]
        for (; t, atoms, back) in saved
            Δx, Δnets[t] = back(reshape(Δe[atoms], 1, :))
            Δdesc[:, atoms] .= Δx
        end
        Δnets_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δnets[k]) for k in eachindex(Δnets)]
        no = ChainRulesCore.NoTangent()
        return no, no, Δdesc, no, Δnets_all
    end
    return e, fitting_pullback
end

function build_energy_fitting(data::AbstractDict, ntypes::Integer, ::Type{T}) where {T}
    data["type"] == "ener" ||
        throw(ArgumentError("unsupported fitting type \"$(data["type"])\"; only \"ener\" is supported"))
    for key in ("numb_fparam", "numb_aparam", "dim_case_embd")
        get(data, key, 0) == 0 || throw(ArgumentError("fitting with $key > 0 is not supported yet"))
    end
    isempty(data["exclude_types"]) ||
        throw(ArgumentError("fitting with exclude_types is not supported yet"))
    get(data, "dim_out", 1) == 1 || throw(ArgumentError("energy fitting must have dim_out = 1"))
    nets, ps = build_collection(data["nets"], T)
    mixed = Bool(data["mixed_types"])
    length(nets) == (mixed ? 1 : ntypes) ||
        throw(ArgumentError("unexpected number of fitting networks: $(length(nets))"))
    bias = data["@variables"]["bias_atom_e"]    # stored (ntypes, 1), read as (1, ntypes)
    f = EnergyFitting(Int(data["dim_descrpt"]), mixed, Int(ntypes), nets)
    return f, (; nets=ps), (; bias_atom_e=Vector{T}(vec(bias)))
end
