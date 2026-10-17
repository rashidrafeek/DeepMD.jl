# Energy fitting, matching the energy case of deepmd-kit's general fitting
# (deepmd/dpmodel/fitting/general_fitting.py).

"""
    EnergyFitting

Maps each atom's descriptor to its energy with one fitting network per atom type, or a
single shared network when `mixed_types`, then adds the per-type `bias_atom_e`.

For the types with `vacuum[t]`, the network's output for a zero descriptor is subtracted,
as deepmd-kit does for models trained with `atom_ener` (its `remove_vaccum_contribution`):
for the types given an energy there, or for all types with `mixed_types`.

Parameters: `nets`, one entry per network. State: `bias_atom_e` (one value per type).
"""
struct EnergyFitting{N <: AbstractVector} <: LuxCore.AbstractLuxLayer
    dim_descrpt::Int
    mixed_types::Bool
    ntypes::Int
    vacuum::Vector{Bool}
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

# Whether network k's output for a zero descriptor is subtracted. That output does not
# depend on the descriptor, so forces are unchanged.
removes_vacuum(f::EnergyFitting, k) = f.mixed_types ? any(f.vacuum) : f.vacuum[k]

function fitting_forward(f::EnergyFitting, desc, ctx, nets_ps)
    blocks = map(fitting_blocks(f, ctx)) do (t, atoms)
        e = vec(first(f.nets[t](desc[:, atoms], nets_ps[t], NamedTuple())))
        removes_vacuum(f, t) || return e
        return e .- only(first(f.nets[t](zero(desc[:, 1:1]), nets_ps[t], NamedTuple())))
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
        back0 = nothing
        if removes_vacuum(f, t)
            y0, back0 = net_with_pullback(f.nets[t], zeros(T, size(desc, 1), 1), nets_ps[t])
            e[atoms] .-= only(y0)
        end
        (; t, atoms, back, back0)
    end
    function fitting_pullback(Δ)
        Δe = ChainRulesCore.unthunk(Δ)
        Δdesc = zeros(T, size(desc))
        Δnets = Any[ChainRulesCore.ZeroTangent() for _ in nets_ps]
        for (; t, atoms, back, back0) in saved
            Δx, Δnets[t] = back(reshape(Δe[atoms], 1, :))
            Δdesc[:, atoms] .= Δx
            if back0 !== nothing
                # Each layer's parameter tangent is a NamedTuple of arrays.
                Δp, Δp0 = Δnets[t], last(back0(fill(-sum(view(Δe, atoms)), 1, 1)))
                Δnets[t] = ChainRulesCore.@thunk map((a, b) -> map(+, a, b),
                                                     ChainRulesCore.unthunk(Δp), ChainRulesCore.unthunk(Δp0))
            end
        end
        Δnets_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δnets[k]) for k in eachindex(Δnets)]
        no = ChainRulesCore.NoTangent()
        return no, no, Δdesc, no, Δnets_all
    end
    return e, fitting_pullback
end

# With tot_ener_zero, deepmd-kit's TensorFlow fitting subtracts the mean atomic energy, so
# the total energy and the forces vanish. Its other backends do not implement it, but keep
# the flag in .dp files converted from TensorFlow models.
function reject_tot_ener_zero(data::AbstractDict)
    something(get(data, "tot_ener_zero", false), false) &&
        throw(ArgumentError("energy fitting with tot_ener_zero is not supported"))
    return nothing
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
    reject_tot_ener_zero(data)
    nets, ps = build_collection(data["nets"], T)
    mixed = Bool(data["mixed_types"])
    length(nets) == (mixed ? 1 : ntypes) ||
        throw(ArgumentError("unexpected number of fitting networks: $(length(nets))"))
    bias = data["@variables"]["bias_atom_e"]    # stored (ntypes, 1), read as (1, ntypes)
    # deepmd-kit removes the vacuum contribution when any type has an atom_ener, for the
    # types that have one (or that the list does not reach), or for all with mixed types.
    atom_ener = something(get(data, "atom_ener", nothing), [])
    vacuum = if all(isnothing, atom_ener)
        fill(false, ntypes)
    else
        [mixed || t > length(atom_ener) || atom_ener[t] !== nothing for t in 1:ntypes]
    end
    f = EnergyFitting(Int(data["dim_descrpt"]), mixed, Int(ntypes), vacuum, nets)
    return f, (; nets=ps), (; bias_atom_e=Vector{T}(vec(bias)))
end
