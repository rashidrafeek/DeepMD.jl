# Energy fitting, matching the energy case of deepmd-kit's general fitting
# (deepmd/dpmodel/fitting/general_fitting.py).

"""
    EnergyFitting

Maps each atom's descriptor to its energy with one fitting network per atom type, or a
single shared network when `mixed_types`, then adds the per-type `bias_atom_e`.

For the types with `vacuum[t]`, the network's output for a zero descriptor is subtracted,
as deepmd-kit does for models trained with `atom_ener` (its `remove_vaccum_contribution`):
for the types given an energy there, or for all types with `mixed_types`. The energies of
atoms whose type is `excluded` (deepmd-kit's `exclude_types`) are zero, bias included.

The networks' input can extend the descriptor with, in this order:

- `numb_fparam` frame parameters, the same for every atom (`ctx.fparam`, or
  `default_fparam` when that is `nothing`), normalized as `(p - fparam_avg) .* fparam_inv_std`;
- `numb_aparam` atomic parameters (`ctx.aparam`, one column per atom), normalized likewise,
  unless `use_aparam_as_mask`, when the model ignores them;
- the fixed `case_embd` (`dim_case_embd` values) of multi-task models.

For the vacuum contribution, only the descriptor part is zero.

Parameters: `nets`, one entry per network. State: `bias_atom_e` (one value per type) and
the statistics and embedding above (empty when unused).
"""
struct EnergyFitting{N <: AbstractVector} <: LuxCore.AbstractLuxLayer
    dim_descrpt::Int
    mixed_types::Bool
    ntypes::Int
    vacuum::Vector{Bool}
    excluded::Vector{Bool}
    numb_fparam::Int
    numb_aparam::Int
    use_aparam_as_mask::Bool
    dim_case_embd::Int
    default_fparam::Union{Nothing, Vector{Float64}}
    nets::N
end

LuxCore.initialparameters(rng::AbstractRNG, f::EnergyFitting) =
    (; nets=map(net -> LuxCore.initialparameters(rng, net), f.nets))
LuxCore.initialstates(::AbstractRNG, f::EnergyFitting) =
    (; bias_atom_e=zeros(f.ntypes), fparam_avg=zeros(f.numb_fparam), fparam_inv_std=ones(f.numb_fparam),
       aparam_avg=zeros(f.numb_aparam), aparam_inv_std=ones(f.numb_aparam), case_embd=zeros(f.dim_case_embd))

(f::EnergyFitting)((desc, ctx), ps, st) = (fitting_energies(f, desc, ctx, ps, st), st)

# The atomic parameters the model takes (0 when it ignores them).
input_aparam(f::EnergyFitting) = f.use_aparam_as_mask ? 0 : f.numb_aparam

"""
    fitting_inputs(f, ctx, st) -> Matrix or nothing

The fitting networks' inputs after the descriptor (one column per atom), or `nothing` if
there are none.
"""
function fitting_inputs(f::EnergyFitting, ctx, st)
    nat = length(ctx.types)
    parts = AbstractMatrix{eltype(st.bias_atom_e)}[]
    if f.numb_fparam > 0
        fp = on_device_of(st.fparam_avg, something(ctx.fparam, f.default_fparam))
        push!(parts, repeat((fp .- st.fparam_avg) .* st.fparam_inv_std, 1, nat))
    end
    input_aparam(f) > 0 && push!(parts, (ctx.aparam .- st.aparam_avg) .* st.aparam_inv_std)
    f.dim_case_embd > 0 && push!(parts, repeat(st.case_embd, 1, nat))
    return isempty(parts) ? nothing : reduce(vcat, parts)
end
ChainRulesCore.@non_differentiable fitting_inputs(::Any, ::Any, ::Any)

function fitting_energies(f::EnergyFitting, desc, ctx, ps, st)
    e = fitting_forward(f, desc, ctx, ps.nets, fitting_inputs(f, ctx, st)) .+ per_atom(st.bias_atom_e, ctx.types)
    return exclude_atoms(f.excluded, e, ctx.types)
end

function fitting_pullback(f::EnergyFitting, desc::AbstractMatrix{<:CPUFloat}, ctx, ps, st)
    e, back = ChainRulesCore.rrule(fitting_forward, f, desc, ctx, ps.nets, fitting_inputs(f, ctx, st))
    e = exclude_atoms(f.excluded, e .+ per_atom(st.bias_atom_e, ctx.types), ctx.types)
    return e, Δ -> back(exclude_atoms(f.excluded, Δ, ctx.types))[3]
end

# (network, atoms) pairs: atoms are sorted by type, so each type is a contiguous block.
fitting_blocks(f::EnergyFitting, ctx) =
    f.mixed_types ? [(1, 1:size(ctx.mask, 2))] :
    [(t, ctx.ranges[t]) for t in 1:f.ntypes if !isempty(ctx.ranges[t])]

# Whether network k's output for a zero descriptor is subtracted. That output does not
# depend on the descriptor, so forces are unchanged.
removes_vacuum(f::EnergyFitting, k) = f.mixed_types ? any(f.vacuum) : f.vacuum[k]

# The networks' input for `atoms`: their descriptors, or zeros for the vacuum
# contribution, followed by the other inputs.
network_input(desc, ::Nothing, atoms) = desc[:, atoms]
network_input(desc, extra, atoms) = vcat(desc[:, atoms], extra[:, atoms])
vacuum_input(desc, ::Nothing, atoms) = zero(desc[:, 1:1])
vacuum_input(desc, extra, atoms) = vcat(zero(desc[:, atoms]), extra[:, atoms])

function fitting_forward(f::EnergyFitting, desc, ctx, nets_ps, extra=nothing)
    blocks = map(fitting_blocks(f, ctx)) do (t, atoms)
        e = vec(first(f.nets[t](network_input(desc, extra, atoms), nets_ps[t], NamedTuple())))
        removes_vacuum(f, t) || return e
        return e .- vec(first(f.nets[t](vacuum_input(desc, extra, atoms), nets_ps[t], NamedTuple())))
    end
    return reduce(vcat, blocks)
end

# Zygote's version of the above spends far more time on bookkeeping than in the small
# fitting networks.
function ChainRulesCore.rrule(::typeof(fitting_forward), f::EnergyFitting, desc::AbstractMatrix{<:RuleFloat}, ctx, nets_ps)
    e, back = ChainRulesCore.rrule(fitting_forward, f, desc, ctx, nets_ps, nothing)
    return e, Δ -> back(Δ)[1:5]
end

function ChainRulesCore.rrule(::typeof(fitting_forward), f::EnergyFitting, desc::AbstractMatrix{T}, ctx,
                              nets_ps, extra) where {T <: RuleFloat}
    e = zeros_like(desc, T, size(desc, 2))
    saved = map(fitting_blocks(f, ctx)) do (t, atoms)
        input = extra === nothing ? scratch_index(desc, :, atoms) : network_input(desc, extra, atoms)
        y, back = net_with_pullback(f.nets[t], input, nets_ps[t])
        e[atoms] .= vec(y)
        back0 = nothing
        if removes_vacuum(f, t)
            y0, back0 = net_with_pullback(f.nets[t], vacuum_input(desc, extra, atoms), nets_ps[t])
            e[atoms] .-= vec(y0)
        end
        (; t, atoms, back, back0)
    end
    nd = size(desc, 1)
    function fitting_pullback(Δ)
        Δe = ChainRulesCore.unthunk(Δ)
        Δdesc = scratch_zeros(desc, T, size(desc))
        Δnets = Any[ChainRulesCore.ZeroTangent() for _ in nets_ps]
        for (; t, atoms, back, back0) in saved
            Δx, Δnets[t] = back(reshape(Δe[atoms], 1, :))
            Δdesc[:, atoms] .= view(Δx, 1:nd, :)
            if back0 !== nothing
                # The vacuum input is one column for all atoms, unless there are other inputs.
                Δ0 = extra === nothing ? fill!(similar(Δe, 1, 1), -sum(view(Δe, atoms))) : -reshape(Δe[atoms], 1, :)
                # Each layer's parameter tangent is a NamedTuple of arrays.
                Δp, Δp0 = Δnets[t], last(back0(Δ0))
                Δnets[t] = ChainRulesCore.@thunk map((a, b) -> map(+, a, b),
                                                     ChainRulesCore.unthunk(Δp), ChainRulesCore.unthunk(Δp0))
            end
        end
        Δnets_all = ChainRulesCore.@thunk [ChainRulesCore.unthunk(Δnets[k]) for k in eachindex(Δnets)]
        no = ChainRulesCore.NoTangent()
        return no, no, Δdesc, no, Δnets_all, no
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
    nfp, nap, ncase = (Int(something(get(data, key, 0), 0)) for key in ("numb_fparam", "numb_aparam", "dim_case_embd"))
    default_fparam = get(data, "default_fparam", nothing)
    default_fparam === nothing || length(default_fparam) == nfp ||
        throw(ArgumentError("default_fparam has $(length(default_fparam)) values for $nfp frame parameters"))
    f = EnergyFitting(Int(data["dim_descrpt"]), mixed, Int(ntypes), vacuum,
                      atom_exclusions(get(data, "exclude_types", []), ntypes), nfp, nap,
                      Bool(something(get(data, "use_aparam_as_mask", false), false)), ncase,
                      default_fparam === nothing ? nothing : Vector{Float64}(default_fparam), nets)
    n_in = first(first(nets).layers).in_dims
    n_in == f.dim_descrpt + nfp + input_aparam(f) + ncase ||
        throw(ArgumentError("fitting networks take $n_in inputs, not the descriptor's $(f.dim_descrpt) plus " *
                            "$nfp frame parameters, $(input_aparam(f)) atomic parameters and a $ncase-wide case embedding"))
    vars = data["@variables"]
    stat(key, n, default) = n == 0 ? T[] : Vector{T}(vec(something(get(vars, key, nothing), fill(default, n))))
    st = (; bias_atom_e=Vector{T}(vec(bias)), fparam_avg=stat("fparam_avg", nfp, 0), fparam_inv_std=stat("fparam_inv_std", nfp, 1),
            aparam_avg=stat("aparam_avg", nap, 0), aparam_inv_std=stat("aparam_inv_std", nap, 1),
            case_embd=stat("case_embd", ncase, 0))
    return f, (; nets=ps), st
end
