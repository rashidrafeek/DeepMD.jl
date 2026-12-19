# Tabulated pair potentials and linear combinations of models, matching deepmd-kit's
# pairtab, linear and DP+ZBL models (deepmd/pt/model/atomic_model/pairtab_atomic_model.py
# and linear_atomic_model.py).

"""
    PairTabModel

deepmd-kit's tabulated pair potential: atom `i` has energy `Σⱼ e(rᵢⱼ) / 2` over its
neighbor slots (`spec`: the nearest neighbors of any type, or in TensorFlow's DP+ZBL the
descriptor's list), plus `out_bias`. For the pair of types `(tᵢ, tⱼ)`, `e` is a cubic spline
on intervals of width `hh` from `rmin`: on interval `k`, with `u` the offset in units of
`hh`, `e = ((a₃ u + a₂) u + a₁) u + a₀`, the coefficients `coefficients[:, k, tⱼ, tᵢ]`.
Beyond `rcut` or the table's end, `e` is zero; distances below `rmin` throw an
`ArgumentError`, matching deepmd-kit's PyTorch and TensorFlow backends.

State: `out_bias` (one value per type).
"""
struct PairTabModel{T} <: AbstractEnergyModel
    spec::NeighborSpec
    rmin::Float64
    hh::Float64
    coefficients::Array{T, 4}
    type_map::Vector{String}
    pair_excluded::Matrix{Bool}
end

neighbor_specs(m::PairTabModel) = (m.spec,)
parameter_fitting(::PairTabModel) = nothing
float_type(m::PairTabModel, ps) = eltype(m.coefficients)
model_name(::PairTabModel) = "PairTab"
values_per_atom(m::PairTabModel) = 4 * nslots(m.spec)

LuxCore.initialparameters(::AbstractRNG, ::PairTabModel) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, m::PairTabModel) = (; out_bias=zeros(ntypes(m)))

# The spline's interval (1-based) and offset at distance r, or nothing beyond the table.
@inline function spline_interval(m::PairTabModel, r)
    nspline = size(m.coefficients, 2)
    rp = primal(r)
    (rp >= m.spec.rcut || rp >= m.rmin + nspline * m.hh) && return nothing
    rp < oftype(rp, m.rmin) &&
        throw(ArgumentError("pair distance $rp is below the pair table's lower bound $(m.rmin)"))
    uu = (r - oftype(rp, m.rmin)) / oftype(rp, m.hh)
    k = clamp(trunc(Int, primal(uu)), 0, nspline - 1)
    return k + 1, uu - k
end

@inline function pair_energy(m::PairTabModel, r, ti, tj, active::Bool=true)
    active || return zero(r)
    at = spline_interval(m, r)
    at === nothing && return zero(r)
    k, u = at
    c = m.coefficients
    @inbounds return ((c[1, k, tj, ti] * u + c[2, k, tj, ti]) * u + c[3, k, tj, ti]) * u + c[4, k, tj, ti]
end

# de/dr.
@inline function pair_energy_derivative(m::PairTabModel, r, ti, tj)
    at = spline_interval(m, r)
    at === nothing && return zero(r)
    k, u = at
    c = m.coefficients
    @inbounds return ((3 * c[1, k, tj, ti] * u + 2 * c[2, k, tj, ti]) * u + c[3, k, tj, ti]) / oftype(r, m.hh)
end

function atomic_energies(m::PairTabModel, D, ctx, ps, st)
    on_device(D) && return host_energies(m, D, ctx, ps, st)
    r = dropdims(slot_distances(D, reshape(ctx.mask, 1, size(ctx.mask)...)); dims=1)
    # Pass the mask into pair_energy so padding slots (distance 1.0) skip spline_interval without an ifelse broadcast.
    e = pair_energy.(Ref(m), r, reshape(ctx.types, 1, :), ctx.neighbor_types, ctx.mask .> 0)
    return vec(sum(e; dims=1)) ./ 2 .+ per_atom(st.out_bias, ctx.types)
end

function model_pullback(m::PairTabModel, D::Array{T, 3}, ctx, ps, st) where {T <: CPUFloat}
    nat = size(D, 3)
    e = zeros(T, nat)
    @inbounds for i in 1:nat, k in axes(D, 2)
        iszero(ctx.mask[k, i]) && continue
        r = sqrt(D[1, k, i]^2 + D[2, k, i]^2 + D[3, k, i]^2)
        e[i] += pair_energy(m, r, ctx.types[i], ctx.neighbor_types[k, i]) / 2
    end
    e .+= per_atom(st.out_bias, ctx.types)
    function pairtab_back(Δe)
        ΔD = zeros(T, size(D))
        @inbounds for i in 1:nat, k in axes(D, 2)
            iszero(ctx.mask[k, i]) && continue
            r = sqrt(D[1, k, i]^2 + D[2, k, i]^2 + D[3, k, i]^2)
            g = Δe[i] * pair_energy_derivative(m, r, ctx.types[i], ctx.neighbor_types[k, i]) / (2r)
            for a in 1:3
                ΔD[a, k, i] = g * D[a, k, i]
            end
        end
        return ΔD
    end
    return e, pairtab_back
end

# On devices, the table lookups run on the CPU.
function model_pullback(m::PairTabModel, D::AbstractArray{T, 3}, ctx, ps, st) where {T <: CPUFloat}
    e, back = model_pullback(m, host(D), to_device(Array, ctx), to_device(Array, ps), to_device(Array, st))
    return on_device_of(D, e), Δe -> on_device_of(D, back(host(Δe)))
end
device_pullback(::PairTabModel) = true

# `tensorflow`: the table of a TensorFlow DP+ZBL model, which takes the descriptor's
# neighbors, selected per type.
function build_pairtab(data::AbstractDict, ::Type{T}; tensorflow::Bool=false) where {T}
    type_map = Vector{String}(data["type_map"])
    nt = length(type_map)
    tab = data["tab"]
    info = tab["@variables"]["tab_info"]   # rmin, hh, nspline, ntypes
    nspline, ntab = round(Int, info[3]), round(Int, info[4])
    ntab == nt || throw(ArgumentError("the pair table has $ntab types, the model $nt"))
    # Stored (ntypes, ntypes, nspline, 4) row-major, read as (4, nspline, ntypes, ntypes).
    coefficients = reshape(Array{T}(vec(tab["@variables"]["tab_data"])), 4, nspline, nt, nt)
    sel, rcut = Vector{Int}(vcat(data["sel"])), Float64(data["rcut"])
    tf = tensorflow || Bool(get(data, "tensorflow", false))
    spec = tf ? NeighborSpec(rcut, sel, length(sel) == 1, true) : NeighborSpec(rcut, [sum(sel)], true)
    model = PairTabModel(spec, Float64(info[1]), Float64(info[2]), coefficients, type_map,
                         exclusion_matrix(get(data, "pair_exclude_types", []), nt))
    isempty(get(data, "atom_exclude_types", [])) ||
        throw(ArgumentError("pair tables with atom_exclude_types are not supported"))
    return model, NamedTuple(), (; out_bias=Vector{T}(data["@variables"]["out_bias"][1, :, 1]))
end

"""
    LinearModel

deepmd-kit's linear energy models: the per-atom energies of `models`, each with its own
neighbor slots (`slots[k]` of the combined ones), weighted and summed, plus `out_bias`.
Each model's energy includes its own output bias, as in deepmd-kit's PyTorch backend.

- `zbl === nothing`: constant `weights`, one per model (deepmd-kit's `linear_ener`).
- DP+ZBL (`zbl = (sw_rmin, sw_rmax, smin_alpha)`): a learned model and a pair table, with
  weights `1 - w` and `w`. For each atom, `σ = Σⱼ rⱼ exp(-rⱼ/α) / Σⱼ exp(-rⱼ/α)` over
  the slots of model `weight_slots` (α = `smin_alpha`) is a smooth minimum of its
  neighbor distances, and `w` goes from 1 at `σ ≤ sw_rmin` to 0 at `σ ≥ sw_rmax`, as
  `1 - 10u³ + 15u⁴ - 6u⁵` with `u = (σ - sw_rmin) / (sw_rmax - sw_rmin)`. Atoms without
  neighbors have `w = 0`.

Atoms of the types with `atom_excluded[t]` have zero energy.

Parameters: a tuple with the models' parameters. State: `models`, the models' states, and
`out_bias`.
"""
struct LinearModel{C <: Tuple} <: AbstractEnergyModel
    models::C
    slots::Vector{UnitRange{Int}}
    weights::Vector{Float64}
    zbl::Union{Nothing, NTuple{3, Float64}}
    weight_slots::Int
    type_map::Vector{String}
    pair_excluded::Matrix{Bool}
    atom_excluded::Vector{Bool}
end

neighbor_specs(m::LinearModel) = Tuple(Iterators.flatten(neighbor_specs(sub) for sub in m.models))
# Every sub-model receives the same inputs, which are checked against the first one's
# fitting or embedding; the builders make sure the others take the same.
function parameter_fitting(m::LinearModel)
    fittings = [f for f in map(parameter_fitting, m.models) if f !== nothing]
    return isempty(fittings) ? nothing : first(fittings)
end
function charge_spin_embedding(m::LinearModel)
    embeddings = [c for c in map(charge_spin_embedding, m.models) if c !== nothing]
    return isempty(embeddings) ? nothing : first(embeddings)
end

# What callers must pass to a fitting or charge and spin embedding: the inputs of two
# parts that take the same signature are validated the same way.
input_signature(f::EnergyFitting) = (f.numb_fparam, input_aparam(f), f.default_fparam === nothing)
input_signature(c::ChargeSpinEmbedding) = (table_rows(c.charge), table_rows(c.spin), c.default === nothing)

# Reject combined models (linear models, hybrid descriptors) whose parts take different
# inputs, as they would be validated against the first part only.
function check_same_inputs(parts, what::AbstractString)
    found = [p for p in parts if p !== nothing]
    isempty(found) || allequal(input_signature.(found)) ||
        throw(ArgumentError("combined models whose parts take different $what are not supported"))
    return nothing
end
float_type(m::LinearModel, ps) = float_type(first(m.models), first(ps))
model_name(m::LinearModel) = (m.zbl === nothing ? "Linear(" : "DPZBL(") * join(map(model_name, m.models), ", ") * ")"
values_per_atom(m::LinearModel) = maximum(values_per_atom, m.models)

LuxCore.initialparameters(rng::AbstractRNG, m::LinearModel) = map(sub -> LuxCore.initialparameters(rng, sub), m.models)
LuxCore.initialstates(rng::AbstractRNG, m::LinearModel) =
    (; models=map(sub -> LuxCore.initialstates(rng, sub), m.models), out_bias=zeros(ntypes(m)))

@inline function zbl_switch(σ, rmin, rmax)
    σ < rmin && return one(σ)
    σ >= rmax && return zero(σ)
    u = (σ - rmin) / (rmax - rmin)
    return quintic_switch(u)
end

@inline function zbl_switch_derivative(σ, rmin, rmax)
    (σ < rmin || σ >= rmax) && return zero(σ)
    u = (σ - rmin) / (rmax - rmin)
    return -30 * u^2 * (u - 1)^2 / (rmax - rmin)
end

# Each atom's nearest real neighbor distance (1 × natoms), 0 without neighbors. The soft
# minimum σ = Σ r exp(-r/α) / Σ exp(-r/α) is unchanged by subtracting it in the exponents,
# and so does not depend on it. Without it every exponential underflows once the nearest
# neighbor is some hundred α away (103 α in single precision), as in deepmd-kit, and the
# atom is taken to have no neighbors: its repulsion vanishes.
function nearest_distance(r, mask)
    d = minimum(ifelse.(mask .> 0, r, convert(eltype(r), Inf)); dims=1)
    return ifelse.(isfinite.(d), d, zero(eltype(r)))
end
ChainRulesCore.@non_differentiable nearest_distance(::Any, ::Any)

# The ZBL weight w of each atom from its slots' displacements D and mask.
function zbl_weights(m::LinearModel, D, mask)
    rmin, rmax, α = map(eltype(D), m.zbl)
    r = dropdims(slot_distances(D, reshape(mask, 1, size(mask)...)); dims=1)
    # Padding has distance 1, which may lie far below the nearest neighbor: its exponent is
    # set to 0 before its weight is, as exp would overflow.
    gap = (r .- nearest_distance(r, mask)) .* mask
    ex = exp.(.-gap ./ α) .* mask
    den = vec(sum(ex; dims=1))
    σ = vec(sum(r .* ex; dims=1)) ./ ifelse.(den .> 0, den, one.(den))
    return ifelse.(den .> 0, zbl_switch.(σ, rmin, rmax), zero.(σ))
end

function zbl_weights_pullback(m::LinearModel, D::Array{T, 3}, mask) where {T}
    rmin, rmax, α = T.(m.zbl)
    nnei, nat = size(D, 2), size(D, 3)
    r = zeros(T, nnei, nat)
    w, dw, σs, dens, nearest = zeros(T, nat), zeros(T, nat), zeros(T, nat), zeros(T, nat), zeros(T, nat)
    @inbounds for i in 1:nat
        near = T(Inf)
        for k in 1:nnei
            iszero(mask[k, i]) && continue
            r[k, i] = sqrt(D[1, k, i]^2 + D[2, k, i]^2 + D[3, k, i]^2)
            near = min(near, r[k, i])
        end
        isfinite(near) || continue
        num = den = zero(T)
        for k in 1:nnei
            iszero(mask[k, i]) && continue
            ex = exp(-(r[k, i] - near) / α)
            num += r[k, i] * ex
            den += ex
        end
        σ = num / den
        w[i], dw[i], σs[i], dens[i], nearest[i] =
            zbl_switch(σ, rmin, rmax), zbl_switch_derivative(σ, rmin, rmax), σ, den, near
    end
    function zbl_back(Δw)
        ΔD = zeros(T, size(D))
        @inbounds for i in 1:nat, k in 1:nnei
            (iszero(mask[k, i]) || iszero(dw[i])) && continue
            # ∂σ/∂rₖ = eₖ (1 + (σ - rₖ)/α) / Σ e, with e = exp(-(r - nearest)/α)
            dσ = exp(-(r[k, i] - nearest[i]) / α) * (1 + (σs[i] - r[k, i]) / α) / dens[i]
            g = Δw[i] * dw[i] * dσ / r[k, i]
            for a in 1:3
                ΔD[a, k, i] = g * D[a, k, i]
            end
        end
        return ΔD
    end
    return w, zbl_back
end

# On devices, on the CPU: a few values per atom.
function zbl_weights_pullback(m::LinearModel, D::AbstractArray{T, 3}, mask) where {T}
    w, back = zbl_weights_pullback(m, host(D), host(mask))
    return on_device_of(D, w), Δw -> on_device_of(D, back(host(Δw)))
end

message_passing(m::LinearModel) = any(message_passing, m.models)
device_pullback(m::LinearModel) = all(device_pullback, m.models)

atomic_energies(m::LinearModel, D, ctx, ps, st) = linear_energies(atomic_energies, m, D, ctx, ps, st)
model_energies(m::LinearModel, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st) =
    linear_energies(model_energies, m, D, ctx, ps, st)

# The weighted sum of the models' energies, each from `energies(model, D, ctx, ps, st)`.
# The models get copies of their slots, as the fast CPU kernels take only `Array`s.
function linear_energies(energies, m::LinearModel, D, ctx, ps, st)
    es = [energies(m.models[k], D[:, m.slots[k], :], sub_context(ctx; slots=m.slots[k]), ps[k], st.models[k])
          for k in eachindex(m.slots)]
    if m.zbl === nothing
        e = sum(eltype(D)(m.weights[k]) .* es[k] for k in eachindex(es))
    else
        s = m.slots[m.weight_slots]
        w = zbl_weights(m, view(D, :, s, :), ctx.mask[s, :])
        e = (1 .- w) .* es[1] .+ w .* es[2]
    end
    return exclude_atoms(m.atom_excluded, e .+ per_atom(st.out_bias, ctx.types), ctx.types)
end

function model_pullback(m::LinearModel, D::AbstractArray{T, 3}, ctx, ps, st) where {T <: CPUFloat}
    parts = [model_pullback(m.models[k], D[:, m.slots[k], :], sub_context(ctx; slots=m.slots[k]), ps[k], st.models[k])
             for k in eachindex(m.slots)]
    es = map(first, parts)
    nat = size(D, 3)
    if m.zbl === nothing
        weights = [fill!(similar(D, T, nat), T(w)) for w in m.weights]
        zbl_back = nothing
    else
        s = m.slots[m.weight_slots]
        w, zbl_back = zbl_weights_pullback(m, D[:, s, :], ctx.mask[s, :])
        weights = [1 .- w, w]
    end
    e = exclude_atoms(m.atom_excluded, sum(weights[k] .* es[k] for k in eachindex(es)) .+ per_atom(st.out_bias, ctx.types),
                      ctx.types)
    function linear_back(Δ)
        Δe = exclude_atoms(m.atom_excluded, Δ, ctx.types)
        ΔD = zeros_like(D, T, size(D))
        for (k, (_, back)) in enumerate(parts)
            view(ΔD, :, m.slots[k], :) .+= back(Δe .* weights[k])
        end
        zbl_back === nothing ||
            (view(ΔD, :, m.slots[m.weight_slots], :) .+= zbl_back(Δe .* (es[2] .- es[1])))
        return ΔD
    end
    return e, linear_back
end

function build_linear(data::AbstractDict, ::Type{T}; tensorflow::Bool=false) where {T}
    tf = tensorflow || Bool(get(data, "tensorflow", false))
    type_map = Vector{String}(data["type_map"])
    nt = length(type_map)
    built = [build_model(sub, T; tensorflow=tf) for sub in data["models"]]
    models = Tuple(map(first, built))
    for sub in models
        sub.type_map == type_map ||
            throw(ArgumentError("linear models whose models have other type maps ($(sub.type_map)) are not supported"))
        any(sub.pair_excluded) &&
            throw(ArgumentError("linear models whose models have pair_exclude_types are not supported"))
    end
    # Sub-models without frame parameters still have a fitting, which must match too.
    check_same_inputs(map(parameter_fitting, models), "frame or atomic parameters")
    check_same_inputs(map(charge_spin_embedding, models), "charge and spin inputs")
    stops = cumsum([sum(nslots, neighbor_specs(sub)) for sub in models])
    slots = [(stop - n + 1):stop for (stop, n) in zip(stops, [sum(nslots, neighbor_specs(sub)) for sub in models])]
    zbl, weight_slots = nothing, 0
    weights = Float64[]
    if data["type"] == "zbl"
        (length(models) == 2 && models[1] isa EnergyModel && models[2] isa PairTabModel) ||
            throw(ArgumentError("a DP+ZBL model must hold a standard model and a pair table"))
        zbl = (Float64(data["sw_rmin"]), Float64(data["sw_rmax"]), Float64(something(data["smin_alpha"], 0.1)))
        zbl[2] > zbl[1] || throw(ArgumentError("sw_rmax must be greater than sw_rmin"))
        isfinite(zbl[3]) && zbl[3] > 0 || throw(ArgumentError("smin_alpha must be positive"))
        # deepmd-kit takes the list with more slots, the pair table's if they have as many.
        weight_slots = length(slots[2]) >= length(slots[1]) ? 2 : 1
    else
        w = get(data, "weights", "mean")
        weights = w == "mean" ? fill(1 / length(models), length(models)) : w == "sum" ? ones(length(models)) :
                  w isa AbstractVector ? Vector{Float64}(w) : throw(ArgumentError("unknown linear model weights \"$w\""))
        length(weights) == length(models) || throw(ArgumentError("expected $(length(models)) weights, got $(length(weights))"))
    end
    model = LinearModel(models, slots, weights, zbl, weight_slots, type_map,
                        exclusion_matrix(get(data, "pair_exclude_types", []), nt),
                        atom_exclusions(get(data, "atom_exclude_types", []), nt))
    st = (; models=Tuple(map(b -> b[3], built)), out_bias=Vector{T}(data["@variables"]["out_bias"][1, :, 1]))
    return model, Tuple(map(b -> b[2], built)), st
end
