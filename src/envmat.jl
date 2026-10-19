# The smooth environment matrix, computed from padded pair displacements.

"""
    per_atom(stat, types)

Per-type statistics or biases (types along the last axis) gathered for each atom. Marked
non-differentiable rather than wrapped in an `ignore_derivatives` closure: with some
packages loaded (Distributions, through Molly), Zygote mishandles such closures in
precompiled package code.
"""
per_atom(stat::AbstractVector, types) = stat[types]
per_atom(stat::AbstractArray{<:Any, 3}, types) = stat[:, :, types]
ChainRulesCore.@non_differentiable per_atom(::Any, ::Any)

"""
    smooth_weight(r, rmin, rmax)

deepmd-kit's quintic switch: 1 below `rmin`, 0 above `rmax`, with continuous first and
second derivatives.
"""
@inline function smooth_weight(r::T, rmin, rmax) where {T}
    u = clamp((r - T(rmin)) / (T(rmax) - T(rmin)), zero(T), one(T))
    return u^3 * (-6u^2 + 15u - 10) + 1
end

"""
    exp_switch_weight(r, rmin, rmax)

deepmd-kit's exponential switch (`use_exp_switch`): `exp(-exp(20 (r - rmin) / rmin))`,
with `r` clamped to `[0, rmax]`. It is small but not zero at `rmax`.
"""
@inline function exp_switch_weight(r::T, rmin, rmax) where {T}
    d = clamp(r, zero(T), T(rmax))
    return exp(-exp(T(20) / T(rmin) * (d - T(rmin))))
end

switch_weight(r, rmin, rmax, exp_switch::Bool) =
    exp_switch ? exp_switch_weight(r, rmin, rmax) : smooth_weight(r, rmin, rmax)

"""
    slot_distances(D, mask)

Neighbor distances (1 × nnei × natoms), 1 for padding (where `mask`, shaped like the
result, is 0), which keeps the norm differentiable. The squares are summed in the order the
pullbacks use: near the cutoff the switch function's polynomial loses most of its
precision to cancellation, and the derivatives through the normalized directions rely on
it rounding the same way in both passes.
"""
slot_distances(D::AbstractArray{T, 3}, m) where {T} =
    sqrt.(D[1:1, :, :] .^ 2 .+ D[2:2, :, :] .^ 2 .+ D[3:3, :, :] .^ 2 .+ (1 .- m))

"""
    env_matrix(D, mask, rcut_smth, rcut; protection=0, radial_only=false, exp_switch=false)

Rows `w(r) (1/(r + p), x/(r + p)², y/(r + p)², z/(r + p)²)` for displacements `D`
(3 × nnei × natoms), or only the first component when `radial_only`. `mask` (nnei × natoms)
is 1 for real neighbors and 0 for padding, whose rows are zero. Returns 4 (or 1) × nnei × natoms.
"""
function env_matrix(D::AbstractArray{T, 3}, mask::AbstractMatrix, rcut_smth, rcut;
                    protection=0, radial_only::Bool=false, exp_switch::Bool=false) where {T}
    m = reshape(mask, 1, size(mask)...)
    r = slot_distances(D, m)
    inv_r = 1 ./ (r .+ T(protection))
    w = switch_weight.(r, rcut_smth, rcut, exp_switch) .* m
    radial_only && return w .* inv_r
    return vcat(w .* inv_r, w .* D .* inv_r .^ 2)
end

@inline function smooth_weight_and_derivative(r::T, rmin, rmax) where {T}
    width = T(rmax) - T(rmin)
    u = (r - T(rmin)) / width
    u <= 0 && return one(T), zero(T)
    u >= 1 && return zero(T), zero(T)
    return u^3 * (-6u^2 + 15u - 10) + 1, -30 * u^2 * (u - 1)^2 / width
end

@inline function switch_weight_and_derivative(r::T, rmin, rmax, exp_switch::Bool) where {T}
    exp_switch || return smooth_weight_and_derivative(r, rmin, rmax)
    a = T(20) / T(rmin)
    e = exp(a * (clamp(r, zero(T), T(rmax)) - T(rmin)))
    w = exp(-e)
    return w, 0 < r < T(rmax) ? -w * e * a : zero(T)
end

"""
    env_matrix_pullback(ΔR, D, mask, rcut_smth, rcut; protection=0, exp_switch=false)

The gradient with respect to `D` of `sum(ΔR .* env_matrix(D, mask, ...))`; `ΔR` has 4
rows, or 1 for the radial-only matrix.
"""
function env_matrix_pullback(ΔR::Array{T, 3}, D::Array{T, 3}, mask::AbstractMatrix, rcut_smth,
                             rcut; protection=0, exp_switch::Bool=false) where {T}
    ΔD = zeros(T, size(D))
    p = T(protection)
    full = size(ΔR, 1) == 4
    @inbounds for i in axes(D, 3), k in axes(D, 2)
        iszero(mask[k, i]) && continue
        x, y, z = D[1, k, i], D[2, k, i], D[3, k, i]
        r = sqrt(x^2 + y^2 + z^2)
        u = 1 / (r + p)
        w, dw = switch_weight_and_derivative(r, rcut_smth, rcut, exp_switch)
        # t0 = w u and t1 = w u² D, with du/dr = -u² and dr/dD = D / r.
        coef = ΔR[1, k, i] * (dw * u - w * u^2)
        if full
            gx, gy, gz = ΔR[2, k, i], ΔR[3, k, i], ΔR[4, k, i]
            coef += (gx * x + gy * y + gz * z) * (dw * u^2 - 2 * w * u^3)
            wu2 = w * u^2
            ΔD[1, k, i] = coef * x / r + wu2 * gx
            ΔD[2, k, i] = coef * y / r + wu2 * gy
            ΔD[3, k, i] = coef * z / r + wu2 * gz
        else
            ΔD[1, k, i] = coef * x / r
            ΔD[2, k, i] = coef * y / r
            ΔD[3, k, i] = coef * z / r
        end
    end
    return ΔD
end

# Type exclusions: deepmd-kit's `exclude_types` (of a descriptor) and `pair_exclude_types`
# (of a model) list pairs of 0-based types whose interactions are removed, in either order.

"""
    exclusion_matrix(pairs, ntypes) -> Matrix{Bool}

`excluded[ti, tj]` for 1-based types, from deepmd-kit's list of 0-based type pairs.
"""
function exclusion_matrix(pairs, ntypes::Integer)
    excluded = fill(false, ntypes, ntypes)
    for pair in something(pairs, [])
        length(pair) == 2 || throw(ArgumentError("exclusions must be pairs of types, got $pair"))
        ti, tj = Int(pair[1]) + 1, Int(pair[2]) + 1
        (1 <= ti <= ntypes && 1 <= tj <= ntypes) || throw(ArgumentError("excluded pair $pair has no such type"))
        excluded[ti, tj] = excluded[tj, ti] = true
    end
    return excluded
end

"""
    pair_keep(excluded, ctx, T) -> Array{T, 3}

1 × nnei × natoms: 0 for real neighbors whose pair of types is excluded, 1 elsewhere
(padding included, as in deepmd-kit).
"""
function pair_keep(excluded::AbstractMatrix{Bool}, ctx, ::Type{T}) where {T}
    keep = [T(!(ctx.mask[k, i] > 0 && excluded[ctx.types[i], ctx.neighbor_types[k, i]]))
            for k in axes(ctx.mask, 1), i in axes(ctx.mask, 2)]
    return reshape(keep, 1, size(keep)...)
end
ChainRulesCore.@non_differentiable pair_keep(::Any, ::Any, ::Any)

"""
    section_keep(excluded, sel, ctx, T) -> Array{T, 3}

As [`pair_keep`](@ref) for deepmd-kit's TensorFlow descriptors, which mask whole sections:
0 for every slot of the neighbor types excluded with the atom's type, padding included.
"""
function section_keep(excluded::AbstractMatrix{Bool}, sel, ctx, ::Type{T}) where {T}
    slot_types = reduce(vcat, [fill(t, n) for (t, n) in enumerate(sel)])
    keep = [T(!excluded[ctx.types[i], slot_types[k]]) for k in eachindex(slot_types), i in axes(ctx.mask, 2)]
    return reshape(keep, 1, size(keep)...)
end
ChainRulesCore.@non_differentiable section_keep(::Any, ::Any, ::Any, ::Any)

"""
    atom_exclusions(types, ntypes) -> Vector{Bool}

`excluded[t]` for 1-based types, from deepmd-kit's list of 0-based types.
"""
function atom_exclusions(types, ntypes::Integer)
    excluded = fill(false, ntypes)
    for t in something(types, [])
        0 <= t < ntypes || throw(ArgumentError("excluded type $t does not exist"))
        excluded[Int(t) + 1] = true
    end
    return excluded
end

# Per-atom values `e` with zeros for the atoms of excluded types.
exclude_atoms(excluded::AbstractVector{Bool}, e, types) = any(excluded) ? e .* atom_keep(excluded, types, eltype(e)) : e
atom_keep(excluded, types, ::Type{T}) where {T} = T[!excluded[t] for t in types]
ChainRulesCore.@non_differentiable atom_keep(::Any, ::Any, ::Any)
