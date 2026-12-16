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
second derivatives. deepmd-kit writes it `u³(-6u² + 15u - 10) + 1`, which near the cutoff
loses its value to cancellation: in single precision it gives exactly zero within about
0.01 Å of a 4 Å cutoff. That zeroes the neighbor's whole environment matrix row, and with
it the direction that DPA-1's attention normalizes, whose derivative then takes the
floor's huge value. The factored form keeps full relative precision.
"""
@inline function smooth_weight(r::T, rmin, rmax) where {T}
    u = clamp((r - T(rmin)) / (T(rmax) - T(rmin)), zero(T), one(T))
    return quintic_switch(u)
end

# 1 - 10u³ + 15u⁴ - 6u⁵, for 0 ≤ u ≤ 1.
@inline quintic_switch(u) = (1 - u)^3 * (1 + 3u + 6u^2)

"""
    exp_switch_weight(r, rmin, rmax)

deepmd-kit's exponential switch (`use_exp_switch`): `exp(-exp(20 (r - rmin) / rmin))`,
with `r` clamped to `[0, rmax]`. It is small but not zero at `rmax`.
"""
@inline exp_switch_weight(r, rmin, rmax) = exp(-exp(exp_switch_exponent(r, rmin, rmax)))

# The inner exponent 20 (r - rmin) / rmin, at most log(1000). Past that the weight is
# exp(-1000) or less, which is 0 in single and double precision, so the cap changes no
# value. Without it the inner exp overflows (in single precision past r = 5.4 rmin, inside
# the cutoff for a small rmin), and the derivative any AD takes, -a w e, is 0 × Inf = NaN.
@inline function exp_switch_exponent(r::T, rmin, rmax) where {T}
    x = T(20) / T(rmin) * (clamp(r, zero(T), T(rmax)) - T(rmin))
    return min(x, T(EXP_SWITCH_CAP))
end
const EXP_SWITCH_CAP = log(1000.0)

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
    return quintic_switch(u), -30 * u^2 * (u - 1)^2 / width
end

@inline function switch_weight_and_derivative(r::T, rmin, rmax, exp_switch::Bool) where {T}
    exp_switch || return smooth_weight_and_derivative(r, rmin, rmax)
    a = T(20) / T(rmin)
    e = exp(exp_switch_exponent(r, rmin, rmax))
    w = exp(-e)
    return w, 0 < r < T(rmax) ? -a * w * e : zero(T)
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
        g = full ? (ΔR[2, k, i], ΔR[3, k, i], ΔR[4, k, i]) : (zero(T), zero(T), zero(T))
        ΔD[1, k, i], ΔD[2, k, i], ΔD[3, k, i] =
            env_gradient(D[1, k, i], D[2, k, i], D[3, k, i], ΔR[1, k, i], g..., p, rcut_smth, rcut, exp_switch, full)
    end
    return ΔD
end

# Device arrays: the same per slot, as a broadcast.
function env_matrix_pullback(ΔR::AbstractArray{T, 3}, D::AbstractArray{T, 3}, mask::AbstractMatrix, rcut_smth,
                             rcut; protection=0, exp_switch::Bool=false) where {T}
    full = size(ΔR, 1) == 4
    row(A, a) = A[a:a, :, :]
    zr = zero(row(D, 1))
    g = env_gradient.(row(D, 1), row(D, 2), row(D, 3), row(ΔR, 1), full ? row(ΔR, 2) : zr, full ? row(ΔR, 3) : zr,
                      full ? row(ΔR, 4) : zr, T(protection), rcut_smth, rcut, exp_switch, full)
    m = reshape(mask .> 0, 1, size(mask)...)
    return ifelse.(m, vcat(getindex.(g, 1), getindex.(g, 2), getindex.(g, 3)), zero(T))
end

# One slot's gradient with respect to its displacement (x, y, z), from the gradients of
# its environment matrix row (g0; gx, gy, gz, zero for the radial-only matrix).
@inline function env_gradient(x::T, y, z, g0, gx, gy, gz, p, rcut_smth, rcut, exp_switch, full) where {T}
    r = sqrt(x^2 + y^2 + z^2)
    u = 1 / (r + p)
    w, dw = switch_weight_and_derivative(r, rcut_smth, rcut, exp_switch)
    # t0 = w u and t1 = w u² D, with du/dr = -u² and dr/dD = D / r.
    coef = g0 * (dw * u - w * u^2)
    full || return (coef * x / r, coef * y / r, coef * z / r)
    coef += (gx * x + gy * y + gz * z) * (dw * u^2 - 2 * w * u^3)
    wu2 = w * u^2
    return (coef * x / r + wu2 * gx, coef * y / r + wu2 * gy, coef * z / r + wu2 * gz)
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
    mask, types, neighbor_types = host(ctx.mask), host(ctx.types), host(ctx.neighbor_types)
    keep = [T(!(mask[k, i] > 0 && excluded[types[i], neighbor_types[k, i]])) for k in axes(mask, 1), i in axes(mask, 2)]
    return on_device_of(ctx.mask, reshape(keep, 1, size(keep)...))
end
ChainRulesCore.@non_differentiable pair_keep(::Any, ::Any, ::Any)

"""
    section_keep(excluded, sel, ctx, T) -> Array{T, 3}

As [`pair_keep`](@ref) for deepmd-kit's TensorFlow descriptors, which mask whole sections:
0 for every slot of the neighbor types excluded with the atom's type, padding included.
"""
function section_keep(excluded::AbstractMatrix{Bool}, sel, ctx, ::Type{T}) where {T}
    slot_types = reduce(vcat, [fill(t, n) for (t, n) in enumerate(sel)])
    types = host(ctx.types)
    keep = [T(!excluded[types[i], slot_types[k]]) for k in eachindex(slot_types), i in eachindex(types)]
    return on_device_of(ctx.mask, reshape(keep, 1, size(keep)...))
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
exclude_atoms(excluded::AbstractVector{Bool}, e, types) = any(excluded) ? e .* atom_keep(excluded, types, e) : e
atom_keep(excluded, types, e) = on_device_of(e, eltype(e)[!excluded[t] for t in host(types)])
ChainRulesCore.@non_differentiable atom_keep(::Any, ::Any, ::Any)
