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
    env_matrix(D, mask, rcut_smth, rcut; protection=0, radial_only=false)

Rows `w(r) (1/(r + p), x/(r + p)², y/(r + p)², z/(r + p)²)` for displacements `D`
(3 × nnei × natoms), or only the first component when `radial_only`. `mask` (nnei × natoms)
is 1 for real neighbors and 0 for padding, whose rows are zero. Returns 4 (or 1) × nnei × natoms.
"""
function env_matrix(D::AbstractArray{T, 3}, mask::AbstractMatrix, rcut_smth, rcut;
                    protection=0, radial_only::Bool=false) where {T}
    m = reshape(mask, 1, size(mask)...)
    r = slot_distances(D, m)
    inv_r = 1 ./ (r .+ T(protection))
    w = smooth_weight.(r, rcut_smth, rcut) .* m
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

"""
    env_matrix_pullback(ΔR, D, mask, rcut_smth, rcut; protection=0)

The gradient with respect to `D` of `sum(ΔR .* env_matrix(D, mask, ...))`; `ΔR` has 4
rows, or 1 for the radial-only matrix.
"""
function env_matrix_pullback(ΔR::Array{T, 3}, D::Array{T, 3}, mask::AbstractMatrix, rcut_smth,
                             rcut; protection=0) where {T}
    ΔD = zeros(T, size(D))
    p = T(protection)
    full = size(ΔR, 1) == 4
    @inbounds for i in axes(D, 3), k in axes(D, 2)
        iszero(mask[k, i]) && continue
        x, y, z = D[1, k, i], D[2, k, i], D[3, k, i]
        r = sqrt(x^2 + y^2 + z^2)
        u = 1 / (r + p)
        w, dw = smooth_weight_and_derivative(r, rcut_smth, rcut)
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
