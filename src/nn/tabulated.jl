# Compressed embedding networks: deepmd-kit's model compression replaces each embedding
# network of se_e2_a, se_e2_r or se_e3, a function of one scalar, by piecewise quintic
# polynomials.

"""
    TabulatedNet(coefficients, lower, upper, xmax, stride0, stride1; xmin=lower)

An embedding network tabulated by deepmd-kit's model compression. The input range is cut
into intervals of width `stride1` from `xmin` to `lower` (se_e3's tables only), of width
`stride0` from `lower` to `upper`, and of width `stride1` from `upper` to `xmax`. On each
interval every output is a quintic polynomial in the offset from the interval's start,
with coefficients `coefficients[k, :, interval]` (out × 6 × nintervals, lowest order
first).

Outside `[xmin, xmax)` the outputs continue linearly from the table's ends, with
matching value and slope, as in deepmd-kit 3.2. Such inputs are far outside the training
data: `lower` is below any neighbor's input, and inputs reach `xmax` only for neighbors
several times closer than the closest pair in the training data.

No parameters: the tables are fixed.
"""
struct TabulatedNet{T} <: LuxCore.AbstractLuxLayer
    coefficients::Array{T, 3}
    xmin::Float64      # the intervals are located in Float64 whatever the precision,
    lower::Float64     # so that they are the ones deepmd-kit uses
    upper::Float64
    xmax::Float64
    stride0::Float64
    stride1::Float64
end

function TabulatedNet(coefficients::Array{T, 3}, lower::Real, upper::Real, xmax::Real,
                      stride0::Real, stride1::Real; xmin::Real=lower) where {T}
    size(coefficients, 2) == 6 || throw(ArgumentError("tables must hold 6 coefficients per output"))
    # deepmd-kit counts the intervals of each part as here, though its se_e3 tables can hold
    # one more (when a part's length is not a multiple of its stride).
    n = floor(Int, (lower - xmin) / stride1) + floor(Int, (upper - lower) / stride0) +
        floor(Int, (xmax - upper) / stride1)
    n <= size(coefficients, 3) <= n + 1 ||
        throw(ArgumentError("table has $(size(coefficients, 3)) intervals; its range and strides give $n"))
    return TabulatedNet{T}(coefficients, Float64(xmin), Float64(lower), Float64(upper), Float64(xmax),
                           Float64(stride0), Float64(stride1))
end

LuxCore.initialparameters(::AbstractRNG, ::TabulatedNet) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::TabulatedNet) = NamedTuple()

out_dims(net::TabulatedNet) = size(net.coefficients, 1)
# On CPU arrays the outputs are never stored (see `tabulated_contract`): a chunk of atoms
# holds about 16 values per neighbor slot, the environment matrix, the displacements and
# their gradients.
max_width(net::TabulatedNet) = 16

(net::TabulatedNet)(x::AbstractMatrix, ps, st) = (tabulate(net, x), st)

primal(x::Real) = x
primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))

# The interval of x (1-based), the offset t from its start, and the distance δ past the
# table's end (zero inside), in deepmd-kit's arithmetic. Outside the table the output is
# p(t) + p'(t) δ, with t at the end.
@inline function locate(net::TabulatedNet, x)
    xp = primal(x)
    n = size(net.coefficients, 3)
    nlow = floor(Int, (net.lower - net.xmin) / net.stride1)
    n0 = nlow + floor(Int, (net.upper - net.lower) / net.stride0)
    if xp < net.xmin
        return 1, zero(x), x - oftype(xp, net.xmin)
    elseif xp < net.lower
        k = clamp(floor(Int, (xp - net.xmin) / net.stride1), 0, n - 1)
        return k + 1, x - oftype(xp, k * net.stride1 + net.xmin), zero(x)
    elseif xp < net.upper
        k = clamp(nlow + floor(Int, (xp - net.lower) / net.stride0), 0, n - 1)
        return k + 1, x - oftype(xp, (k - nlow) * net.stride0 + net.lower), zero(x)
    elseif xp < net.xmax
        k = clamp(n0 + floor(Int, (xp - net.upper) / net.stride1), 0, n - 1)
        return k + 1, x - oftype(xp, (k - n0) * net.stride1 + net.upper), zero(x)
    else
        # deepmd-kit's last interval: the one holding the largest number below xmax.
        k = clamp(n0 + floor(Int, (prevfloat(net.xmax) - net.upper) / net.stride1), 0, n - 1)
        return k + 1, zero(x) + oftype(xp, net.xmax - ((k - n0) * net.stride1 + net.upper)),
               x - oftype(xp, net.xmax)
    end
end

Base.@propagate_inbounds value(c, k, i, t) =
    evalpoly(t, (c[k, 1, i], c[k, 2, i], c[k, 3, i], c[k, 4, i], c[k, 5, i], c[k, 6, i]))
Base.@propagate_inbounds slope(c, k, i, t) =
    evalpoly(t, (c[k, 2, i], 2 * c[k, 3, i], 3 * c[k, 4, i], 4 * c[k, 5, i], 5 * c[k, 6, i]))

"""
    tabulate(net, x) -> y

The tabulated network's outputs (out × n) for the inputs `x` (1 × n).
"""
function tabulate(net::TabulatedNet, x::AbstractMatrix)
    size(x, 1) == 1 || throw(DimensionMismatch("tabulated networks take one input row"))
    # On devices, the lookups run on the CPU.
    on_device(x) && return on_device_of(x, tabulate(net, host(x)))
    y = similar(x, promote_type(eltype(x), eltype(net.coefficients)), out_dims(net), size(x, 2))
    return tabulate!(y, net, x)
end

function tabulate!(y::AbstractMatrix, net::TabulatedNet, x::AbstractMatrix)
    c = net.coefficients
    @inbounds for j in axes(x, 2)
        i, t, δ = locate(net, x[1, j])
        if iszero(δ)
            @simd for k in axes(c, 1)
                y[k, j] = value(c, k, i, t)
            end
        else
            for k in axes(c, 1)
                y[k, j] = value(c, k, i, t) + slope(c, k, i, t) * δ
            end
        end
    end
    return y
end

# Δx[j] = Σₖ Δy[k, j] ∂y[k, j]/∂x[j], the polynomials' slopes at the same offsets (also
# outside the table, where the outputs are linear).
function tabulate_pullback(net::TabulatedNet, x::AbstractMatrix, Δy::AbstractMatrix)
    on_device(x) && return on_device_of(x, tabulate_pullback(net, host(x), host(Δy)))
    c = net.coefficients
    Δx = similar(x, promote_type(eltype(x), eltype(Δy)), 1, size(x, 2))
    @inbounds for j in axes(x, 2)
        i, t, _ = locate(net, x[1, j])
        s = zero(eltype(Δx))
        @simd for k in axes(c, 1)
            s += Δy[k, j] * slope(c, k, i, t)
        end
        Δx[1, j] = s
    end
    return Δx
end

function ChainRulesCore.rrule(::typeof(tabulate), net::TabulatedNet, x::AbstractMatrix)
    y = tabulate(net, x)
    no = ChainRulesCore.NoTangent()
    tabulate_back(Δ) = (no, no, tabulate_pullback(net, x, ChainRulesCore.unthunk(Δ)))
    return y, tabulate_back
end

"""
    tabulated_contract(net, R) -> T

se_e2_a's contraction with the table lookup fused into it, as in deepmd-kit's
TabulateFusionSeA, so the embedding outputs are never stored. For `R` (4 × nslot × natoms),
`T[k, m, a] = Σⱼ y[k](R[1, j, a]) R[m, j, a]` (out × 4 × natoms), with `y` the network's
outputs.
"""
function tabulated_contract(net::TabulatedNet, R::Array{T, 3}) where {T <: CPUFloat}
    c = net.coefficients
    out = zeros(T, out_dims(net), 4, size(R, 3))
    @inbounds for a in axes(R, 3), j in axes(R, 2)
        i, t, δ = locate(net, R[1, j, a])
        r1, r2, r3, r4 = R[1, j, a], R[2, j, a], R[3, j, a], R[4, j, a]
        if iszero(δ)
            @simd for k in axes(c, 1)
                y = value(c, k, i, t)
                out[k, 1, a] += y * r1
                out[k, 2, a] += y * r2
                out[k, 3, a] += y * r3
                out[k, 4, a] += y * r4
            end
        else
            for k in axes(c, 1)
                y = value(c, k, i, t) + slope(c, k, i, t) * δ
                out[k, 1, a] += y * r1
                out[k, 2, a] += y * r2
                out[k, 3, a] += y * r3
                out[k, 4, a] += y * r4
            end
        end
    end
    return out
end

"""
    tabulated_contract_pullback(net, R, ΔT, mask=nothing) -> ΔR

The pullback of [`tabulated_contract`](@ref), recomputing the outputs and their slopes.
With a `mask` (nslot × natoms), only for the slots where it is nonzero; the others get
zero.
"""
function tabulated_contract_pullback(net::TabulatedNet, R::Array{T, 3}, ΔT::AbstractArray{T, 3},
                                     mask=nothing) where {T <: CPUFloat}
    c = net.coefficients
    ΔR = zeros(T, size(R))
    @inbounds for a in axes(R, 3), j in axes(R, 2)
        mask === nothing || !iszero(mask[j, a]) || continue
        i, t, δ = locate(net, R[1, j, a])
        r1, r2, r3, r4 = R[1, j, a], R[2, j, a], R[3, j, a], R[4, j, a]
        # ΔR[m] = Σₖ ΔT[k, m] y[k], and the input's share Σₖ y'[k] Σₘ ΔT[k, m] R[m].
        s1 = s2 = s3 = s4 = sx = zero(T)
        if iszero(δ)
            @simd for k in axes(c, 1)
                y, dy = value(c, k, i, t), slope(c, k, i, t)
                g1, g2, g3, g4 = ΔT[k, 1, a], ΔT[k, 2, a], ΔT[k, 3, a], ΔT[k, 4, a]
                s1 += g1 * y
                s2 += g2 * y
                s3 += g3 * y
                s4 += g4 * y
                sx += dy * (g1 * r1 + g2 * r2 + g3 * r3 + g4 * r4)
            end
        else
            for k in axes(c, 1)
                dy = slope(c, k, i, t)
                y = value(c, k, i, t) + dy * δ
                g1, g2, g3, g4 = ΔT[k, 1, a], ΔT[k, 2, a], ΔT[k, 3, a], ΔT[k, 4, a]
                s1 += g1 * y
                s2 += g2 * y
                s3 += g3 * y
                s4 += g4 * y
                sx += dy * (g1 * r1 + g2 * r2 + g3 * r3 + g4 * r4)
            end
        end
        ΔR[1, j, a] = s1 + sx
        ΔR[2, j, a] = s2
        ΔR[3, j, a] = s3
        ΔR[4, j, a] = s4
    end
    return ΔR
end

function ChainRulesCore.rrule(::typeof(tabulated_contract), net::TabulatedNet, R::Array{<:CPUFloat, 3})
    no = ChainRulesCore.NoTangent()
    contract_back(ΔT) = (no, no, tabulated_contract_pullback(net, R, ChainRulesCore.unthunk(ΔT)))
    return tabulated_contract(net, R), contract_back
end

# se_e2_a's contraction on CPU arrays; dual numbers and other arrays take the generic
# method, which stores the outputs.
embed_contract(net::TabulatedNet, ps, R::Array{<:CPUFloat, 3}) = tabulated_contract(net, R)

function contract_pullback(net::TabulatedNet, R::Array{<:CPUFloat, 3}, ps, mask; need_input::Bool=true)
    T = tabulated_contract(net, R)
    return T, ΔT -> (need_input ? tabulated_contract_pullback(net, R, ΔT, mask) : ChainRulesCore.NoTangent(),
                     ChainRulesCore.NoTangent())
end

# deepmd-kit stores each table as (nintervals, 6 × out) row-major, read as (6 × out, nintervals).
function build_tabulated(data::AbstractDict, ::Type{T}) where {T}
    table = data["@variables"]["coefficients"]
    size(table, 1) % 6 == 0 || throw(ArgumentError("table rows must hold 6 coefficients per output"))
    coefficients = permutedims(reshape(Array{T}(table), 6, :, size(table, 2)), (2, 1, 3))
    net = TabulatedNet(coefficients, data["lower"], data["upper"], data["xmax"],
                       data["stride0"], data["stride1"]; xmin=get(data, "xmin", data["lower"]))
    return net, NamedTuple()
end

# For descriptors that keep the outputs (se_e2_r, se_e3).
function net_with_pullback(net::TabulatedNet, x::AbstractMatrix{<:RuleFloat}, ps; need_input::Bool=true)
    return tabulate(net, x), Δy -> (need_input ? tabulate_pullback(net, x, Δy) : ChainRulesCore.NoTangent(),
                                    ChainRulesCore.NoTangent())
end

# deepmd-kit's NumPy backend (`dp --dp compress`) keeps the networks and adds the tables
# under the descriptor's "compress" key: `compress_data[k]` (nintervals × 6 out, empty for
# networks left out) and `compress_info[k]` = [lower, upper, xmax, stride0, stride1,
# check frequency], in the networks' order. DPA-1 and DPA-2 also store the strip network's
# output for every type pair, which is what the network gives, and have no tables at all
# when the geometric part was not compressed (`geo_compress`, false with attention layers).
# The collection with the tables in place of the networks they replace.
function tabulated_collection(collection::AbstractDict, compress)
    compress === nothing && return collection
    get(compress, "geo_compress", true) || return collection
    vars = compress["@variables"]
    tables, info = vars["compress_data"], vars["compress_info"]
    networks = collection["networks"]
    length(tables) == length(info) == length(networks) ||
        throw(ArgumentError("the model has $(length(networks)) embedding networks but $(length(tables)) tables"))
    tabulated = map(networks, tables, info) do net, table, i
        isempty(table) && return net
        length(i) >= 5 || throw(ArgumentError("a table's range has $(length(i)) values, not 6"))
        Dict{String, Any}("@class" => "TabulatedEmbedding", "lower" => Float64(i[1]), "upper" => Float64(i[2]),
                          "xmax" => Float64(i[3]), "stride0" => Float64(i[4]), "stride1" => Float64(i[5]),
                          "@variables" => Dict{String, Any}("coefficients" => table))
    end
    return merge(collection, Dict{String, Any}("networks" => Any[tabulated...]))
end
