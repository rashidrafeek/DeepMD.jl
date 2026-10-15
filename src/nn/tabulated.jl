# Compressed embedding networks: deepmd-kit's model compression replaces each se_e2_a
# embedding network, a function of one scalar, by piecewise quintic polynomials.

"""
    TabulatedNet(coefficients, lower, upper, xmax, stride0, stride1)

An embedding network tabulated by deepmd-kit's model compression. The input range is cut
into intervals of width `stride0` from `lower` to `upper` and of width `stride1` from
`upper` to `xmax`. On each interval every output is a quintic polynomial in the offset
from the interval's start, with coefficients `coefficients[k, :, interval]`
(out × 6 × nintervals, lowest order first).

Outside `[lower, xmax)` the outputs continue linearly from the table's ends, with
matching value and slope, as in deepmd-kit 3.2. Such inputs are far outside the training
data: `lower` is below any neighbor's input, and inputs reach `xmax` only for neighbors
several times closer than the closest pair in the training data.

No parameters: the tables are fixed.
"""
struct TabulatedNet{T} <: LuxCore.AbstractLuxLayer
    coefficients::Array{T, 3}
    lower::Float64     # the intervals are located in Float64 whatever the precision,
    upper::Float64     # so that they are the ones deepmd-kit uses
    xmax::Float64
    stride0::Float64
    stride1::Float64
end

function TabulatedNet(coefficients::Array{T, 3}, lower::Real, upper::Real, xmax::Real,
                      stride0::Real, stride1::Real) where {T}
    size(coefficients, 2) == 6 || throw(ArgumentError("tables must hold 6 coefficients per output"))
    n = floor(Int, (upper - lower) / stride0) + floor(Int, (xmax - upper) / stride1)
    size(coefficients, 3) == n ||
        throw(ArgumentError("table has $(size(coefficients, 3)) intervals; its range and strides give $n"))
    return TabulatedNet{T}(coefficients, Float64(lower), Float64(upper), Float64(xmax),
                           Float64(stride0), Float64(stride1))
end

LuxCore.initialparameters(::AbstractRNG, ::TabulatedNet) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::TabulatedNet) = NamedTuple()

out_dims(net::TabulatedNet) = size(net.coefficients, 1)
max_width(net::TabulatedNet) = out_dims(net)

(net::TabulatedNet)(x::AbstractMatrix, ps, st) = (tabulate(net, x), st)

primal(x::Real) = x
primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))

# The interval of x (1-based), the offset t from its start, and the distance δ past the
# table's end (zero inside), in deepmd-kit's arithmetic. Outside the table the output is
# p(t) + p'(t) δ, with t at the end.
@inline function locate(net::TabulatedNet, x)
    xp = primal(x)
    n = size(net.coefficients, 3)
    n0 = floor(Int, (net.upper - net.lower) / net.stride0)
    if xp < net.lower
        return 1, zero(x), x - oftype(xp, net.lower)
    elseif xp < net.upper
        k = clamp(floor(Int, (xp - net.lower) / net.stride0), 0, n - 1)
        return k + 1, x - oftype(xp, k * net.stride0 + net.lower), zero(x)
    elseif xp < net.xmax
        k = clamp(n0 + floor(Int, (xp - net.upper) / net.stride1), 0, n - 1)
        return k + 1, x - oftype(xp, (k - n0) * net.stride1 + net.upper), zero(x)
    else
        return n, zero(x) + oftype(xp, net.xmax - ((n - 1 - n0) * net.stride1 + net.upper)),
               x - oftype(xp, net.xmax)
    end
end

@inline value(c, k, i, t) = evalpoly(t, (c[k, 1, i], c[k, 2, i], c[k, 3, i], c[k, 4, i], c[k, 5, i], c[k, 6, i]))
@inline slope(c, k, i, t) = evalpoly(t, (c[k, 2, i], 2 * c[k, 3, i], 3 * c[k, 4, i], 4 * c[k, 5, i], 5 * c[k, 6, i]))

"""
    tabulate(net, x) -> y

The tabulated network's outputs (out × n) for the inputs `x` (1 × n).
"""
function tabulate(net::TabulatedNet, x::AbstractMatrix)
    size(x, 1) == 1 || throw(DimensionMismatch("tabulated networks take one input row"))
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

function net_with_pullback(net::TabulatedNet, x::Matrix{<:CPUFloat}, ps)
    y = tabulate(net, x)
    return y, Δy -> (tabulate_pullback(net, x, Δy), ChainRulesCore.NoTangent())
end

# deepmd-kit stores each table as (nintervals, 6 × out) row-major, read as (6 × out, nintervals).
function build_tabulated(data::AbstractDict, ::Type{T}) where {T}
    table = data["@variables"]["coefficients"]
    size(table, 1) % 6 == 0 || throw(ArgumentError("table rows must hold 6 coefficients per output"))
    coefficients = permutedims(reshape(Array{T}(table), 6, :, size(table, 2)), (2, 1, 3))
    net = TabulatedNet(coefficients, data["lower"], data["upper"], data["xmax"],
                       data["stride0"], data["stride1"])
    return net, NamedTuple()
end
