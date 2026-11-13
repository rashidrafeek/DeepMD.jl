# Evaluation on GPUs and other devices. A device is given as a function that moves a CPU
# array of numbers to it, such as `CuArray` from CUDA.jl, keeping the element type. The
# parameters move once, when the potential is built; on each evaluation the neighbor list
# is built on the CPU and its arrays moved over, the model and its gradient run on the
# device, and the forces and virial are summed on the CPU.

"""
    to_device(device, x)

`x` with every array of numbers moved by `device`, through tuples, named tuples and
vectors of them (the layout of parameters and states). Ranges stay as they are, and
`device = nothing` changes nothing.
"""
to_device(::Nothing, x) = x
to_device(device, x) = move(device, x)

move(device, x::AbstractArray{<:Number}) = device(x)
move(device, x::AbstractRange) = x
move(device, x::AbstractArray) = map(y -> move(device, y), x)
move(device, x::Union{Tuple, NamedTuple}) = map(y -> move(device, y), x)
move(device, x) = x

# A CPU copy of an array, which may be on a device.
host(x::Array) = x
host(x::AbstractArray) = Array(x)
host(::Nothing) = nothing

# The CPU array `x` on the device of `like`, for constants built on the CPU (masks, one-hot
# inputs, padding) that meet device arrays.
on_device_of(like::Array, x::Array) = x
on_device_of(like::AbstractArray, x::Array) = copyto!(similar(like, eltype(x), size(x)), x)
on_device_of(like, x) = x
ChainRulesCore.@non_differentiable on_device_of(::Any, ::Any)

# Whether `x` holds plain numbers on a device rather than in CPU memory. (Dual numbers and
# traced arrays are not on a device in this sense, nor are views and other wrappers of CPU
# arrays.)
on_device(x::AbstractArray) = !(storage(x) isa Array) && eltype(x) <: CPUFloat

# The array that holds the data of `x`, below any views, reshapes and other wrappers.
function storage(x::AbstractArray)
    p = parent(x)
    return p === x ? x : storage(p)
end
ChainRulesCore.@non_differentiable on_device(::Any)

"""
    host_energies(model, D, ctx, ps, st)

Per-atom energies of `model` computed on the CPU from device arrays, differentiated with
the model's hand-written derivative, and returned to the device. For small parts with
irregular memory access, such as the tabulated pair potential of DP+ZBL.
"""
host_energies(m, D, ctx, ps, st) = first(ChainRulesCore.rrule(host_energies, m, D, ctx, ps, st))

function ChainRulesCore.rrule(::typeof(host_energies), m, D, ctx, ps, st)
    e, back = model_pullback(m, host(D), to_device(Array, ctx), to_device(Array, ps), to_device(Array, st))
    function host_energies_pullback(Δ)
        ΔD = on_device_of(D, back(host(ChainRulesCore.unthunk(Δ))))
        return ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), ΔD, ChainRulesCore.NoTangent(),
               ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent()
    end
    return on_device_of(D, e), host_energies_pullback
end

# An array of zeros of element type T and size `dims` on the device of `like`.
zeros_like(like::AbstractArray, ::Type{T}, dims...) where {T} = fill!(similar(like, T, dims...), zero(T))
ChainRulesCore.@non_differentiable zeros_like(::Any...)
