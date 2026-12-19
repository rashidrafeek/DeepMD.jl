# Arrays that the hand-written derivatives reuse from one evaluation to the next.

"""
    DeepMDMolly.Workspace()

Temporary arrays of the hand-written derivatives (CPU only), kept between evaluations that
run under [`DeepMDMolly.with_workspace`](@ref). An evaluation's `k`th request reuses the
memory of the previous evaluation's `k`th request when its element type matches and it is
large enough (on Julia 1.10, when the size matches), so repeated evaluations of similar
structures allocate almost nothing. Without an active
workspace, every request allocates as usual.

A workspace serves one evaluation at a time: do not share one between tasks, and run each
pullback before the next evaluation under the same workspace starts. The results of an
evaluation (energies, gradients) are always newly allocated, so they stay valid.
"""
mutable struct Workspace
    arrays::Vector{Any}
    next::Int
end
Workspace() = Workspace(Any[], 1)

const WORKSPACE_KEY = :DeepMDMolly_workspace

"""
    DeepMDMolly.with_workspace(f, workspace)

Call `f()` with `workspace` serving the temporary arrays of the hand-written derivatives
in the current task. Starts a new evaluation: arrays handed out before are reused, so
everything that `f` computes from them must be done by the time it returns.
"""
function with_workspace(f, ws::Workspace)
    ws.next = 1
    return task_local_storage(f, WORKSPACE_KEY, ws)
end

current_workspace() = get(task_local_storage(), WORKSPACE_KEY, nothing)::Union{Nothing, Workspace}
ChainRulesCore.@non_differentiable current_workspace()

"""An uninitialized `Array{T}` of size `dims`, from the active workspace if there is one."""
buffer(::Type{T}, dims::Integer...) where {T} = buffer(T, Int.(dims))
function buffer(::Type{T}, dims::NTuple{N, Int}) where {T, N}
    ws = current_workspace()
    ws === nothing && return Array{T, N}(undef, dims)
    i = ws.next
    ws.next += 1
    i > length(ws.arrays) && push!(ws.arrays, nothing)
    return workspace_array(ws.arrays, i, T, dims)
end

@static if VERSION >= v"1.11"
    # The workspace keeps memory and wraps it in an array of the requested size, so a
    # request that changes size (frames with different neighbor counts or atom numbers)
    # reuses it while it is large enough. Grown memory gets some room to spare.
    function workspace_array(arrays, i, ::Type{T}, dims::NTuple{N, Int}) where {T, N}
        n = prod(dims)
        m = arrays[i]
        if !(m isa Memory{T}) || length(m) < n
            m = Memory{T}(undef, m isa Memory{T} ? n + n ÷ 8 : n)
            arrays[i] = m
        end
        return Base.wrap(Array, m, dims)
    end
else
    function workspace_array(arrays, i, ::Type{T}, dims::NTuple{N, Int}) where {T, N}
        a = arrays[i]
        a isa Array{T, N} && size(a) == dims && return a
        a = Array{T, N}(undef, dims)
        arrays[i] = a
        return a
    end
end

fresh(::Type{T}, dims::Integer...) where {T} = Array{T}(undef, Int.(dims))
fresh(::Type{T}, dims::Tuple) where {T} = Array{T}(undef, dims)

# Scratch arrays like `like`: from the workspace for CPU arrays, `similar` for others.
scratch(like::Array, ::Type{T}, dims...) where {T} = buffer(T, dims...)
scratch(like, ::Type{T}, dims...) where {T} = similar(like, T, dims...)
scratch_zeros(like, ::Type{T}, dims...) where {T} = fill!(scratch(like, T, dims...), zero(T))

"""`A[inds...]` (with ranges and colons), copied into a scratch array."""
function scratch_index(A::Array, inds...)
    v = view(A, inds...)
    return copyto!(buffer(eltype(A), size(v)), v)
end
scratch_index(A, inds...) = A[inds...]
ChainRulesCore.@non_differentiable buffer(::Any...)
ChainRulesCore.@non_differentiable scratch(::Any...)
ChainRulesCore.@non_differentiable scratch_zeros(::Any...)
