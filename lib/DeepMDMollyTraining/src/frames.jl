"""A labeled frame in Å and eV. Coordinates and forces are input-order 3 × N.
Types are 1-based, cell vectors are columns, virial is the total r ⊗ f tensor.
"""
struct TrainingFrame
    coords::Matrix{Float64}
    cell::Union{Nothing, Matrix{Float64}}
    types::Vector{Int}
    energy::Union{Nothing, Float64}
    forces::Union{Nothing, Matrix{Float64}}
    virial::Union{Nothing, Matrix{Float64}}
    function TrainingFrame(coords, cell, types; energy=nothing, forces=nothing, virial=nothing)
        n = length(types)
        n > 0 && size(coords) == (3, n) || throw(DimensionMismatch("coordinates must be 3 × N"))
        all(>(0), types) || throw(ArgumentError("types must be positive"))
        cell === nothing || (size(cell) == (3, 3) && abs(det(cell)) > 0) ||
            throw(ArgumentError("cell must be nonsingular 3 × 3"))
        forces === nothing || size(forces) == (3, n) || throw(DimensionMismatch("force shape"))
        virial === nothing || size(virial) == (3, 3) || throw(DimensionMismatch("virial shape"))
        for a in (coords, cell, forces, virial, energy)
            a === nothing || all(isfinite, a) || throw(ArgumentError("nonfinite frame data"))
        end
        new(copy(coords), cell === nothing ? nothing : copy(cell), collect(types), energy,
            forces === nothing ? nothing : copy(forces), virial === nothing ? nothing : copy(virial))
    end
end

"""
    EFLoss(; energy=1, forces=1, virial=0, intensive=true)

Weights for squared energy, mean force component and virial component errors.
A weight is a number or a `start => limit` pair. With a learning-rate schedule,
pairs interpolate as in deepmd-kit: `limit + (start - limit) * lr / start_lr`.
Without one, the start weight applies, and a term that starts at zero stays off.
`intensive=true` divides energy and virial
errors by N² (squared per-atom errors); `intensive=false` divides by N, as
deepmd-kit does by default (`intensive_ener_virial = false`).
"""
struct EFLoss
    energy::Float64
    forces::Float64
    virial::Float64
    limit_energy::Float64
    limit_forces::Float64
    limit_virial::Float64
    intensive::Bool
    function EFLoss(; energy=1.0, forces=1.0, virial=0.0, intensive::Bool=true)
        start = map(w -> Float64(w isa Pair ? first(w) : w), (energy, forces, virial))
        limit = map(w -> Float64(w isa Pair ? last(w) : w), (energy, forces, virial))
        all(x -> isfinite(x) && x >= 0, (start..., limit...)) ||
            throw(ArgumentError("weights must be finite and nonnegative"))
        sum(start) + sum(limit) > 0 || throw(ArgumentError("a loss weight must be positive"))
        new(start..., limit..., intensive)
    end
end

"""Terms whose weight can be positive: those with a positive start weight, and those with
a positive limit if the learning-rate ratio falls below 1. `floor` is the smallest ratio:
1 without a schedule, where pair weights keep their start values.
"""
loss_terms(loss::EFLoss, floor=0.0) = filter(key -> getproperty(loss, key) > 0 ||
    (floor < 1 && getproperty(loss, Symbol(:limit_, key)) > 0), (:energy, :forces, :virial))

"""Weights at a learning-rate ratio `lr / start_lr` (1 at the start of a schedule).
deepmd-kit's `limit + (start - limit) * ratio`, written to be exact at both ends.
"""
loss_weights(loss::EFLoss, ratio=1.0) = (;
    (key => getproperty(loss, key) * ratio + getproperty(loss, Symbol(:limit_, key)) * (1 - ratio)
     for key in (:energy, :forces, :virial))...)

"""
    ExponentialDecay(; start, stop, steps, decay_steps=5000, smooth=false)

deepmd-kit's `exp` learning-rate schedule without warmup: `start * r^⌊s / decay_steps⌋`
(or `r^(s / decay_steps)` when `smooth`), with `r = (stop / start)^(decay_steps / steps)`
and the rate held at or above `stop`, which must not exceed `start`: pair loss weights
interpolate over `lr / start_lr` in [0, 1]. `s` counts completed updates. As in deepmd-kit,
`decay_steps >= steps` is replaced by `steps ÷ 100 + 1` (at most 100).
"""
struct ExponentialDecay
    start::Float64
    stop::Float64
    decay_steps::Int
    decay_rate::Float64
    smooth::Bool
    function ExponentialDecay(; start, stop, steps::Integer, decay_steps::Integer=5000,
                              smooth::Bool=false)
        isfinite(start) && start > 0 || throw(ArgumentError("start must be positive"))
        isfinite(stop) && 0 <= stop || throw(ArgumentError("stop must be nonnegative"))
        # A growing rate would extrapolate pair loss weights, to negative values.
        stop <= start || throw(ArgumentError("stop must not exceed start"))
        steps > 0 && decay_steps > 0 || throw(ArgumentError("steps and decay_steps must be positive"))
        if decay_steps >= steps
            decay_steps = steps ÷ 10 > 100 ? 100 : steps ÷ 100 + 1
        end
        # deepmd-kit raises stop to 1e-10 here, to avoid log(0). Not above start, which
        # would make the rate grow.
        rate = exp(log(max(stop, min(1e-10, start)) / start) / (steps / decay_steps))
        new(start, stop, decay_steps, rate, smooth)
    end
end

"""Learning rate for the update after `step` completed updates."""
function learning_rate(s::ExponentialDecay, step::Integer)
    exponent = s.smooth ? step / s.decay_steps : Float64(step ÷ s.decay_steps)
    max(s.start * s.decay_rate^exponent, s.stop)
end
learning_rate(rate::Real, step::Integer) = Float64(rate)
start_rate(s::ExponentialDecay) = s.start
start_rate(rate::Real) = Float64(rate)
# The smallest `lr / start_lr` of a run: 1 for a fixed rate. A decaying schedule continues
# past `steps` until it reaches `stop`.
ratio_floor(s::ExponentialDecay) = s.decay_rate < 1 ? s.stop / s.start : 1.0
ratio_floor(rate) = 1.0

mutable struct TrainingRun
    model
    ps
    st
    tree::Dict{String, Any}
    optimizer_state
    loss::EFLoss
    learning_rate::Union{Nothing, Float64, ExponentialDecay}
    rng
    step::Int
    permutation::Vector{Int}
    cursor::Int
    batchsize::Int
    data_id::String
    history::Vector{NamedTuple}
end

function check_model(model)
    model isa DeepMDMolly.EnergyModel{<:DeepMDMolly.DescrptSeA} ||
        throw(ArgumentError("training requires standard se_e2_a"))
    all(n -> n isa DeepMDMolly.DPNet, model.descriptor.embeddings) ||
        throw(ArgumentError("training requires uncompressed networks"))
    f = model.fitting
    f.numb_fparam == f.numb_aparam == f.dim_case_embd == 0 ||
        throw(ArgumentError("auxiliary inputs are unsupported"))
end

function new_run(tree; precision=Float64)
    model, ps, st = load_model(tree; precision)
    check_model(model)
    TrainingRun(model, ps, st, tree, nothing, EFLoss(), nothing, Xoshiro(0), 0,
                Int[], 1, 1, "", NamedTuple[])
end

"""Load a standard dense se_e2_a .dp model for CPU fine-tuning, retaining its normalization."""
function warmstart(path::AbstractString; precision=Float64)
    lowercase(splitext(path)[2]) == ".dp" || throw(ArgumentError("warmstart requires .dp"))
    precision in (Float32, Float64) || throw(ArgumentError("precision must be Float32 or Float64"))
    new_run(read_dp(path); precision)
end

tree_map(f, p::AbstractArray{<:Number}) = f(p)
tree_map(f, p) = map(x -> tree_map(f, x), p)
tree_zip(f, p::AbstractArray{<:Number}, q) = f(p, q)
tree_zip(f, p, q) = map((a, b) -> tree_zip(f, a, b), p, q)

struct GeometryTangent end
restore_gradient(p::AbstractArray{<:Number}, ::Nothing, c) = zero(p)
restore_gradient(p, ::Nothing, c) = map(x -> restore_gradient(x, nothing, c), p)
gradient_value(x::ForwardDiff.Dual, c) = c * ForwardDiff.value(x) + ForwardDiff.partials(x, 1)
gradient_value(x::Real, c) = c * x
restore_gradient(p::AbstractArray{<:Number}, g, c) =
    eltype(p).(gradient_value.(g, c))
restore_gradient(p, g, c) = map((a, b) -> restore_gradient(a, b, c), p, g)

# Energy and virial errors are divided by N² (intensive) or N (deepmd-kit's default).
size_norm(n, intensive) = intensive ? n^2 : n

function component_errors(pred, frame; intensive=true)
    n = length(frame.types)
    m = size_norm(n, intensive)
    (; energy=frame.energy === nothing ? 0.0 : (pred.energy - frame.energy)^2 / m,
       forces=frame.forces === nothing ? 0.0 : sum(abs2, pred.forces - frame.forces) / (3n),
       virial=frame.virial === nothing ? 0.0 : sum(abs2, pred.virial - frame.virial) / (9m))
end

# Per task, one workspace for each kind of pass: the hand-written derivatives then reuse
# their temporary arrays from frame to frame. Each pass allocates the same sequence of
# arrays for frames of one size, which separate workspaces keep from interleaving.
workspaces() = get!(task_local_storage(), :DeepMDMollyTraining_workspaces) do
    (; energy=DeepMDMolly.Workspace(), forces=DeepMDMolly.Workspace(), mixed=DeepMDMolly.Workspace())
end::NamedTuple{(:energy, :forces, :mixed), NTuple{3, DeepMDMolly.Workspace}}

function frame_gradient(run, frame, weights; intensive=true)
    maximum(frame.types) <= length(run.model.type_map) || throw(ArgumentError("unknown atom type"))
    prepared = DeepMDMolly.prepare_frame(
        run.model, run.ps, run.st, frame.coords, frame.cell, frame.types)
    # The prepared frame's type is not inferred: a function barrier.
    return frame_gradient(run, frame, weights, prepared.neighbors, prepared.order,
                          prepared.context, intensive)
end

function frame_gradient(run, frame, weights, nb, order, ctx, intensive)
    ws = workspaces()
    n = length(frame.types)
    m = size_norm(n, intensive)
    if weights.forces == 0 && weights.virial == 0
        energy, raw = DeepMDMolly.with_workspace(() -> parameter_gradient(run, nb.D, ctx), ws.energy)
        c = frame.energy === nothing ? 0.0 : 2weights.energy * (energy - frame.energy) / m
        error = frame.energy === nothing ? 0.0 : (energy - frame.energy)^2 / m
        return (; energy=error, forces=0.0, virial=0.0), restore_gradient(run.ps, raw, c)
    end
    energy, G = DeepMDMolly.with_workspace(() -> displacement_gradient(run, nb.D, ctx), ws.forces)
    pred = (; energy, DeepMDMolly.forces_virial(G, nb, order)...)
    c = frame.energy === nothing ? 0.0 : 2weights.energy * (energy - frame.energy) / m
    a = frame.forces === nothing ? zeros(3, n) :
        (2weights.forces / (3n)) .* (pred.forces - frame.forces)[:, order.perm]
    B = frame.virial === nothing ? zeros(3, 3) :
        (2weights.virial / (9m)) .* (pred.virial - frame.virial)
    u = force_residual(nb, a, B)
    dual = ForwardDiff.Dual{GeometryTangent}.(nb.D, u)
    raw = last(DeepMDMolly.with_workspace(() -> parameter_gradient(run, dual, ctx), ws.mixed))
    return component_errors(pred, frame; intensive), restore_gradient(run.ps, raw, c)
end

# The energy and its displacement gradient: through the hand-written derivatives on CPU
# arrays, through Zygote otherwise. Avoiding Zygote keeps first-update compilation short
# and avoids the Julia 1.13 Zygote/Distributions clash when Molly is also loaded.
function displacement_gradient(run, D, ctx)
    if D isa Array{<:DeepMDMolly.CPUFloat, 3}
        e, back = DeepMDMolly.model_pullback(run.model, D, ctx, run.ps, run.st)
        return sum(e), back(fill!(similar(e), one(eltype(e))))
    end
    energy, back = Zygote.pullback(x -> DeepMDMolly.total_energy(x, run.model, run.ps, run.st, ctx), D)
    return energy, only(back(one(energy)))
end

# The energy and its parameter gradient at displacements D: through the hand-written
# derivatives where the core package chains them, through Zygote otherwise.
function parameter_gradient(run, D, ctx)
    pulled = DeepMDMolly.model_parameter_pullback(run.model, D, ctx, run.ps, run.st)
    if pulled === nothing
        energy, back = Zygote.pullback(p -> DeepMDMolly.total_energy(D, run.model, p, run.st, ctx), run.ps)
        return energy, only(back(one(energy)))
    end
    e, back = pulled
    return sum(e), back(fill!(similar(e, ForwardDiff.valtype(eltype(e))), 1))
end

# The displacement tangent whose directional derivative of the energy's parameter gradient
# gives the force and virial terms' parameter gradient: a_i - a_j - Bᵀ d for each neighbor
# slot of displacement d from atom i to atom j, zero in empty slots.
function force_residual(nb, a::AbstractMatrix, B::AbstractMatrix)
    u = zero(nb.D)
    @inbounds for i in axes(u, 3), k in axes(u, 2)
        iszero(nb.mask[k, i]) && continue
        j = nb.index[k, i]
        d1, d2, d3 = nb.D[1, k, i], nb.D[2, k, i], nb.D[3, k, i]
        for c in 1:3
            u[c, k, i] = a[c, i] - a[c, j] - (B[1, c] * d1 + B[2, c] * d2 + B[3, c] * d3)
        end
    end
    return u
end

# Each term's weight per labeled frame of the batch, 0 for a term without labels.
function batch_weights(frames, loss::EFLoss, ratio)
    frames = as_frames(frames)
    counts = (; (key => count(f -> getproperty(f, key) !== nothing, frames)
                  for key in (:energy, :forces, :virial))...)
    w = loss_weights(loss, ratio)
    return (; (key => (counts[key] == 0 ? 0.0 : w[key] / counts[key]) for key in keys(counts))...)
end

as_frames(frame::TrainingFrame) = [frame]
as_frames(frames) = frames
check_data(run, data) = nothing

"""Recheck on-disk metadata for a [`DeepMDDataset`](@ref) (or a `view` of one) and clear
its set cache so subsequent reads reload frame arrays from disk. Throws if species,
periodicity or set directories changed; reopen the dataset in that case. No-op for
in-memory frame collections. Returns `data`.
"""
refresh!(data) = data

"""Return batch loss and gradient. Each term averages over its labeled frames.
Pair weights use `ratio = lr / start_lr` in [0, 1] (default 1, the start weights).
A batch whose labels all have zero weight at this ratio gives a zero loss and gradient.
"""
function loss_and_gradient(run::TrainingRun, batch, loss::EFLoss=run.loss; ratio=1.0)
    0 <= ratio <= 1 || throw(ArgumentError("ratio must lie in [0, 1]"))
    check_data(run, batch)
    frames = as_frames(batch)
    isempty(frames) && throw(ArgumentError("empty batch"))
    any(key -> any(f -> getproperty(f, key) !== nothing, frames), loss_terms(loss)) ||
        throw(ArgumentError("batch lacks active labels"))
    weights = batch_weights(frames, loss, ratio)
    gradient = tree_map(zero, run.ps)
    value = 0.0
    # Only labels of terms that a schedule has yet to switch on.
    sum(values(weights)) > 0 || return value, gradient
    for frame in frames
        errors, g = frame_gradient(run, frame, weights; loss.intensive)
        value += sum(weights[key] * errors[key] for key in keys(weights))
        gradient = tree_zip(+, gradient, g)
    end
    return value, gradient
end

"""Validation RMSE in eV/atom, eV/Å and eV/atom, plus labeled frame counts.
Uses cached sets of a [`DeepMDDataset`](@ref) by default (for fast repeated evaluation
inside `fit` callbacks); pass `refresh=true` or call [`refresh!`](@ref) first to recheck
on-disk metadata and reload frame arrays from disk.
"""
function metrics(run::TrainingRun, data; refresh::Bool=false)
    check_data(run, data)
    refresh && refresh!(data)
    sums, counts = zeros(3), zeros(Int, 3)
    pot = DeepPotential(run.model, run.ps, run.st)
    for frame in data
        errors = component_errors(evaluate(frame.coords, frame.cell, frame.types, pot), frame)
        for (i, key) in enumerate(keys(errors))
            getproperty(frame, key) === nothing && continue
            sums[i] += errors[key]
            counts[i] += 1
        end
    end
    rmse = [counts[i] == 0 ? NaN : sqrt(sums[i] / counts[i]) for i in 1:3]
    (; energy=rmse[1], forces=rmse[2], virial=rmse[3], counts=Tuple(counts))
end
