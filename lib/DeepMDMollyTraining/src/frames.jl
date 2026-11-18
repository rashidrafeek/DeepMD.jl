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

"""Weights for squared per-atom energy, mean force component and per-atom virial errors."""
struct EFLoss
    energy::Float64
    forces::Float64
    virial::Float64
    function EFLoss(; energy=1.0, forces=1.0, virial=0.0)
        all(x -> isfinite(x) && x >= 0, (energy, forces, virial)) ||
            throw(ArgumentError("weights must be finite and nonnegative"))
        energy + forces + virial > 0 || throw(ArgumentError("a loss weight must be positive"))
        new(energy, forces, virial)
    end
end

mutable struct TrainingRun
    model
    ps
    st
    tree::Dict{String, Any}
    optimizer_state
    loss::EFLoss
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
    TrainingRun(model, ps, st, tree, nothing, EFLoss(), Xoshiro(0), 0,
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

function component_errors(pred, frame)
    n = length(frame.types)
    (; energy=frame.energy === nothing ? 0.0 : ((pred.energy - frame.energy) / n)^2,
       forces=frame.forces === nothing ? 0.0 : sum(abs2, pred.forces - frame.forces) / (3n),
       virial=frame.virial === nothing ? 0.0 : sum(abs2, pred.virial - frame.virial) / (9n^2))
end

function frame_gradient(run, frame, weights)
    maximum(frame.types) <= length(run.model.type_map) || throw(ArgumentError("unknown atom type"))
    prepared = DeepMDMolly.prepare_frame(
        run.model, run.ps, run.st, frame.coords, frame.cell, frame.types)
    nb, order, ctx = prepared.neighbors, prepared.order, prepared.context
    E(D, p) = DeepMDMolly.total_energy(D, run.model, p, run.st, ctx)
    n = length(frame.types)
    if weights.forces == 0 && weights.virial == 0
        energy, back = Zygote.pullback(p -> E(nb.D, p), run.ps)
        c = frame.energy === nothing ? 0.0 : 2weights.energy * (energy - frame.energy) / n^2
        error = frame.energy === nothing ? 0.0 : ((energy - frame.energy) / n)^2
        return (; energy=error, forces=0.0, virial=0.0),
               restore_gradient(run.ps, only(back(one(energy))), c)
    end
    energy, back = Zygote.pullback(D -> E(D, run.ps), nb.D)
    G = only(back(one(energy)))
    pred = (; energy, DeepMDMolly.forces_virial(G, nb, order)...)
    c = frame.energy === nothing ? 0.0 : 2weights.energy * (energy - frame.energy) / n^2
    a = frame.forces === nothing ? zeros(3, n) :
        (2weights.forces / (3n)) .* (pred.forces - frame.forces)[:, order.perm]
    B = frame.virial === nothing ? zeros(3, 3) :
        (2weights.virial / (9n^2)) .* (pred.virial - frame.virial)
    u = zero(nb.D)
    for i in axes(u, 3), k in axes(u, 2)
        iszero(nb.mask[k, i]) && continue
        u[:, k, i] .= a[:, i] .- a[:, nb.index[k, i]] .- transpose(B) * nb.D[:, k, i]
    end
    dual = ForwardDiff.Dual{GeometryTangent}.(nb.D, u)
    raw = only(Zygote.gradient(p -> E(dual, p), run.ps))
    return component_errors(pred, frame), restore_gradient(run.ps, raw, c)
end

as_frames(frame::TrainingFrame) = [frame]
as_frames(frames) = frames
check_data(run, data) = nothing

"""Return batch loss and gradient. Each term averages over its labeled frames."""
function loss_and_gradient(run::TrainingRun, batch, loss::EFLoss=run.loss)
    check_data(run, batch)
    frames = as_frames(batch)
    isempty(frames) && throw(ArgumentError("empty batch"))
    counts = (; (key => count(f -> getproperty(f, key) !== nothing, frames)
                  for key in (:energy, :forces, :virial))...)
    weights = (; (key => (counts[key] == 0 ? 0.0 : getproperty(loss, key) / counts[key])
                   for key in keys(counts))...)
    sum(values(weights)) > 0 || throw(ArgumentError("batch lacks active labels"))
    gradient = tree_map(zero, run.ps)
    value = 0.0
    for frame in frames
        errors, g = frame_gradient(run, frame, weights)
        value += sum(weights[key] * errors[key] for key in keys(weights))
        gradient = tree_zip(+, gradient, g)
    end
    return value, gradient
end

"""Validation RMSE in eV/atom, eV/Å and eV/atom, plus labeled frame counts."""
function metrics(run::TrainingRun, data)
    check_data(run, data)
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
