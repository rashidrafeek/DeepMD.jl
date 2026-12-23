owned_rng(rng) = deepcopy(rng)
owned_rng(rng::Random.TaskLocalRNG) = copy(rng)

function scan_training_data(data, loss, floor)
    refresh!(data)
    ctx = SHA.SHA2_256_CTX()
    active = loss_terms(loss, floor)
    found = Set{Symbol}()
    eligible = Int[]
    io = IOBuffer()
    for (i, f) in enumerate(data)
        Serialization.serialize(io, (f.coords, f.cell, f.types, f.energy, f.forces, f.virial))
        SHA.update!(ctx, take!(io))
        labeled = filter(key -> getproperty(f, key) !== nothing, active)
        if !isempty(labeled)
            push!(eligible, i)
            union!(found, labeled)
        end
    end
    return bytes2hex(SHA.digest!(ctx)), active, found, eligible
end

"""Perform additional CPU updates on an owned copy. Data supports integer indexing.
Epochs shuffle frames with a label of at least one active term, one whose weight is
positive at some point of the run. Ragged batches average each term over frames with that
label. While a schedule holds the weights of all of a batch's labels at zero, the batch
is skipped: it counts as an update, for the step count, the schedule and the sampler, and
is recorded with loss 0, but leaves the parameters and the optimizer state alone (Adam's
momentum would otherwise still move the parameters).

`learning_rate` (a number or an [`ExponentialDecay`](@ref)) sets the optimizer's rate
before every update from the count of completed updates, and scales pair loss weights
by `lr / start_lr`. Without it the optimizer's own rate stays fixed and pair weights
use their start values. Like the loss and optimizer, it is kept on continuation.

If `callback` is provided, `callback(run)` is invoked after each update (for logging,
periodic validation, or checkpointing without restarting `fit` and rescanning `data`).
Callbacks must not mutate `run`.
"""
function fit(initial::TrainingRun, data; steps::Integer, validation=nothing,
             loss=initial.loss, optimizer=nothing, batchsize=initial.batchsize, rng=nothing,
             learning_rate=nothing, callback=nothing)
    steps >= 0 || throw(ArgumentError("steps must be nonnegative"))
    batchsize > 0 || throw(ArgumentError("batchsize must be positive"))
    isempty(data) && throw(ArgumentError("empty training data"))
    check_data(initial, data)
    validation === nothing || check_data(initial, validation)
    learning_rate === nothing || learning_rate isa Union{Real, ExponentialDecay} ||
        throw(ArgumentError("learning_rate must be a number or an ExponentialDecay"))
    learning_rate isa Real && !(isfinite(learning_rate) && learning_rate > 0) &&
        throw(ArgumentError("learning_rate must be positive"))
    schedule = initial.optimizer_state === nothing ? learning_rate : initial.learning_rate
    identity, active, found, eligible = scan_training_data(data, loss, ratio_floor(schedule))
    isempty(active) && throw(ArgumentError(
        "no loss term has a positive weight: without a decaying learning rate, pair weights keep their start values"))
    run = deepcopy(initial)
    if run.optimizer_state === nothing
        default = learning_rate === nothing ? Optimisers.Adam(1e-3) :
            Optimisers.Adam(start_rate(learning_rate))
        run.optimizer_state = Optimisers.setup(something(optimizer, default), run.ps)
        run.learning_rate = learning_rate isa Real ? Float64(learning_rate) : learning_rate
        run.rng = owned_rng(something(rng, run.rng))
        run.loss, run.batchsize, run.data_id = loss, batchsize, identity
    else
        identity == run.data_id || throw(ArgumentError("training data changed since checkpoint"))
        optimizer === nothing && rng === nothing && learning_rate === nothing &&
            batchsize == run.batchsize && loss == run.loss ||
            throw(ArgumentError("continuation retains optimizer, learning rate, RNG, batch size and loss"))
        if length(run.permutation) > length(eligible)
            # Older checkpoints also shuffled frames without active labels.
            usable = BitSet(eligible)
            run.cursor = 1 + count(in(usable), view(run.permutation, 1:(run.cursor - 1)))
            filter!(in(usable), run.permutation)
        end
    end
    for key in active
        key in found || throw(ArgumentError("no labels for active $key loss"))
    end
    for _ in 1:steps
        if run.cursor > length(run.permutation)
            run.permutation = eligible[randperm(run.rng, length(eligible))]
            run.cursor = 1
        end
        last = run.cursor + min(run.batchsize, length(run.permutation) - run.cursor + 1) - 1
        batch = [data[i] for i in run.permutation[run.cursor:last]]
        ratio = 1.0
        if run.learning_rate !== nothing
            rate = DeepMDMollyTraining.learning_rate(run.learning_rate, run.step)
            Optimisers.adjust!(run.optimizer_state, rate)
            ratio = rate / start_rate(run.learning_rate)
        end
        value = 0.0
        if any(>(0), batch_weights(batch, run.loss, ratio))
            value, gradient = loss_and_gradient(run, batch, run.loss; ratio)
            isfinite(value) || error("nonfinite loss at step $(run.step + 1)")
            tree_map(gradient) do g
                all(isfinite, g) || error("nonfinite gradient")
            end
            run.optimizer_state, run.ps = Optimisers.update(run.optimizer_state, run.ps, gradient)
            tree_map(run.ps) do p
                all(isfinite, p) || error("nonfinite parameters")
            end
        end
        run.cursor = last + 1
        run.step += 1
        push!(run.history, (; step=run.step, loss=value))
        callback === nothing || callback(run)
    end
    validation === nothing || push!(run.history, (; step=run.step, validation=metrics(run, validation; refresh=true)))
    run
end
