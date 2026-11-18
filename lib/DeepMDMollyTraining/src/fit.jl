refresh_training_data!(data) = nothing

owned_rng(rng) = deepcopy(rng)
owned_rng(rng::Random.TaskLocalRNG) = copy(rng)

function scan_training_data(data, loss)
    refresh_training_data!(data)
    ctx = SHA.SHA2_256_CTX()
    active = filter(key -> getproperty(loss, key) > 0, (:energy, :forces, :virial))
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
Epochs shuffle frames with at least one active label. Ragged batches average
each term over frames with that label.
"""
function fit(initial::TrainingRun, data; steps::Integer, validation=nothing,
             loss=initial.loss, optimizer=nothing, batchsize=initial.batchsize, rng=nothing)
    steps >= 0 || throw(ArgumentError("steps must be nonnegative"))
    batchsize > 0 || throw(ArgumentError("batchsize must be positive"))
    isempty(data) && throw(ArgumentError("empty training data"))
    check_data(initial, data)
    identity, active, found, eligible = scan_training_data(data, loss)
    run = deepcopy(initial)
    if run.optimizer_state === nothing
        run.optimizer_state = Optimisers.setup(something(optimizer, Optimisers.Adam(1e-3)), run.ps)
        run.rng = owned_rng(something(rng, run.rng))
        run.loss, run.batchsize, run.data_id = loss, batchsize, identity
    else
        identity == run.data_id || throw(ArgumentError("training data changed since checkpoint"))
        optimizer === nothing && rng === nothing && batchsize == run.batchsize && loss == run.loss ||
            throw(ArgumentError("continuation retains optimizer, RNG, batch size and loss"))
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
        value, gradient = loss_and_gradient(run, batch, run.loss)
        isfinite(value) || error("nonfinite loss at step $(run.step + 1)")
        tree_map(gradient) do g
            all(isfinite, g) || error("nonfinite gradient")
        end
        run.optimizer_state, run.ps = Optimisers.update(run.optimizer_state, run.ps, gradient)
        tree_map(run.ps) do p
            all(isfinite, p) || error("nonfinite parameters")
        end
        run.cursor = last + 1
        run.step += 1
        push!(run.history, (; step=run.step, loss=value))
    end
    validation === nothing || push!(run.history, (; step=run.step, validation=metrics(run, validation)))
    run
end
