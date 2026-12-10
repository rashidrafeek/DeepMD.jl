function atomic_write(writer, path)
    target = abspath(path)
    temp, io = mktemp(dirname(target))
    close(io)
    try
        writer(temp)
        Base.Filesystem.rename(temp, target)
    finally
        isfile(temp) && rm(temp)
    end
    path
end

"""Export current weights and fixed state to a backend-neutral .dp model."""
function save_model(path::AbstractString, run::TrainingRun)
    tree = DeepMDMolly.model_tree(run.tree, run.model, run.ps, run.st)
    atomic_write(p -> write_dp(p, tree), path)
end

checkpoint_versions() = (julia=string(VERSION), trainer=string(pkgversion(DeepMDMollyTraining)),
    core=string(pkgversion(DeepMDMolly)), optimiser=string(pkgversion(Optimisers)))

"""Atomically save an HDF5 checkpoint containing a versioned Julia payload.
Resume requires the same Julia and package versions. Load trusted checkpoints only.
"""
function save_checkpoint(path::AbstractString, run::TrainingRun)
    tree = DeepMDMolly.model_tree(run.tree, run.model, run.ps, run.st)
    precision = eltype(run.ps.fitting.nets[1][1].weight)
    payload = (; tree, precision, run.optimizer_state, run.loss, run.learning_rate, run.rng, run.step,
               run.permutation, run.cursor, run.batchsize, run.data_id, run.history)
    io = IOBuffer()
    Serialization.serialize(io, payload)
    bytes = take!(io)
    atomic_write(path) do temp
        HDF5.h5open(temp, "w") do file
            HDF5.attributes(file)["format_version"] = 1
            for (key, version) in pairs(checkpoint_versions())
                HDF5.attributes(file)[string(key)] = version
            end
            HDF5.attributes(file)["sha256"] = bytes2hex(SHA.sha256(bytes))
            file["payload"] = bytes
        end
    end
end

"""Restore a trusted checkpoint, including optimizer moments and sampler position."""
function resume(path::AbstractString)
    payload = HDF5.h5open(path, "r") do file
        HDF5.read_attribute(file, "format_version") == 1 ||
            throw(ArgumentError("unsupported checkpoint format"))
        for (key, version) in pairs(checkpoint_versions())
            HDF5.read_attribute(file, string(key)) == version ||
                throw(ArgumentError("checkpoint $key version differs"))
        end
        bytes = read(file["payload"])
        bytes2hex(SHA.sha256(bytes)) == HDF5.read_attribute(file, "sha256") ||
            throw(ArgumentError("checkpoint payload checksum mismatch"))
        Serialization.deserialize(IOBuffer(bytes))
    end
    payload.rng isa Random.TaskLocalRNG &&
        throw(ArgumentError("checkpoint contains a task-local RNG without saved sampler state"))
    run = new_run(payload.tree; precision=payload.precision)
    for key in (:optimizer_state, :loss, :learning_rate, :rng, :step, :permutation, :cursor,
                :batchsize, :data_id, :history)
        setproperty!(run, key, getproperty(payload, key))
    end
    run
end
