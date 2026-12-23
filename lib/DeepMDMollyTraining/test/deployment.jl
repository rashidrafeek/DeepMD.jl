@testset "data, resume and export" begin
    initial = warmstart(MODEL)
    x = [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1]
    types = [1, 2, 1, 2]
    teacher = deepcopy(initial)
    teacher.ps.fitting.nets[1][1].weight .+= 0.01
    frames = [labeled(teacher, x .* s, types) for s in (1.0, 1.02, 1.04)]
    kwargs = (; loss=EFLoss(energy=1, forces=1, virial=0.1),
               optimizer=Adam(1e-5), rng=Xoshiro(21), batchsize=2)
    uninterrupted = fit(initial, frames; steps=5, kwargs...)
    partial = fit(initial, frames; steps=2, kwargs...)
    mktempdir() do dir
        checkpoint = joinpath(dir, "run.h5")
        save_checkpoint(checkpoint, partial)
        restored = resume(checkpoint)
        continued = fit(restored, frames; steps=3)
        @test continued.ps == uninterrupted.ps
        @test continued.step == uninterrupted.step
        @test continued.permutation == uninterrupted.permutation
        @test continued.cursor == uninterrupted.cursor
        @test continued.history == uninterrupted.history
        # Callback fires once per step and can checkpoint mid-run without changing the trajectory.
        seen_steps = Int[]
        cb_ckpt = joinpath(dir, "cb.h5")
        cb_run = fit(initial, frames; steps=5, kwargs..., callback=r -> begin
            push!(seen_steps, r.step)
            r.step == 2 && save_checkpoint(cb_ckpt, r)
        end)
        @test seen_steps == [1, 2, 3, 4, 5]
        @test cb_run.ps == uninterrupted.ps
        @test cb_run.history == uninterrupted.history
        cb_cont_steps = Int[]
        cb_cont = fit(resume(cb_ckpt), frames; steps=3, callback=r -> push!(cb_cont_steps, r.step))
        @test cb_cont_steps == [3, 4, 5]
        @test cb_cont.ps == uninterrupted.ps
        @test cb_cont.history == uninterrupted.history
        @test_throws ArgumentError fit(restored, reverse(frames); steps=1)
        # Overwriting an existing checkpoint is also supported.
        save_checkpoint(checkpoint, continued)
        @test resume(checkpoint).ps == continued.ps
        exported = joinpath(dir, "trained.dp")
        save_model(exported, continued)
        loaded = DeepPotential(exported)
        @test loaded.ps != initial.ps
        # A fresh inference process loads only the core project.
        inference_project = joinpath(dir, "inference")
        mkpath(inference_project)
        setup = "using Pkg; Pkg.offline(true); Pkg.activate(ARGS[1]); " *
                "Pkg.develop(path=ARGS[2]); Pkg.add(\"HDF5\")"
        load_path = join(["@", "@stdlib"], Sys.iswindows() ? ";" : ":")
        run(addenv(`$(Base.julia_cmd()) --project=$inference_project --startup-file=no -e $setup $inference_project $ROOT`,
                   "JULIA_LOAD_PATH"=>load_path))
        fresh_input, fresh_output = joinpath(dir, "input.h5"), joinpath(dir, "output.h5")
        HDF5.h5open(fresh_input, "w") do file
            file["coords"], file["types"] = x, types
        end
        script = """
            using DeepMDMolly, HDF5
            x, t = h5open(ARGS[2], "r") do f
                read(f["coords"]), read(f["types"])
            end
            p = evaluate(x, nothing, t, DeepPotential(ARGS[1]))
            h5open(ARGS[3], "w") do f
                f["energy"], f["forces"], f["virial"] = p.energy, p.forces, p.virial
            end
            """
        run(addenv(`$(Base.julia_cmd()) --project=$inference_project --startup-file=no -e $script $exported $fresh_input $fresh_output`,
                   "JULIA_LOAD_PATH"=>load_path))
        expected = evaluate(x, nothing, types, loaded)
        HDF5.h5open(fresh_output, "r") do file
            @test read(file["energy"]) ≈ expected.energy atol=1e-12
            @test read(file["forces"]) ≈ expected.forces atol=1e-12
            @test read(file["virial"]) ≈ expected.virial atol=1e-12
        end
        if haskey(ENV, "DEEPMDMOLLY_TRAINING_PYTHON")
            frame = frames[1]
            input, output = joinpath(dir, "inputs.npz"), joinpath(dir, "outputs.npz")
            NPZ.npzwrite(input, Dict("coord" => reshape(vec(frame.coords), 1, :),
                                     "types" => frame.types .- 1))
            python = ENV["DEEPMDMOLLY_TRAINING_PYTHON"]
            run(`$python $(joinpath(@__DIR__, "compare_deepmd.py")) $exported $input $output`)
            reference = NPZ.npzread(output)
            actual = evaluate(frame.coords, frame.cell, frame.types, loaded)
            @test actual.energy ≈ only(reference["energy"]) atol=1e-10
            @test actual.forces ≈ reshape(vec(permutedims(reshape(reference["force"], :, 3))), 3, :) atol=1e-10
            @test actual.virial ≈ reshape(vec(reference["virial"]), 3, 3) atol=1e-10
        end
        for frame in frames
            actual = evaluate(frame.coords, frame.cell, frame.types, loaded)
            expected = evaluate(frame.coords, frame.cell, frame.types,
                                DeepPotential(continued.model, continued.ps, continued.st))
            @test actual.energy ≈ expected.energy atol=1e-12
            @test actual.forces ≈ expected.forces atol=1e-12
            @test actual.virial ≈ expected.virial atol=1e-12
        end
        # Export preserves both independent energy shifts.
        shifted = deepcopy(continued)
        shifted.st.out_bias .= [1.0, 2.0]
        shifted.st.fitting.bias_atom_e .= [3.0, 4.0]
        save_model(exported, shifted)
        @test DeepPotential(exported).st == shifted.st

        # NumPy rows flatten xyz and box lattice vectors. reshape to Julia
        # columns also transposes the disk's f ⊗ r virial convention.
        write(joinpath(dir, "type_map.raw"), "Kr\nAr\n")
        write(joinpath(dir, "type.raw"), "1 0 1 0")
        cell = [12.0 1.0 0.5; 0.0 11.0 0.7; 0.0 0.0 10.0]
        sentinel = reshape(collect(1.0:9.0), 3, 3)
        for k in 0:1
            set = joinpath(dir, "set.00$k")
            mkdir(set)
            NPZ.npzwrite(joinpath(set, "coord.npy"), reshape(vec(x), 1, :))
            NPZ.npzwrite(joinpath(set, "box.npy"), reshape(vec(cell), 1, :))
            NPZ.npzwrite(joinpath(set, "force.npy"), reshape(vec(frames[1].forces), 1, :))
            NPZ.npzwrite(joinpath(set, "energy.npy"), [frames[1].energy])
            NPZ.npzwrite(joinpath(set, "virial.npy"), reshape(vec(sentinel), 1, :))
        end
        data = DeepMDDataset(dir; type_map=["Ar", "Kr"], cache_sets=1)
        @test length(data) == 2
        @test data[1].types == types
        @test data[1].coords == x
        @test data[1].cell == cell
        @test data[1].virial == sentinel
        @test data[1].forces == frames[1].forces
        disk_run = fit(initial, data; steps=2, loss=EFLoss(energy=1, forces=1, virial=0.1),
                       optimizer=Adam(1e-6))
        save_checkpoint(checkpoint, disk_run)
        disk_continued = fit(resume(checkpoint), data; steps=1)
        @test disk_continued.step == 3
        wrong_order = DeepMDDataset(dir)
        @test_throws ArgumentError fit(initial, wrong_order; steps=1)
        # A view, as for a validation split, keeps the dataset's type-map check.
        @test_throws "type_map" fit(initial, view(wrong_order, 1:2); steps=0)
        @test_throws "type_map" loss_and_gradient(initial, view(wrong_order, 1:1))
        @test_throws "type_map" Training.metrics(initial, view(wrong_order, 2:2))
        @test_throws "type_map" fit(initial, data; steps=0, validation=view(wrong_order, 1:2))
        # It is reread on continuation: labels changed on disk are not hidden by the cache.
        subset = view(data, 1:1)
        viewed = fit(initial, subset; steps=1, optimizer=Adam(1e-6))
        @test viewed.data_id != disk_run.data_id
        NPZ.npzwrite(joinpath(dir, "set.000", "energy.npy"), [frames[1].energy + 1])
        @test_throws "data changed" fit(viewed, subset; steps=1)
        NPZ.npzwrite(joinpath(dir, "set.000", "energy.npy"), [frames[1].energy])
        @test fit(viewed, subset; steps=1).step == 2
        # deepmd-kit's mixed_type sets hold each frame's species, which type.raw does not show.
        marker = joinpath(dir, "set.001", "real_atom_types.npy")
        NPZ.npzwrite(marker, [1 0 1 0])
        @test_throws "mixed-type" DeepMDDataset(dir; type_map=["Ar", "Kr"])
        @test_throws "mixed-type" fit(resume(checkpoint), data; steps=1)
        rm(marker)
        data[2]
        @test length(data.cache) == 1
        changed = data[1]
        changed.coords[1] = 99
        @test data[1].coords == x
        for (name, old, new) in (("type.raw", "1 0 1 0", "0 1 0 1"),
                                 ("type_map.raw", "Kr\nAr\n", "Ar\nKr\n"))
            write(joinpath(dir, name), new)
            @test_throws ArgumentError fit(resume(checkpoint), data; steps=1)
            reopened = DeepMDDataset(dir; type_map=["Ar", "Kr"])
            @test_throws ArgumentError fit(resume(checkpoint), reopened; steps=1)
            write(joinpath(dir, name), old)
        end
        write(joinpath(dir, "nopbc"), "")
        @test_throws ArgumentError fit(resume(checkpoint), data; steps=1)
        @test DeepMDDataset(dir)[1].cell === nothing
        rm(joinpath(dir, "nopbc"))
        extra_set = cp(joinpath(dir, "set.000"), joinpath(dir, "set.002"))
        @test_throws ArgumentError fit(resume(checkpoint), data; steps=1)
        rm(extra_set; recursive=true)
        NPZ.npzwrite(joinpath(dir, "set.000", "coord.npy"), reshape(vec(x .+ 0.01), 1, :))
        @test_throws ArgumentError fit(resume(checkpoint), data; steps=1)
        @test_throws ArgumentError DeepMDDataset(dir; type_map=["Ar"])
        NPZ.npzwrite(joinpath(dir, "set.000", "force.npy"), zeros(1, 5))
        bad = DeepMDDataset(dir)
        @test_throws DimensionMismatch bad[1]
        @test_throws BoundsError data[3]
        HDF5.h5open(checkpoint, "r+") do file
            file["payload"][1] = 0x00
        end
        @test_throws ArgumentError resume(checkpoint)
    end
end

@testset "multi-system species mapping" begin
    x = [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1]
    function write_system(root, ids; type_map=nothing, energy=-1.0)
        mkpath(joinpath(root, "set.000"))
        type_map === nothing || write(joinpath(root, "type_map.raw"), type_map)
        write(joinpath(root, "type.raw"), ids)
        write(joinpath(root, "nopbc"), "")
        NPZ.npzwrite(joinpath(root, "set.000", "coord.npy"), reshape(vec(x), 1, :))
        NPZ.npzwrite(joinpath(root, "set.000", "energy.npy"), [energy])
        return root
    end
    mktempdir() do dir
        mapped = write_system(joinpath(dir, "mapped"), "1 0 1 0"; type_map="Kr\nAr\n")
        unmapped = write_system(joinpath(dir, "unmapped"), "0 1 0 1")
        pure_ar = write_system(joinpath(dir, "pure_ar"), "0 0 0 0"; type_map="Ar\n")
        empty_map = write_system(joinpath(dir, "empty_map"), "0 0 0 0"; type_map="")

        # Any system missing type_map.raw requires an explicit type_map, regardless of order.
        @test_throws "type_map" DeepMDDataset(unmapped)
        @test_throws "type_map" DeepMDDataset([mapped, unmapped])
        @test_throws "type_map" DeepMDDataset([unmapped, mapped])
        @test_throws "empty" DeepMDDataset(mapped; type_map=String[])
        @test_throws "empty" DeepMDDataset(empty_map)
        @test_throws "empty" DeepMDDataset(empty_map; type_map=["Ar", "Kr"])

        # With explicit type_map, mapped systems remap by name and unmapped ones use type_map order.
        ab = DeepMDDataset([mapped, unmapped]; type_map=["Ar", "Kr"])
        ba = DeepMDDataset([unmapped, mapped]; type_map=["Ar", "Kr"])
        @test ab.type_map == ["Ar", "Kr"]
        @test ab[1].types == [1, 2, 1, 2]
        @test ab[2].types == [1, 2, 1, 2]
        @test ba[1].types == [1, 2, 1, 2]
        @test ba[2].types == [1, 2, 1, 2]

        # Combining mapped systems with subset/superset species unions their species without failing by order.
        sub_first = DeepMDDataset([pure_ar, mapped])
        sup_first = DeepMDDataset([mapped, pure_ar])
        @test sub_first.type_map == ["Ar", "Kr"]
        @test sub_first[1].types == [1, 1, 1, 1]
        @test sub_first[2].types == [1, 2, 1, 2]
        @test sup_first.type_map == ["Kr", "Ar"]
        @test sup_first[1].types == [2, 1, 2, 1]
        @test sup_first[2].types == [2, 2, 2, 2]
    end
end

@testset "dataset refresh and validation cache" begin
    initial = warmstart(MODEL)
    x = [0.0 2.1 0.3 2.5; 0.0 0.2 2.4 2.8; 0.0 0.4 0.3 0.1]
    types = [1, 2, 1, 2]
    pred = evaluate(x, nothing, types, DeepPotential(initial.model, initial.ps, initial.st))
    mktempdir() do dir
        train_dir = joinpath(dir, "train")
        valid_dir = joinpath(dir, "valid")
        for (root, e) in ((train_dir, pred.energy), (valid_dir, pred.energy))
            mkpath(joinpath(root, "set.000"))
            write(joinpath(root, "type_map.raw"), "Ar\nKr\n")
            write(joinpath(root, "type.raw"), "0 1 0 1")
            write(joinpath(root, "nopbc"), "")
            NPZ.npzwrite(joinpath(root, "set.000", "coord.npy"), reshape(vec(x), 1, :))
            NPZ.npzwrite(joinpath(root, "set.000", "energy.npy"), [e])
        end
        train = DeepMDDataset(train_dir)
        valid = DeepMDDataset(valid_dir)
        valid_view = view(valid, 1:1)
        @test metrics(initial, valid).energy ≈ 0 atol=1e-12

        # Overwriting labels on disk: default metrics reuses cache, refresh=true and refresh! reload.
        NPZ.npzwrite(joinpath(valid_dir, "set.000", "energy.npy"), [pred.energy + 4.0])
        @test metrics(initial, valid).energy ≈ 0 atol=1e-12
        @test metrics(initial, valid; refresh=true).energy ≈ 1.0 atol=1e-12

        NPZ.npzwrite(joinpath(valid_dir, "set.000", "energy.npy"), [pred.energy + 8.0])
        @test metrics(initial, valid_view).energy ≈ 1.0 atol=1e-12
        @test refresh!(valid_view) === valid_view
        @test metrics(initial, valid_view).energy ≈ 2.0 atol=1e-12

        # fit refreshes its validation dataset when computing final validation metrics.
        NPZ.npzwrite(joinpath(valid_dir, "set.000", "energy.npy"), [pred.energy + 12.0])
        @test metrics(initial, valid).energy ≈ 2.0 atol=1e-12
        ran = fit(initial, train; steps=0, validation=valid, loss=EFLoss(energy=1, forces=0))
        @test ran.history[end].validation.energy ≈ 3.0 atol=1e-12

        # refresh! is a no-op on in-memory frames and catches metadata changes on disk.
        inmem = [TrainingFrame(x, nothing, types; energy=pred.energy)]
        @test refresh!(inmem) === inmem
        write(joinpath(valid_dir, "type_map.raw"), "Kr\nAr\n")
        @test_throws "metadata changed" refresh!(valid)
        @test_throws "metadata changed" metrics(initial, valid; refresh=true)
    end
end
