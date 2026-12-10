# Score deepmd-kit checkpoints converted by training_lj_deepmd.py with the same
# validation metrics as training_lj.jl. Run under lib/DeepMDMollyTraining's project.
# Args: split root (containing valid/), run directory (containing checkpoints/).
# Writes RUN_DIR/metrics.csv.
using DeepMDMolly, DeepMDMollyTraining

length(ARGS) == 2 || error("usage: training_lj_score.jl SPLIT_ROOT RUN_DIR")
split_root, run_dir = ARGS
valid = DeepMDDataset(joinpath(split_root, "valid"); type_map=["Ar", "Kr"])
files = filter(f -> occursin(r"^step_\d+\.dp$", f), readdir(joinpath(run_dir, "checkpoints")))
isempty(files) && error("no converted checkpoints in $run_dir")
step(f) = parse(Int, match(r"\d+", f).match)
open(joinpath(run_dir, "metrics.csv"), "w") do io
    println(io, "model,step,energy_eV_per_atom,force_eV_per_A,virial_eV_per_atom")
    for f in sort(files; by=step)
        m = metrics(warmstart(joinpath(run_dir, "checkpoints", f)), valid)
        line = join(("deepmd-kit", step(f), m.energy, m.forces, m.virial), ',')
        println(line)
        println(io, line)
    end
end
