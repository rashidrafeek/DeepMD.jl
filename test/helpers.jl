using HDF5
using LinearAlgebra

const FIXTURES = joinpath(@__DIR__, "fixtures")
const REFERENCES = joinpath(FIXTURES, "references.h5")
model_path(name) = joinpath(FIXTURES, "models", "$name.dp")

const SUPPORTED_MODELS = ["se_e2_a", "se_e2_a_two_side", "se_e2_r", "se_e3", "dpa1", "se_atten_v2",
                          "hybrid", "se_e2_a_atom_ener", "dpa1_atom_ener", "se_e2_a_exclude", "se_e2_r_exclude",
                          "se_e3_exclude", "dpa1_exclude", "se_e3_tebd", "se_e3_tebd_strip", "dpa1_zbl", "dpa1_linear"]
# Models with frame or atomic parameters, given with each structure's reference.
const PARAMETER_MODELS = ["se_e2_a_fparam", "dpa1_default_fparam"]

"""
    fixture_config(name) -> (; x, cell, types, description)

A reference structure: 3 × natoms coordinates (Å), cell with lattice vectors as columns
(or `nothing`), and 1-based types into `["O", "H", "C"]`.
"""
function fixture_config(name)
    h5open(REFERENCES) do f
        g = f["configs/$name"]
        cell = haskey(g, "cell") ? read(g["cell"]) : nothing
        (; x=read(g["coord"]), cell, types=read(g["atype"]) .+ 1,
           description=read_attribute(g, "description"))
    end
end

fixture_configs() = h5open(f -> sort(keys(f["configs"])), REFERENCES)

# HDF5.jl reverses deepmd-kit's row-major axes, which turns its f ⊗ r virials into the
# r ⊗ f convention used here, so the arrays compare directly. With the evaluation's frame
# and atomic parameters, if any (aparam reads as nap × natoms).
function fixture_reference(model, config)
    h5open(REFERENCES) do f
        g = f["models/$model/$config"]
        (; energy=read(g["energy"]), forces=read(g["force"]), virial=read(g["virial"]),
           atom_energy=vec(read(g["atom_energy"])), atom_virial=read(g["atom_virial"]),
           fparam=haskey(g, "fparam") ? read(g["fparam"]) : nothing,
           aparam=haskey(g, "aparam") ? read(g["aparam"]) : nothing)
    end
end
