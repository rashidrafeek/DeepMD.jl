using HDF5
using LinearAlgebra

const FIXTURES = joinpath(@__DIR__, "fixtures")
const REFERENCES = joinpath(FIXTURES, "references.h5")
model_path(name) = joinpath(FIXTURES, "models", "$name.dp")

# DPA-2 and DPA-3, whose layers pass messages between neighbors.
const MESSAGE_PASSING_MODELS = ["dpa2", "dpa2_three_body", "dpa2_rough", "dpa2_zbl", "dpa3", "dpa3_compress",
                                "dpa3_variant", "dpa3_dynamic", "dpa3_sequential", "dpa3_no_angle"]
const SUPPORTED_MODELS = ["se_e2_a", "se_e2_a_two_side", "se_e2_r", "se_e3", "dpa1", "se_atten_v2",
                          "hybrid", "se_e2_a_atom_ener", "dpa1_atom_ener", "se_e2_a_exclude", "se_e2_r_exclude",
                          "se_e3_exclude", "dpa1_exclude", "se_e3_tebd", "se_e3_tebd_strip", "dpa1_zbl", "dpa1_linear",
                          MESSAGE_PASSING_MODELS...]
# Models with only deepmd-kit's NumPy energies: its PyTorch backend fails to compile them.
const ENERGY_ONLY_MODELS = ["dpa3_res_avg", "dpa3_res_incr"]
# DEEPMDMOLLY_EXTENDED_TESTS=true adds slow checks that mostly repeat others, mainly by
# compiling more models: Zygote on more message-passing models, every model through an AD
# backend, and multithreaded evaluation of every message-passing model on every structure.
const EXTENDED = get(ENV, "DEEPMDMOLLY_EXTENDED_TESTS", "false") == "true"
# Zygote takes a minute or two and a few hundred MB to compile each message-passing model,
# so only these are differentiated with it.
const ZYGOTE_MESSAGE_PASSING = EXTENDED ? ["dpa2", "dpa3_variant"] : ["dpa2"]
# Models with frame or atomic parameters, given with each structure's reference.
const PARAMETER_MODELS = ["se_e2_a_fparam", "dpa1_default_fparam"]
# DPA-3 with a charge and spin embedding, evaluated with each structure's (charge,
# multiplicity) but triclinic's, the default.
const CHARGE_SPIN_MODELS = ["dpa3_charge_spin"]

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
# and atomic parameters and its charge and multiplicity, if any (aparam reads as
# nap × natoms).
function fixture_reference(model, config)
    h5open(REFERENCES) do f
        g = f["models/$model/$config"]
        optional(key) = haskey(g, key) ? read(g[key]) : nothing
        (; energy=read(g["energy"]), forces=optional("force"), virial=optional("virial"),
           atom_energy=vec(read(g["atom_energy"])), atom_virial=optional("atom_virial"),
           fparam=optional("fparam"), aparam=optional("aparam"), charge_spin=optional("charge_spin"))
    end
end
