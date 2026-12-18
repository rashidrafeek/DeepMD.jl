"""
    DeepMDMolly

A native Julia implementation of deepmd-kit (DeePMD) energy models, loaded from
deepmd-kit's `.dp` files or TensorFlow frozen models (`.pb`) and usable from
AtomsCalculators and Molly.
"""
module DeepMDMolly

using LinearAlgebra: Adjoint, BLAS, Transpose, cross, det, dot, mul!, norm
using Random: AbstractRNG, Xoshiro
using StaticArrays: SMatrix, SVector
using Unitful: @u_str, ustrip
import Unitful
using AtomsBase: AbstractSystem
import AtomsBase
import AtomsCalculators
import ChainRulesCore
import DifferentiationInterface as DI
import ForwardDiff
using ADTypes: AutoZygote
import HDF5
import JSON
import LuxCore
import NNlib
import PrecompileTools
import Preferences
using NNlib: batched_mul, batched_transpose

export DeepPotential, load_model, evaluate, read_dp, read_pb, write_dp, compress
# Public but not exported: their names are common in other packages.
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Meta.parse("public type_map, cutoff, neighbor_rebuilds"))
end

include("io/dpfile.jl")
include("io/tfgraph.jl")
include("device.jl")
include("workspace.jl")
include("nn/activations.jl")
include("nn/dual.jl")
include("nn/layers.jl")
include("nn/tabulated.jl")
include("nn/econf.jl")
include("envmat.jl")
include("neighbors.jl")
include("descriptors/se_e2_a.jl")
include("descriptors/se_e2_r.jl")
include("descriptors/se_e3.jl")
include("descriptors/dpa1.jl")
include("descriptors/se_e3_tebd.jl")
include("descriptors/repformers.jl")
include("descriptors/dpa2.jl")
include("descriptors/repflows.jl")
include("descriptors/dpa3.jl")
include("descriptors/hybrid.jl")
include("fitting/energy.jl")
include("model.jl")
include("compress.jl")
include("linear.jl")
include("forces.jl")
include("calculator.jl")
include("training_interface.jl")
include("precompile.jl")

end
