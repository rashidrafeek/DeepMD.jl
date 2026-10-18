# Forces through Enzyme instead of Zygote. Enzyme takes minutes to install and compile, so
# it is not a test dependency: run these tests separately, in a temporary environment,
# with
#
#     julia test/enzyme.jl

import Pkg
Pkg.activate(; temp=true)
Pkg.develop(path=dirname(@__DIR__))
Pkg.add([Pkg.PackageSpec(name="Enzyme", version="0.13"), Pkg.PackageSpec(name="ADTypes"),
         Pkg.PackageSpec(name="HDF5")])

using DeepMDMolly
using ADTypes: AutoEnzyme
using Test
import Enzyme

include("helpers.jl")

# Enzyme needs runtime activity for this code.
@testset "Enzyme backend" begin
    backend = AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))
    pot = DeepPotential(model_path("se_e2_a"); backend)
    (; x, cell, types) = fixture_config("triclinic")
    ref = fixture_reference("se_e2_a", "triclinic")
    r = evaluate(pot, x, cell, types)
    @test pot.backend isa AutoEnzyme
    @test r.energy ≈ ref.energy atol = 1e-10
    @test r.forces ≈ ref.forces atol = 1e-10
    @test r.virial ≈ ref.virial atol = 1e-10
end
