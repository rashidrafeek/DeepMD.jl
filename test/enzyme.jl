# Forces through Enzyme instead of Zygote. Enzyme needs runtime activity for this code.

import Enzyme
using ADTypes: AutoEnzyme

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
