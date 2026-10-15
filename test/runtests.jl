using DeepMDMolly
using Random
using Test

include("helpers.jl")

@testset "DeepMDMolly" begin
    include("fixtures.jl")
    include("neighbors.jl")
    include("physics.jl")
    include("pullbacks.jl")
    include("atomsbase.jl")
    # Enzyme takes minutes to compile the gradient, so it runs only on request.
    get(ENV, "DEEPMDMOLLY_TEST_ENZYME", "false") == "true" && include("enzyme.jl")
end
