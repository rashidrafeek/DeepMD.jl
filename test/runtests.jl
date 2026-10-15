using DeepMDMolly
using ADTypes: AutoZygote
using Random
using Test

include("helpers.jl")

@testset "DeepMDMolly" begin
    include("fixtures.jl")
    include("neighbors.jl")
    include("physics.jl")
    include("pullbacks.jl")
    include("atomsbase.jl")
    include("tensorflow.jl")
    include("threads.jl")
    # Enzyme takes minutes to compile the gradient, so it runs only on request.
    get(ENV, "DEEPMDMOLLY_TEST_ENZYME", "false") == "true" && include("enzyme.jl")
    # Last: loading Molly (through Distributions) breaks Zygote on this package's code,
    # which the tests above use.
    include("molly.jl")
end
