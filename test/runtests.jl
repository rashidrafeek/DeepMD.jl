using DeepMDMolly
using ADTypes: AutoEnzyme, AutoZygote
using Zygote   # loads the package's Zygote extension
using Random
using Test

include("helpers.jl")

@testset "DeepMDMolly" begin
    include("fixtures.jl")
    include("neighbors.jl")
    include("physics.jl")
    include("pullbacks.jl")
    include("training_gradients.jl")
    include("atomsbase.jl")
    include("tensorflow.jl")
    include("compressed.jl")
    include("econf.jl")
    include("threads.jl")
    # Last: loading Molly (through Distributions) breaks Zygote on this package's code,
    # which the tests above use.
    include("molly.jl")
end
