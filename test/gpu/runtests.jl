# GPU tests, run on a machine with an NVIDIA GPU (not in CI):
#
#     julia --project=test/gpu test/gpu/runtests.jl
#
# Every fixture and TensorFlow model on the GPU in double precision against deepmd-kit's
# references, as on the CPU, and the fixture models in single precision.
using CUDA
using DeepMDMolly
using Test

include(joinpath(@__DIR__, "..", "helpers.jl"))

CUDA.functional() || error("CUDA is not functional on this machine")
CUDA.allowscalar(false)
@info "GPU tests on $(CUDA.name(CUDA.device()))"

# The keyword arguments of an evaluation: the reference's parameters, for the models that take them.
function call_parameters(name, ref)
    name in PARAMETER_MODELS && return (; ref.fparam, ref.aparam)
    name in CHARGE_SPIN_MODELS && return (; ref.charge_spin)
    return (;)
end

const GPU_MODELS = [SUPPORTED_MODELS; PARAMETER_MODELS; CHARGE_SPIN_MODELS]

@testset "GPU" begin
    @testset "double precision: $name" for name in GPU_MODELS
        pot = DeepPotential(model_path(name); device=CuArray)
        @testset "$config" for config in fixture_configs()
            (; x, cell, types) = fixture_config(config)
            ref = fixture_reference(name, config)
            kw = call_parameters(name, ref)
            r = evaluate(pot, x, cell, types; atomic=true, kw...)
            @test r.energy ≈ ref.energy atol = 1e-9
            @test r.forces ≈ ref.forces atol = 1e-9
            @test r.virial ≈ ref.virial atol = 1e-9
            @test r.atom_energy ≈ ref.atom_energy atol = 1e-9
            @test r.atom_virial ≈ ref.atom_virial atol = 1e-9
            @test evaluate(pot, x, cell, types; forces=false, kw...).energy ≈ ref.energy atol = 1e-9
        end
    end

    # TensorFlow models, including compressed ones, whose table lookups run on the CPU.
    @testset "TensorFlow: $name" for name in TF_MODELS
        pot = DeepPotential(tf_model_path(name); device=CuArray)
        tol = startswith(name, "se_atten") ? 1e-9 : 1e-10
        @testset "$config" for config in tf_configs()
            (; x, cell, types) = tf_config(config)
            ref = tf_reference(name, config)
            r = evaluate(pot, x, cell, types; atomic=true, ref.fparam, ref.aparam)
            @test r.energy ≈ ref.energy atol = 10tol
            @test r.forces ≈ ref.forces atol = 10tol
            @test r.virial ≈ ref.virial atol = 10tol
            @test r.atom_energy ≈ ref.atom_energy atol = 10tol
            # As on the CPU, DP+ZBL's per-atom virials differ from TensorFlow's split.
            endswith(name, "_zbl") || @test r.atom_virial ≈ ref.atom_virial atol = 10tol
        end
    end

    # Single precision against the double-precision references, as in the CPU tests.
    @testset "single precision: $name" for name in GPU_MODELS
        pot = DeepPotential(model_path(name); precision=Float32, device=CuArray)
        tol = startswith(name, "dpa2") ? 3e-3 : 1e-4
        @testset "$config" for config in fixture_configs()
            (; x, cell, types) = fixture_config(config)
            ref = fixture_reference(name, config)
            r = evaluate(pot, x, cell, types; call_parameters(name, ref)...)
            @test r.energy isa Float32
            @test r.energy ≈ ref.energy atol = tol * max(1, abs(ref.energy))
            @test maxdiff(r.forces, ref.forces) <= tol * max(1, maximum(abs, ref.forces; init=0))
            @test maxdiff(r.virial, ref.virial) <= tol * max(1, maximum(abs, ref.virial))
        end
    end
end
