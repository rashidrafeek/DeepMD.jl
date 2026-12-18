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
            r = evaluate(x, cell, types, pot; atomic=true, kw...)
            @test r.energy ≈ ref.energy atol = 1e-9
            @test r.forces ≈ ref.forces atol = 1e-9
            @test r.virial ≈ ref.virial atol = 1e-9
            @test r.atom_energy ≈ ref.atom_energy atol = 1e-9
            @test r.atom_virial ≈ ref.atom_virial atol = 1e-9
            @test evaluate(x, cell, types, pot; forces=false, kw...).energy ≈ ref.energy atol = 1e-9
        end
    end

    # TensorFlow models, including compressed ones, whose table lookups run on the CPU.
    @testset "TensorFlow: $name" for name in TF_MODELS
        pot = DeepPotential(tf_model_path(name); device=CuArray)
        tol = startswith(name, "se_atten") ? 1e-9 : 1e-10
        @testset "$config" for config in tf_configs()
            (; x, cell, types) = tf_config(config)
            ref = tf_reference(name, config)
            r = evaluate(x, cell, types, pot; atomic=true, ref.fparam, ref.aparam)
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
        # The dpa2 fixture models are ill-conditioned (see test/fixtures.jl): rounding the
        # coordinates of dense_overflow to single precision alone moves its forces by 3e-3
        # of their scale, and the GPU's summation order adds about 1% to that.
        tol = startswith(name, "dpa2") ? 4e-3 : 1e-4
        @testset "$config" for config in fixture_configs()
            (; x, cell, types) = fixture_config(config)
            ref = fixture_reference(name, config)
            r = evaluate(x, cell, types, pot; call_parameters(name, ref)...)
            @test r.energy isa Float32
            @test r.energy ≈ ref.energy atol = tol * max(1, abs(ref.energy))
            @test maxdiff(r.forces, ref.forces) <= tol * max(1, maximum(abs, ref.forces; init=0))
            @test maxdiff(r.virial, ref.virial) <= tol * max(1, maximum(abs, ref.virial))
        end
    end

    # Overflow and underflow cases of the CPU tests (physics.jl), in single precision.
    @testset "single precision: extreme switch parameters" begin
        x, types = [0.0 0.9; 0 0; 0 0], [1, 2]
        zbl = read_dp(model_path("dpa1_zbl"))
        zbl["model"]["smin_alpha"] = 0.001
        cpu = evaluate(x, nothing, types, DeepPotential(zbl; precision=Float32))
        gpu = evaluate(x, nothing, types, DeepPotential(zbl; precision=Float32, device=CuArray))
        @test abs(cpu.forces[1, 1]) > 1
        @test gpu.forces ≈ cpu.forces rtol = 1e-5
        dpa3 = read_dp(model_path("dpa3"))
        dpa3["model"]["descriptor"]["repflow_args"]["use_exp_switch"] = true
        for r in (0.52, 2.8)
            y = [0.0 r; 0 0; 0 0]
            cpu = evaluate(y, nothing, types, DeepPotential(dpa3; precision=Float32))
            gpu = evaluate(y, nothing, types, DeepPotential(dpa3; precision=Float32, device=CuArray))
            @test all(isfinite, gpu.forces) && all(isfinite, gpu.virial)
            @test gpu.energy ≈ cpu.energy rtol = 1e-5
            @test gpu.forces ≈ cpu.forces rtol = 1e-4 atol = 1e-6
        end
        @test_throws "coincide" evaluate(zeros(3, 2), nothing, types, DeepPotential(model_path("se_e2_a"); device=CuArray))
    end
end
