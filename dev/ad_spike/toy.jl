# A small se_e2_a-like energy model written over padded pair displacement vectors,
# the formulation planned for DeepMDMolly. It has no atom types; the spike only
# needs the same kinds of array operations as the real descriptor.

using Lux, NNlib, Random, LinearAlgebra

# Dense layer as plain array code, bypassing LuxLib's fused kernels and their
# custom AD rules. deepmd's layers (time step, residual) need a custom layer anyway.
struct PlainDense{F} <: Lux.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    activation::F
end
PlainDense(p::Pair, activation=identity) = PlainDense(first(p), last(p), activation)

Lux.initialparameters(rng::AbstractRNG, l::PlainDense) =
    (; weight=randn(rng, Float32, l.out_dims, l.in_dims) ./ sqrt(Float32(l.in_dims)),
       bias=randn(rng, Float32, l.out_dims))
(l::PlainDense)(x, ps, st) = (l.activation.(ps.weight * x .+ ps.bias), st)

# PLAIN_DENSE=1 switches the toy model to PlainDense.
const DenseLayer = get(ENV, "PLAIN_DENSE", "0") == "1" ? PlainDense : Dense

function toy_model(; neurons=(8, 16, 32), axis=4, fit=32)
    n1, n2, m = neurons
    L = DenseLayer
    embed = Chain(L(1 => n1, tanh), L(n1 => n2, tanh), L(n2 => m, tanh))
    fitting = Chain(L(m * axis => fit, tanh), L(fit => fit, tanh), L(fit => 1))
    return (; embed, fitting, axis, rcut=4.0, rcut_smth=0.5)
end

function toy_setup(rng, model)
    ps_e, st_e = Lux.setup(rng, model.embed)
    ps_f, st_f = Lux.setup(rng, model.fitting)
    return f64((; embed=ps_e, fitting=ps_f)), (; embed=st_e, fitting=st_f)
end

# deepmd's quintic switch: 1 below rs, 0 above rc, C2-continuous.
@inline function smooth(r, rs, rc)
    u = clamp((r - rs) / (rc - rs), zero(r), one(r))
    return u^3 * (-6u^2 + 15u - 10) + 1
end

"""
    toy_energy(model, ps, st, D, mask)

`D` is 3 × nnei × natoms (neighbor position minus center position, image shift
included) and `mask` is nnei × natoms with 1 for real neighbors and 0 for padding.
"""
function toy_energy(model, ps, st, D, mask)
    nnei, nat = size(mask)
    m3 = reshape(mask, 1, nnei, nat)
    # Padded slots have D = 0; give them r = 1 so the norm stays differentiable.
    r = sqrt.(sum(abs2, D; dims=1) .+ (1 .- m3))
    s = smooth.(r, model.rcut_smth, model.rcut) .* m3 ./ r
    R = vcat(s, s .* D ./ r)                                        # 4 × nnei × nat
    g, _ = model.embed(reshape(s, 1, :), ps.embed, st.embed)        # M × (nnei·nat)
    g = reshape(g, :, nnei, nat)
    T = batched_mul(g, permutedims(R, (2, 1, 3))) ./ nnei           # M × 4 × nat
    T2 = T[1:model.axis, :, :]
    Dm = batched_mul(T, permutedims(T2, (2, 1, 3)))                 # M × axis × nat
    e, _ = model.fitting(reshape(Dm, :, nat), ps.fitting, st.fitting)
    return sum(e)
end

function edge_vectors(x, nlist, shift)
    nnei, nat = size(nlist)
    xj = reshape(x[:, vec(nlist)], 3, nnei, nat)
    return xj .+ shift .- reshape(x, 3, 1, nat)
end

# Forces and virial from G = ∂E/∂D. Written without mutation so outer AD can
# differentiate through them. Padded slots point at the center atom with G = 0.
function forces_from_grad(G, nlist)
    nat = size(nlist, 2)
    center = dropdims(sum(G; dims=2); dims=2)
    neighbor = NNlib.scatter(+, reshape(G, 3, :), vec(nlist); dstsize=(3, nat))
    return center .- neighbor
end
virial_from_grad(G, D) = -reshape(D, 3, :) * transpose(reshape(G, 3, :))

"""
    random_system(rng; natoms, box, nnei, rcut)

Random periodic configuration with a padded neighbor list built by brute force
over the 27 nearest images. Padded entries point at the center atom.
"""
function random_system(rng; natoms=128, density=0.08, nnei=48, rcut=4.0, min_dist=0.9)
    box = (natoms / density)^(1 / 3)
    x = zeros(3, 0)
    while size(x, 2) < natoms
        p = rand(rng, 3) .* box
        ok = all(1:size(x, 2)) do j
            d = p .- x[:, j]
            norm(d .- box .* round.(d ./ box)) >= min_dist
        end
        ok && (x = hcat(x, p))
    end
    nlist = repeat(collect(1:natoms)', nnei, 1)
    shift = zeros(3, nnei, natoms)
    mask = zeros(nnei, natoms)
    for i in 1:natoms
        found = Tuple{Float64, Int, Vector{Float64}}[]
        for j in 1:natoms, a in -1:1, b in -1:1, c in -1:1
            sh = box .* [a, b, c]
            (i == j && iszero(sh)) && continue
            r = norm(x[:, j] .+ sh .- x[:, i])
            r < rcut && push!(found, (r, j, sh))
        end
        length(found) <= nnei || error("atom $i has $(length(found)) neighbors > nnei")
        sort!(found; by=first)
        for (k, (_, j, sh)) in enumerate(found)
            nlist[k, i] = j
            shift[:, k, i] = sh
            mask[k, i] = 1
        end
    end
    return (; x, nlist, shift, mask, box)
end
