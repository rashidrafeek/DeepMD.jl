# Forces and virials from G = ∂E/∂D, the energy gradient with respect to the padded pair
# displacements D[:, k, i] = x[j] + shift - x[i] (j the neighbor in slot k of atom i).
#
# - force: atom i gains G[:, k, i] and its neighbor j loses it;
# - virial W = Σ r ⊗ f = -Σ D ⊗ G, the convention of Molly and AtomsCalculators;
# - per-atom virial: each pair's -D ⊗ G goes to the neighbor j, as in deepmd-kit. With
#   message passing, deepmd-kit's per-atom virials depend on which atom's energy each part
#   of the gradient belongs to (see forces_virial).
#
# Note deepmd-kit writes virials the other way round, f ⊗ r: its arrays are transposes
# of these.

"""
    forces_virial(G, nb::PaddedNeighbors, order::AtomOrder; atomic=false, owners=nothing)

Forces (3 × natoms, input atom order) and the virial (3 × 3) from the gradient `G`, plus
per-atom virials (3 × 3 × natoms) when `atomic`.

For models with message passing, an atom's energy `eᵢ` also depends on pairs of other
atoms, and deepmd-kit gives the atom at `r_b` the virial `-Σᵢ (r_b - rᵢ) ⊗ ∂eᵢ/∂r_b`.
`owners = (r, Gr)` supplies what that needs: the positions `r` (3 × natoms, model order,
wrapped into the cell as deepmd-kit does) and `Gr`, the gradients of `Σᵢ r[a, i] eᵢ` for
`a = 1:3`. A pair `(c, b)` then gives `-r_b ⊗ G + H` to `b` and `r_c ⊗ G - H` to `c`,
with `H[a, :]` the pair's entry of `Gr[a]`; without message passing, `H = r_c ⊗ G`.
"""
function forces_virial(G::AbstractArray{T, 3}, nb::PaddedNeighbors, order::AtomOrder;
                       atomic::Bool=false, owners=nothing) where {T}
    nat = size(nb.index, 2)
    # Each task accumulates into its own buffers. (Their names must differ from the
    # function's own variables, or the closure would share one variable across tasks.)
    parts = map_chunks(nat) do atoms
        Fc = zeros(T, 3, nat)
        Wc = zeros(T, 3, 3)
        Watc = atomic ? zeros(T, 3, 3, nat) : nothing
        accumulate_pairs!(Fc, Wc, owners === nothing ? Watc : nothing, G, nb.D, nb.index, nb.mask, atoms)
        atomic && owners !== nothing && accumulate_owner_virials!(Watc, G, owners..., nb.D, nb.index, nb.mask, atoms)
        (Fc, Wc, Watc)
    end
    forces = sum(p[1] for p in parts)[:, order.iperm]
    virial = sum(p[2] for p in parts)
    atomic || return (; forces, virial)
    return (; forces, virial, atom_virial=sum(p[3] for p in parts)[:, :, order.iperm])
end

function accumulate_pairs!(F::Matrix{T}, W::Matrix{T}, Wat::Union{Nothing, Array{T, 3}},
                           G::AbstractArray{T, 3}, D::Array{T, 3}, index::Matrix{Int},
                           mask::Matrix{T}, atoms) where {T}
    @inbounds for s in atoms, k in axes(index, 1)
        iszero(mask[k, s]) && continue
        j = index[k, s]
        for a in 1:3
            F[a, s] += G[a, k, s]
            F[a, j] -= G[a, k, s]
        end
        for b in 1:3, a in 1:3
            w = -D[a, k, s] * G[b, k, s]
            W[a, b] += w
            Wat === nothing || (Wat[a, b, j] += w)
        end
    end
    return F
end

function accumulate_owner_virials!(Wat::Array{T, 3}, G::AbstractArray{T, 3}, r::Matrix{T}, Gr, D::Array{T, 3},
                                   index::Matrix{Int}, mask::Matrix{T}, atoms) where {T}
    @inbounds for s in atoms, k in axes(index, 1)
        iszero(mask[k, s]) && continue
        j = index[k, s]
        for b in 1:3, a in 1:3
            h = Gr[a][b, k, s]
            rc = r[a, s]
            Wat[a, b, j] += h - (rc + D[a, k, s]) * G[b, k, s]
            Wat[a, b, s] += rc * G[b, k, s] - h
        end
    end
    return Wat
end
