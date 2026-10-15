# Forces and virials from G = ∂E/∂D, the energy gradient with respect to the padded pair
# displacements D[:, k, i] = x[j] + shift - x[i] (j the neighbor in slot k of atom i).
#
# - force: atom i gains G[:, k, i] and its neighbor j loses it;
# - virial W = Σ r ⊗ f = -Σ D ⊗ G, the convention of Molly and AtomsCalculators;
# - per-atom virial: each pair's -D ⊗ G goes to the neighbor j, as in deepmd-kit.
#
# Note deepmd-kit writes virials the other way round, f ⊗ r: its arrays are transposes
# of these.

"""
    forces_virial(G, nb::PaddedNeighbors, order::AtomOrder; atomic=false)

Forces (3 × natoms, input atom order) and the virial (3 × 3) from the gradient `G`, plus
per-atom virials (3 × 3 × natoms) when `atomic`.
"""
function forces_virial(G::AbstractArray{T, 3}, nb::PaddedNeighbors, order::AtomOrder;
                       atomic::Bool=false) where {T}
    nnei, nat = size(nb.index)
    parts = map_chunks(nat) do atoms
        F = zeros(T, 3, nat)
        W = zeros(T, 3, 3)
        Wat = atomic ? zeros(T, 3, 3, nat) : nothing
        for s in atoms, k in 1:nnei
            iszero(nb.mask[k, s]) && continue
            j = nb.index[k, s]
            for a in 1:3
                F[a, s] += G[a, k, s]
                F[a, j] -= G[a, k, s]
            end
            for b in 1:3, a in 1:3
                w = -nb.D[a, k, s] * G[b, k, s]
                W[a, b] += w
                atomic && (Wat[a, b, j] += w)
            end
        end
        (F, W, Wat)
    end
    F = sum(p[1] for p in parts)
    W = sum(p[2] for p in parts)
    forces = F[:, order.iperm]
    atomic || return (; forces, virial=W)
    Wat = sum(p[3] for p in parts)
    return (; forces, virial=W, atom_virial=Wat[:, :, order.iperm])
end
