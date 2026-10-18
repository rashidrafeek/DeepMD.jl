# DeepPotential: a loaded model plus the machinery to evaluate it on a structure, exposed
# through `evaluate` and the AtomsCalculators interface.

# Candidate neighbors from the last rebuild, reused while no atom has moved more than
# skin / 2 and the cell is unchanged. Also, for the Molly extension, the energy of the
# structure whose forces Molly computed in step `step` (see `step_energy`).
mutable struct NeighborCache{T}
    candidates::Union{Nothing, Candidates}
    x_ref::Matrix{T}
    cell_ref::Union{Nothing, SMatrix{3, 3, T, 9}}
    rebuilds::Int
    step::Int
    step_structure::Any
    step_energy::T
    lock::ReentrantLock
end

NeighborCache{T}() where {T} =
    NeighborCache{T}(nothing, zeros(T, 3, 0), nothing, 0, 0, nothing, zero(T), ReentrantLock())

"""
    DeepPotential(path; precision=Float64, backend=nothing, skin=1.0)
    DeepPotential(model, ps, st; backend=nothing, skin=1.0)

A deepmd-kit energy model evaluated natively in Julia. `path` is a `.dp` model file or a
TensorFlow frozen model (`.pb`, compressed or not); convert PyTorch models with
`dp convert-backend`. Implements the AtomsCalculators interface, and
works as a general interaction in Molly through the package extension.

- `backend`: how forces are differentiated. `nothing` (the default) uses the package's
  hand-written derivatives; alternatively a DifferentiationInterface backend such as
  `AutoZygote()`, or `AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))`
  after loading Enzyme. Zygote currently fails on this package's code when Molly (through
  Distributions) is loaded on Julia 1.13, so keep the default with Molly.
- `skin` (Å): candidate neighbors are found within `rcut + skin` and reused until an atom
  moves more than `skin / 2` or the cell changes. Use 0 to search on every call.

Calls on one `DeepPotential` are serialized by a lock; use separate potentials to evaluate
structures concurrently.
"""
struct DeepPotential{M <: EnergyModel, P, S, B, T}
    model::M
    ps::P
    st::S
    backend::B
    skin::T
    cache::NeighborCache{T}
end

function DeepPotential(model::EnergyModel, ps, st; backend=nothing, skin::Real=1.0)
    T = eltype(first(first(ps.fitting.nets)).weight)
    skin >= 0 || throw(ArgumentError("skin must be nonnegative"))
    return DeepPotential(model, ps, st, backend, T(skin), NeighborCache{T}())
end

DeepPotential(path::AbstractString; precision::Type{<:AbstractFloat}=Float64, kwargs...) =
    DeepPotential(load_model(path; precision)...; kwargs...)

type_map(pot::DeepPotential) = pot.model.type_map
cutoff(pot::DeepPotential) = cutoff(pot.model)

function Base.show(io::IO, pot::DeepPotential)
    print(io, "DeepPotential(", nameof(typeof(pot.model.descriptor)), ", type_map=",
          type_map(pot), ", rcut=", cutoff(pot), ")")
end

same_cell(a, b) = a === nothing ? b === nothing : (b !== nothing && a == b)

# Remove whole-cell jumps (from wrapping) relative to the reference positions.
function unwrap(x::AbstractMatrix{T}, cell, x_ref::AbstractMatrix{T}) where {T}
    cell === nothing && return Matrix(x)
    C = SMatrix{3, 3, T}(cell)
    jumps = round.(C \ (x .- x_ref))
    return x .- C * jumps
end

# Positions consistent with the cached candidates, rebuilding them if needed.
function current_neighbors!(cache::NeighborCache{T}, x::AbstractMatrix, cell, rc, skin) where {T}
    xT = Matrix{T}(x)
    cellT = cell === nothing ? nothing : SMatrix{3, 3, T, 9}(cell)
    if cache.candidates !== nothing && size(cache.x_ref) == size(xT) && same_cell(cellT, cache.cell_ref)
        xu = unwrap(xT, cellT, cache.x_ref)
        maxdisp = maximum(sqrt.(sum(abs2, xu .- cache.x_ref; dims=1)); init=zero(T))
        maxdisp <= skin / 2 && return xu, cache.candidates
    end
    cache.candidates = find_candidates(xT, cellT, rc + skin)
    cache.x_ref = xT
    cache.cell_ref = cellT
    cache.rebuilds += 1
    return xT, cache.candidates
end

function prepare(pot::DeepPotential, x::AbstractMatrix, cell, types::AbstractVector{<:Integer})
    size(x, 1) == 3 || throw(DimensionMismatch("coordinates must be a 3 × natoms matrix"))
    length(types) == size(x, 2) || throw(DimensionMismatch("need one type per atom"))
    cell === nothing || size(cell) == (3, 3) || throw(DimensionMismatch("cell must be 3 × 3"))
    order = AtomOrder(types, ntypes(pot.model))
    specs = neighbor_specs(pot.model)
    nb = lock(pot.cache.lock) do
        xu, cand = current_neighbors!(pot.cache, x, cell, cutoff(pot), pot.skin)
        pad_neighbors(specs, xu, cell, cand, order)
    end
    # Empty slots of mixed-type neighbor lists take the type of the first atom, as in
    # deepmd-kit, where they point at atom 0 (DPA-1 uses their type embedding).
    neighbor_types = ifelse.(nb.mask .> 0, order.types[nb.index], types[1])
    ctx = (; mask=nb.mask, types=order.types, ranges=order.ranges, neighbor_types)
    return nb, order, ctx
end

"""
    evaluate(pot, coords, cell, types; forces=true, atomic=false)

Evaluate `pot` on one structure, in deepmd-kit's units (Å, eV):

- `coords`: 3 × natoms positions;
- `cell`: 3 × 3 matrix with the lattice vectors as columns, or `nothing` if nonperiodic;
- `types`: each atom's 1-based index into the model's type map.

Returns `(; energy, forces, virial)` with forces 3 × natoms and the virial
`W = Σ r ⊗ f` (3 × 3, not divided by the volume). With `atomic = true`, also
`atom_energy` and `atom_virial` (3 × 3 × natoms). With `forces = false`, only the
energies.
"""
function evaluate(pot::DeepPotential, x::AbstractMatrix, cell, types::AbstractVector{<:Integer};
                  forces::Bool=true, atomic::Bool=false)
    nb, order, ctx = prepare(pot, x, cell, types)
    (; model, ps, st) = pot
    if !forces
        e = atom_energies(model, nb.D, ctx, ps, st)
        energy = sum(e)
        return atomic ? (; energy, atom_energy=e[order.iperm]) : (; energy)
    end
    energy, G, e = energy_and_gradient(pot.backend, nb.D, model, ps, st, ctx)
    fv = forces_virial(G, nb, order; atomic)
    atomic || return (; energy, fv.forces, fv.virial)
    e === nothing && (e = atom_energies(model, nb.D, ctx, ps, st))
    return (; energy, fv.forces, fv.virial, atom_energy=e[order.iperm], fv.atom_virial)
end

# Per-atom energies without derivatives, on all threads for CPU arrays.
atom_energies(model, D::Array{<:CPUFloat, 3}, ctx, ps, st) =
    first(chunked_energies(model, D, ctx, ps, st; gradient=false))
atom_energies(model, D, ctx, ps, st) = atomic_energies(model, D, ctx, ps, st)

# Within a step, Molly asks for the energy of the structure whose forces it has just
# computed, for loggers and barostats. The Molly extension records that energy with the
# step number and reuses it for the same step and structure. Molly numbers the steps of a
# simulation from 1. Calls outside a simulation pass step 0, whose energy is never reused,
# so changes to the parameters or state between such calls take effect.
function remember_step_energy!(pot::DeepPotential, step::Integer, structure, energy)
    lock(pot.cache.lock) do
        pot.cache.step = step
        pot.cache.step_structure = step > 0 ? structure : nothing
        pot.cache.step_energy = energy
    end
end

function step_energy(pot::DeepPotential, step::Integer, structure)
    step > 0 || return nothing
    return lock(pot.cache.lock) do
        c = pot.cache
        c.step == step && isequal(c.step_structure, structure) ? c.step_energy : nothing
    end
end

# The total energy, its gradient with respect to D, and the per-atom energies, or nothing
# if the backend gives only the total. The default backend uses the hand-written
# derivatives for CPU arrays, which give the per-atom energies, and Zygote otherwise.
function energy_and_gradient(::Nothing, D::Array{<:CPUFloat, 3}, model, ps, st, ctx)
    e, G = chunked_energies(model, D, ctx, ps, st)
    return sum(e), G, e
end
energy_and_gradient(::Nothing, D, model, ps, st, ctx) =
    energy_and_gradient(AutoZygote(), D, model, ps, st, ctx)

function energy_and_gradient(backend, D, model, ps, st, ctx)
    energy, G = DI.value_and_gradient(total_energy, backend, D, DI.Constant(model), DI.Constant(ps),
                                      DI.Constant(st), DI.Constant(ctx))
    return energy, G, nothing
end

# Differentiating a closure lets Zygote skip the unused parameter gradients, which it
# would build for DifferentiationInterface's constant arguments.
function energy_and_gradient(::AutoZygote, D, model, ps, st, ctx)
    energy, back = Zygote.pullback(D -> total_energy(D, model, ps, st, ctx), D)
    return energy, only(back(one(energy))), nothing
end

# AtomsBase systems

function structure_arrays(sys::AbstractSystem, pot::DeepPotential)
    length(sys) > 0 || throw(ArgumentError("cannot evaluate an empty system"))
    pbc = AtomsBase.periodicity(sys)
    (all(pbc) || !any(pbc)) ||
        throw(ArgumentError("DeePMD supports only fully periodic or fully nonperiodic systems"))
    x = reduce(hcat, [ustrip.(u"Å", AtomsBase.position(sys, i)) for i in 1:length(sys)])
    cell = any(pbc) ? reduce(hcat, [ustrip.(u"Å", v) for v in AtomsBase.cell_vectors(sys)]) : nothing
    tm = type_map(pot)
    types = map(1:length(sys)) do i
        sym = string(AtomsBase.atomic_symbol(sys, i))
        t = findfirst(==(sym), tm)
        t === nothing && throw(ArgumentError("species $sym is not in the model's type map $tm"))
        t
    end
    return x, cell, types
end

evaluate(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    evaluate(pot, structure_arrays(sys, pot)...; kwargs...)

with_force_units(F) = [SVector{3}(F[:, i]) * u"eV/Å" for i in axes(F, 2)]

AtomsCalculators.energy_unit(::DeepPotential) = u"eV"
AtomsCalculators.length_unit(::DeepPotential) = u"Å"

AtomsCalculators.potential_energy(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    evaluate(sys, pot; forces=false).energy * u"eV"

AtomsCalculators.forces(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    with_force_units(evaluate(sys, pot).forces)

# Adds to `f`, as the AtomsCalculators interface (and Molly) expects.
function AtomsCalculators.forces!(f::AbstractVector, sys::AbstractSystem, pot::DeepPotential; kwargs...)
    length(f) == length(sys) || throw(DimensionMismatch("force buffer must have one entry per atom"))
    f .+= AtomsCalculators.forces(sys, pot; kwargs...)
    return f
end

AtomsCalculators.virial(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    SMatrix{3, 3}(evaluate(sys, pot).virial) * u"eV"

function AtomsCalculators.energy_forces(sys::AbstractSystem, pot::DeepPotential; kwargs...)
    r = evaluate(sys, pot)
    return (; energy=r.energy * u"eV", forces=with_force_units(r.forces))
end

function AtomsCalculators.energy_forces_virial(sys::AbstractSystem, pot::DeepPotential; kwargs...)
    r = evaluate(sys, pot)
    return (; energy=r.energy * u"eV", forces=with_force_units(r.forces),
            virial=SMatrix{3, 3}(r.virial) * u"eV")
end

for (Property, key, method) in ((AtomsCalculators.Energy, :energy, :potential_energy),
                                (AtomsCalculators.Forces, :forces, :forces),
                                (AtomsCalculators.Virial, :virial, :virial))
    @eval function AtomsCalculators.calculate(::$Property, sys::AbstractSystem, pot::DeepPotential,
                                              ps=nothing, st=nothing; kwargs...)
        return (; $key=AtomsCalculators.$method(sys, pot; kwargs...), state=nothing)
    end
end
