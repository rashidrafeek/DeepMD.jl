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
    DeepPotential(path; precision=Float64, device=nothing, backend=nothing, skin=1.0, fparam=nothing,
                  aparam=nothing, charge_spin=nothing)
    DeepPotential(model, ps, st; device=nothing, backend=nothing, skin=1.0, fparam=nothing, aparam=nothing,
                  charge_spin=nothing)

A deepmd-kit energy model evaluated natively in Julia. `path` is a `.dp` model file or a
TensorFlow frozen model (`.pb`, compressed or not); convert PyTorch models with
`dp convert-backend`. Implements the AtomsCalculators interface, and
works as a general interaction in Molly through the package extension.

- `device`: where the model runs, given as a function that moves a CPU array to the
  device with its element type, such as `CuArray` after `using CUDA`; `nothing` for the
  CPU. The neighbor list and the sums giving forces and virials stay on the CPU. Use
  `precision=Float32` on consumer GPUs, which are slow in double precision.
- `backend`: how forces are differentiated. `nothing` (the default) uses the package's
  hand-written derivatives; alternatively a DifferentiationInterface backend such as
  `AutoZygote()`, or `AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))`
  after loading Enzyme. Zygote currently fails on this package's code when Molly (through
  Distributions) is loaded on Julia 1.13, so keep the default with Molly.
- `skin` (Å): candidate neighbors are found within `rcut + skin` and reused until an atom
  moves more than `skin / 2` or the cell changes. Use 0 to search on every call.
- `fparam`, `aparam`, `charge_spin`: the frame and atomic parameters, and the total charge
  and spin multiplicity, for models that take them (see [`evaluate`](@ref)), used when a
  call does not give its own, as in Molly simulations.

Calls on one `DeepPotential` are serialized by a lock; use separate potentials to evaluate
structures concurrently.
"""
struct DeepPotential{M <: AbstractEnergyModel, P, S, Dev, B, T}
    model::M
    ps::P
    st::S
    device::Dev
    backend::B
    skin::T
    fparam::Any
    aparam::Any
    charge_spin::Any
    cache::NeighborCache{T}
end

function DeepPotential(model::AbstractEnergyModel, ps, st; device=nothing, backend=nothing, skin::Real=1.0,
                       fparam=nothing, aparam=nothing, charge_spin=nothing)
    T = float_type(model, ps)
    skin >= 0 || throw(ArgumentError("skin must be nonnegative"))
    return DeepPotential(model, to_device(device, ps), to_device(device, st), device, backend, T(skin), fparam,
                         aparam, charge_spin, NeighborCache{T}())
end

DeepPotential(path::AbstractString; precision::Type{<:AbstractFloat}=Float64, kwargs...) =
    DeepPotential(load_model(path; precision)...; kwargs...)

type_map(pot::DeepPotential) = pot.model.type_map
cutoff(pot::DeepPotential) = cutoff(pot.model)

# Universal models' type maps (all 118 elements) are shortened to their ends.
function Base.show(io::IO, pot::DeepPotential)
    tm = type_map(pot)
    types = length(tm) <= 10 ? repr(tm) :
            "[" * join(repr.(tm[1:3]), ", ") * ", …, " * repr(tm[end]) * "] ($(length(tm)) types)"
    print(io, "DeepPotential(", model_name(pot.model), ", type_map=", types, ", rcut=", cutoff(pot), ")")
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

function prepare(pot::DeepPotential, x::AbstractMatrix, cell, types::AbstractVector{<:Integer};
                 fparam=pot.fparam, aparam=pot.aparam, charge_spin=pot.charge_spin)
    size(x, 1) == 3 || throw(DimensionMismatch("coordinates must be a 3 × natoms matrix"))
    length(types) == size(x, 2) || throw(DimensionMismatch("need one type per atom"))
    cell === nothing || size(cell) == (3, 3) || throw(DimensionMismatch("cell must be 3 × 3"))
    order = AtomOrder(types, ntypes(pot.model))
    fp, ap = parameter_inputs(parameter_fitting(pot.model), fparam, aparam, order)
    cs = charge_spin_input(charge_spin_embedding(pot.model), charge_spin)
    specs = neighbor_specs(pot.model)
    nb = lock(pot.cache.lock) do
        xu, cand = current_neighbors!(pot.cache, x, cell, cutoff(pot), pot.skin)
        exclude_pairs!(pad_neighbors(specs, xu, cell, cand, order), order, pot.model.pair_excluded)
    end
    # Empty slots of mixed-type neighbor lists take the type of the first atom, as in
    # deepmd-kit, where they point at atom 0 (DPA-1 uses their type embedding).
    neighbor_types = ifelse.(nb.mask .> 0, order.types[nb.index], types[1])
    ctx = (; mask=nb.mask, types=order.types, ranges=order.ranges, neighbor_types, padding_type=types[1],
           index=nb.index, fparam=fp, aparam=ap, charge_spin=cs)
    return nb, order, ctx
end

# The frame parameters (a vector, or nothing for the model's default) and the atomic
# parameters (a matrix with a column per atom, in model order), checked against what the
# fitting takes. `aparam` may also be a vector, deepmd-kit's flattened natoms × nap array.
function parameter_inputs(::Nothing, fparam, aparam, order::AtomOrder)
    fparam === nothing || throw(ArgumentError("the model takes no frame parameters"))
    aparam === nothing || throw(ArgumentError("the model takes no atomic parameters"))
    return nothing, nothing
end

function parameter_inputs(f::EnergyFitting, fparam, aparam, order::AtomOrder)
    nat = length(order.perm)
    fp = nothing
    if f.numb_fparam > 0
        fparam === nothing && f.default_fparam === nothing &&
            throw(ArgumentError("the model takes $(f.numb_fparam) frame parameters; pass fparam"))
        fparam === nothing || (fp = vec(collect(fparam)))
        fp === nothing || length(fp) == f.numb_fparam ||
            throw(DimensionMismatch("the model takes $(f.numb_fparam) frame parameters, not $(length(fp))"))
    elseif fparam !== nothing
        throw(ArgumentError("the model takes no frame parameters"))
    end
    ap = nothing
    if input_aparam(f) > 0
        aparam === nothing && throw(ArgumentError("the model takes $(f.numb_aparam) atomic parameters per atom; pass aparam"))
        length(aparam) == f.numb_aparam * nat ||
            throw(DimensionMismatch("the model takes $(f.numb_aparam) atomic parameters for each of $nat atoms, " *
                                    "not $(length(aparam)) values"))
        ap = reshape(collect(aparam), f.numb_aparam, nat)[:, order.perm]
    elseif aparam !== nothing && f.numb_aparam == 0
        throw(ArgumentError("the model takes no atomic parameters"))
    end
    return fp, ap
end

"""
    evaluate(pot, coords, cell, types; forces=true, atomic=false, fparam=pot.fparam, aparam=pot.aparam,
             charge_spin=pot.charge_spin)

Evaluate `pot` on one structure, in deepmd-kit's units (Å, eV):

- `coords`: 3 × natoms positions;
- `cell`: 3 × 3 matrix with the lattice vectors as columns, or `nothing` if nonperiodic;
- `types`: each atom's 1-based index into the model's type map;
- `fparam`: for models with frame parameters, their values (a vector), or `nothing` for
  the model's `default_fparam`;
- `aparam`: for models with atomic parameters, a matrix with `numb_aparam` rows and one
  column per atom (or a vector, for one parameter per atom);
- `charge_spin`: for models with a charge and spin embedding (DPA-3's `add_chg_spin_ebd`),
  the structure's total charge and spin multiplicity, two integers such as `(0, 1)`, or
  `nothing` for the model's `default_chg_spin`.

Returns `(; energy, forces, virial)` with forces 3 × natoms and the virial
`W = Σ r ⊗ f` (3 × 3, not divided by the volume). With `atomic = true`, also
`atom_energy` and `atom_virial` (3 × 3 × natoms). With `forces = false`, only the
energies.
"""
function evaluate(pot::DeepPotential, x::AbstractMatrix, cell, types::AbstractVector{<:Integer};
                  forces::Bool=true, atomic::Bool=false, fparam=pot.fparam, aparam=pot.aparam,
                  charge_spin=pot.charge_spin)
    nb, order, ctx = prepare(pot, x, cell, types; fparam, aparam, charge_spin)
    (; model, ps, st, device) = pot
    D, dctx = to_device(device, nb.D), to_device(device, ctx)
    if !forces
        e = host(atom_energies(model, D, dctx, ps, st))
        energy = sum(e)
        return atomic ? (; energy, atom_energy=e[order.iperm]) : (; energy)
    end
    energy, G, e = energy_and_gradient(pot.backend, D, model, ps, st, dctx)
    G, e = host(G), host(e)
    owners = nothing
    if atomic && message_passing(model)
        r = Matrix{eltype(nb.D)}(wrapped_positions(x, cell)[:, order.perm])
        Gr = weighted_gradients(pot.backend, D, model, ps, st, dctx, [to_device(device, r[a, :]) for a in 1:3])
        owners = (r, map(host, Gr))
    end
    fv = forces_virial(G, nb, order; atomic, owners)
    atomic || return (; energy, fv.forces, fv.virial)
    e === nothing && (e = host(atom_energies(model, D, dctx, ps, st)))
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
# On devices, the hand-written derivative where the model has one.
function energy_and_gradient(::Nothing, D, model, ps, st, ctx)
    on_device(D) && device_pullback(model) || return energy_and_gradient(AutoZygote(), D, model, ps, st, ctx)
    e, G = chunked_energies(model, D, ctx, ps, st)
    return sum(e), G, e
end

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

# Gradients with respect to D of Σᵢ w[i] eᵢ, for each weight vector w (model order).
function weighted_gradients(::Nothing, D::Array{T, 3}, model, ps, st, ctx, weights) where {T <: CPUFloat}
    _, back = model_pullback(model, D, ctx, ps, st)
    return [back(Vector{T}(w)) for w in weights]
end
function weighted_gradients(::Nothing, D, model, ps, st, ctx, weights)
    on_device(D) && device_pullback(model) || return weighted_gradients(AutoZygote(), D, model, ps, st, ctx, weights)
    _, back = model_pullback(model, D, ctx, ps, st)
    return [back(w) for w in weights]
end

function weighted_gradients(backend, D, model, ps, st, ctx, weights)
    return [DI.gradient(weighted_energy, backend, D, DI.Constant(model), DI.Constant(ps), DI.Constant(st),
                        DI.Constant(ctx), DI.Constant(w)) for w in weights]
end

function weighted_gradients(::AutoZygote, D, model, ps, st, ctx, weights)
    _, back = Zygote.pullback(D -> atomic_energies(model, D, ctx, ps, st), D)
    return [only(back(w)) for w in weights]
end

weighted_energy(D, model, ps, st, ctx, w) = sum(w .* atomic_energies(model, D, ctx, ps, st))

# Positions wrapped into the cell as deepmd-kit wraps them (fractional coordinates modulo 1).
function wrapped_positions(x::AbstractMatrix, cell)
    xT = Matrix{float(eltype(x))}(x)
    cell === nothing && return xT
    C = Matrix{eltype(xT)}(cell)
    return C * mod.(C \ xT, 1)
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

# The frame and atomic parameters and the charge and spin of a call (keywords fparam,
# aparam and charge_spin), or the potential's.
call_params(pot::DeepPotential, kwargs) =
    (; fparam=get(kwargs, :fparam, pot.fparam), aparam=get(kwargs, :aparam, pot.aparam),
       charge_spin=get(kwargs, :charge_spin, pot.charge_spin))

AtomsCalculators.potential_energy(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    evaluate(sys, pot; forces=false, call_params(pot, kwargs)...).energy * u"eV"

AtomsCalculators.forces(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    with_force_units(evaluate(sys, pot; call_params(pot, kwargs)...).forces)

# Adds to `f`, as the AtomsCalculators interface (and Molly) expects.
function AtomsCalculators.forces!(f::AbstractVector, sys::AbstractSystem, pot::DeepPotential; kwargs...)
    length(f) == length(sys) || throw(DimensionMismatch("force buffer must have one entry per atom"))
    f .+= AtomsCalculators.forces(sys, pot; kwargs...)
    return f
end

AtomsCalculators.virial(sys::AbstractSystem, pot::DeepPotential; kwargs...) =
    SMatrix{3, 3}(evaluate(sys, pot; call_params(pot, kwargs)...).virial) * u"eV"

function AtomsCalculators.energy_forces(sys::AbstractSystem, pot::DeepPotential; kwargs...)
    r = evaluate(sys, pot; call_params(pot, kwargs)...)
    return (; energy=r.energy * u"eV", forces=with_force_units(r.forces))
end

function AtomsCalculators.energy_forces_virial(sys::AbstractSystem, pot::DeepPotential; kwargs...)
    r = evaluate(sys, pot; call_params(pot, kwargs)...)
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
