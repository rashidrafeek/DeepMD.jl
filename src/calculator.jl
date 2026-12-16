# DeepPotential: a loaded model plus the machinery to evaluate it on a structure, exposed
# through `evaluate` and the AtomsCalculators interface.

# Candidate neighbors from the last rebuild, reused while no atom has moved more than
# skin / 2 and the cell is unchanged. Positions and cells are kept in Float64 whatever the
# model's precision, so that displacements stay accurate far from the origin.
mutable struct NeighborCache
    candidates::Union{Nothing, Candidates}
    x_ref::Matrix{Float64}
    cell_ref::Union{Nothing, SMatrix{3, 3, Float64, 9}}
    rebuilds::Int
    lock::ReentrantLock
end

NeighborCache() = NeighborCache(nothing, zeros(3, 0), nothing, 0, ReentrantLock())

# For the Molly extension, the energy of the structure whose forces Molly computed in step
# `step` (see `step_energy`).
mutable struct StepEnergy
    step::Int
    structure::Any
    energy::Float64
    lock::ReentrantLock
end

StepEnergy() = StepEnergy(0, nothing, 0.0, ReentrantLock())

# What a model takes besides the structure, as given by the caller (checked in `prepare`):
# frame parameters, atomic parameters, and the total charge and spin multiplicity, each
# `nothing` if not given.
struct ModelInputs
    fparam::Any
    aparam::Any
    charge_spin::Any
end

"""
    DeepPotential(path; precision=Float64, device=nothing, backend=nothing, skin=1.0, species=nothing,
                  fparam=nothing, aparam=nothing, charge_spin=nothing)
    DeepPotential(model, ps, st; device=nothing, backend=nothing, skin=1.0, species=nothing,
                  fparam=nothing, aparam=nothing, charge_spin=nothing)

A deepmd-kit energy model evaluated natively in Julia. `path` is a `.dp` model file or a
TensorFlow frozen model (`.pb`, compressed or not), or instead a model tree such as
[`compress`](@ref) returns; convert PyTorch models with `dp convert-backend`. Implements
the AtomsCalculators interface, and works as a general interaction in Molly through the
package extension.

- `device`: where the model runs, given as a function that moves a CPU array to the
  device with its element type, such as `CuArray` after `using CUDA`; `nothing` for the
  CPU. The neighbor list and the sums giving forces and virials stay on the CPU. Use
  `precision=Float32` on consumer GPUs, which are slow in double precision.
- `backend`: how forces are differentiated. `nothing` (the default) uses the package's
  hand-written derivatives; alternatively a DifferentiationInterface backend such as
  `AutoZygote()` after loading Zygote, or
  `AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))` after loading Enzyme.
  Zygote currently fails on this package's code when Molly (through Distributions) is
  loaded on Julia 1.13, so keep the default with Molly.
- `skin` (Å): candidate neighbors are found within `rcut + skin` and reused until an atom
  moves more than `skin / 2` or the cell changes. Use 0 to search on every call.
- `species`: how the atoms of AtomsBase and Molly systems map to the model's type map,
  for names that are not entries of it, as a dictionary from names (symbols or strings) to
  entries: for example `Dict(:D => "H")`. AtomsBase atoms are looked up by their
  `atom_name` (such as `:OW` for `ChemicalSpecies(:O; atom_name=:OW)`), then by their
  symbol (`:D` for deuterium), then by their element; Molly atoms by `atoms_data` elements.
  Each name is matched as given unless the dictionary maps it.
- `fparam`, `aparam`, `charge_spin`: the frame and atomic parameters, and the total charge
  and spin multiplicity, for models that take them (see [`evaluate`](@ref)), used when a
  call does not give its own, as in Molly simulations. For AtomsBase systems with the
  properties `:charge` and `:multiplicity`, those come before `charge_spin`.

Calls on one `DeepPotential` from several tasks are safe: only the update of its cached
neighbor candidates is serialized, and the models run concurrently. The candidates are
those of the last structure evaluated, so concurrent calls on different structures rebuild
them each time; give each structure its own potential to keep their candidates.

On the CPU with several Julia threads, an evaluation sets BLAS to one thread (its chunks
run in parallel instead) and restores the previous count when the last concurrent
evaluation finishes. Other code running at the same time sees BLAS on one thread.
"""
struct DeepPotential{M <: AbstractEnergyModel, P, S, Dev, B, T}
    model::M
    ps::P
    st::S
    device::Dev
    backend::B
    skin::T
    species::Dict{Symbol, String}
    inputs::ModelInputs
    cache::NeighborCache
    step_energy::StepEnergy
end

function DeepPotential(model::AbstractEnergyModel, ps, st; device=nothing, backend=nothing, skin::Real=1.0,
                       species=nothing, fparam=nothing, aparam=nothing, charge_spin=nothing)
    T = float_type(model, ps)
    skin >= 0 || throw(ArgumentError("skin must be nonnegative"))
    check_backend(backend)
    names = Dict{Symbol, String}(Symbol(k) => String(v) for (k, v) in something(species, ()))
    for (k, v) in names
        v in model.type_map || throw(ArgumentError("species maps $k to \"$v\", which is not in the type map"))
    end
    return DeepPotential(model, to_device(device, ps), to_device(device, st), device, backend, T(skin), names,
                         ModelInputs(fparam, aparam, charge_spin), NeighborCache(), StepEnergy())
end

DeepPotential(path_or_tree::Union{AbstractString, AbstractDict}; precision::Type{<:AbstractFloat}=Float64,
              kwargs...) =
    DeepPotential(load_model(path_or_tree; precision)...; kwargs...)

# A DifferentiationInterface backend works once its package is loaded.
check_backend(::Nothing) = nothing
function check_backend(backend)
    DI.check_available(backend) && return nothing
    name = replace(string(nameof(typeof(backend))), r"^Auto" => "")
    throw(ArgumentError("backend $(nameof(typeof(backend))) needs its package loaded: run `using $name` first"))
end

"""
    type_map(pot)

The model's type map: the name of each atom type, indexed by the types `evaluate` takes.
"""
type_map(pot::DeepPotential) = pot.model.type_map

"""
    cutoff(pot)

The model's cutoff radius in Å (the largest, for models with several neighbor lists).
"""
cutoff(pot::DeepPotential) = cutoff(pot.model)

"""
    neighbor_rebuilds(pot)

How many times `pot` has searched for candidate neighbors, which it reuses between calls
until atoms move more than `skin / 2` or the cell changes.
"""
neighbor_rebuilds(pot::DeepPotential) = pot.cache.rebuilds

float_type(::DeepPotential{M, P, S, Dev, B, T}) where {M, P, S, Dev, B, T} = T

# The 1-based type of an atom known by `names`, most specific first, or nothing.
function model_type(pot::DeepPotential, names)
    for name in names
        t = findfirst(==(get(pot.species, Symbol(name), String(Symbol(name)))), type_map(pot))
        t === nothing || return t
    end
    return nothing
end

# Universal models' type maps (all 118 elements) are shortened to their ends.
function Base.show(io::IO, pot::DeepPotential)
    tm = type_map(pot)
    types = length(tm) <= 10 ? repr(tm) :
            "[" * join(repr.(tm[1:3]), ", ") * ", …, " * repr(tm[end]) * "] ($(length(tm)) types)"
    print(io, "DeepPotential(", model_name(pot.model), ", type_map=", types, ", rcut=", cutoff(pot), ")")
end

same_cell(a, b) = a === nothing ? b === nothing : (b !== nothing && a == b)

# Remove whole-cell jumps (from wrapping) relative to the reference positions.
function unwrap(x::Matrix{Float64}, cell, x_ref::Matrix{Float64})
    cell === nothing && return x
    jumps = round.(cell \ (x .- x_ref))
    return x .- cell * jumps
end

# Positions consistent with the cached candidates (Float64), rebuilding them if needed.
function current_neighbors!(cache::NeighborCache, x::AbstractMatrix, cell, rc, skin)
    x64 = Matrix{Float64}(x)
    cell64 = cell === nothing ? nothing : SMatrix{3, 3, Float64, 9}(cell)
    if cache.candidates !== nothing && size(cache.x_ref) == size(x64) && same_cell(cell64, cache.cell_ref)
        xu = unwrap(x64, cell64, cache.x_ref)
        maxdisp = maximum(sqrt.(sum(abs2, xu .- cache.x_ref; dims=1)); init=0.0)
        maxdisp <= skin / 2 && return xu, cache.candidates
    end
    cache.candidates = find_candidates(x64, cell64, rc + skin)
    cache.x_ref = x64
    cache.cell_ref = cell64
    cache.rebuilds += 1
    return x64, cache.candidates
end

function prepare(pot::DeepPotential, x::AbstractMatrix, cell, types::AbstractVector{<:Integer},
                 inputs::ModelInputs=pot.inputs)
    size(x, 1) == 3 || throw(DimensionMismatch("coordinates must be a 3 × natoms matrix"))
    length(types) == size(x, 2) || throw(DimensionMismatch("need one type per atom"))
    cell === nothing || size(cell) == (3, 3) || throw(DimensionMismatch("cell must be 3 × 3"))
    check_structure(x, cell)
    order = AtomOrder(types, ntypes(pot.model))
    fp, ap = parameter_inputs(parameter_fitting(pot.model), inputs.fparam, inputs.aparam, order)
    cs = charge_spin_input(charge_spin_embedding(pot.model), inputs.charge_spin)
    specs = neighbor_specs(pot.model)
    nb = lock(pot.cache.lock) do
        xu, cand = current_neighbors!(pot.cache, x, cell, cutoff(pot), pot.skin)
        check_distances(exclude_pairs!(pad_neighbors(float_type(pot), specs, xu, cell, cand, order), order,
                                       pot.model.pair_excluded), order)
    end
    # Empty slots of mixed-type neighbor lists take the type of the first atom, as in
    # deepmd-kit, where they point at atom 0 (DPA-1 uses their type embedding).
    neighbor_types = ifelse.(nb.mask .> 0, order.types[nb.index], types[1])
    ctx = ModelContext(nb.mask, order.types, order.ranges, neighbor_types, Int(types[1]), nb.index, fp, ap, cs,
                       nothing)
    return nb, order, ctx
end

function check_structure(x::AbstractMatrix, cell)
    size(x, 2) > 0 || throw(ArgumentError("cannot evaluate a structure with no atoms"))
    all(isfinite, x) || throw(ArgumentError("coordinates must be finite"))
    cell === nothing && return nothing
    all(isfinite, cell) || throw(ArgumentError("cell must be finite"))
    # Degenerate when the volume is negligible next to the product of the edge lengths.
    vol = abs(det(Matrix{Float64}(cell)))
    vol > 1e-10 * prod(norm, eachcol(cell)) ||
        throw(ArgumentError("cell is singular: its lattice vectors (columns) span no volume"))
    return nothing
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
    evaluate(coords, cell, types, pot; forces=true, atomic=false, fparam, aparam, charge_spin)
    evaluate(sys, pot; kwargs...)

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

The keywords default to the potential's (see [`DeepPotential`](@ref)). An AtomsBase
system `sys` gives the coordinates, cell and types (through the potential's `species`
mapping), and with the properties `:charge` and `:multiplicity`, the default `charge_spin`.

Returns `(; energy, forces, virial)` with forces 3 × natoms and the virial
`W = Σ r ⊗ f` (3 × 3, not divided by the volume). With `atomic = true`, also
`atom_energy` and `atom_virial` (3 × 3 × natoms). With `forces = false`, only the
energies.
"""
function evaluate(x::AbstractMatrix, cell, types::AbstractVector{<:Integer}, pot::DeepPotential;
                  forces::Bool=true, atomic::Bool=false, fparam=pot.inputs.fparam, aparam=pot.inputs.aparam,
                  charge_spin=pot.inputs.charge_spin)
    nb, order, ctx = prepare(pot, x, cell, types, ModelInputs(fparam, aparam, charge_spin))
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

# The potential used to be the first argument.
evaluate(pot::DeepPotential, x, cell, types; kwargs...) =
    throw(ArgumentError("the potential is now the last argument: evaluate(coords, cell, types, pot)"))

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
    c = pot.step_energy
    lock(c.lock) do
        c.step = step
        c.structure = step > 0 ? structure : nothing
        c.energy = energy
    end
end

function step_energy(pot::DeepPotential, step::Integer, structure)
    step > 0 || return nothing
    c = pot.step_energy
    return lock(c.lock) do
        c.step == step && isequal(c.structure, structure) ? c.energy : nothing
    end
end

# The total energy, its gradient with respect to D, and the per-atom energies, or nothing
# if the backend gives only the total. The default backend uses the hand-written
# derivatives for CPU arrays, which give the per-atom energies, and Zygote otherwise
# (which needs Zygote loaded; every model in this package has device derivatives).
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
    types = map(1:length(sys)) do i
        names = species_names(sys, i)
        t = model_type(pot, names)
        t === nothing && throw(ArgumentError("species $(first(names)) is not in the model's type map " *
                                             "$(type_map(pot)); map it with the species keyword"))
        t
    end
    return x, cell, types
end

# An atom's names, most specific first: its atom name, symbol (isotopes have their own,
# such as :D) and element.
function species_names(sys::AbstractSystem, i)
    element = Symbol(AtomsBase.ChemicalSpecies(AtomsBase.atomic_number(sys, i)))
    return unique!(Symbol[AtomsBase.atom_name(sys, i), Symbol(AtomsBase.atomic_symbol(sys, i)), element])
end

# The total charge and spin multiplicity from the system's properties `:charge` (in
# elementary charges, or a Unitful charge) and `:multiplicity`, for models that take them.
function system_charge_spin(sys::AbstractSystem, pot::DeepPotential)
    charge_spin_embedding(pot.model) === nothing && return nothing
    (haskey(sys, :charge) && haskey(sys, :multiplicity)) || return nothing
    q = sys[:charge]
    q isa Unitful.Quantity && (q = Unitful.uconvert(Unitful.NoUnits, q / Unitful.q))
    return (round_if_close(q), round_if_close(sys[:multiplicity]))
end

# Charges converted from atomic units are integers only up to rounding.
round_if_close(x::Integer) = x
round_if_close(x::Real) = isapprox(x, round(x); atol=1e-8) ? round(Int, x) : x

function evaluate(sys::AbstractSystem, pot::DeepPotential; kwargs...)
    if !haskey(kwargs, :charge_spin)
        cs = system_charge_spin(sys, pot)
        cs === nothing || return evaluate(structure_arrays(sys, pot)..., pot; kwargs..., charge_spin=cs)
    end
    return evaluate(structure_arrays(sys, pot)..., pot; kwargs...)
end

with_force_units(F) = [SVector{3}(F[:, i]) * u"eV/Å" for i in axes(F, 2)]

AtomsCalculators.energy_unit(::DeepPotential) = u"eV"
AtomsCalculators.length_unit(::DeepPotential) = u"Å"

# The keywords of `evaluate` among those of an AtomsCalculators call, which may hold others
# (such as Molly's); `evaluate` takes the rest from the system or the potential.
call_params(pot::DeepPotential, kwargs) =
    NamedTuple(k => kwargs[k] for k in (:fparam, :aparam, :charge_spin) if haskey(kwargs, k))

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

# The low-level interface: parameters and state as arguments. They are used as given, so
# for a potential on a device they must already be there (as from `get_parameters`).
AtomsCalculators.get_parameters(pot::DeepPotential) = pot.ps
AtomsCalculators.get_state(pot::DeepPotential) = pot.st

# Despite the names (AtomsCalculators'), these do not change `pot`: they return a potential
# with the new parameters or state, sharing the neighbor candidates (which depend only on
# the structure) but not the energy cached for Molly.
AtomsCalculators.set_parameters!(pot::DeepPotential, ps) = with_parameters(pot, ps, pot.st)
AtomsCalculators.set_state!(pot::DeepPotential, st) = with_parameters(pot, pot.ps, st)

function with_parameters(pot::DeepPotential, ps, st)
    return DeepPotential(pot.model, ps, st, pot.device, pot.backend, pot.skin, pot.species, pot.inputs, pot.cache,
                         StepEnergy())
end

for (Property, key, method) in ((AtomsCalculators.Energy, :energy, :potential_energy),
                                (AtomsCalculators.Forces, :forces, :forces),
                                (AtomsCalculators.Virial, :virial, :virial))
    @eval function AtomsCalculators.calculate(::$Property, sys::AbstractSystem, pot::DeepPotential,
                                              ps=nothing, st=nothing; kwargs...)
        p = ps === nothing && st === nothing ? pot : with_parameters(pot, something(ps, pot.ps), something(st, pot.st))
        return (; $key=AtomsCalculators.$method(sys, p; kwargs...), state=p.st)
    end
end
