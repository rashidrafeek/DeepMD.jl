module DeepMDMollyMollyExt

# DeepPotential as a general interaction in Molly. Molly works in nm and kJ/mol by
# default, the model in Å and eV; unitless systems follow Molly's convention (nm, kJ/mol).

using DeepMDMolly: DeepMDMolly, DeepPotential, evaluate, type_map
using Molly: Molly, System, CubicBoundary, TriclinicBoundary
import AtomsCalculators
using StaticArrays: SVector, SMatrix
using Unitful: Unitful, @u_str, ustrip, uconvert, unit, dimension, NoUnits

const MOLAR_ENERGY = dimension(u"kJ * mol^-1")
const MOLAR_FORCE = dimension(u"kJ * mol^-1 * nm^-1")

# Lengths in Å, as plain numbers.
to_angstrom(x::Unitful.Quantity) = ustrip(u"Å", x)
to_angstrom(x::Real) = 10 * x   # unitless Molly lengths are nm

function cell_matrix(b::CubicBoundary)
    sides = to_angstrom.(b.side_lengths)
    all(isinf, sides) && return nothing
    any(isinf, sides) &&
        throw(ArgumentError("DeePMD supports only fully periodic or fully nonperiodic systems"))
    return SMatrix{3, 3}(sides[1], 0, 0, 0, sides[2], 0, 0, 0, sides[3])
end
cell_matrix(b::TriclinicBoundary) = SMatrix{3, 3}(reduce(hcat, [to_angstrom.(v) for v in b.basis_vectors]))
cell_matrix(b) = throw(ArgumentError("unsupported boundary $(typeof(b)) for DeepPotential"))

function model_types(sys::System, pot::DeepPotential)
    isempty(sys.atoms_data) &&
        throw(ArgumentError("DeepPotential needs atoms_data with elements matching the type map $(type_map(pot))"))
    return map(sys.atoms_data) do ad
        t = DeepMDMolly.model_type(pot, (ad.element,))
        t === nothing && throw(ArgumentError("element \"$(ad.element)\" is not in the model's type map " *
                                             "$(type_map(pot)); map it with the species keyword"))
        t
    end
end

function molly_structure(sys::System{3}, pot::DeepPotential)
    coords = Array(sys.coords)
    x = Matrix{Float64}(undef, 3, length(coords))
    for (i, c) in enumerate(coords)
        x[:, i] .= to_angstrom.(c)
    end
    return x, cell_matrix(sys.boundary), model_types(sys, pot)
end
molly_structure(::System, ::DeepPotential) = throw(ArgumentError("DeepPotential needs a 3D system"))

# eV and eV/Å to the system's units.
function energy_to_units(e, energy_units)
    energy_units == NoUnits && return ustrip.(u"kJ * mol^-1", e .* (Unitful.Na * u"eV"))
    dimension(energy_units) == MOLAR_ENERGY && return uconvert.(energy_units, e .* (Unitful.Na * u"eV"))
    return uconvert.(energy_units, e .* u"eV")
end

function force_to_units(f, force_units)
    force_units == NoUnits && return ustrip.(u"kJ * mol^-1 * nm^-1", f .* (Unitful.Na * u"eV/Å"))
    dimension(force_units) == MOLAR_FORCE && return uconvert.(force_units, f .* (Unitful.Na * u"eV/Å"))
    return uconvert.(force_units, f .* u"eV/Å")
end

"""
    AtomsCalculators.forces!(fs, sys::Molly.System, pot::DeepPotential; needs_vir, buffers, kwargs...)

Add the model's forces to `fs` and, when Molly asks for it, its virial to `buffers.virial`.
Molly's neighbor list is not used: DeePMD needs all periodic images within the cutoff,
which the potential finds itself. The energy is kept for `potential_energy` calls on the
same structure in the same Molly step (`step_n` ≥ 1).
"""
function AtomsCalculators.forces!(fs::AbstractVector, sys::System{3, AT, T}, pot::DeepPotential;
                                  needs_vir::Bool=false, buffers=nothing, step_n::Integer=0,
                                  kwargs...) where {AT, T}
    structure = molly_structure(sys, pot)
    r = evaluate(structure..., pot)
    DeepMDMolly.remember_step_energy!(pot, step_n, structure, r.energy)
    F = [SVector{3, T}(r.forces[1, i], r.forces[2, i], r.forces[3, i]) for i in axes(r.forces, 2)]
    inc = force_to_units.(F, Ref(sys.force_units))
    if AT <: Array
        fs .+= inc
    else
        fs .+= Molly.to_device(convert(Vector{eltype(fs)}, inc), AT)
    end
    if needs_vir
        buffers === nothing && throw(ArgumentError("buffers must be provided to calculate the virial"))
        # Both use W = Σ r ⊗ f.
        buffers.virial .+= energy_to_units(T.(r.virial), sys.energy_units)
    end
    return fs
end

# Within a Molly step, the energy from that step's force evaluation is reused.
function AtomsCalculators.potential_energy(sys::System{3, AT, T}, pot::DeepPotential;
                                           step_n::Integer=0, kwargs...) where {AT, T}
    structure = molly_structure(sys, pot)
    e = DeepMDMolly.step_energy(pot, step_n, structure)
    e === nothing && (e = evaluate(structure..., pot; forces=false).energy)
    return energy_to_units(T(e), sys.energy_units)
end

end
