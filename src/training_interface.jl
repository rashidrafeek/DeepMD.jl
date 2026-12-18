# Qualified interfaces shared by the evaluator and the companion training package.

"""
    DeepMDMolly.prepare_frame(model, ps, st, coords, cell, types)

Return owned `(; neighbors, order, context)` for a fixed training geometry.
The result is independent of calculator caches and can be reused across weight updates.
"""
function prepare_frame(model, ps, st, coords, cell, types)
    nb, order, ctx = prepare(DeepPotential(model, ps, st), coords, cell, types)
    return (; neighbors=nb, order, context=ctx)
end

"""
    DeepMDMolly.model_parameter_pullback(model, D, ctx, ps, st) -> (atom_energies, pullback)

Like [`model_pullback`](@ref), but the pullback `Δe -> Δps` gives the tangent of the
parameters: a tree like `ps`, with `nothing` for networks the energies do not depend on.
Chained from the hand-written derivatives for dense and tabulated se_e2_a energy models on
the CPU, at real or dual-number displacements. `nothing` for other models.

Training differentiates the energy this way: through an AD system, the parameter tangents
at dual-number displacements would be copied element by element to match the parameters'
real element type.
"""
model_parameter_pullback(m, D, ctx, ps, st) = nothing

function model_parameter_pullback(m::EnergyModel{<:DescrptSeA, <:EnergyFitting},
                                  D::Array{<:RuleFloat, 3}, ctx, ps, st)
    d, f = m.descriptor, m.fitting
    desc, back_desc = ChainRulesCore.rrule(se_a_forward, d, D, ctx, ps.descriptor.embeddings,
                                           per_atom(st.descriptor.davg, ctx.types),
                                           per_atom(st.descriptor.dstd, ctx.types))
    e, back_fit = ChainRulesCore.rrule(fitting_forward, f, desc, ctx, ps.fitting.nets,
                                       fitting_inputs(f, ctx, st.fitting))
    # As `atomic_energies` and `fitting_energies`.
    e = exclude_atoms(f.excluded, e .+ per_atom(st.fitting.bias_atom_e, ctx.types), ctx.types)
    e = exclude_atoms(m.atom_excluded, e .+ per_atom(st.out_bias, ctx.types), ctx.types)
    function parameter_pullback(Δe)
        Δe = exclude_atoms(f.excluded, exclude_atoms(m.atom_excluded, Δe, ctx.types), ctx.types)
        _, _, Δdesc, _, Δnets, _ = back_fit(Δe)
        Δeps = back_desc(Δdesc)[5]
        return (; descriptor=(; embeddings=plain_tangent(Δeps)),
                fitting=(; nets=plain_tangent(Δnets)))
    end
    return e, parameter_pullback
end

# A tangent as Zygote gives it: thunks evaluated, zero tangents as `nothing`.
plain_tangent(x::ChainRulesCore.AbstractThunk) = plain_tangent(ChainRulesCore.unthunk(x))
plain_tangent(::ChainRulesCore.AbstractZero) = nothing
plain_tangent(x::Union{Tuple, NamedTuple}) = map(plain_tangent, x)
plain_tangent(x::AbstractArray) = eltype(x) <: Number ? x : map(plain_tangent, x)

"""
    DeepMDMolly.model_tree(template, model, ps, st)

Copy an imported standard, dense se_e2_a tree and replace its trainable variables
and statistics. Metadata is preserved. The result can be passed to `write_dp`.
"""
function model_tree(template, model::EnergyModel{<:DescrptSeA}, ps, st)
    all(net -> net isa DPNet, model.descriptor.embeddings) ||
        throw(ArgumentError("model export requires dense embedding networks"))
    tree = deepcopy(template)
    data = tree["model"]
    data["type"] == "standard" && data["descriptor"]["type"] == "se_e2_a" ||
        throw(ArgumentError("template must describe a standard se_e2_a model"))
    precision = lowercase(string(float_type(model, ps)))
    data["descriptor"]["precision"] = precision
    data["fitting"]["precision"] = precision
    for (collection, parameters) in (
            (data["descriptor"]["embeddings"], ps.descriptor.embeddings),
            (data["fitting"]["nets"], ps.fitting.nets))
        length(collection["networks"]) == length(parameters) ||
            throw(DimensionMismatch("network count differs from template"))
        for (network, netps) in zip(collection["networks"], parameters)
            network["precision"] = precision
            length(network["layers"]) == length(netps) ||
                throw(DimensionMismatch("layer count differs from template"))
            for (layer, p) in zip(network["layers"], netps)
                layer["precision"] = precision
                vars = layer["@variables"]
                for (key, value) in (("w", p.weight), ("b", p.bias), ("idt", p.idt))
                    old = get(vars, key, nothing)
                    if old === nothing
                        isempty(value) || throw(DimensionMismatch("unexpected $key parameter"))
                    else
                        length(old) == length(value) || throw(DimensionMismatch("$key shape changed"))
                        vars[key] = reshape(copy(value), size(old))
                    end
                end
            end
        end
    end
    dv = data["descriptor"]["@variables"]
    dv["davg"], dv["dstd"] = copy(st.descriptor.davg), copy(st.descriptor.dstd)
    fv = data["fitting"]["@variables"]
    fv["bias_atom_e"] = reshape(copy(st.fitting.bias_atom_e), size(fv["bias_atom_e"]))
    # Auxiliary-input models are excluded by the first trainer release.
    data["@variables"]["out_bias"] = reshape(copy(st.out_bias), size(data["@variables"]["out_bias"]))
    return tree
end
