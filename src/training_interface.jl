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
