# hybrid: several descriptors side by side, matching deepmd-kit's hybrid descriptor
# (deepmd/dpmodel/descriptor/hybrid.py).

"""
    DescrptHybrid

Concatenates its descriptors' outputs. Each descriptor takes its neighbor slots,
`slots[k]`, from the hybrid's neighbor lists `specs`, which deepmd-kit's backends form
differently:

- PyTorch and NumPy: one list, with the largest cutoff and, per type, the largest `sel`
  (one section of the largest `sum(sel)` if any descriptor has mixed types). Each
  descriptor takes the first `sel[t]` slots of each section, which can hold neighbors
  beyond its own cutoff; their switch weight is zero. A descriptor without mixed types
  in a hybrid with them takes its slots from a second list, the first list's neighbors
  sorted into sections.
- TensorFlow: each descriptor has its own list.

Parameters and state: a tuple with one entry per descriptor.
"""
struct DescrptHybrid{L <: Tuple} <: LuxCore.AbstractLuxLayer
    descriptors::L
    specs::Vector{NeighborSpec}
    slots::Vector{Vector{Int}}
end

neighbor_specs(d::DescrptHybrid) = Tuple(d.specs)
output_dim(d::DescrptHybrid) = sum(output_dim, d.descriptors)
max_width(d::DescrptHybrid) = maximum(max_width, d.descriptors)
values_per_atom(d::DescrptHybrid) = maximum(values_per_atom, d.descriptors)
message_passing(d::DescrptHybrid) = any(message_passing, d.descriptors)

LuxCore.initialparameters(rng::AbstractRNG, d::DescrptHybrid) =
    map(sub -> LuxCore.initialparameters(rng, sub), d.descriptors)
LuxCore.initialstates(rng::AbstractRNG, d::DescrptHybrid) =
    map(sub -> LuxCore.initialstates(rng, sub), d.descriptors)

(d::DescrptHybrid)((D, ctx), ps, st) = (descriptor_forward(d, D, ctx, ps, st), st)

# The slots of one descriptor.
function charge_spin_embedding(d::DescrptHybrid)
    embeddings = [c for c in map(charge_spin_embedding, d.descriptors) if c !== nothing]
    return isempty(embeddings) ? nothing : first(embeddings)
end

sub_context(ctx, slots) =
    (; ctx..., mask=ctx.mask[slots, :], neighbor_types=ctx.neighbor_types[slots, :], index=ctx.index[slots, :])
ChainRulesCore.@non_differentiable sub_context(::Any, ::Any)

function descriptor_forward(d::DescrptHybrid, D, ctx, ps, st)
    # A view keeps the generic code path for views (see test/pullbacks.jl).
    outs = [descriptor_forward(d.descriptors[k], view(D, :, d.slots[k], :), sub_context(ctx, d.slots[k]),
                               ps[k], st[k])
            for k in eachindex(d.slots)]
    return reduce(vcat, outs)
end

device_pullback(d::DescrptHybrid) = all(device_pullback, d.descriptors)

function descriptor_pullback(d::DescrptHybrid, D::AbstractArray{T, 3}, ctx, ps, st) where {T <: CPUFloat}
    parts = [descriptor_pullback(d.descriptors[k], D[:, d.slots[k], :], sub_context(ctx, d.slots[k]), ps[k], st[k])
             for k in eachindex(d.slots)]
    rows = cumsum([0; [size(first(part), 1) for part in parts]])
    function hybrid_pullback(Δ)
        ΔD = zeros_like(D, T, size(D))
        for (k, (slots, (_, back))) in enumerate(zip(d.slots, parts))
            view(ΔD, :, slots, :) .+= back(Δ[(rows[k] + 1):rows[k + 1], :])
        end
        return ΔD
    end
    return reduce(vcat, map(first, parts)), hybrid_pullback
end

descriptor_values(d::DescrptHybrid, D::AbstractArray{<:CPUFloat, 3}, ctx, ps, st) =
    reduce(vcat, [descriptor_values(d.descriptors[k], D[:, d.slots[k], :], sub_context(ctx, d.slots[k]), ps[k], st[k])
                  for k in eachindex(d.slots)])

# The neighbor lists and each descriptor's slots in them (see DescrptHybrid).
function hybrid_slots(subs, tensorflow::Bool)
    specs = [only(neighbor_specs(sub)) for sub in subs]
    if tensorflow
        stops = cumsum(nslots.(specs))
        return specs, [(stop - nslots(spec) + 1):stop for (spec, stop) in zip(specs, stops)]
    end
    rcut = maximum(spec -> spec.rcut, specs)
    if any(spec -> spec.mixed_types, specs)
        nsel = maximum(nslots, specs)
        lists = [NeighborSpec(rcut, [nsel], true)]
        typed = filter(spec -> !spec.mixed_types, specs)
        if !isempty(typed)
            sel = reduce((a, b) -> max.(a, b), [spec.sel for spec in typed])
            push!(lists, NeighborSpec(rcut, sel, false, false, nsel))
        end
    else
        lists = [NeighborSpec(rcut, reduce((a, b) -> max.(a, b), [spec.sel for spec in specs]), false)]
    end
    slots = map(specs) do spec
        k = spec.mixed_types ? 1 : length(lists)
        before = sum(nslots, lists[1:(k - 1)]; init=0)
        spec.mixed_types && return collect(before .+ (1:nslots(spec)))
        starts = before .+ cumsum([0; lists[k].sel[1:(end - 1)]])
        return reduce(vcat, [collect(start .+ (1:n)) for (start, n) in zip(starts, spec.sel)])
    end
    return lists, slots
end

function build_hybrid(data::AbstractDict, ntypes::Integer, ::Type{T}; tensorflow::Bool=false) where {T}
    isempty(data["list"]) && throw(ArgumentError("hybrid descriptor with no descriptors"))
    built = [build_descriptor(sub, ntypes, T; tensorflow) for sub in data["list"]]
    subs = Tuple(map(first, built))
    any(sub -> sub isa DescrptHybrid, subs) && throw(ArgumentError("nested hybrid descriptors are not supported"))
    check_same_inputs(map(charge_spin_embedding, subs), "charge and spin inputs")
    specs, slots = hybrid_slots(subs, tensorflow)
    return DescrptHybrid(subs, specs, map(collect, slots)),
           Tuple(map(b -> b[2], built)), Tuple(map(b -> b[3], built))
end
