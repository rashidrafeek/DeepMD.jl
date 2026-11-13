# Type embeddings from electronic configurations (deepmd-kit's `use_econf_tebd`): the type
# embedding network takes, instead of a one-hot vector, a vector describing the element's
# ground-state electron configuration. For each subshell 1s, 2s, 2p, 3s, 3p, 3d, 4s, 4p,
# 4d, 4f, 5s, 5p, 5d, 5f, 6s, 6p, 6d, 7s, 7p, in that order, and each of its 2l + 1
# orbitals, two entries: (-1, -1) if the orbital is empty, (-1, 1) if it holds one electron,
# (1, 1) if two. Electrons pair up only once every orbital of the subshell holds one (Hund's
# rule), and the paired orbitals come first. 118 entries, scaled by 1/sqrt(118).

const ELEMENTS = split("""
    H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge
    As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm
    Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U
    Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og""")

# The subshells (n, l) of the embedding, in its order.
const ECONF_SUBSHELLS = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3),
                         (5, 0), (5, 1), (5, 2), (5, 3), (6, 0), (6, 1), (6, 2), (7, 0), (7, 1)]
const ECONF_DIM = 2 * sum(2l + 1 for (_, l) in ECONF_SUBSHELLS)

# Subshells in the order they fill (Madelung's rule).
const FILLING_ORDER = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1), (5, 0), (4, 2), (5, 1),
                       (6, 0), (4, 3), (5, 2), (6, 1), (7, 0), (5, 3), (6, 2), (7, 1)]

# Ground states that differ from Madelung filling: electrons per subshell, for the
# subshells that differ. For darmstadtium and roentgenium, the (predicted) configurations
# deepmd-kit uses, from the mendeleev package.
const CONFIGURATION_EXCEPTIONS = Dict(
    "Cr" => Dict((3, 2) => 5, (4, 0) => 1), "Cu" => Dict((3, 2) => 10, (4, 0) => 1),
    "Nb" => Dict((4, 2) => 4, (5, 0) => 1), "Mo" => Dict((4, 2) => 5, (5, 0) => 1),
    "Ru" => Dict((4, 2) => 7, (5, 0) => 1), "Rh" => Dict((4, 2) => 8, (5, 0) => 1),
    "Pd" => Dict((4, 2) => 10, (5, 0) => 0), "Ag" => Dict((4, 2) => 10, (5, 0) => 1),
    "La" => Dict((4, 3) => 0, (5, 2) => 1), "Ce" => Dict((4, 3) => 1, (5, 2) => 1),
    "Gd" => Dict((4, 3) => 7, (5, 2) => 1), "Pt" => Dict((5, 2) => 9, (6, 0) => 1),
    "Au" => Dict((5, 2) => 10, (6, 0) => 1), "Ac" => Dict((5, 3) => 0, (6, 2) => 1),
    "Th" => Dict((5, 3) => 0, (6, 2) => 2), "Pa" => Dict((5, 3) => 2, (6, 2) => 1),
    "U" => Dict((5, 3) => 3, (6, 2) => 1), "Np" => Dict((5, 3) => 4, (6, 2) => 1),
    "Cm" => Dict((5, 3) => 7, (6, 2) => 1),
    "Ds" => Dict((6, 2) => 9, (7, 0) => 1), "Rg" => Dict((6, 2) => 10, (7, 0) => 1),
)

# Electrons per subshell in the element's ground state.
function electron_configuration(element::AbstractString)
    z = findfirst(==(element), ELEMENTS)
    z === nothing && throw(ArgumentError("\"$element\" is not an element, so it has no electron configuration"))
    occupation = Dict{Tuple{Int, Int}, Int}()
    left = z
    for (n, l) in FILLING_ORDER
        k = min(left, 2(2l + 1))
        occupation[(n, l)] = k
        left -= k
    end
    merge!(occupation, get(CONFIGURATION_EXCEPTIONS, element, Dict{Tuple{Int, Int}, Int}()))
    sum(values(occupation)) == z || error("electron configuration of $element does not hold $z electrons")
    return occupation
end

"""
    econf_embedding(element) -> Vector{Float64}

deepmd-kit's electronic-configuration input to the type embedding network for `element`
(its `use_econf_tebd`): two entries per orbital of each subshell, scaled by 1/sqrt(118).
"""
function econf_embedding(element::AbstractString)
    occupation = electron_configuration(element)
    v = Float64[]
    for (n, l) in ECONF_SUBSHELLS
        m = 2l + 1
        k = get(occupation, (n, l), 0)
        pairs = max(0, k - m)
        for orbital in 1:m
            count = orbital <= pairs ? 2 : orbital <= k - pairs ? 1 : 0
            append!(v, count == 0 ? (-1, -1) : count == 1 ? (-1, 1) : (1, 1))
        end
    end
    return v ./ sqrt(ECONF_DIM)
end

# The type embedding network's tree, with an electronic-configuration input folded into
# its first layer: the layer is linear in its input, so the network on the one-hot vector
# of type t, with weights W E (E: the types' inputs as columns), gives what the network on
# E[:, t] gives.
function type_embedding_tree(te::AbstractDict)
    net = te["embedding"]
    get(te, "use_econf_tebd", false) == true || return net
    type_map = get(te, "type_map", nothing)
    type_map === nothing &&
        throw(ArgumentError("a type embedding from electronic configurations needs the type map"))
    E = reduce(hcat, [econf_embedding(t) for t in type_map])
    folded = deepcopy(net)
    first_layer = folded["layers"][1]
    w = first_layer["@variables"]["w"]    # (out, in), as read
    out = size(w, 1)
    size(w, 2) == ECONF_DIM ||
        throw(ArgumentError("the type embedding takes $(size(w, 2)) inputs, not the $ECONF_DIM of electronic configurations"))
    first_layer["resnet"] && out in (ECONF_DIM, 2 * ECONF_DIM) &&
        throw(ArgumentError("type embeddings from electronic configurations with a residual first layer are not supported"))
    first_layer["@variables"]["w"] = Matrix{eltype(w)}(Float64.(w) * E)
    first_layer["resnet"] = false
    return folded
end
