module DeepMDZygoteExt

# Forces with Zygote (backend = AutoZygote()). Differentiating a closure lets Zygote skip
# the unused parameter gradients, which it would build for DifferentiationInterface's
# constant arguments.

using DeepMD: DeepMD, total_energy, atomic_energies
using ADTypes: AutoZygote
import Zygote

function DeepMD.energy_and_gradient(::AutoZygote, D, model, ps, st, ctx)
    energy, back = Zygote.pullback(D -> total_energy(D, model, ps, st, ctx), D)
    G = only(back(one(energy)))
    return energy, G === nothing ? zero(D) : G, nothing
end

function DeepMD.weighted_gradients(::AutoZygote, D, model, ps, st, ctx, weights)
    _, back = Zygote.pullback(D -> atomic_energies(model, D, ctx, ps, st), D)
    return [let G = only(back(w)); G === nothing ? zero(D) : G end for w in weights]
end

end
