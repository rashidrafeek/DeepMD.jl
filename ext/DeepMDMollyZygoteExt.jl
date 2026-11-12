module DeepMDMollyZygoteExt

# Forces with Zygote (backend = AutoZygote()). Differentiating a closure lets Zygote skip
# the unused parameter gradients, which it would build for DifferentiationInterface's
# constant arguments.

using DeepMDMolly: DeepMDMolly, total_energy, atomic_energies
using ADTypes: AutoZygote
import Zygote

function DeepMDMolly.energy_and_gradient(::AutoZygote, D, model, ps, st, ctx)
    energy, back = Zygote.pullback(D -> total_energy(D, model, ps, st, ctx), D)
    return energy, only(back(one(energy))), nothing
end

function DeepMDMolly.weighted_gradients(::AutoZygote, D, model, ps, st, ctx, weights)
    _, back = Zygote.pullback(D -> atomic_energies(model, D, ctx, ps, st), D)
    return [only(back(w)) for w in weights]
end

end
