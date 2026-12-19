# Type embeddings from electronic configurations (use_econf_tebd), against deepmd-kit's
# PyTorch backend (fixtures/econf/generate.py). The models' type map is Cu, O, Gd.

const ECONF_REFERENCES = joinpath(FIXTURES, "econf_reference.h5")
const ECONF_MODELS = ["dpa1_econf", "se_atten_v2_econf", "se_e3_tebd_econf", "dpa2_econf", "dpa3_econf"]

function econf_reference(model, config)
    h5open(ECONF_REFERENCES) do f
        g = f["models/$model/$config"]
        (; energy=read(g["energy"]), forces=read(g["force"]), virial=read(g["virial"]),
           atom_energy=vec(read(g["atom_energy"])), atom_virial=read(g["atom_virial"]))
    end
end

@testset "electronic-configuration type embeddings: $name" for name in ECONF_MODELS
    pot = DeepPotential(model_path(name))
    @test DeepMDMolly.type_map(pot) == ["Cu", "O", "Gd"]
    @testset "$config" for config in fixture_configs()
        (; x, cell, types) = fixture_config(config)
        ref = econf_reference(name, config)
        r = evaluate(x, cell, types, pot; atomic=true)
        @test r.energy ≈ ref.energy atol = 1e-10
        @test r.forces ≈ ref.forces atol = 1e-10
        @test r.virial ≈ ref.virial atol = 1e-10
        @test r.atom_energy ≈ ref.atom_energy atol = 1e-10
        @test r.atom_virial ≈ ref.atom_virial atol = 1e-10
    end
end

@testset "electronic configurations" begin
    # Cu: [Ar] 3d10 4s1, one electron moved from 4s to 3d.
    v = DeepMDMolly.econf_embedding("Cu") .* sqrt(DeepMDMolly.ECONF_DIM)
    @test length(v) == 118
    @test v[1:2] == [1, 1]                          # 1s full
    @test v[19:28] == fill(1, 10)                   # 3d (orbitals 10-14) full
    @test v[29:30] == [-1, 1]                       # 4s half full
    # Hund's rule: N's 2p has three unpaired electrons.
    @test (DeepMDMolly.econf_embedding("N") .* sqrt(118))[5:10] == [-1, 1, -1, 1, -1, 1]
    @test sum(values(DeepMDMolly.electron_configuration("Og"))) == 118
    @test_throws "not an element" DeepMDMolly.econf_embedding("Xx")
    digest = let h = UInt64(0xcbf29ce484222325)
        for (z, el) in enumerate(DeepMDMolly.ELEMENTS)
            @test sum(values(DeepMDMolly.electron_configuration(el))) == z
            raw = Int8.(round.(DeepMDMolly.econf_embedding(el) .* sqrt(DeepMDMolly.ECONF_DIM)))
            @test length(raw) == DeepMDMolly.ECONF_DIM
            @test all(x -> x in (-1, 1), raw)
            @test count(==(1), raw) == z
            @test all(k -> (raw[k], raw[k + 1]) in ((-1, -1), (-1, 1), (1, 1)), 1:2:(DeepMDMolly.ECONF_DIM - 1))
            for b in reinterpret(UInt8, raw)
                h = (h ⊻ UInt64(b)) * 0x100000001b3
            end
        end
        h
    end
    @test digest == 0x46def717ae9071f7
end
