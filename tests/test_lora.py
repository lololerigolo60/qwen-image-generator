# Tests LoRA sans GPU ni réseau : fusion manuelle des poids (_fusionner_lora),
# échec explicite d'un LoRA incompatible (_appliquer_loras), assainissement
# configuration.valider et rechargement déclenché (doit_recharger).
import types

import pytest
import torch
import torch.nn as nn

import configuration
import moteur


class _Norme(nn.Module):
    """Module « norm » minimal : un seul paramètre weight (comme RMSNorm)."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


def _modele():
    """Transformer minimal : un nn.Linear (4 sorts, 6 entrées) + une norm."""
    m = nn.Module()
    m.couche = nn.Linear(6, 4, bias=False)
    m.norm = _Norme(6)
    return m


def _etat(rank=2):
    """État LoRA au format diffusers (A : rank x in, B : out x rank)."""
    return {"couche.lora_A.weight": torch.randn(rank, 6),
            "couche.lora_B.weight": torch.randn(4, rank)}


def test_fusion_delta_force():
    modele, etat = _modele(), _etat()
    avant = modele.couche.weight.data.clone()
    a, b = etat["couche.lora_A.weight"], etat["couche.lora_B.weight"]
    for force in (0.0, 0.5, 1.0):
        with torch.no_grad():  # modèle réinitialisé à chaque tour
            modele.couche.weight.data.copy_(avant)
        assert moteur._fusionner_lora(modele, dict(etat), force) == (1, [])
        attendu = avant + force * (b.float() @ a.float())
        assert torch.allclose(modele.couche.weight.data, attendu)


def test_fusion_prefixe_transformer_et_text_encoder_ignores():
    etat = _etat()
    etat = {f"transformer.{k}": v for k, v in etat.items()}
    etat["text_encoder.modele.lora_A.weight"] = torch.randn(2, 6)
    etat["text_encoder.modele.lora_B.weight"] = torch.randn(4, 2)
    modele = _modele()
    assert moteur._fusionner_lora(modele, etat, 1.0) == (1, [])


def test_fusion_alpha_replie_alpha_sur_rang():
    modele, etat = _modele(), _etat(rank=2)
    avant = modele.couche.weight.data.clone()
    etat["couche.alpha"] = torch.tensor(3.0)  # 3.0 / rang 2 = 1.5
    assert moteur._fusionner_lora(modele, etat, 1.0) == (1, [])
    a, b = etat["couche.lora_A.weight"], etat["couche.lora_B.weight"]
    attendu = avant + 1.5 * (b.float() @ a.float())
    assert torch.allclose(modele.couche.weight.data, attendu)


def test_fusion_convention_lora_down_up():
    modele = _modele()
    etat = {"couche.lora_down.weight": torch.randn(2, 6),
            "couche.lora_up.weight": torch.randn(4, 2)}
    assert moteur._fusionner_lora(modele, etat, 1.0) == (1, [])


def test_fusion_manques_non_fusionnes():
    modele = _modele()
    etat = {"couche.lora_A.weight": torch.randn(2, 6),   # B incohérent avec A
            "couche.lora_B.weight": torch.randn(4, 5),
            "absent.lora_A.weight": torch.randn(2, 6),   # module inexistant
            "absent.lora_B.weight": torch.randn(4, 2),
            "seul.lora_A.weight": torch.randn(2, 6)}     # B manquant
    appliqués, manqués = moteur._fusionner_lora(modele, etat, 1.0)
    assert appliqués == 0
    assert sorted(manqués) == sorted(["couche.lora_A.weight",
                                      "absent.lora_A.weight",
                                      "seul.lora_A.weight"])


def test_fusion_cle_diff():
    """Clés « *.diff » : delta direct (W += force * diff), préfixe
    « diffusion_model. » retiré, forme incohérente -> manquée."""
    modele = _modele()
    avant = modele.norm.weight.data.clone()
    assert moteur._fusionner_lora(
        modele, {"diffusion_model.norm.diff": torch.full((6,), 0.5)}, 2.0) == (1, [])
    assert torch.allclose(modele.norm.weight.data, avant + 1.0)
    assert moteur._fusionner_lora(
        modele, {"diffusion_model.norm.diff": torch.zeros(3)}, 1.0) == (0, ["norm.diff"])


def test_etat_lora_local_avec_cles_diff(tmp_path):
    """Fichier local au format ComfyUI (préfixe diffusion_model., alpha)
    PORTANT des clés « *.diff » : le convertisseur diffusers les refuserait
    (ValueError) ; _etat_lora doit les écarter, convertir les paires et les
    rendre avec l'état, puis la fusion complète doit réussir."""
    from safetensors.torch import save_file
    brut = {"diffusion_model.couche.lora_down.weight": torch.randn(2, 6),
            "diffusion_model.couche.lora_up.weight": torch.randn(4, 2),
            "diffusion_model.couche.alpha": torch.tensor(2.0),
            "diffusion_model.norm.diff": torch.full((6,), 0.25)}
    fichier = tmp_path / "lora.safetensors"
    save_file(brut, str(fichier))
    etat = moteur._etat_lora(str(fichier))
    # Paires converties au format diffusers (préfixe « transformer. »),
    # alpha replié (2.0 / rang 2 = 1.0), clé diff conservée telle quelle.
    assert "transformer.couche.lora_A.weight" in etat
    assert "transformer.couche.lora_B.weight" in etat
    assert "diffusion_model.norm.diff" in etat
    modele = _modele()
    # 2 modules fusionnés : la paire A/B de « couche » + le delta « norm ».
    assert moteur._fusionner_lora(modele, etat, 1.0) == (2, [])


def test_scinder_gate_up():
    """Paire fusionnée « img_mlp.gate_up » scindée en gate_layer (1re
    moitié) + proj (2e moitié), clés d'origine retirées ; A partagé."""
    a = torch.randn(2, 6)
    b = torch.randn(4, 2)
    etat = {"transformer.couche.img_mlp.gate_up.lora_A.weight": a,
            "transformer.couche.img_mlp.gate_up.lora_B.weight": b}
    out = moteur._scinder_gate_up(etat)
    assert not any(k.endswith("gate_up.lora_A.weight") for k in out)
    assert torch.equal(out["transformer.couche.img_mlp.gate_layer.lora_A.weight"], a)
    assert torch.equal(out["transformer.couche.img_mlp.gate_layer.lora_B.weight"], b[:2])
    assert torch.equal(out["transformer.couche.img_mlp.proj.lora_A.weight"], a)
    assert torch.equal(out["transformer.couche.img_mlp.proj.lora_B.weight"], b[2:])
    # Sans paire gate_up : état inchangé (même objet).
    assert moteur._scinder_gate_up({"x": 1}) == {"x": 1}


def test_appliquer_loras_sans_liste_ne_fait_rien():
    # Aucun import diffusers requis quand la liste est vide.
    assert moteur._appliquer_loras(
        types.SimpleNamespace(transformer=_modele()),
        {"lora_modeles": [], "lora_force": 1.0}) is None


def test_appliquer_lora_incompatible_leve_runtime(monkeypatch):
    import diffusers
    faux = type("PipeFaux", (), {"lora_state_dict": staticmethod(
        lambda src: {"inconnu.lora_A.weight": torch.zeros(2, 6),
                     "inconnu.lora_B.weight": torch.zeros(4, 2)})})
    monkeypatch.setattr(diffusers, "QwenImage21Pipeline", faux)
    pipe = types.SimpleNamespace(transformer=_modele())
    with pytest.raises(RuntimeError, match="incompatible"):
        moteur._appliquer_loras(pipe, {"lora_modeles": ["x"], "lora_force": 1.0})


def test_valider_lora_assainissement():
    r = configuration.valider({"lora_modeles": [" a ", "", 3, None, "b"],
                               "lora_force": 5})
    assert r["lora_modeles"] == ["a", "b"]
    assert r["lora_force"] == 2.0          # borné à 2.0
    assert configuration.valider({"lora_force": -1})["lora_force"] == 0.0
    assert configuration.valider({})["lora_modeles"] == []
    assert configuration.valider({})["lora_force"] == 1.0
    # La liste retournée n'est PAS la liste partagée de DEFAUTS.
    r["lora_modeles"].append("pollue")
    assert configuration.DEFAUTS["lora_modeles"] == []


def test_doit_recharger_sur_changement_lora():
    base = {"lora_modeles": [], "lora_force": 1.0}
    m = moteur.Moteur(dict(base))
    assert not m.doit_recharger(dict(base))
    assert m.doit_recharger({**base, "lora_modeles": ["mon-lora"]})
    assert m.doit_recharger({**base, "lora_force": 0.8})