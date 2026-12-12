# Tests etape 24 : wildcards __nom__ (stdlib seule, sans UI ni GPU).
# Le determinisme a seed fixe (exige par le plan) passe par le rng injectable,
# comme tirer_variables.
import random

import pytest

import file_travaux


def _dossier(tmp_path):
    """Dossier de wildcards de test : deux fichiers, lignes vides comprise."""
    d = tmp_path / "wildcards"
    d.mkdir()
    (d / "chat.txt").write_text("un chat\n\n  \nchat noir\n", encoding="utf-8")
    (d / "fond.txt").write_text("ciel bleu\nsoir\n", encoding="utf-8")
    return str(d)


def test_charger_wildcards_lignes_non_vides(tmp_path):
    """Une entree par ligne non vide, ordre preserve, espaces retires."""
    d = _dossier(tmp_path)
    assert file_travaux.charger_wildcards("chat", dossier=d) == ["un chat", "chat noir"]


def test_charger_wildcards_absent_ou_vide_erreur_explicite(tmp_path):
    d = _dossier(tmp_path)
    (tmp_path / "wildcards" / "vide.txt").write_text("  \n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        file_travaux.charger_wildcards("fantome", dossier=d)  # fichier absent
    with pytest.raises(ValueError):
        file_travaux.charger_wildcards("vide", dossier=d)  # fichier vide


def test_tirage_deterministe_a_seed_fixe(tmp_path):
    """Exige par le plan : meme seed -> meme declinaison."""
    d = _dossier(tmp_path)
    a = file_travaux.decliner_prompt("__chat__", "tirage",
                                     dossier=d, rng=random.Random(7))
    b = file_travaux.decliner_prompt("__chat__", "tirage",
                                     dossier=d, rng=random.Random(7))
    assert a == b
    assert a[0] in ("un chat", "chat noir")


def test_tirage_combinable_wildcards_et_variables(tmp_path):
    """__nom__ et {a|b} dans le meme prompt : wildcards resolus d'abord,
    puis tirage des variables, avec le meme rng (determinisme commun)."""
    d = _dossier(tmp_path)
    p = "__chat__ {jour|nuit}"
    r = file_travaux.decliner_prompt(p, "tirage", dossier=d, rng=random.Random(3))
    assert len(r) == 1
    assert r[0].startswith(("un chat", "chat noir"))
    assert r[0].endswith(("jour", "nuit"))
    assert file_travaux.decliner_prompt(p, "tirage", dossier=d,
                                        rng=random.Random(3)) == r


def test_produit_cartesien_wildcards_ordre(tmp_path):
    """Meme ordre que produire_variables : la variable la plus a gauche
    varie en dernier."""
    d = _dossier(tmp_path)
    r = file_travaux.decliner_prompt("__chat__ et __fond__",
                                     "produit cartésien", dossier=d)
    assert r == ["un chat et ciel bleu", "un chat et soir",
                 "chat noir et ciel bleu", "chat noir et soir"]


def test_produit_cartesien_wildcards_et_variables(tmp_path):
    d = _dossier(tmp_path)
    r = file_travaux.decliner_prompt("__chat__ {a|b}", "produit cartésien",
                                     dossier=d)
    assert r == ["un chat a", "un chat b", "chat noir a", "chat noir b"]


def test_mode_aucune_laisse_tout_inchange(tmp_path):
    d = _dossier(tmp_path)
    p = "__chat__ {a|b}"
    assert file_travaux.decliner_prompt(p, "aucune", dossier=d) == [p]
    # reglages par defaut : pas de dossier lu, prompt tel quel
    assert file_travaux.decliner_prompt("texte simple") == ["texte simple"]


def test_decliner_prompt_wildcard_inconnu_erreur(tmp_path):
    d = _dossier(tmp_path)
    with pytest.raises(ValueError):
        file_travaux.decliner_prompt("__fantome__", "tirage", dossier=d)