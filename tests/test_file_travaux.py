# Tests de la file d'attente de travaux (T2.1) : stdlib seule, sans UI ni GPU.
import file_travaux


def test_creer_travail_fige_les_reglages():
    """Le travail garde SA copie des réglages : modifier le dict d'origine
    (réglages vivants de l'UI) ne change pas le travail déjà figé."""
    reglages = {"prompt": "un chat", "steps": 10}
    t = file_travaux.creer_travail(reglages)
    reglages["prompt"] = "modifié après coup"
    assert t["reglages"]["prompt"] == "un chat"
    assert t["etat"] == "attente"
    assert t["erreur"] == ""


def test_ajouter_retirer_deplacer_prochain():
    file = []
    t1 = file_travaux.creer_travail({"prompt": "a"})
    t2 = file_travaux.creer_travail({"prompt": "b"})
    t3 = file_travaux.creer_travail({"prompt": "c"})
    for t in (t1, t2, t3):
        file_travaux.ajouter(file, t)
    assert file_travaux.prochain(file) is t1
    t1["etat"] = "fait"
    assert file_travaux.prochain(file) is t2
    # Réordonner : c passe en première position.
    assert file_travaux.deplacer(file, 2, 0) is True
    assert file[0] is t3
    assert file_travaux.deplacer(file, 5, 0) is False  # hors bornes
    assert file_travaux.retirer(file, 0) is t3
    assert file_travaux.retirer(file, 9) is None       # hors bornes
    assert [t["reglages"]["prompt"] for t in file] == ["a", "b"]


def test_sauver_charger_aller_retour(tmp_path):
    """Aller-retour JSON ; « en_cours » redevient « attente » au rechargement
    (reprise après crash : le travail n'a pas abouti)."""
    chemin = str(tmp_path / "file_travaux.json")
    file = []
    for i, etat in enumerate(("attente", "en_cours", "fait", "echoue")):
        t = file_travaux.creer_travail({"prompt": f"p{i}", "steps": 10 + i})
        t["etat"] = etat
        t["erreur"] = "boom" if etat == "echoue" else ""
        file.append(t)
    file_travaux.sauver(file, chemin)
    lu = file_travaux.charger(chemin)
    assert [t["reglages"]["prompt"] for t in lu] == ["p0", "p1", "p2", "p3"]
    assert [t["etat"] for t in lu] == ["attente", "attente", "fait", "echoue"]
    assert lu[3]["erreur"] == "boom"


def test_charger_fichier_absent_vide_ou_corrompu_ne_leve_rien(tmp_path):
    """Même contrat que config.json / presets.json : jamais d'exception,
    les entrées invalides sont ignorées."""
    assert file_travaux.charger(str(tmp_path / "invisible.json")) == []
    vide = tmp_path / "vide.json"
    vide.write_text("", encoding="utf-8")
    assert file_travaux.charger(str(vide)) == []
    casse = tmp_path / "casse.json"
    casse.write_text("{pas du json", encoding="utf-8")
    assert file_travaux.charger(str(casse)) == []
    mixte = tmp_path / "mixte.json"
    mixte.write_text(
        "[1, 2, {\"reglages\": 3}, {\"reglages\": {\"prompt\": \"ok\"}}]",
        encoding="utf-8")
    lu = file_travaux.charger(str(mixte))
    assert len(lu) == 1
    assert lu[0]["reglages"]["prompt"] == "ok"
    assert lu[0]["etat"] == "attente"