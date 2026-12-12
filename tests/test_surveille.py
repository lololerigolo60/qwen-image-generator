# -*- coding: utf-8 -*-
"""Etape 30 : dossier surveillé. Tests de surveille.ingerer (fonction pure,
aucune fenêtre) et du crochet _verifier_entree de FileMixin (stub d'app,
même motif que test_ui.py). Aucune génération réelle."""
import os
from types import SimpleNamespace

import file_travaux

BASE = {"prompt": "racine", "steps": 30, "seed": -1}


def _depose(dossier, nom, contenu):
    chemin = os.path.join(dossier, nom)
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(contenu)
    return chemin


def test_ingere_un_txt_comme_travail(tmp_path):
    import surveille
    entree = tmp_path / "entree"
    _depose(entree, "b.txt", "  chat qui porte un chapeau  \n")
    _depose(entree, "a.txt", "autre prompt")
    file = []
    n = surveille.ingerer(str(entree), file, dict(BASE))
    assert n == 2
    assert [t["reglages"]["prompt"] for t in file] == [
        "autre prompt", "chat qui porte un chapeau"]  # ordre alphabétique
    assert all(t["etat"] == "attente" for t in file)
    assert file[0]["reglages"]["steps"] == 30  # base conservée, prompt écrasé
    # fichiers déplacés hors d'entree/ (pas de double ingestion)
    assert not list(entree.glob("*.txt"))
    traites = sorted(p.name for p in (entree / "traites").iterdir())
    assert traites == ["a.txt", "b.txt"]


def test_ignere_vide_et_non_txt(tmp_path):
    import surveille
    entree = tmp_path / "entree"
    _depose(entree, "vide.txt", "   \n")
    _depose(entree, "image.png", "pas du texte")
    os.makedirs(entree / "sous_dossier")
    _depose(entree / "sous_dossier", "perdu.txt", "non recursif")
    file = []
    assert surveille.ingerer(str(entree), file, dict(BASE)) == 0
    assert file == []
    # le .txt vide est déplacé (visible), le .png et le sous-dossier intacts
    assert sorted(p.name for p in (entree / "traites").iterdir()) == ["vide.txt"]
    assert (entree / "image.png").exists()


def test_second_passage_sans_doublon(tmp_path):
    import surveille
    entree = str(tmp_path / "entree")
    os.makedirs(entree)
    _depose(entree, "x.txt", "prompt unique")
    file = []
    assert surveille.ingerer(entree, file, dict(BASE)) == 1
    assert surveille.ingerer(entree, file, dict(BASE)) == 0
    assert len(file) == 1


def test_dossier_cree_si_absent(tmp_path):
    import surveille
    entree = str(tmp_path / "entree")
    assert surveille.ingerer(entree, [], dict(BASE)) == 0
    assert os.path.isdir(os.path.join(entree, "traites"))


def test_nom_deja_pris_suffixe(tmp_path):
    import surveille
    entree = tmp_path / "entree"
    os.makedirs(entree / "traites")
    _depose(entree / "traites", "x.txt", "ancien")
    _depose(entree, "x.txt", "nouveau")
    file = []
    assert surveille.ingerer(str(entree), file, dict(BASE)) == 1
    assert (entree / "traites" / "x_1.txt").read_text(encoding="utf-8") == "nouveau"
    assert (entree / "traites" / "x.txt").read_text(encoding="utf-8") == "ancien"


# ------------------------------------------------- crochet côté application

def test_verifier_entree_ajoute_sauve_et_replanifie(tmp_path, monkeypatch):
    import ui_file
    import surveille
    entree = tmp_path / "entree"
    os.makedirs(entree)
    _depose(entree, "depot.txt", "prompt déposé")
    monkeypatch.setattr(surveille, "CHEMIN_ENTREE", str(entree))
    sauves = []
    monkeypatch.setattr(file_travaux, "sauver",
                        lambda f, chemin=None: sauves.append(list(f)))
    appels_after = []
    statuts = []
    app = SimpleNamespace(
        _file_travaux=[],
        _collecter_reglages=lambda: dict(BASE),
        _statut=statuts.append,
        _rafraichir_file_travaux=lambda: None,
        _verifier_entree=lambda: None,  # le crochet se replifie lui-meme
        after=lambda ms, fn: appels_after.append(ms),
    )
    ui_file.FileMixin._verifier_entree(app)
    assert len(app._file_travaux) == 1
    assert app._file_travaux[0]["reglages"]["prompt"] == "prompt déposé"
    assert sauves and sauves[0] == app._file_travaux  # sauvé une fois
    assert statuts and "entree" in statuts[0]
    assert appels_after == [2000]  # se replifie
    # sans dépôt : rien de plus, mais le repli a lieu quand même
    ui_file.FileMixin._verifier_entree(app)
    assert len(app._file_travaux) == 1
    assert len(sauves) == 1
    assert appels_after == [2000, 2000]