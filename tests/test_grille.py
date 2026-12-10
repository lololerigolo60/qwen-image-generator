# Tests T2.5 : grille de paramètres (analyses pures, stdlib + Pillow,
# sans UI ni GPU). Tout se passe en mémoire ou dans tmp_path.

import os

from PIL import Image

import grille

# Réglages de base au format ui.py::_collecter_reglages (valeurs valides).
BASE = {"prompt": "un chat", "largeur": 512, "hauteur": 512, "steps": 20,
        "cfg": 1.0, "scheduler": "euler", "shift": 0.0, "seed": 7}


def test_construire_cellules_un_parametre():
    """Un paramètre varié : une cellule par valeur, libellé « nom=valeur »,
    types recastés (chaîne -> int), base copiée et non mutée."""
    c = grille.construire_cellules(BASE, [("steps", ["10", "20"])])
    assert [lab for lab, _ in c] == ["steps=10", "steps=20"]
    assert [r["steps"] for _, r in c] == [10, 20]
    assert c[0][1]["prompt"] == "un chat"
    assert BASE["steps"] == 20  # la base d'origine n'est pas mutée


def test_construire_cellules_deux_parametres_produit_cartesien():
    """Deux paramètres : produit cartésien, la variable la plus à gauche
    varie en dernier (même ordre que produire_variables, T2.2)."""
    c = grille.construire_cellules(BASE, [("steps", ["10", "20"]),
                                          ("cfg", ["1.0", "2.0"])])
    assert [lab for lab, _ in c] == ["steps=10 cfg=1.0", "steps=10 cfg=2.0",
                                     "steps=20 cfg=1.0", "steps=20 cfg=2.0"]
    assert isinstance(c[1][1]["cfg"], float)


def test_construire_cellules_types_et_scheduler():
    """shift recasté en float ; scheduler reste une chaîne."""
    c = grille.construire_cellules(BASE, [("shift", ["1.5"]),
                                          ("scheduler", ["beta"])])
    _, r = c[0]
    assert r["shift"] == 1.5 and r["scheduler"] == "beta"


def test_construire_cellules_rejet():
    """0 ou 3+ paramètres, liste de valeurs vide, nom inconnu -> ValueError."""
    for paires in ([], [("steps", ["1", "2"]), ("cfg", ["1"]),
                        ("shift", ["0"])]):
        try:
            grille.construire_cellules(BASE, paires)
            raise AssertionError("devrait lever ValueError")
        except ValueError:
            pass
    for paires in ([("steps", [])], [("inconnu", ["1"])]):
        try:
            grille.construire_cellules(BASE, paires)
            raise AssertionError("devrait lever ValueError")
        except ValueError:
            pass


def _im(couleur):
    return Image.new("RGBA", (300, 300), couleur)


def test_assembler_grille_planche_annotee(tmp_path):
    """Planche annotée : grille (<= 4 colonnes), cellules réduites, libellé
    dessiné sous chaque cellule ; renvoie le chemin écrit."""
    c = [("steps=10", _im("red")), ("steps=20", _im("blue")),
         ("steps=30", _im("green")), ("steps=40", _im("black"))]
    sortie = str(tmp_path / "planche.png")
    chemin = grille.assembler_grille(c, sortie, taille=64)
    assert chemin == sortie and os.path.isfile(sortie)
    with Image.open(sortie) as im:
        # 4 cellules -> 2 colonnes ; chaque ligne = cellule + bandeau de texte.
        assert im.size == (128, 2 * (64 + 20))
        # Le bandeau sous la première cellule n'est pas vierge (texte noir).
        bande = im.crop((0, 64, 64, 64 + 20)).convert("L")
        assert bande.getextrema()[0] < 250  # getdata est déprécié (Pillow 14)