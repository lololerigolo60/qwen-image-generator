# Etape 5 du PLAN_CHRONOLOGIQUE : test anti-doublons. Parse chaque .py racine
# en AST et échoue si une fonction ou classe de premier niveau y est définie
# deux fois (le bug « bloc recollé » qui avait dupliqué du code dans ui.py).
# Stdlib uniquement, sans GPU ni UI.

import ast
from pathlib import Path

# Racine du projet = parent du dossier tests/. Résolue depuis ce fichier (pas
# depuis sys.path) pour ne globber que les .py de la racine, pas ceux de tests/.
RACINE = Path(__file__).resolve().parent.parent


def _doublons_premier_niveau(source):
    """Noms des fonctions/classes de premier niveau redéfinies (>= 2 fois),
    triés. Les définitions imbriquées (dans une fonction, une classe, un
    if/try) ne comptent pas : seul le premier niveau est visé."""
    corps = ast.parse(source).body
    noms = [
        noeud.name
        for noeud in corps
        if isinstance(noeud, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    return sorted({nom for nom in noms if noms.count(nom) > 1})


def test_fichiers_racine_sans_bloc_duplique():
    """Chaque .py racine parse et ne redéfinit aucune fonction/classe de
    premier niveau. Passe maintenant ; échoue si on recolle un bloc."""
    fichiers = sorted(RACINE.glob("*.py"))
    assert fichiers, f"aucun .py trouvé dans {RACINE} (racine mal résolue ?)"
    for py in fichiers:
        source = py.read_text(encoding="utf-8")
        doublons = _doublons_premier_niveau(source)
        assert not doublons, f"{py.name} : définitions dupliquées {doublons}"


def test_la_detection_attrape_un_bloc_recolle():
    """La détection n'est pas vacile : une fonction et une classe recopiées au
    premier niveau sont signalées ; les définitions imbriquées, elles, non."""
    recolle = (
        "def foo():\n    pass\n"
        "class Bar:\n    pass\n"
        "def foo():\n    pass\n"
        "class Bar:\n    pass\n"
    )
    assert _doublons_premier_niveau(recolle) == ["Bar", "foo"]
    imbrique = "def outer():\n    def inner():\n        pass\n"
    assert _doublons_premier_niveau(imbrique) == []