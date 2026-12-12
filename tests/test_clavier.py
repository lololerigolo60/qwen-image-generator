# -*- coding: utf-8 -*-
"""Etape 31 : raccourcis clavier. Logique de navigation de _MenuDeroulant
(fleches / Entree / Echap), compte des menus ouverts et handlers globaux
de l'application (Ctrl+Entrée = générer, Échap = annuler), au stub
(motif test_ui.py) plus un test fenetre reelle pour _MenuDeroulant.
Aucune génération réelle."""
from types import SimpleNamespace

import pytest

import ui
import ui_widgets


class FauxBouton:
    def __init__(self):
        self.opts = {}

    def configure(self, **kw):
        self.opts.update(kw)


class FauxFenetre:
    def __init__(self):
        self.debinds = []
        self.detruite = False

    def unbind_all(self, seq):
        self.debinds.append(seq)

    def destroy(self):
        self.detruite = True


class FauxCanvas:
    def __init__(self, vue=(0.0, 1.0)):
        self.vue = vue
        self.moves = []

    def yview(self):
        return self.vue

    def yview_moveto(self, frac):
        self.moves.append(frac)


def _menu(valeurs, choix=None, vue=(0.0, 1.0)):
    """_MenuDeroulant sans Tk : attributs mis en place par _ouvrir."""
    m = ui_widgets._MenuDeroulant.__new__(ui_widgets._MenuDeroulant)
    m._appels = []
    m._commande = lambda v: m._appels.append(v)
    m._valeurs = list(valeurs)
    m._choix = choix if choix is not None else "(aucun)"
    m._fenetre = FauxFenetre()
    m.bouton = FauxBouton()
    m._boutons = [FauxBouton() for _ in valeurs]
    m._curseur = (m._valeurs.index(m._choix)
                  if m._choix in m._valeurs else 0)
    m._liste = SimpleNamespace(_parent_canvas=FauxCanvas(vue))
    return m


def _app(occupe):
    appels = []
    app = SimpleNamespace(
        _occupe=occupe,
        _demarrer_generation=lambda: appels.append("generer"),
        _annuler=lambda: appels.append("annuler"))
    return app, appels


def test_fleches_deplacent_le_curseur():
    m = _menu(["a", "b", "c"])
    m._touche_bas(None)
    m._touche_bas(None)
    m._touche_bas(None)  # bloquee en bas de liste
    assert m._curseur == 2
    assert m._boutons[2].opts.get("border_width") == 2
    assert m._boutons[0].opts.get("border_width") == 0
    for _ in range(5):
        m._touche_haut(None)  # bloquee en haut
    assert m._curseur == 0
    assert m._boutons[0].opts.get("border_width") == 2


def test_entree_choisit_l_entree_du_curseur(monkeypatch):
    # le stub ferme via _fermer (décrémente le compteur sans _ouvrir) :
    # on isole le compteur global pour ne pas le laisser a -1.
    monkeypatch.setattr(ui_widgets, "_menus_ouverts", 0)
    m = _menu(["a", "b", "c"])
    m._touche_bas(None)
    assert m._touche_entrer(None) == "break"
    assert m._appels == ["b"]
    assert m.get() == "b"
    assert m._fenetre is None  # le menu s'est ferme


def test_echap_ferme_sans_choisir(monkeypatch):
    monkeypatch.setattr(ui_widgets, "_menus_ouverts", 1)
    m = _menu(["a", "b"])
    fen = m._fenetre
    assert m._touche_echap(None) == "break"
    assert fen.detruite and m._fenetre is None
    assert set(ui_widgets._MenuDeroulant._TOUCHES) <= set(fen.debinds)
    assert m.get() == "(aucun)"  # inchangé
    assert m._appels == []
    assert ui_widgets.menus_ouverts() == 0  # décrémentation


def test_defilement_seulement_hors_vue():
    # 10 entrees, 3 visibles a la fois (fractions 0.0 - 0.3)
    m = _menu([str(i) for i in range(10)], vue=(0.0, 0.3))
    m._survoler()  # curseur 0 : deja dans la vue
    assert m._liste._parent_canvas.moves == []
    m._curseur = 5
    m._survoler()
    assert m._liste._parent_canvas.moves == [pytest.approx(0.3)]


def test_raccourci_generer():
    app, appels = _app(False)
    assert ui.Application._raccourci_generer(app) == "break"
    assert appels == ["generer"]
    app2, appels2 = _app(True)  # operation deja en cours : pas de doublon
    assert ui.Application._raccourci_generer(app2) == "break"
    assert appels2 == []


def test_raccourci_annuler():
    app, appels = _app(True)
    assert ui.Application._raccourci_annuler(app) == "break"
    assert appels == ["annuler"]
    app2, appels2 = _app(False)  # rien en cours : inoffensif
    assert ui.Application._raccourci_annuler(app2) == "break"
    assert appels2 == []


def test_raccourcis_s_effacent_menu_ouvert(monkeypatch):
    monkeypatch.setattr(ui_widgets, "menus_ouverts", lambda: 1)
    app, appels = _app(True)
    ui.Application._raccourci_generer(app)
    assert appels == []
    # Échap sans « break » : la liaison du menu s'exécute ensuite
    assert ui.Application._raccourci_annuler(app) is None
    assert appels == []


def test_menu_reel_ouverture_navigation_fermeture():
    import customtkinter as ctk
    root = ctk.CTk()
    root.withdraw()
    try:
        assert ui_widgets.menus_ouverts() == 0
        m = ui_widgets._MenuDeroulant(root)
        m.configure(values=["a", "b", "c"])
        m._ouvrir()
        assert ui_widgets.menus_ouverts() == 1
        assert m._curseur == 0
        assert m._boutons[0].cget("border_width") == 2  # survol initial
        m._touche_bas(None)
        assert m._curseur == 1
        assert m._touche_entrer(None) == "break"
        assert m.get() == "b"
        assert m._fenetre is None
        assert ui_widgets.menus_ouverts() == 0
    finally:
        root.destroy()