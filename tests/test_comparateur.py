# -*- coding: utf-8 -*-
"""Etape 17 : comparateur A/B. Fenetre reelle (Windows a un affichage ;
meme motif que test_ui.py qui instancie Application) : bascule de mode,
bornes du zoom et du curseur, composition (A a gauche du curseur, B a
droite ; cote a cote = meme chose avec les images cadrees a part)."""
import time
import tkinter

import pytest
from PIL import Image, ImageTk


@pytest.fixture(scope="module")
def racine():
    """UNE racine Tk partagee par tout le module. Sous Windows, un second
    Tk() cree apres la destruction du premier ne mappe plus ses
    CTkToplevel (le canvas reste a sa taille par defaut, teste en 2026-12 :
    canvas 200x140 au lieu de la geometrie). L'app reelle n'a qu'une racine ;
    c'est une limite du banc de test, pas du produit."""
    root = tkinter.Tk()
    root.withdraw()
    yield root
    root.destroy()


def _comparateur_pret(racine):
    import comparateur
    a = Image.new("RGBA", (64, 32), "red")
    b = Image.new("RGBA", (64, 32), "blue")
    fen = comparateur.FenetreComparateur(racine, a, b)
    # La mappe du canvas est asynchrone sous Windows : on boucle jusqu'a ce
    # que fen._photo existe (premier dessin via <Configure>). Delai borne
    # plutot qu'un compte d'essais : sous charge, 10 mises a jour pouvaient
    # ne suffire pas (flake du 12/12/2026, photo restee a None).
    fin = time.monotonic() + 5.0
    while fen._photo is None and time.monotonic() < fin:
        fen._fen.update()
    return fen


def _verre(fen):
    """Le composite affiche, en PIL (le PhotoImage vit dans fen._photo)."""
    return ImageTk.getimage(fen._photo).convert("RGBA")


def test_comparateur_bascule_mode_et_borne_zoom(racine):
    import comparateur
    fen = _comparateur_pret(racine)
    try:
        assert fen.mode == "cote_a_cote"
        fen._basculer_mode()
        assert fen.mode == "reveal"
        fen._basculer_mode()
        assert fen.mode == "cote_a_cote"
        fen._zoomer(1e6)   # borne haute : le zoom synchronise ne depasse pas
        assert fen._zoom == comparateur._ZOOM_MAX
        fen._zoomer(1e-6)
        assert fen._zoom == comparateur._ZOOM_MIN
    finally:
        fen._fermer()


def test_comparateur_revelation_a_gauche_b_a_droite(racine):
    import comparateur
    fen = _comparateur_pret(racine)
    try:
        fen._basculer_mode()  # -> reveal
        fen._position_revelation(0.5)
        assert fen._photo is not None
        im = _verre(fen)
        largeur, hauteur = im.size
        assert largeur > 100 and hauteur > 100  # canvas mappe
        # gauche du curseur = A (rouge), droite = B (bleu)
        assert im.getpixel((largeur // 4, hauteur // 2))[0] > 128
        assert im.getpixel((3 * largeur // 4, hauteur // 2))[2] > 128
        # curseur a 10 % : la gauche redevient B
        fen._position_revelation(0.1)
        im = _verre(fen)
        largeur, hauteur = im.size
        assert im.getpixel((largeur // 4, hauteur // 2))[2] > 128
        # bornes du curseur
        fen._position_revelation(-5)
        assert fen._x_revelation == pytest.approx(
            comparateur._LIMITE_REVELATION)
        fen._position_revelation(5)
        assert fen._x_revelation == pytest.approx(
            1 - comparateur._LIMITE_REVELATION)
    finally:
        fen._fermer()


def test_comparateur_cote_a_cote(racine):
    fen = _comparateur_pret(racine)
    try:
        im = _verre(fen)
        largeur, hauteur = im.size
        # A cadre a gauche du separateur, B a droite
        assert im.getpixel((largeur // 4, hauteur // 2))[0] > 128
        assert im.getpixel((3 * largeur // 4, hauteur // 2))[2] > 128
    finally:
        fen._fermer()