# -*- coding: utf-8 -*-
"""Grille de paramètres (T2.5) : faire varier 1 ou 2 paramètres
(steps, cfg, scheduler, shift, seed) et assembler les résultats en une
planche annotée. Stdlib + Pillow uniquement : ni customtkinter, ni torch
(contrat technique PLAN_AGENT §1) ; aucune génération ici (l'UI boucle)."""
import itertools
import math

from PIL import Image, ImageDraw, ImageFont

PARAMETRES = ("steps", "cfg", "scheduler", "shift", "seed")

# Types natifs des valeurs de grille : les champs du dialogue sont des
# chaînes ; scheduler reste une chaîne, les autres sont recastés.
_TYPES = {"steps": int, "seed": int, "cfg": float, "shift": float}

_BANDEAU = 20  # hauteur du bandeau de texte sous chaque cellule (px)


def construire_cellules(reglages, parametres):
    """Décline les réglages de base en une cellule par combinaison.

    - `parametres` : liste de (nom, [valeurs en chaînes]), 1 ou 2 paires
      (noms dans PARAMETRES) ; ValueError sinon, ou si une liste est vide,
      ou si une valeur n'est pas convertible au type du paramètre.
    - retour : [(libellé, réglages en dur), ...] en produit cartésien --
      la variable la plus à gauche varie en dernier, même ordre que
      file_travaux.produire_variables (T2.2). La base n'est pas mutée.
    """
    if not 1 <= len(parametres) <= 2:
        raise ValueError("la grille fait varier 1 ou 2 paramètres")
    noms, groupes = [], []
    for nom, valeurs in parametres:
        if nom not in PARAMETRES:
            raise ValueError(f"paramètre inconnu : {nom}")
        valeurs = [str(v).strip() for v in valeurs if str(v).strip()]
        if not valeurs:
            raise ValueError(f"aucune valeur pour {nom}")
        cast = _TYPES.get(nom)
        groupes.append([cast(v) if cast else v for v in valeurs])
        noms.append(nom)
    cellules = []
    for combo in itertools.product(*groupes):
        r = dict(reglages)
        morceaux = []
        for nom, val in zip(noms, combo):
            r[nom] = val
            morceaux.append(f"{nom}={val}")
        cellules.append((" ".join(morceaux), r))
    return cellules


def assembler_grille(cellules, chemin, taille=256):
    """Assemble [(libellé, image PIL)] en UNE planche PNG annotée.

    Grille d'au plus 4 colonnes ; chaque image est réduite pour tenir dans
    `taille` px (transparence préservée via collage avec masque alpha) ;
    le libellé (jusqu'à 40 caractères) est dessiné en noir sous la cellule.
    Renvoie le chemin écrit. Liste vide -> ValueError.
    """
    n = len(cellules)
    if n == 0:
        raise ValueError("rien à assembler")
    colonnes = min(4, math.ceil(math.sqrt(n)))
    planche = Image.new("RGB",
                        (colonnes * taille,
                         math.ceil(n / colonnes) * (taille + _BANDEAU)),
                        "white")
    dessin = ImageDraw.Draw(planche)
    police = ImageFont.load_default()
    for i, (libelle, im) in enumerate(cellules):
        x = (i % colonnes) * taille
        y = (i // colonnes) * (taille + _BANDEAU)
        v = im.copy()
        v.thumbnail((taille, taille))
        planche.paste(v, (x + (taille - v.width) // 2,
                          y + (taille - v.height) // 2),
                      v if v.mode == "RGBA" else None)
        dessin.text((x + 2, y + taille + 3), libelle[:40],
                    fill="black", font=police)
    planche.save(chemin, format="PNG")
    return chemin