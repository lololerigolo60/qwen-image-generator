# -*- coding: utf-8 -*-
"""Planche contact (etape 18 du plan chronologique) : export d'une selection
d'historique en ZIP — PNG originaux, planche annotée (reutilise
grille.assembler_grille : libelle « seed N | prompt ») et manifeste
planche.json (prompt, seed, date par fichier). Stdlib zipfile + Pillow ;
ni customtkinter, ni torch (même contrat que grille.py / historique.py).

Ruling (RECHERCHE §17) : ZIP plutot que PDF — le plan laisse le choix
(« Export PDF ou ZIP »), aucune bibliotheque PDF n'est dans les dependances
et le ZIP
preserve les originaux + metadonnees exactes. Aucun widget ici : l'UI
(ui_galerie._exporter_planche) choisit le fichier et appelle cette fonction.
"""
import json
import os
import tempfile
import zipfile

from PIL import Image

import grille


def exporter_planche(entrees, chemin_zip):
    """`entrees` : entrees d'historique ({"chemin", "reglages", "seed",
    "date"}) ; `chemin_zip` : destination. Ecrit planche.png + un PNG par
    entree + planche.json ; renvoie le chemin ecrit. Liste vide ->
    ValueError ; PNG illisible -> OSError laisse remonter (l'UI affiche le
    statut). Deux fichiers de meme nom (sous-dossiers journaliers) sont
    renommes deterministement (prefixe indexant), manifeste compris."""
    if not entrees:
        raise ValueError("rien à exporter")
    cellules = []
    manifeste = []
    vus = set()
    for i, e in enumerate(entrees):
        chemin = e["chemin"]
        with Image.open(chemin) as im:
            copie = im.copy()  # l'image fermee par le context manager
        reg = e.get("reglages") or {}
        seed = e.get("seed", reg.get("seed"))
        prompt = reg.get("prompt", "")
        nom = os.path.basename(chemin)
        if nom in vus:
            nom = f"{i:03d}_{nom}"
        vus.add(nom)
        cellules.append((f"seed {seed} | {prompt}", copie))
        manifeste.append({"fichier": nom, "prompt": prompt,
                          "seed": seed, "date": e.get("date", "")})
    with tempfile.TemporaryDirectory() as tmp:
        planche_tmp = os.path.join(tmp, "planche.png")
        grille.assembler_grille(cellules, planche_tmp)
        with zipfile.ZipFile(chemin_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(planche_tmp, "planche.png")
            for e, entree_man in zip(entrees, manifeste):
                z.write(e["chemin"], entree_man["fichier"])
            z.writestr("planche.json",
                       json.dumps(manifeste, ensure_ascii=False, indent=2))
    return chemin_zip