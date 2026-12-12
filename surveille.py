# -*- coding: utf-8 -*-
"""Etape 30 : dossier surveillé. Chaque .txt déposé dans entree/ devient un
travail de la file (file_travaux). Standard library only.

Contrat :
- entree/ est créé s'il n'existe pas ; seuls les .txt DIRECTS sont pris
  (pas de récursion, les autres fichiers sont ignorés) ;
- un .txt est DÉPLACÉ vers entree/traites/ (nom suffixé _1, _2... si un
  homonyme y est déjà) : le déplacement EST la réservation, donc un
  fichier encore verrouillé par un éditeur (OSError au renommage) est
  simplement repris au cycle suivant, et un fichier déjà ingéré ne
  l'est jamais deux fois ;
- fichier vide (ou illisible) : déplacé dans traites/ mais aucun travail
  créé (visible pour l'utilisateur, jamais ré-ingéré) ;
- ingerer ne SAUVE PAS la file : l'appelant sauve une fois après la
  passe (même motif que l'import de lot, ui_file.py).

Nom ASCII sans accent, comme les autres fonctions du projet
(creer_travail, resoudre_wildcards...)."""
import os

import file_travaux

_DOSSIER = os.path.dirname(os.path.abspath(__file__))
CHEMIN_ENTREE = os.path.join(_DOSSIER, "entree")
SOUS_DOSSIER_TRAITES = "traites"


def _nom_libre(dossier: str, nom: str) -> str:
    """Chemin dans `dossier` pour `nom`, suffixé (_1, _2...) si déjà pris."""
    dest = os.path.join(dossier, nom)
    base, ext = os.path.splitext(nom)
    i = 1
    while os.path.exists(dest):
        dest = os.path.join(dossier, f"{base}_{i}{ext}")
        i += 1
    return dest


def ingerer(dossier: str, file: list, reglages: dict) -> int:
    """Ingère les .txt de `dossier` (en pratique CHEMIN_ENTREE) : chaque
    fichier non vide ajoute un travail à `file` (réglages de base figés,
    prompt = contenu du fichier) et le déplace dans dossier/traites/.
    Retourne le nombre de travaux ajoutés. Ne sauve pas la file (l'appelant
    le fait après la passe)."""
    os.makedirs(dossier, exist_ok=True)
    dossier_traites = os.path.join(dossier, SOUS_DOSSIER_TRAITES)
    os.makedirs(dossier_traites, exist_ok=True)
    ajoutes = 0
    for nom in sorted(os.listdir(dossier)):
        src = os.path.join(dossier, nom)
        if not nom.lower().endswith(".txt") or not os.path.isfile(src):
            continue
        dest = _nom_libre(dossier_traites, nom)
        try:
            os.rename(src, dest)  # réservation : verrouillé -> repris plus tard
        except OSError:
            continue
        try:
            with open(dest, encoding="utf-8-sig") as f:  # BOM toléré
                prompt = f.read().strip()
        except (OSError, UnicodeDecodeError):
            continue  # déjà dans traites/ : visible, pas de travail créé
        if not prompt:
            continue
        r = dict(reglages)
        r["prompt"] = prompt
        file_travaux.ajouter(file, file_travaux.creer_travail(r))
        ajoutes += 1
    return ajoutes