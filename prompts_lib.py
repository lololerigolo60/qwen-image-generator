# Bibliothèque de prompts et de styles (T3.3).
# Standard library only : aucun import de customtkinter / torch / diffusers.
# prompts.json = {"favoris": [prompt, ...], "styles": [{"nom": ..., "texte": ...}]}
# même contrat que file_travaux.py : fichier absent/vide/corrompu -> structure
# vide sans lever d'exception.
import json
import os
import re

_DOSSIER = os.path.dirname(os.path.abspath(__file__))
CHEMIN_PROMPTS = os.path.join(_DOSSIER, "prompts.json")

# Corpus numéroté T3.3 : « [n] description » -> le numéro est retiré, le
# résultat reste consommable par file_travaux.analyser_prompts (T2.2).
NUM_DESC_RE = re.compile(r"^\s*\[(\d+)\]\s*")


def _vide():
    return {"favoris": [], "styles": []}


def _nettoyer(brut):
    """Valide la structure lue ; toute anomalie -> structure vide."""
    if not isinstance(brut, dict):
        return _vide()
    bruts = [brut.get(cle) for cle in ("favoris", "styles")]
    bruts = [v if isinstance(v, list) else [] for v in bruts]
    favoris = [p.strip() for p in bruts[0]
               if isinstance(p, str) and p.strip()]
    styles = [{"nom": str(s["nom"]), "texte": str(s.get("texte", ""))}
              for s in bruts[1] if isinstance(s, dict)
              and str(s.get("nom", "")).strip()]
    return {"favoris": favoris, "styles": styles}


def charger(chemin: str | None = None) -> dict:
    """Relit prompts.json ; absent/vide/corrompu -> structure vide."""
    fichier = chemin if chemin is not None else CHEMIN_PROMPTS
    try:
        with open(fichier, "r", encoding="utf-8") as f:
            return _nettoyer(json.load(f))
    except (OSError, ValueError):
        return _vide()


def sauver(donnees: dict, chemin: str | None = None) -> str:
    """Écrit la bibliothèque en JSON (indent 2, accents préservés)."""
    fichier = chemin if chemin is not None else CHEMIN_PROMPTS
    with open(fichier, "w", encoding="utf-8") as f:
        json.dump(_nettoyer(donnees), f, indent=2, ensure_ascii=False)
    return fichier


def ajouter_favori(donnees: dict, prompt: str) -> dict:
    """Ajoute `prompt` aux favoris (espaces rognés ; doublon et vide ignorés)
    et rend la structure modifiée."""
    p = prompt.strip()
    if p and p not in donnees["favoris"]:
        donnees["favoris"].append(p)
    return donnees


def ajouter_style(donnees: dict, nom: str, texte: str) -> dict:
    """Ajoute un style réutilisable ; un nom déjà pris est remplacé."""
    for s in donnees["styles"]:
        if s["nom"] == nom:
            s["texte"] = texte
            return donnees
    donnees["styles"].append({"nom": nom, "texte": texte})
    return donnees


def depuis_corpus(texte: str) -> list:
    """Import de corpus numéroté « [n] description » : préfixe retiré des
    lignes numérotées ; ligne sans numéro conservée telle quelle ; lignes
    vides ignorées. Le résultat alimente le lot T2.2."""
    prompts = []
    for ligne in texte.splitlines():
        ligne = NUM_DESC_RE.sub("", ligne).strip()
        if ligne:
            prompts.append(ligne)
    return prompts