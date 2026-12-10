# -*- coding: utf-8 -*-
"""Téléchargement et contrôle de présence du modèle Qwen/Qwen-Image-2.1.

Standard library + huggingface_hub uniquement : PAS de torch, PAS de customtkinter.
Aucun accès réseau hors de ``telecharger()`` — ``etat_modele()`` inspecte le disque seul.
"""

import os
import threading
import time

# Dépôt Hugging Face du modèle (identifiant fixe du projet).
REPO_ID = "Qwen/Qwen-Image-2.1"

# Fichiers indispensables pour charger le pipeline. Les chemins sont relatifs
# au dossier de cache ; une entrée se terminant par "/" désigne un dossier.
FICHIERS_INDISPENSABLES = [
    "model_index.json",
    "scheduler/scheduler_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/model-00001-of-00004.safetensors",
    "text_encoder/model-00002-of-00004.safetensors",
    "text_encoder/model-00003-of-00004.safetensors",
    "text_encoder/model-00004-of-00004.safetensors",
    "processor/",
]

# Poids par composant (octets, issus de RECHERCHE.md §1 — liste des fichiers du
# dépôt Hugging Face). Servent uniquement à estimer la progression : la
# complétude est jugée sur la présence des fichiers, jamais sur ces tailles.
TAILLES_COMPOSANTS = {
    "transformer": 14_230_284_408,
    "text_encoder": 17_516_282_488,
    "vae": 1_350_989_512,
    "processor": 19_000_000,
}


class ErreurTelechargement(Exception):
    """Échec du téléchargement (réseau, disque, dépôt introuvable, dépendance)."""


class TelechargementAnnule(Exception):
    """L'utilisateur a annulé le téléchargement."""


class ModeleDejaComplet(Exception):
    """Le cache local contient déjà tous les fichiers indispensables."""


# Garde anti-double-worker : après annulation, le worker daemon peut survivre
# à telecharger() ; sans ce garde, une relance lancerait un second
# snapshot_download concurrent sur le même dossier (deux écritures sur les
# mêmes fichiers).
_verrou_travail = threading.Lock()
_travailleur_courant = None


def dossier_modele(reglages: dict) -> str:
    """Résout le dossier de cache du modèle.

    ``chemin_modele`` non vide → utilisé tel quel (dossier local explicite).
    Sinon → ``dossier_modele`` (défaut : <script>/modeles via configuration).
    """
    r = reglages if isinstance(reglages, dict) else {}
    explicite = (r.get("chemin_modele") or "").strip()
    if explicite:
        return explicite
    dossier = (r.get("dossier_modele") or "").strip()
    if dossier:
        return dossier
    import configuration  # standard library, pas de circularité coûteuse
    return configuration.DEFAUTS["dossier_modele"]


def fichiers_attendu() -> list:
    """Liste (copie) des fichiers/dossiers indispensables, relatifs."""
    return list(FICHIERS_INDISPENSABLES)


def _taille_entree(dossier: str, entree: str) -> int:
    chemin = os.path.join(dossier, *entree.split("/"))
    if entree.endswith("/"):
        total = 0
        if os.path.isdir(chemin):
            for racine, _, fichiers in os.walk(chemin):
                for nom in fichiers:
                    try:
                        total += os.path.getsize(os.path.join(racine, nom))
                    except OSError:
                        pass
        return total
    for candidat in (chemin, chemin + ".incomplete"):
        if os.path.isfile(candidat):
            try:
                return os.path.getsize(candidat)
            except OSError:
                return 0
    return 0


def poids_total() -> int:
    """Octet total attendu (~31 Go), calculé depuis TAILLES_COMPOSANTS ; 0 si inconnu."""
    try:
        return sum(v for v in TAILLES_COMPOSANTS.values() if isinstance(v, int) and v > 0)
    except Exception:
        return 0


def etat_modele(reglages: dict) -> dict:
    """État du cache local SANS téléchargement ni réseau.

    Retourne {"complet": bool, "present": [..], "manquant": [..], "octets": int}.
    ``complet=False`` si le dossier n'existe pas.
    """
    dossier = dossier_modele(reglages)
    present, manquant, octets = [], [], 0
    for entree in FICHIERS_INDISPENSABLES:
        chemin = os.path.join(dossier, *entree.split("/"))
        ok = os.path.isdir(chemin) if entree.endswith("/") else os.path.isfile(chemin)
        (present if ok else manquant).append(entree)
        octets += _taille_entree(dossier, entree)
    return {
        "complet": bool(os.path.isdir(dossier)) and not manquant,
        "present": present,
        "manquant": manquant,
        "octets": octets,
    }


def _lever_explicite(e: BaseException) -> None:
    """Convertit une exception huggingface_hub en ErreurTelechargement en français."""
    nom = type(e).__name__
    message = str(e)
    bas = message.lower()
    if nom in ("RepositoryNotFoundError", "EntryNotFoundError", "HFValidationError", "LocalEntryNotFoundError"):
        raise ErreurTelechargement(
            f"Dépôt Hugging Face introuvable ou inconnu ({REPO_ID}) : {message}"
        ) from e
    if "no space" in bas or "enospc" in bas or "disk full" in bas:
        raise ErreurTelechargement(
            "Disque plein : espace insuffisant pour stocker le modèle (~31 Go). "
            f"Détail : {message}"
        ) from e
    if isinstance(e, OSError):
        raise ErreurTelechargement(
            f"Échec réseau ou disque pendant le téléchargement : {message}"
        ) from e
    if any(motif in nom for motif in ("Connection", "Timeout", "HTTP", "Request", "Remote", "Gated")):
        raise ErreurTelechargement(
            f"Échec réseau pendant le téléchargement (repo {REPO_ID}) : {message}"
        ) from e
    raise ErreurTelechargement(f"Téléchargement impossible : {message}") from e


def _patterns():
    p = [e for e in FICHIERS_INDISPENSABLES if not e.endswith("/")]
    p.append("processor/*")
    return p


def telecharger(reglages: dict, on_progression=None, annulation=None) -> str:
    """Télécharge le modèle dans le dossier de cache ; retourne le dossier.

    ``on_progression(fraction: float 0..1, message: str)`` appelé régulièrement.
    ``annulation`` : threading.Event ; une fois set, lève TelechargementAnnule.
    Lève ModeleDejaComplet si le cache est déjà complet ; ErreurTelechargement
    avec message français en cas de disque plein / réseau KO / dépôt introuvable.
    NB : la variable d'environnement HF_HUB_ENABLE_HF_TRANSFER est laissée telle
    quelle (ni forcée, ni supprimée).
    """
    dossier = dossier_modele(reglages)
    etat = etat_modele(reglages)
    if etat["complet"]:
        raise ModeleDejaComplet(
            f"Le modèle est déjà complet dans « {dossier} » : aucun téléchargement nécessaire."
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ErreurTelechargement(
            "La bibliothèque huggingface_hub n'est pas installée : installez les "
            f"dépendances (lancer.bat) avant de télécharger. Détail : {e}"
        ) from e

    os.makedirs(dossier, exist_ok=True)
    attendu = max(poids_total(), 1)
    erreurs: dict = {}

    def _tache():
        try:
            # max_workers=4 ; hf_transfer éventuellement activé via l'environnement.
            snapshot_download(
                repo_id=REPO_ID,
                local_dir=dossier,
                allow_patterns=_patterns(),
                max_workers=4,
            )
        except BaseException as e:  # re-levé côté thread principal
            erreurs["e"] = e

    if on_progression:
        on_progression(0.0, "Début du téléchargement du modèle (~31 Go)…")

    travailleur = threading.Thread(target=_tache, daemon=True)
    global _travailleur_courant
    with _verrou_travail:
        if _travailleur_courant is not None and _travailleur_courant.is_alive():
            raise ErreurTelechargement(
                "Un téléchargement est déjà en cours en arrière-plan (une "
                "annulation récente peut l'y laisser) : attendez sa fin avant "
                "de relancer.")
        _travailleur_courant = travailleur
    travailleur.start()
    while travailleur.is_alive():
        if annulation is not None and annulation.is_set():
            travailleur.join(timeout=3.0)
            raise TelechargementAnnule("Téléchargement annulé par l'utilisateur.")
        fraction = min(1.0, _octets_dossiers(dossier) / attendu)
        if on_progression:
            on_progression(fraction, f"Téléchargement en cours… {fraction * 100:.0f}%")
        time.sleep(1.0)
    travailleur.join()
    if "e" in erreurs:
        _lever_explicite(erreurs["e"])

    etat = etat_modele(reglages)
    if not etat["complet"]:
        raise ErreurTelechargement(
            "Téléchargement terminé mais le cache reste incomplet ; "
            f"fichiers manquants : {', '.join(etat['manquant'])}. Relancez le téléchargement."
        )
    if on_progression:
        on_progression(1.0, "Téléchargement terminé.")
    return dossier


def _octets_dossiers(dossier: str) -> int:
    """Octets déjà posés au disque (fichiers finaux + .incomplete) : estimation."""
    total = 0
    for entree in FICHIERS_INDISPENSABLES:
        total += _taille_entree(dossier, entree)
    return total
