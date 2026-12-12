# File d'attente de travaux de génération (T2.1).
# Standard library only : aucun import de customtkinter / torch / diffusers.
# Un travail = {"reglages": dict figé, "etat": attente|en_cours|fait|echoue,
# "erreur": str}. Persistance JSON (file_travaux.json), même contrat que
# config.json / presets.json : fichier absent/vide/corrompu -> [] sans lever
# d'exception.
import itertools
import json
import os
import random
import re
import threading
import time

_DOSSIER = os.path.dirname(os.path.abspath(__file__))
CHEMIN_FILE = os.path.join(_DOSSIER, "file_travaux.json")

# États possibles d'un travail. « en_cours » n'est jamais relu : un fichier
# recovery après crash remet le travail en attente (il n'a pas abouti).
ETATS = ("attente", "en_cours", "fait", "echoue")

# Sérialise les écritures (worker de génération + thread Tk peuvent sauver
# la file concurremment) : un écriture entrecoupée laisserait un JSON partiel.
_VERROU = threading.Lock()


def creer_travail(reglages: dict) -> dict:
    """Fige une copie des réglages courants dans un travail en attente."""
    return {"reglages": dict(reglages), "etat": "attente", "erreur": ""}


def ajouter(file: list, travail: dict) -> None:
    file.append(travail)


def retirer(file: list, index: int):
    """Retire le travail à l'index donné ; None si l'index est hors bornes."""
    if 0 <= index < len(file):
        return file.pop(index)
    return None


def deplacer(file: list, i: int, j: int) -> bool:
    """Déplace le travail de l'index i vers l'index j ; False si hors bornes."""
    n = len(file)
    if not (0 <= i < n and 0 <= j < n):
        return False
    file.insert(j, file.pop(i))
    return True


def prochain(file: list):
    """Premier travail « attente », ou None si la file est terminée."""
    for t in file:
        if t.get("etat") == "attente":
            return t
    return None


def _nettoyer(brut):
    """Valide une entrée lue ; None si l'entrée est invalide."""
    if not isinstance(brut, dict) or not isinstance(brut.get("reglages"), dict):
        return None
    etat = brut.get("etat")
    if etat not in ETATS or etat == "en_cours":
        etat = "attente"  # crash pendant la génération : à rejouer
    return {"reglages": dict(brut["reglages"]), "etat": etat,
            "erreur": str(brut.get("erreur", ""))}


def sauver(file: list, chemin: str | None = None) -> str:
    """Écrit la file en JSON (indent 2, accents préservés) ; retourne le chemin."""
    fichier = chemin if chemin is not None else CHEMIN_FILE
    donnees = [_nettoyer(t) or t for t in file]  # defense : jamais de dict bizarre
    with _VERROU:
        dossier = os.path.dirname(fichier)
        if dossier:
            os.makedirs(dossier, exist_ok=True)
        # Ecriture ATOMIQUE (tmp + os.replace) : un lecteur (API etape 28,
        # CLI etape 27, application) ne voit jamais un fichier a moitie
        # ecrit, et un crash ne corrompt plus la file.
        tmp = fichier + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(donnees, f, indent=2, ensure_ascii=False)
        # Windows : os.replace peut se heurter a un lecteur qui tient le
        # fichier ouvert (PermissionError transitoire) -> quelques tentatives.
        for tentative in range(10):
            try:
                os.replace(tmp, fichier)
                break
            except PermissionError:
                if tentative == 9:
                    raise
                time.sleep(0.05)
    return fichier


def charger(chemin: str | None = None) -> list:
    """Relit la file ; fichier absent/vide/corrompu -> [] (jamais d'exception).
    Les entrées invalides sont ignorées ; « en_cours » redevient « attente »."""
    fichier = chemin if chemin is not None else CHEMIN_FILE
    try:
        with open(fichier, "r", encoding="utf-8") as f:
            brut = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(brut, list):
        return []
    return [t for t in (_nettoyer(e) for e in brut) if t is not None]


# ---------------------------------------------------------------------------
# T2.2 : listes de prompts (« lot ») : analyse pure, sans UI ni GPU.

# Variable = {v1|v2|...} : le groupe doit contenir au moins une barre, sinon
# un littéral comme {json} dans un prompt serait mangé.
_VARIABLE = re.compile(r"\{([^{}|]*\|[^{}]*)\}")


def analyser_prompts(texte: str, blocs: bool = False) -> list:
    """Découpe un texte en prompts. Deux modes, car les deux formats de la
    spec produisent des fichiers structurellement identiques : aucun parseur
    ne peut deviner lequel est lequel, le choix est explicite.
    - défaut « un prompt par ligne » : chaque ligne non vide = un prompt ;
    - blocs=True : les lignes vides séparent les prompts, les lignes
      consécutives d'un bloc sont jointes par des espaces (prompt multiligne).
    Texte vide -> []."""
    prompts = []
    bloc: list = []
    for ligne in texte.splitlines():
        if ligne.strip():
            if blocs:
                bloc.append(ligne.strip())
            else:
                prompts.append(ligne.strip())
        elif bloc:
            prompts.append(" ".join(bloc))
            bloc = []
    if bloc:
        prompts.append(" ".join(bloc))
    return prompts


def tirer_variables(prompt: str, rng=None) -> str:
    """Remplace chaque {a|b|c} par un tirage aléatoire (rng injectable pour
    les tests ; défaut : random au module)."""
    source = rng if rng is not None else random
    return _VARIABLE.sub(
        lambda m: source.choice([v.strip() for v in m.group(1).split("|")]),
        prompt)


def produire_variables(prompt: str) -> list:
    """Décline chaque {a|b|c} en produit cartésien : une entrée par variante
    (ordre itertools.product : la variable la plus à gauche varie en dernier)."""
    morceaux = _VARIABLE.split(prompt)  # [texte, contenu, texte, ..., texte]
    groupes = [[morceau] if i % 2 == 0
               else [v.strip() for v in morceau.split("|")]
               for i, morceau in enumerate(morceaux)]
    return ["".join(cle) for cle in itertools.product(*groupes)]


# ---------------------------------------------------------------------------
# Etape 24 : wildcards __nom__ lus dans wildcards/nom.txt, combinables avec
# {a|b} : la résolution a lieu à la création des travaux (même mode que les
# variables), jamais pendant la génération.

# Nom de wildcard : lettres, chiffres, _ et - ; « : » pour les corpus
# préfixés « corpus: » (etape 25).
_WILDCARD = re.compile(r"__([A-Za-z0-9_:-]+)__")

# Au-delà de ce nombre de travaux, le dialogue de lot demande confirmation.
SEUIL_CONFIRMATION_LOT = 200


def charger_wildcards(nom: str, dossier: str | None = None) -> list:
    """Lit wildcards/nom.txt : une entrée par ligne non vide (espaces
    retirés, BOM toléré). Dossier par défaut : wildcards/ à côté de ce
    module. Fichier absent, vide ou illisible -> ValueError explicite.
    Préfixe « corpus: » (etape 25) : le fichier est lu au format numéroté
    « [n] description » via prompts_lib.depuis_corpus (le numéro est
    retiré, les lignes sans numéro sont conservées)."""
    import prompts_lib
    base = dossier if dossier is not None else os.path.join(_DOSSIER, "wildcards")
    if nom.startswith("corpus:"):
        chemin = os.path.join(base, nom[len("corpus:"):] + ".txt")
        try:
            with open(chemin, encoding="utf-8-sig") as f:
                lignes = prompts_lib.depuis_corpus(f.read())
        except OSError:
            raise ValueError(f"Corpus inconnu : {chemin}") from None
        if not lignes:
            raise ValueError(f"Corpus vide : {chemin}")
        return lignes
    chemin = os.path.join(base, f"{nom}.txt")
    try:
        with open(chemin, encoding="utf-8-sig") as f:
            lignes = [l.strip() for l in f if l.strip()]
    except OSError:
        raise ValueError(f"Wildcard inconnu : {chemin}") from None
    if not lignes:
        raise ValueError(f"Wildcard vide : {chemin}")
    return lignes


def resoudre_wildcards(prompt: str, dossier: str | None = None, rng=None) -> str:
    """Remplace chaque __nom__ par un tirage dans wildcards/nom.txt (rng
    injectable pour le déterminisme à seed fixe ; défaut : random au module,
    même contrat que tirer_variables)."""
    source = rng if rng is not None else random
    return _WILDCARD.sub(
        lambda m: source.choice(charger_wildcards(m.group(1), dossier)),
        prompt)


def produire_wildcards(prompt: str, dossier: str | None = None) -> list:
    """Décline chaque __nom__ en produit cartésien : une entrée par
    combinaison (même ordre que produire_variables)."""
    morceaux = _WILDCARD.split(prompt)
    groupes = [[morceau] if i % 2 == 0
               else charger_wildcards(morceau, dossier)
               for i, morceau in enumerate(morceaux)]
    return ["".join(cle) for cle in itertools.product(*groupes)]


def decliner_prompt(prompt: str, mode: str = "aucune",
                    dossier: str | None = None, rng=None) -> list:
    """Variantes finales d'un prompt de lot, wildcards __nom__ comprises,
    dans le vocabulaire de mode du dialogue (« aucune », « tirage »,
    « produit cartésien »). Wildcards résolues d'abord, puis {a|b}. Le
    plafond SEUIL_CONFIRMATION_LOT est décidé par l'appelant (UI)."""
    if mode == "produit cartésien":
        sortie = []
        for p in produire_wildcards(prompt, dossier):
            sortie.extend(produire_variables(p))
        return sortie
    if mode == "tirage":
        source = rng if rng is not None else random
        p = resoudre_wildcards(prompt, dossier, rng=source)
        return [tirer_variables(p, rng=source)]
    return [prompt]