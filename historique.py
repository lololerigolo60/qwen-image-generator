# -*- coding: utf-8 -*-
"""Historique persistant des images generees (PLAN_AGENT T1.1).

Index JSON Lines (`index.jsonl` a cote des images) + miniatures
(`.thumb.jpg` ~256 px, creees a la demande). Stdlib + Pillow uniquement :
ni customtkinter, ni torch (contrat technique PLAN_AGENT §1). send2trash
est utilise s'il est installable, sinon repli sur `_corbeille/`.
"""
import json
import os
import shutil
from datetime import datetime

from PIL import Image

_TAILLE_MINIATURE = 256  # cote max des miniatures (.thumb.jpg)
_CLES_ENTIERS = ("seed", "seed_demandee", "steps", "cfg", "largeur",
                 "hauteur", "nombre_images")


def _normaliser(chemin):
    """Compare deux chemins sans se soucier de la casse ni du relatif/absolu."""
    return os.path.normcase(os.path.abspath(chemin))


def _tags_valides(valeur):
    """Etape 32 : forme propre d'une valeur `tags` d'entree : liste de chaines
    non vides, sans doublon (comparaison insensible a la casse). Toute autre
    forme (absente, chaine, nombre, ...) vaut [] ; les elements non chaines
    sont convertis en chaine. Utilisee pour la migration douce des anciennes
    lignes (a la lecture) et pour normaliser definir_tags()."""
    if not isinstance(valeur, list):
        return []
    tags, vus = [], set()
    for t in valeur:
        t = str(t).strip()
        if t and t.casefold() not in vus:
            vus.add(t.casefold())
            tags.append(t)
    return tags


def lire_meta(chemin):
    """Metadonnees d'un PNG : .json lateral si present et valide, sinon
    chunks tEXt (valeurs alors des chaines : reconverties ici).

    Fonction publique (extraction T1.2) : l'UI la réutilise pour charger les
    reglages d'une image choisie ou d'une entree d'historique, hors index.
    """
    lateral = chemin + ".json"
    if os.path.isfile(lateral):
        try:
            with open(lateral, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass  # lateral illisible : on tente les chunks du PNG
    try:
        with Image.open(chemin) as im:
            brut = im.text or {}
    except (OSError, ValueError):
        return {}
    meta = {}
    for cle, val in brut.items():
        if cle in _CLES_ENTIERS:
            try:
                val = int(val)
            except ValueError:
                pass  # tEXt inattendu : la chaine brute est conservee
        elif cle == "seed_aleatoire":
            val = str(val).strip().lower() in ("true", "1")
        elif cle == "generation_secondes":
            try:
                val = float(val)
            except ValueError:
                pass  # idem : la chaine brute est conservee
        meta[cle] = val
    return meta


def duree_moyenne(entrees, largeur, hauteur, steps, offload=""):
    """T2.6 : durée moyenne de génération (secondes) des entrées correspondant
    au MÊME couple (résolution, steps, offload) ; 0.0 si aucune donnée
    exploitable (l'UI affiche alors l'estimation « inconnue »).

    La durée vient de `duree_s` (index) ou, en repli, de
    `reglages.generation_secondes` (entrées reconstruites depuis les chunks
    tEXt, dont les valeurs peuvent être des chaînes). Les durées <= 0 et les
    entrées aux valeurs non convertibles sont ignorées.

    `duree_s` couvre l'APPEL ENTIER (toutes les images) : la moyenne est
    ramenée au niveau PAR IMAGE (divisée par `reglages.nombre_images`,
    défaut 1 ; absent/invalide/<=0 compte pour 1), car l'UI la re-multiplie
    par nombre_images dans _estimer_travail.
    """
    durees = []
    for e in entrees:
        reg = e.get("reglages") or {}
        try:
            if (int(reg.get("largeur")) != int(largeur)
                    or int(reg.get("hauteur")) != int(hauteur)
                    or int(reg.get("steps")) != int(steps)):
                continue
        except (TypeError, ValueError):
            continue
        if str(reg.get("offload", "")) != str(offload):
            continue
        try:
            d = float(e.get("duree_s") or reg.get("generation_secondes") or 0.0)
        except (TypeError, ValueError):
            continue
        try:
            n = int(reg.get("nombre_images") or 1)
        except (TypeError, ValueError):
            n = 1
        if d > 0:
            durees.append(d / n if n > 0 else d)
    return sum(durees) / len(durees) if durees else 0.0


class Historique:
    """Index des images d'un dossier de sortie (une instance par dossier).

    Entree : {"chemin", "miniature", "reglages", "seed", "duree_s", "date",
    "favori", "tags"}. `reglages` porte les metadonnees telles que gravees
    par ui.py::_sauver_images (prompt, steps, cfg, seed, ...).
    """

    def __init__(self, dossier):
        self.dossier = dossier
        self._chemin_index = os.path.join(dossier, "index.jsonl")

    # -- lecture ---------------------------------------------------------

    def _entries(self):
        """Lit l'index ; le reconstruit s'il est absent ou illisible."""
        if not os.path.isfile(self._chemin_index):
            return self.reconstruire()
        try:
            with open(self._chemin_index, encoding="utf-8") as f:
                entrees = [json.loads(l) for l in f if l.strip()]
        except (OSError, ValueError):
            return self.reconstruire()  # index corrompu : on repart des PNG
        # Etape 32 : migration DOUCE des anciennes lignes (cle tags absente ou
        # de mauvais type) : normalisees en memoire, le fichier n'est reecrit
        # qu'a la prochaine ecriture habituelle (ajouter/favori/tags...).
        for e in entrees:
            e["tags"] = _tags_valides(e.get("tags"))
        return entrees

    def lister(self, texte="", favoris=False, ordre="desc", tag=""):
        """Entrees triees par date ; filtres : prompt (texte), favoris et
        tag (etape 32 : correspondance EXACTE d'un tag, insensible a la
        casse ; tag vide = pas de filtre).

        Ruling CHANGELOG T1.1 : parametres nommes d'apres les filtres reels
        attendus en T1.3 (recherche texte, favoris) au lieu de (filtre, tri).
        """
        entrees = self._entries()
        if texte:
            motive = texte.casefold()
            entrees = [e for e in entrees if motive in
                       str(e.get("reglages", {}).get("prompt", "")).casefold()]
        if favoris:
            entrees = [e for e in entrees if e.get("favori")]
        if tag:
            motive = tag.casefold()
            entrees = [e for e in entrees
                       if any(motive == str(t).casefold()
                              for t in e.get("tags", []))]
        return sorted(entrees, key=lambda e: e.get("date", ""),
                      reverse=ordre != "asc")

    # -- ecriture ---------------------------------------------------------

    def ajouter(self, entree):
        """Ajoute une entree a l'index (une ligne JSON) + sa miniature.

        L'index absent est d'abord reconstruit : les PNG d'une session
        precedente ne doivent pas disparaitre de la galerie a la premiere
        generation du nouveau programme.
        """
        entree = dict(entree)
        entrees = self._entries()  # reconstruit si l'index est absent/corrompu
        entree.setdefault("reglages", {})
        entree.setdefault("seed", None)
        entree.setdefault("duree_s", 0.0)
        entree.setdefault("date", datetime.now().isoformat(timespec="seconds"))
        entree.setdefault("favori", False)
        entree.setdefault("tags", [])
        entree["miniature"] = self.creer_miniature(entree["chemin"])
        # Le PNG vient d'etre ecrit sur disque : la reconstruction eventuelle
        # l'a deja indexe ; on remplace son entree par la vraie (seed mesuree).
        cible = _normaliser(entree["chemin"])
        entrees = [e for e in entrees
                   if _normaliser(e.get("chemin", "")) != cible]
        entrees.append(entree)
        self._ecrire_index(entrees)
        return entree

    def basculer_favori(self, chemin):
        """Bascule le favori d'une entree ; renvoie le nouvel etat, None
        si le chemin est inconnu de l'index."""
        cible = _normaliser(chemin)
        entrees = self._entries()
        trouve = None
        for e in entrees:
            if _normaliser(e.get("chemin", "")) == cible:
                e["favori"] = not e.get("favori", False)
                trouve = e["favori"]
        if trouve is not None:
            self._ecrire_index(entrees)
        return trouve

    def definir_tags(self, chemin, tags):
        """Etape 32 : remplace la liste de tags d'une entree (normalisee par
        _tags_valides) ; renvoie la liste ecrite, None si le chemin est
        inconnu de l'index."""
        cible = _normaliser(chemin)
        entrees = self._entries()
        trouve = None
        for e in entrees:
            if _normaliser(e.get("chemin", "")) == cible:
                e["tags"] = _tags_valides(tags)
                trouve = e["tags"]
        if trouve is not None:
            self._ecrire_index(entrees)
        return trouve

    def supprimer(self, chemin, corbeille=True):
        """Retire une entree de l'index ; PNG + .json + miniature partent
        vers la corbeille (ou sont supprimes si corbeille=False)."""
        cible = _normaliser(chemin)
        entrees = self._entries()
        miniature = ""
        restantes = []
        for e in entrees:
            if _normaliser(e.get("chemin", "")) == cible:
                miniature = e.get("miniature", "")
            else:
                restantes.append(e)
        fichiers = [f for f in (chemin, chemin + ".json", miniature)
                   if f and os.path.isfile(f)]
        if corbeille:
            self._vers_corbeille(fichiers)
        else:
            for f in fichiers:
                os.remove(f)
        self._ecrire_index(restantes)

    def _vers_corbeille(self, chemins):
        """send2trash si installable, sinon deplacement vers _corbeille/."""
        try:
            from send2trash import send2trash
        except ImportError:
            send2trash = None
        if send2trash is not None:
            for c in chemins:
                send2trash(c)
            return
        corbeille = os.path.join(self.dossier, "_corbeille")
        os.makedirs(corbeille, exist_ok=True)
        for c in chemins:
            shutil.move(c, os.path.join(corbeille, os.path.basename(c)))

    def _ecrire_index(self, entrees):
        with open(self._chemin_index, "w", encoding="utf-8") as f:
            for e in entrees:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # -- reconstruction ----------------------------------------------------

    def reconstruire(self):
        """Reconstruit l'index depuis les PNG presents sur disque et le
        renvoie. Le .json lateral prime sur les chunks tEXt ; les
        miniatures ne sont PAS creees ici : la galerie les lit a la demande
        (chargement paresseux, T1.3), jamais en masse au demarrage.

        Recursif (T1.4) : les sous-dossiers journaliers sont indexes par
        l'historique de la racine ; _corbeille/ est saute (les PNG y sont
        deja retires de l'index par supprimer()).
        """
        entrees = []
        for racine, dossiers, _fichiers in os.walk(self.dossier):
            dossiers[:] = [d for d in dossiers if d != "_corbeille"]
            for nom in sorted(os.listdir(racine)):
                if nom.lower().endswith(".png"):
                    entrees.append(self._entree_depuis_png(
                        os.path.join(racine, nom)))
        self._ecrire_index(entrees)
        return entrees

    def _entree_depuis_png(self, chemin):
        meta = lire_meta(chemin)
        if not meta.get("date"):
            # Ancien PNG sans date : l'horodatage du fichier fait foi (tri).
            meta["date"] = datetime.fromtimestamp(
                os.path.getmtime(chemin)).isoformat(timespec="seconds")
        return {"chemin": chemin,
                "miniature": chemin + ".thumb.jpg",
                "reglages": meta,
                "seed": meta.get("seed"),
                "duree_s": meta.get("generation_secondes", 0.0),
                "date": meta.get("date", ""),
                "favori": False,
                "tags": []}

    # -- miniatures ---------------------------------------------------------

    def creer_miniature(self, chemin):
        """Cree <chemin>.thumb.jpg (~256 px) s'il n'existe pas ; renvoie le
        chemin de la miniature ou "" si le PNG est absent/illisible.

        JPEG ne gere pas la transparence : conversion RGB (alpha perdu,
        acceptable pour une miniature). Appelee paresseusement par la
        galerie (T1.3) et par ajouter() ; jamais en masse au demarrage.
        """
        if not chemin or not os.path.isfile(chemin):
            return ""
        miniature = chemin + ".thumb.jpg"
        if os.path.isfile(miniature):
            return miniature
        try:
            with Image.open(chemin) as im:
                im.thumbnail((_TAILLE_MINIATURE, _TAILLE_MINIATURE))
                im.convert("RGB").save(miniature, "JPEG", quality=85)
        except (OSError, ValueError):
            return ""  # PNG illisible : la galerie afficha un remplacement
        return miniature