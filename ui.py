# -*- coding: utf-8 -*-
"""Interface graphique (CustomTkinter) du générateur Qwen-Image 2.1.

Toute la logique d'interface vit dans cette classe `Application`.
Les opérations longues (téléchargement, chargement du modèle, génération)
tournent dans des `threading.Thread(daemon=True)` qui ne touchent JAMAIS
un widget : ils déposent des messages dans un `queue.Queue`, vidé par
`self.after` dans le thread principal (Tk est mono-thread).

NOTE : `import ui` exige le module `customtkinter` (et `Pillow`).
Sans lui, un RuntimeError explicite est levé au niveau du module.
"""
import importlib.util
import json
import os
import queue
import re
import threading
import traceback
from datetime import datetime
from tkinter import Menu, filedialog, messagebox

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

import configuration
import file_travaux
import grille
import historique
import llm_local
import prompts_lib
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from PIL.PngImagePlugin import PngInfo

# Dossier du script + fichier de log des erreurs inattendues (à côté du script).
_DOSSIER = os.path.dirname(os.path.abspath(__file__))
_CHEMIN_LOG = os.path.join(_DOSSIER, "erreurs.log")
# Rotation de erreurs.log a ~1 Mo (D9) : l'ancien contenu part dans
# erreurs.log.1 (remplace a chaque rotation), le log repart ensuite a zero.
_TAILLE_LOG_MAX = 1_000_000

# T1.3 : la galerie se charge par lots (60 miniatures au depart, le reste
# a la demande) : critere « 1000 entrees, < 1 s d'affichage initial ».
_LOT_GALERIE = 60


def _demander_texte(titre, invite):
    """Dialogue de saisie texte (CustomTkinter). tkinter.messagebox n'a PAS
    d'askstring (elle n'existe que dans simpledialog) : on utilise
    ctk.CTkInputDialog, qui rend None si annulé, la saisie rognée sinon."""
    dialogue = ctk.CTkInputDialog(title=titre, text=invite)
    valeur = dialogue.get_input()
    return valeur.strip() if isinstance(valeur, str) else None


# T3.3 BugFix : une vue pleine élargit le CTkOptionMenu (dynamic_resizing
# vaut True par défaut dans customtkinter 6) et pousse les autres boutons
# de la ligne hors de la colonne. Les favoris s'affichent donc tronqués et
# numérotés ; le texte complet est retrouvé par le numéro (_favori_choisi).
_APERCU_FAVORI = 30


def _vue_favori(index, prompt):
    """Vue courte d'un favori pour le menu déroulant : « N. début… »."""
    apercu = prompt[:_APERCU_FAVORI]
    return f"{index + 1}. {apercu}" + ("…" if len(prompt) > _APERCU_FAVORI else "")


def _favori_choisi(choix, favoris):
    """Texte complet du favori affiché « N. … » ; None si « (aucun) » ou
    numéro hors plage."""
    m = re.match(r"^(\d+)\.\s", choix or "")
    if m:
        i = int(m.group(1)) - 1
        if 0 <= i < len(favoris):
            return favoris[i]
    return None


class _MenuDeroulant:
    """Remplace CTkOptionMenu : la liste defile a la molette dans une
    fenetre pop-up. Les menus Tk n'ont pas de defilement (aucune notion
    de molette ni de hauteur limitee) ; 153 styles debordent l'ecran.
    API limitee au necessaire : configure(values=...), set(), get().
    # ponytail: fermeture par clic-hors ou choix d'une entree seulement ;
    # navigation clavier non geree."""

    _LARGEUR_LISTE = 400
    _HAUTEUR_LISTE_MAX = 300

    def __init__(self, parent, largeur=140):
        self._commande = None
        self._valeurs = []
        self._choix = "(aucun)"
        self._fenetre = None
        self.bouton = ctk.CTkButton(parent, text="(aucun)", width=largeur,
                                    anchor="w", command=self._ouvrir)

    def configure(self, **kwargs):
        if "command" in kwargs:
            self._commande = kwargs["command"]
        if "values" in kwargs:
            self._valeurs = list(kwargs["values"])
            if self._choix not in self._valeurs:
                self.set(self._valeurs[0] if self._valeurs else "(aucun)")

    def set(self, valeur):
        self._choix = valeur
        self.bouton.configure(text=valeur)

    def get(self):
        return self._choix

    def _choisir(self, valeur):
        self.set(valeur)
        self._fermer()
        if self._commande:
            self._commande(valeur)

    def _ouvrir(self):
        if self._fenetre is not None:
            self._fermer()
            return
        fen = ctk.CTkToplevel(self.bouton)
        fen.overrideredirect(True)
        fen.attributes("-topmost", True)
        fen.geometry("+{}+{}".format(self.bouton.winfo_rootx(),
                                     self.bouton.winfo_rooty()
                                     + self.bouton.winfo_height()))
        liste = ctk.CTkScrollableFrame(
            fen, width=self._LARGEUR_LISTE,
            height=min(self._HAUTEUR_LISTE_MAX, 34 * len(self._valeurs) + 20))
        liste.pack(fill="both", expand=True)

        def molette(evt):
            liste._parent_canvas.yview_scroll(int(-evt.delta / 120), "units")

        for v in self._valeurs:
            b = ctk.CTkButton(liste, text=v, anchor="w", height=26,
                              command=lambda v=v: self._choisir(v))
            b.pack(fill="x", padx=2, pady=1)
            b.bind("<MouseWheel>", molette)
        liste.bind("<MouseWheel>", molette)
        self._fenetre = fen
        fen.bind_all("<Button-1>", self._cliquille_hors)

    def _cliquille_hors(self, evt):
        """Ferme au clic en dehors de la pop-up ET du bouton qui l'ouvre
        (sinon le relachement sur le bouton la rouvrirait immediatement)."""
        w = evt.widget
        while w is not None:
            if w is self._fenetre or w is self.bouton:
                return
            w = getattr(w, "master", None)
        self._fermer()

    def _fermer(self):
        if self._fenetre is None:
            return
        self._fenetre.unbind_all("<Button-1>")
        self._fenetre.destroy()
        self._fenetre = None


def _lot_suivant(entrees, deja_affichees, lot=_LOT_GALERIE):
    """Lot de chargement paresseux de la galerie : les `lot` entrees
    suivant `deja_affichees`. Renvoie (lot, nouveau_deja_affichees, fini)."""
    fin = min(deja_affichees + lot, len(entrees))
    return entrees[deja_affichees:fin], fin, fin >= len(entrees)

# Cache paresseux de l'import torch (D9) : la boucle VRAM (toutes les 2 s)
# ne doit pas re-importer torch a chaque tour.
_TORCH = None


def _importer_torch():
    """Importe torch UNE fois et le met en cache (niveau module)."""
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = torch
    return _TORCH


def _ecrire_log(texte):
    """Ajoute `texte` a erreurs.log ; rotation a ~1 Mo (D9)."""
    try:
        if os.path.getsize(_CHEMIN_LOG) > _TAILLE_LOG_MAX:
            os.replace(_CHEMIN_LOG, _CHEMIN_LOG + ".1")
    except OSError:
        pass  # fichier absent ou inaccessible : on continue en append normal
    try:
        with open(_CHEMIN_LOG, "a", encoding="utf-8") as f:
            f.write(texte)
    except OSError:
        pass  # journaliser ne doit jamais faire planter l'application


def _versions_installees():
    """Versions python/torch/diffusers/transformers ; paquet absent ou
    import raté -> note lisible (le diagnostic reste toujours possible)."""
    import sys
    versions = {"python": sys.version.split()[0]}
    for nom in ("torch", "diffusers", "transformers"):
        try:
            module = importlib.import_module(nom)
            versions[nom] = getattr(module, "__version__", "?")
        except Exception:
            versions[nom] = "non installé"
    return versions


def _info_gpu():
    """Nom du GPU et VRAM totale ; état lisible si CUDA indisponible."""
    try:
        torch = _importer_torch()
        if not torch.cuda.is_available():
            return "aucun GPU CUDA"
        libre, total = torch.cuda.mem_get_info()
        return (f"{torch.cuda.get_device_name(0)} ; "
                f"{total / 1024 ** 3:.1f} Go au total, "
                f"{libre / 1024 ** 3:.1f} Go libres")
    except Exception:
        return "indisponible"


def _texte_diagnostic(reglages, versions, gpu, memoire, chemin_log,
                      nb_lignes=30):
    """Construit le texte copié par « Copier le diagnostic » (étape 7).

    Pure : aucune fenêtre Tk, aucun import lourd — les données sont
    collectées par l'appelant. Les prompts utilisateur (prompt,
    prompt_negatif) sont exclus du bloc réglages ; le texte se termine par
    les `nb_lignes` dernières lignes d'erreurs.log (note si le fichier
    est absent).
    """
    lignes = ["=== Diagnostic (generateur Qwen-Image 2.1) ===",
              "Versions : " + " ; ".join(f"{k} {v}" for k, v in versions.items()),
              f"GPU : {gpu}",
              (f"VRAM : {memoire['alloue_go']:.1f} Go alloués, "
               f"{memoire['reserve_go']:.1f} Go réservés, "
               f"{memoire['libre_go']:.1f} Go libres") if memoire
              else "VRAM : inconnue",
              "Réglages :"]
    for cle in sorted(reglages):
        if cle not in ("prompt", "prompt_negatif"):
            lignes.append(f"  {cle}: {reglages[cle]}")
    lignes.append(f"{nb_lignes} dernières lignes d'erreurs.log :")
    try:
        with open(chemin_log, "r", encoding="utf-8", errors="replace") as f:
            contenu = f.readlines()[-nb_lignes:]
    except OSError:
        contenu = ["(erreurs.log absent)"]
    lignes.extend(l.rstrip("\n") for l in contenu)
    return "\n".join(lignes)


def _triton_disponible():
    """Triton importable ? Requisite par le « mode rapide » (torch.compile,
    D10/T0.8) ; sans lui la case est masquee dans l'interface."""
    return importlib.util.find_spec("triton") is not None


def _entier(valeur):
    """Convertit une metadonnee (entier, chaine numerique tEXt...) en
    entier ; None si non convertible (les booléens sont exclus)."""
    try:
        return int(str(valeur).strip())
    except (TypeError, ValueError):
        return None


def _reglages_depuis_meta(meta):
    """Convertit les metadonnees d'un PNG (ecrites par _sauver_images) en
    reglages d'application (T1.2). Seules les cles portees par la meta sont
    rendues : les reglages non graves (offload, scheduler, VAE, tiling)
    restent ceux de l'UI — l'appelant fusionne avec les siens."""
    r = {}
    for cle in ("prompt", "prompt_negatif"):
        if isinstance(meta.get(cle), str):
            r[cle] = meta[cle]
    for cle in ("steps", "nombre_images"):
        valeur = _entier(meta.get(cle))
        if valeur is not None:
            r[cle] = valeur
    try:
        r["cfg"] = float(str(meta.get("cfg")).strip())
    except (TypeError, ValueError):
        pass  # cfg absent ou illisible : le reglage courant est conserve
    largeur, hauteur = _entier(meta.get("largeur")), _entier(meta.get("hauteur"))
    for cle, (l, h) in configuration.RESOLUTIONS.items():
        if (l, h) == (largeur, hauteur):
            r["resolution"] = cle
            break
    seed = _entier(meta.get("seed_demandee"))
    if meta.get("seed_aleatoire") or seed is None or seed < 0:
        r["seed"] = -1  # seed aleatoire : la seed reelle ne se « recharge » pas
    else:
        r["seed"] = seed
    return r

# Taille maximale de l'aperçu (une copie redimensionnée, jamais l'originale).
_TAILLE_APERCU = 420

# Schedulers disponibles pour Qwen-Image-2.1 (FlowMatch / diffusers) :
#  - "euler"             : intégrateur Euler standard, sigmas dynamiques (défaut officiel)
#  - "beta"              : sigmas beta, recommandés contre les stries verticales
#  - "euler_stochastique": bruit ré-injecté (équivalent approximatif de er_sde)
#  - "euler_animate"     : Euler à pas constants (mu fixe), style animation/vidéo
#  - "heun"              : Heun (ordre 2) : deux passes modèle par étape ->
#                          détails fins, temps de calcul ~2x
# NB : res_multistep / dpmpp_2m / bong_tangent / lcm sont propres à ComfyUI
# (nœuds RES4LYF, LoRA Turbo) et n'existent pas dans ce pipeline diffusers.
SCHEDULEURS = ["euler", "beta", "euler_stochastique", "euler_animate", "heun"]

# VAE communautaire "texture-fix" : corrige les coutures de tuiles dans les
# textures (défaut connu de Qwen-Image 2.1). "aucun" = VAE officiel.
VAES_DISPONIBLES = {
    "aucun (VAE officiel)": "aucun",
    "texture-fix (madebyollin)": "madebyollin/texture-fix-vae-for-qwen-image-2.1",
}


_DELAIS_INACTIF = {"jamais": 0, "2 min": 2, "5 min": 5, "10 min": 10,
                   "30 min": 30}


# ------------------------------------- Boutons sur image (PNG sans texte)
# assets/bouton_bleu.png est une forme (pastille brillante, coins
# transparents) SANS libellé : le libellé est peint dans l'image.
# CTkButton ne prend pas d'image de fond, donc CTkLabel habillé en bouton.
# Trois états : normal, survol (éclairci), désactivé (grisé).
_CHEMIN_BOUTON = os.path.join(_DOSSIER, "assets", "bouton_bleu.png")
_POLICES_BOUTON = ("segoeuib.ttf", "arialbd.ttf", "msyhbd.ttf")


def _police_bouton(taille):
    dossier = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for nom in _POLICES_BOUTON:
        chemin = os.path.join(dossier, nom)
        if os.path.isfile(chemin):
            return ImageFont.truetype(chemin, taille)
    return ImageFont.load_default(size=taille)


def _teinter(im, cible):
    """Recolore l'image (luminance × couleur cible), transparence et
    nuances conservées : le même PNG sert à d'autres boutons d'autres
    couleurs."""
    l = im.convert("L")
    canaux = [l.point(lambda v, c=c: v * c // 255) for c in cible]
    return Image.merge("RGBA", tuple(canaux) + (im.getchannel("A"),))


def _peindre_libelle(im, texte, police, couleur):
    """Peint le libellé au centre de l'image (+1 px sous le reflet brillant
    du haut, où le blanc se lirait mal)."""
    im = im.copy()
    dessin = ImageDraw.Draw(im)
    largeur, hauteur = im.size
    boite = dessin.textbbox((0, 0), texte, font=police)
    x = (largeur - (boite[2] - boite[0])) / 2 - boite[0]
    y = (hauteur - (boite[3] - boite[1])) / 2 - boite[1] + 1
    dessin.text((x, y), texte, font=police, fill=couleur)
    return im


def _images_bouton(texte, largeur, hauteur, cible=None):
    """Les trois états PIL d'un bouton image, libellé inclus."""
    base = Image.open(_CHEMIN_BOUTON).convert("RGBA").resize(
        (largeur, hauteur), Image.Resampling.LANCZOS)
    if cible is not None:
        base = _teinter(base, cible)
    police = _police_bouton(max(12, round(hauteur * 0.4)))
    return {
        "normal": _peindre_libelle(base, texte, police, "white"),
        "hover": _peindre_libelle(
            ImageEnhance.Brightness(base).enhance(1.1), texte, police, "white"),
        "disabled": _peindre_libelle(
            ImageEnhance.Brightness(ImageEnhance.Color(base).enhance(0.2))
            .enhance(0.8), texte, police, (210, 210, 210)),
    }


class BoutonImage(ctk.CTkLabel):
    """Bouton sur image PNG : le libellé est peint dans l'image.
    configure(state="normal"/"disabled") comme CTkButton (utilisé par
    _etat_boutons). Pas d'état « pressé » (jamais demandé)."""

    def __init__(self, parent, texte, largeur, hauteur, command, cible=None):
        # text="" : le CTkLabel porte le texte par défaut « CTkLabel »,
        # visible si l'image n'est pas affichée ; la taille est explicite :
        # le défaut de CTkImage est (20, 20) (bouton réduit à un point).
        super().__init__(parent, width=largeur, height=hauteur, text="",
                         cursor="hand2")
        self._command = command
        self._images = {etat: ctk.CTkImage(im, size=(largeur, hauteur))
                        for etat, im in _images_bouton(
                            texte, largeur, hauteur, cible).items()}
        self._etat = "normal"
        self.configure(image=self._images["normal"])
        self.bind("<Button-1>", self._clic)
        self.bind("<Enter>", self._survole)
        self.bind("<Leave>", self._quitte)

    def configure(self, **kwargs):
        if "state" in kwargs:
            etat = kwargs.pop("state")
            if etat in self._images:
                self._etat = etat
            self._afficher(self._etat)
        super().configure(**kwargs)

    def _afficher(self, etat):
        super(BoutonImage, self).configure(
            image=self._images[etat],
            cursor="hand2" if etat == "normal" else "arrow")

    def _clic(self, _event):
        if self._etat == "normal" and self._command:
            self._command()

    def _survole(self, _event):
        if self._etat == "normal":
            self._afficher("hover")

    def _quitte(self, _event):
        self._afficher(self._etat)




# T4.1 : fonds de l'aperçu, dans l'ordre du bouton « Fond : ... ».
FONDS_APERCU = ("damier", "sombre", "clair")


def _fond_apercu(taille, choix, case=16):
    """Fond (image RVB de `taille`) sur lequel collage de l'aperçu.

    « damier » rend la transparence lisible ; « sombre » est le fond
    historique de l'application ; « clair » montre les traits clairs.
    """
    if choix != "damier":
        # Tout choix inconnu retombe sur le fond sombre (comportement d'origine).
        return Image.new("RGB", taille,
                         (245, 245, 245) if choix == "clair" else (33, 33, 38))
    # Damier : un motif 2x2 etire au NEAREST jusqu'a la taille voulue, en
    # deux passages (le 1er cree les carreaux, le 2nd les agrandit a `case`
    # px). Etirer directement l'image finale etirerait le motif. Les
    # carreaux peuvent deriver d'1 px quand la taille n'est pas un multiple.
    motif = Image.new("L", (2, 2), 200)
    motif.putpixel((0, 0), 155)
    motif.putpixel((1, 1), 155)
    motif = motif.resize((max(1, (taille[0] + case - 1) // case),
                          max(1, (taille[1] + case - 1) // case)), Image.NEAREST)
    return motif.resize(taille, Image.NEAREST).convert("RGB")


class Application(ctk.CTk):
    """Fenêtre principale : réglages, génération en thread, aperçu, historique."""

    def __init__(self):
        super().__init__()
        self.title("Générateur d'images — Qwen-Image 2.1 (local)")
        self.geometry("1480x820")
        self.minsize(1120, 620)

        # File de messages thread -> UI (seul canal de communication).
        self.file = queue.Queue()
        # Drapeau d'annulation partagé avec les threads.
        self._evenement_annule = threading.Event()
        # T3.1 : annulation dédiée au prompteur LLM (urllib n'est pas
        # interruptible en cours d'appel ; vérifiée avant l'envoi et après).
        self._annulation_llm = threading.Event()
        self._llm_occupe = False  # T3 : une seule opération LLM à la fois
        # Vrai pendant un téléchargement OU une génération.
        self._occupe = False
        # T2.3 : dernière seed réelle utilisée (pour « copier la seed »).
        self._derniere_seed = None
        # T2.6 : durée totale estimée de la génération unitaire en cours (ETA).
        self._estimation_totale_s = None

        # Réglages de travail (dict persisté) ; rechargés au démarrage.
        self._reglages = configuration.charger()
        # T2.1 : file d'attente de travaux (réglages figés), persistée.
        # Reprise après crash : seuls les travaux « attente » sont conservés
        # (fait/échec = images déjà visibles dans la galerie).
        self._file_travaux = [
            t for t in file_travaux.charger() if t["etat"] == "attente"]
        file_travaux.sauver(self._file_travaux)
        self._evenement_pause = threading.Event()
        # Galerie persistante (T1.3) : entrees issues de l'index historique,
        # affichees par lots (miniatures ouvertes a la demande seulement).
        self._entrees_galerie = []
        self._lot_affiche = 0
        self._bouton_plus = None
        self._images_galerie = []  # garde les references CTkImage (pas de GC)
        # Entree visee par les boutons « réutiliser » (dernier clic galerie).
        self._historique_selection = -1
        self._memoire_masque = False
        self._image_apercu = None  # garde la référence CTkImage (pas de GC)
        self._fond_apercu = "sombre"  # T4.1 : fond par défaut (comportement d'origine)
        self._derniere_apercu = None  # T4.1 : copie affinee, pour changer de fond

        # Le moteur est construit paresseusement (aucun appel bloquant).
        import moteur as module_moteur
        self.moteur = module_moteur.Moteur(self._reglages)

        self._construire_interface()
        self._appliquer_fichier(self._reglages)
        self.protocol("WM_DELETE_WINDOW", self._fermer)
        # Boucles de fond : vidage de la file + rafraîchissement mémoire GPU.
        self.after(100, self._traiter_file)
        self.after(2000, self._rafraichir_memoire)
        # T3.1 : préremplit la liste des modèles LLM locaux au démarrage
        # (silencieux si aucun serveur ne répond ; message clair au clic).
        threading.Thread(target=self._thread_modeles_llm, daemon=True).start()

    # ------------------------------------------------------------- interface

    def _construire_interface(self):
        """Crée les widgets (aucun appel bloquant ici)."""
        # --- Colonne gauche : réglages -----------------------------------
        gauche = ctk.CTkFrame(self, corner_radius=8)
        # Largeur fixe (2x l'ancienne zone) : la colonne réglages ne se réduit plus.
        gauche.pack(side="left", fill="y", padx=(10, 5), pady=10)
        gauche.pack_propagate(False)
        gauche.configure(width=760)
        # Onglets : « Génération » (réglages de la génération) et « Paramètres »
        # (réglages mémoire / modèles, déposés par les tâches suivantes).
        onglets = ctk.CTkTabview(gauche, corner_radius=0)
        onglets.pack(fill="both", expand=True)
        s = ctk.CTkScrollableFrame(onglets.add("Génération"), corner_radius=0)
        s_param = ctk.CTkScrollableFrame(onglets.add("Paramètres"), corner_radius=0)
        # Sans ce pack(), la frame enveloppante interne du CTkScrollableFrame
        # reste sans gestionnaire de géométrie : les pages d'onglets sont vides.
        s.pack(fill="both", expand=True)
        s_param.pack(fill="both", expand=True)
        self.schede = s
        self.schede_param = s_param

        ctk.CTkLabel(s, text="Prompt", anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.texte_prompt = ctk.CTkTextbox(s, height=110)
        self.texte_prompt.pack(fill="x", padx=8)
        self.texte_prompt.bind("<FocusOut>", lambda e: self._sauver_config())

        ctk.CTkLabel(
            s, anchor="w",
            text="Prompt négatif (actif uniquement si CFG > 1)",
            font=ctk.CTkFont(size=12),
        ).pack(fill="x", padx=8, pady=(8, 0))
        self.texte_negatif = ctk.CTkTextbox(s, height=70)
        self.texte_negatif.pack(fill="x", padx=8)
        self.texte_negatif.bind("<FocusOut>", lambda e: self._sauver_config())

        # T3.1 : Prompteur IA (LLM local, facultatif ; stdlib uniquement).
        ctk.CTkLabel(
            s, text="Prompteur IA (LLM local)", anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(fill="x", padx=8, pady=(10, 0))
        ligne_llm = ctk.CTkFrame(s, fg_color="transparent")
        ligne_llm.pack(fill="x", padx=8)
        self.option_style_llm = ctk.CTkOptionMenu(
            ligne_llm, values=list(llm_local.STYLES), width=180)
        self.option_style_llm.pack(side="left")
        self.bouton_ameliorer = ctk.CTkButton(
            ligne_llm, text="Améliorer le prompt", width=150,
            command=self._demarrer_llm)
        self.bouton_ameliorer.pack(side="left", padx=(6, 0))
        # T3.2 : traduction FR->EN opt-in (décochée par défaut) + suggestion
        # de prompt négatif (remplit texte_negatif).
        self.case_traduire = ctk.CTkCheckBox(ligne_llm, text="Traduire",
                                             width=70)
        self.case_traduire.pack(side="left", padx=(6, 0))
        self.bouton_negatif = ctk.CTkButton(
            ligne_llm, text="Suggérer un négatif", width=130,
            command=self._demarrer_negatif)
        self.bouton_negatif.pack(side="left", padx=(6, 0))
        # Modification du prompt sur instruction (LLM local) : le résultat
        # passe par l'aperçu avant/après existant (« Appliquer »).
        ligne_modif = ctk.CTkFrame(s, fg_color="transparent")
        ligne_modif.pack(fill="x", padx=8, pady=(4, 0))
        self.bouton_modifier_llm = ctk.CTkButton(
            ligne_modif, text="Modifier", width=90,
            command=self._demarrer_modification)
        self.bouton_modifier_llm.pack(side="right")
        self.champ_instruction_llm = ctk.CTkEntry(
            ligne_modif,
            placeholder_text="modifier le prompt : ex. « ciel plus rouge, "
                             "enlever la voiture »")
        self.champ_instruction_llm.pack(side="left", fill="x", expand=True,
                                        padx=(0, 6))

        # T3.3 : Bibliothèque de prompts et de styles (prompts.json).
        ctk.CTkLabel(
            s, text="Bibliothèque (prompts et styles)", anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(fill="x", padx=8, pady=(10, 0))
        ligne_biblio = ctk.CTkFrame(s, fg_color="transparent")
        ligne_biblio.pack(fill="x", padx=8)
        # Menus défilants (molette) : les CTkOptionMenu ne défilent pas.
        self.option_favoris = _MenuDeroulant(ligne_biblio, largeur=260)
        self.option_favoris.bouton.pack(side="left")
        ctk.CTkButton(ligne_biblio, text="Insérer", width=70,
                      command=self._inserer_favori).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_biblio, text="★ Favori", width=80,
                      command=self._ajouter_favori).pack(side="left", padx=(6, 0))
        self.option_styles = _MenuDeroulant(ligne_biblio, largeur=140)
        self.option_styles.bouton.pack(side="left", padx=(12, 0))
        ctk.CTkButton(ligne_biblio, text="Préfixe", width=70,
                      command=self._ajouter_prefixe).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_biblio, text="+ suffixe", width=85,
                      command=self._ajouter_suffixe).pack(side="left", padx=(6, 0))
        # « Nouveau style… » sur sa propre ligne : la ligne au-dessus est
        # pleine (colonne fixe de 760 px logiques).
        ligne_styles = ctk.CTkFrame(s, fg_color="transparent")
        ligne_styles.pack(fill="x", padx=8)
        ctk.CTkButton(ligne_styles, text="Nouveau style…", width=105,
                      command=self._nouveau_style).pack(side="left", pady=(2, 0))
        self._rafraichir_bibliotheque()

        # Résolution : les 7 ratios officiels uniquement.
        libelles = [f"{cle}  ({l}×{h})" for cle, (l, h) in sorted(
            configuration.RESOLUTIONS.items())]
        ctk.CTkLabel(s, text="Résolution", anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.option_resolution = ctk.CTkOptionMenu(s, values=libelles)
        self.option_resolution.pack(fill="x", padx=8)
        self.option_resolution.configure(command=lambda v: self._changement_resolution(v))
        self.libelle_dimensions = ctk.CTkLabel(s, text="", anchor="w",
                                               font=ctk.CTkFont(size=11))
        self.libelle_dimensions.pack(fill="x", padx=8)

        def ligne_plage(titre, mini, maxi):
            """Fabrique un curseur avec libellé de valeur à droite."""
            ctk.CTkLabel(s, text=titre, anchor="w").pack(fill="x", padx=8, pady=(8, 0))
            ligne = ctk.CTkFrame(s, fg_color="transparent")
            ligne.pack(fill="x", padx=8)
            curseur = ctk.CTkSlider(ligne, from_=mini, to=maxi)
            curseur.pack(side="left", fill="x", expand=True)
            lib = ctk.CTkLabel(ligne, width=48, justify="right")
            lib.pack(side="left", padx=(6, 0))
            return curseur, lib

        self.curseur_steps, self.libelle_steps = ligne_plage("Steps", 1, 100)
        self.curseur_steps.configure(command=lambda v: self._valeur_curseur(
            self.libelle_steps, int(float(v)), self._sauver_config))
        self.curseur_cfg, self.libelle_cfg = ligne_plage("CFG (guidance)", 0, 20)
        self.curseur_cfg.configure(command=lambda v: self._valeur_curseur(
            self.libelle_cfg, round(float(v), 1), self._sauver_config))
        self.curseur_nb, self.libelle_nb = ligne_plage("Nombre d'images", 1, 8)
        self.curseur_nb.configure(command=lambda v: self._valeur_curseur(
            self.libelle_nb, int(float(v)), self._sauver_config))

        # Seed : case « aléatoire » (seed = -1) + champ numérique.
        ligne_seed = ctk.CTkFrame(s, fg_color="transparent")
        ligne_seed.pack(fill="x", padx=8, pady=(8, 0))
        self.case_seed_aleatoire = ctk.CTkCheckBox(
            ligne_seed, text="Seed aléatoire",
            command=self._changement_seed)
        self.case_seed_aleatoire.pack(side="left")
        self.champ_seed = ctk.CTkEntry(ligne_seed, width=120, placeholder_text="seed fixe")
        self.champ_seed.pack(side="left", padx=(8, 0))
        self.champ_seed.bind("<FocusOut>", lambda e: self._sauver_config())
        self.case_seed_par_image = ctk.CTkCheckBox(
            ligne_seed, text="une seed par image",
            command=lambda: self._sauver_config())
        self.case_seed_par_image.pack(side="left", padx=(8, 0))
        # T2.3 : actions sur la seed (nouvelle / copier / verrouiller).
        ligne_seeds = ctk.CTkFrame(s, fg_color="transparent")
        ligne_seeds.pack(fill="x", padx=8, pady=(4, 0))
        ctk.CTkButton(ligne_seeds, text="🎲 nouvelle seed", width=130,
                      command=self._nouvelle_seed).pack(side="left")
        ctk.CTkButton(ligne_seeds, text="copier la seed", width=110,
                      command=self._copier_seed).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_seeds, text="verrouiller la seed", width=130,
                      command=self._verrouiller_seed).pack(side="left", padx=(6, 0))

        # Blocs déplacés dans l'onglet « Paramètres » (parent changé uniquement).
        ctk.CTkLabel(s_param, text="Offload GPU ↔ CPU", anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.option_offload = ctk.CTkOptionMenu(
            s_param, values=["cpu", "sequentiel", "aucun"],
            command=lambda v: self._sauver_config())
        self.option_offload.pack(fill="x", padx=8)

        ctk.CTkLabel(s_param, text="Décharger le modèle si inactif", anchor="w").pack(
            fill="x", padx=8, pady=(8, 0))
        self.option_inactif = ctk.CTkOptionMenu(
            s_param, values=list(_DELAIS_INACTIF),
            command=lambda v: self._sauver_config())
        self.option_inactif.pack(fill="x", padx=8)
        self.case_fp8_natif = ctk.CTkCheckBox(
            s_param, text="Encodeur fp8 natif (−8 Go de mémoire, recharge le modèle)",
            command=self._sauver_config)
        self.case_fp8_natif.pack(anchor="w", padx=8, pady=(8, 0))
        # Tâche 9 : quantisation native du transformer (fichiers ComfyUI
        # uniques) ; persistée par _sauver_config, validée par valider().
        ctk.CTkLabel(s_param, text="Quantisation du transformer (fichiers ComfyUI)",
                     anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.option_quant = ctk.CTkOptionMenu(
            s_param, values=["auto", "aucune", "fp8", "fp4"],
            command=lambda v: self._sauver_config())
        self.option_quant.pack(fill="x", padx=8)
        ctk.CTkLabel(
            s_param, anchor="w", justify="left",
            font=ctk.CTkFont(size=11), text_color="gray",
            text="natif en VRAM via torch._scaled_mm ; fp4 exige un GPU "
                 "Blackwell (RTX 50xx) ; repli bf16 automatique sinon",
        ).pack(fill="x", padx=8, pady=(2, 0))

        # --- Scheduler (.FlowMatch) et décalage des sigmas ----------------
        ligne_sch = ctk.CTkFrame(s, fg_color="transparent")
        ligne_sch.pack(fill="x", padx=8)
        bloc_a = ctk.CTkFrame(ligne_sch, fg_color="transparent")
        bloc_a.pack(side="left")
        ctk.CTkLabel(bloc_a, text="Scheduler", anchor="w").pack(anchor="w")
        self.option_scheduler = ctk.CTkOptionMenu(
            bloc_a, values=SCHEDULEURS,
            command=lambda v: self._sauver_config())
        self.option_scheduler.pack(anchor="w")
        bloc_b = ctk.CTkFrame(ligne_sch, fg_color="transparent")
        bloc_b.pack(side="left", padx=(16, 0))
        ctk.CTkLabel(bloc_b, text="Shift sigmas (0 = auto)", anchor="w").pack(anchor="w")
        self.curseur_shift = ctk.CTkSlider(bloc_b, from_=0, to=12, number_of_steps=48,
                                           width=220)
        self.curseur_shift.pack(anchor="w")
        self.libelle_shift = ctk.CTkLabel(bloc_b, text="0.0", width=40, anchor="w",
                                          font=ctk.CTkFont(size=12))
        self.libelle_shift.pack(anchor="w")
        # La signature de _valeur_curseur est (libelle, valeur, sauve) ; le
        # slider ne passe que sa valeur -> on adapte.
        self.curseur_shift.configure(command=lambda v: self._valeur_curseur(
            self.libelle_shift, f"{float(v):.1f}", self._sauver_config))

        # --- VAE alternatif (texture-fix contre les coutures de tuiles) -----
        ligne_vae = ctk.CTkFrame(s_param, fg_color="transparent")
        ligne_vae.pack(fill="x", padx=8)
        bloc_v = ctk.CTkFrame(ligne_vae, fg_color="transparent")
        bloc_v.pack(side="left")
        ctk.CTkLabel(bloc_v, text="VAE", anchor="w").pack(anchor="w")
        self.option_vae = ctk.CTkOptionMenu(
            bloc_v, values=list(VAES_DISPONIBLES.keys()),
            command=lambda v: self._sauver_config())
        self.option_vae.pack(anchor="w")

        # --- Modeles personnalises : meme principe que le VAE ci-dessus, mais
        # saisie libre (id de dépôt HF ou dossier local). Vide = composant
        # officiel du dépôt Qwen/Qwen-Image-2.1.
        ctk.CTkLabel(
            s_param, anchor="w", font=ctk.CTkFont(size=12),
            text="Modèle custom / encodeur (fichier, dossier ou repo HF, vide = officiel)",
        ).pack(fill="x", padx=8, pady=(8, 0))
        # Bouton « … » : boîte de dialogue native (arborescence des disques).
        ligne_mc = ctk.CTkFrame(s_param, fg_color="transparent")
        ligne_mc.pack(fill="x", padx=8)
        self.champ_modele_custom = ctk.CTkEntry(
            ligne_mc, placeholder_text="modèle custom (transformer)")
        self.champ_modele_custom.pack(side="left", fill="x", expand=True)
        self.champ_modele_custom.bind("<FocusOut>", lambda e: self._sauver_config())
        ctk.CTkButton(ligne_mc, text="…", width=30,
                      command=lambda: self._parcourir_fichier(
                          self.champ_modele_custom)).pack(side="left", padx=(6, 0))
        ligne_ec = ctk.CTkFrame(s_param, fg_color="transparent")
        ligne_ec.pack(fill="x", padx=8, pady=(0, 4))
        self.champ_encodeur_custom = ctk.CTkEntry(
            ligne_ec, placeholder_text="encodeur de texte (Qwen3-VL)")
        self.champ_encodeur_custom.pack(side="left", fill="x", expand=True)
        self.champ_encodeur_custom.bind("<FocusOut>", lambda e: self._sauver_config())
        ctk.CTkButton(ligne_ec, text="…", width=30,
                      command=lambda: self._parcourir_fichier(
                          self.champ_encodeur_custom)).pack(side="left", padx=(6, 0))

        # --- LoRA : deux chargements possibles — fichier .safetensors local
        # (bouton « … », ajouté directement) ou dépôt HF (saisie libre +
        # « Ajouter »). Un ou plusieurs LoRA, fusionnés dans le transformer
        # au chargement du modèle (moteur._appliquer_loras ; chemin bf16
        # imposé quand un LoRA est actif).
        ctk.CTkLabel(
            s_param, anchor="w", font=ctk.CTkFont(size=12),
            text="LoRA (fichier .safetensors local ou dépôt HF, un ou plusieurs)",
        ).pack(fill="x", padx=8, pady=(8, 0))
        ligne_lora = ctk.CTkFrame(s_param, fg_color="transparent")
        ligne_lora.pack(fill="x", padx=8)
        self.champ_lora = ctk.CTkEntry(
            ligne_lora,
            placeholder_text="chemin du fichier .safetensors ou dépôt HF "
                             "(ex. utilisateur/mon-lora)")
        self.champ_lora.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(ligne_lora, text="…", width=30,
                      command=self._parcourir_lora).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_lora, text="Ajouter", width=70,
                      command=self._ajouter_lora).pack(side="left", padx=(6, 0))
        self.liste_loras = ctk.CTkFrame(s_param, fg_color="transparent")
        self.liste_loras.pack(fill="x", padx=8, pady=(2, 0))
        self._rafraichir_liste_loras()
        # Force commune à tous les LoRA ; 0 = inoffensifs. Un changement
        # force le rechargement du modèle (moteur.doit_recharger).
        ctk.CTkLabel(s_param, text="Force LoRA (multiplicateur commun)",
                     anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        ligne_force = ctk.CTkFrame(s_param, fg_color="transparent")
        ligne_force.pack(fill="x", padx=8)
        self.curseur_lora_force = ctk.CTkSlider(ligne_force, from_=0.0, to=2.0,
                                                number_of_steps=40)
        self.curseur_lora_force.pack(side="left", fill="x", expand=True)
        self.libelle_lora_force = ctk.CTkLabel(ligne_force, width=48,
                                               justify="right")
        self.libelle_lora_force.pack(side="left", padx=(6, 0))
        self.curseur_lora_force.configure(command=lambda v: self._valeur_curseur(
            self.libelle_lora_force, f"{float(v):.2f}", self._sauver_config))

        # Tache 8 : choix du serveur et du modele LLM (persistes dans
        # config.json). Le serveur prefere est resolu par resoudre_serveur
        # (repli sur le premier serveur joignable si absent/injoignable).
        ctk.CTkLabel(s_param, text="Serveur LLM", anchor="w",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=8, pady=(8, 0))
        self.option_serveur_llm = ctk.CTkOptionMenu(
            s_param, values=["auto"] + list(llm_local.SERVEURS),
            command=self._changer_serveur_llm)
        self.option_serveur_llm.pack(fill="x", padx=8)
        ctk.CTkLabel(s_param, text="Modèle LLM", anchor="w",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=8, pady=(8, 0))
        self.option_modele_llm = ctk.CTkOptionMenu(
            s_param, values=["(aucun serveur)"], width=280)
        self.option_modele_llm.pack(fill="x", padx=8)

        # Étape 7 : diagnostic copiable pour le débogage (versions, GPU/VRAM,
        # réglages sans le prompt, dernières lignes d'erreurs.log).
        ctk.CTkButton(s_param, text="Copier le diagnostic",
                      command=self._copier_diagnostic).pack(
            anchor="w", padx=8, pady=(12, 8))

        self.case_tiling = ctk.CTkCheckBox(
            s, text="Tiling VRAM (VAE en morceaux)",
            command=lambda: self._sauver_config())
        self.case_tiling.pack(anchor="w", padx=8, pady=(8, 0))
        # T4.1 : mode transparence RGBA. Le préambule officiel est préfixé au
        # prompt à la génération (moteur.PREAMBLE_RGBA) ; il n'est jamais écrit
        # dans le prompt enregistré.
        self.case_rgba = ctk.CTkCheckBox(
            s, text="Image à fond transparent (préambule RGBA)",
            command=lambda: self._sauver_config())
        self.case_rgba.pack(anchor="w", padx=8, pady=(8, 0))
        self.case_masque_alpha = ctk.CTkCheckBox(
            s, text="Exporter le masque alpha (PNG noir et blanc)",
            command=lambda: self._sauver_config())
        self.case_masque_alpha.pack(anchor="w", padx=8, pady=(0, 4))
        # D10/T0.8 : le « mode rapide » exige un Triton fonctionnel
        # (torch.compile) ; sans lui on masque la case et on affiche la
        # raison. Sans `command` : options_rapide n'est plus appelee a chaud,
        # seulement au lancement d'une generation (thread worker).
        if _triton_disponible():
            self.case_rapide = ctk.CTkCheckBox(
                s, text="Mode rapide (expérimental)")
            self.case_rapide.pack(anchor="w", padx=8, pady=(0, 4))
        else:
            self.case_rapide = None
            ctk.CTkLabel(
                s, text="Mode rapide indisponible (Triton absent)",
                text_color="gray", anchor="w").pack(anchor="w", padx=8, pady=(0, 4))

        # --- T2.4 : Presets nommés ----------------------------------------
        ligne_presets = ctk.CTkFrame(s, fg_color="transparent")
        ligne_presets.pack(fill="x", padx=8, pady=(10, 0))
        ctk.CTkLabel(ligne_presets, text="Presets", anchor="w").pack(side="left")
        self.option_presets = ctk.CTkOptionMenu(ligne_presets, values=[])
        self.option_presets.pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_presets, text="Appliquer", width=85,
                      command=self._appliquer_presets_ui).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_presets, text="Enregistrer…", width=95,
                      command=self._enregistrer_presets_ui).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_presets, text="Supprimer", width=85,
                      command=self._supprimer_presets_ui).pack(side="left", padx=(6, 0))
        self._rafraichir_presets()

        # --- T2.1 : File d'attente de générations --------------------------
        ligne_file = ctk.CTkFrame(s, fg_color="transparent")
        ligne_file.pack(fill="x", padx=8, pady=(10, 0))
        ctk.CTkButton(ligne_file, text="Ajouter à la file", width=120,
                      command=self._ajouter_travail).pack(side="left")
        ctk.CTkButton(ligne_file, text="Importer un lot…", width=110,
                      command=self._importer_lot).pack(side="left", padx=(6, 0))
        # Ne pas enchaîner .pack() : il renvoie None et l'attribut
        # self.bouton_* deviendrait None (.configure() planterait).
        self.bouton_lancer_file = ctk.CTkButton(
            ligne_file, text="▶ Lancer la file", width=110,
            command=self._lancer_file)
        self.bouton_lancer_file.pack(side="left", padx=(6, 0))
        self.bouton_pause_file = ctk.CTkButton(
            ligne_file, text="⏸ Pause", width=80,
            command=self._pause_file)
        self.bouton_pause_file.pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_file, text="Annuler tout", width=90,
                      command=self._annuler_tout).pack(side="left", padx=(6, 0))
        ctk.CTkButton(ligne_file, text="Grille XY…", width=90,
                      command=self._grille_xy).pack(side="left", padx=(6, 0))
        self.zone_file = ctk.CTkScrollableFrame(s, height=100)
        self.zone_file.pack(fill="x", padx=8, pady=(4, 0))
        self._rafraichir_file_travaux()

        # --- Barres de progression (deux usages distincts) ----------------
        ctk.CTkLabel(s, text="Téléchargement du modèle", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(
            fill="x", padx=8, pady=(14, 0))
        self.barre_telechargement = ctk.CTkProgressBar(s)
        self.barre_telechargement.set(0)
        self.barre_telechargement.pack(fill="x", padx=8)
        self.libelle_telechargement = ctk.CTkLabel(s, text="au repos", anchor="w",
                                                   font=ctk.CTkFont(size=11))
        self.libelle_telechargement.pack(fill="x", padx=8)

        ctk.CTkLabel(s, text="Génération (étapes de diffusion)", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(
            fill="x", padx=8, pady=(10, 0))
        self.barre_generation = ctk.CTkProgressBar(s)
        self.barre_generation.set(0)
        self.barre_generation.pack(fill="x", padx=8)
        self.libelle_generation = ctk.CTkLabel(s, text="en attente", anchor="w",
                                               font=ctk.CTkFont(size=11))
        self.libelle_generation.pack(fill="x", padx=8)

        # --- Boutons -------------------------------------------------------
        grilles = ctk.CTkFrame(s, fg_color="transparent")
        grilles.pack(fill="x", padx=8, pady=(12, 4))
        self.bouton_generer = ctk.CTkButton(
            grilles, text="Générer", height=38, command=self._demarrer_generation)
        self.bouton_generer.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.bouton_annuler = ctk.CTkButton(
            grilles, text="Annuler", height=38, fg_color="#8a4b4b",
            command=self._annuler)
        self.bouton_annuler.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=4)
        self.bouton_liberer = ctk.CTkButton(
            grilles, text="Libérer la mémoire", command=self._liberer_memoire)
        self.bouton_liberer.grid(row=1, column=0, columnspan=2, sticky="ew", pady=4)
        ctk.CTkButton(grilles, text="Dossier de sortie",
                      command=self._ouvrir_dossier_sortie
                      ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
        ctk.CTkButton(grilles, text="Recharger les réglages",
                      command=self._recharger_fichier
                      ).grid(row=3, column=0, columnspan=2, sticky="ew", pady=4)
        ctk.CTkButton(grilles, text="Charger les réglages d'une image",
                      command=self._charger_reglages_image
                      ).grid(row=4, column=0, columnspan=2, sticky="ew", pady=4)
        for c in range(2):
            grilles.grid_columnconfigure(c, weight=1)

        self.libelle_statut = ctk.CTkLabel(s, text="Prêt.", anchor="w", wraplength=720)
        self.libelle_statut.pack(fill="x", padx=8, pady=(6, 0))
        self.libelle_memoire = ctk.CTkLabel(s, text="VRAM : …", anchor="w",
                                            font=ctk.CTkFont(size=11))
        self.libelle_memoire.pack(fill="x", padx=8, pady=(0, 12))

        # --- Colonne droite : aperçu + historique --------------------------
        droite = ctk.CTkFrame(self, corner_radius=8)
        droite.pack(side="left", fill="both", expand=True, padx=(5, 10), pady=10)

        ctk.CTkLabel(droite, text="Aperçu (adapté à la hauteur — l'original est conservé)",
                     anchor="w").grid(row=0, column=0, sticky="w", padx=8, pady=(8, 0))
        # T4.1 : choix du fond de l'aperçu (damier = transparence lisible).
        self.bouton_fond = ctk.CTkButton(
            droite, text="", width=170, height=24,
            command=self._changer_fond_apercu)
        self.bouton_fond.grid(row=0, column=1, sticky="e", padx=8, pady=(6, 0))
        self._changer_fond_apercu()
        # Fond sombre fixe : rend la transparence (canal alpha RGBA) lisible.
        # weight=8 : l'aperçu capte l'essentiel de la hauteur disponible.
        droite.grid_rowconfigure(0, weight=8)
        droite.grid_rowconfigure(1, weight=0)  # libellé galerie : hauteur fixe
        droite.grid_rowconfigure(2, weight=0)  # barre recherche / favoris
        droite.grid_rowconfigure(3, weight=1)  # galerie (l'aperçu prime)
        droite.grid_columnconfigure(0, weight=1)
        self.zone_apercu = ctk.CTkFrame(droite, fg_color="#212126", height=200)
        self.zone_apercu.grid(row=0, column=0, sticky="nsew", padx=8, pady=4)
        self.libelle_apercu = ctk.CTkLabel(
            self.zone_apercu, text="Aucune image pour l'instant",
            fg_color="transparent", text_color="#9a9aa2")
        self.libelle_apercu.grid(row=0, column=0)

        ctk.CTkLabel(droite, text="Galerie (sessions précédentes comprises)",
                     anchor="w").grid(row=1, column=0, sticky="w", padx=8, pady=(8, 0))
        barre = ctk.CTkFrame(droite, fg_color="transparent")
        barre.grid(row=2, column=0, sticky="ew", padx=8, pady=(4, 0))
        barre.grid_columnconfigure(0, weight=1)
        self.champ_recherche = ctk.CTkEntry(
            barre, placeholder_text="rechercher dans les prompts…")
        self.champ_recherche.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.champ_recherche.bind("<Return>", lambda _e: self._rafraichir_galerie())
        self.case_favoris = ctk.CTkCheckBox(barre, text="favoris")
        self.case_favoris.grid(row=0, column=1)
        self.case_favoris.configure(command=self._rafraichir_galerie)
        self.galerie = ctk.CTkScrollableFrame(droite, fg_color="transparent")
        self.galerie.grid(row=3, column=0, sticky="nsew", padx=4, pady=4)

        # T1.2 : actions sur l'entree de galerie selectionnee (dernier clic).
        ligne_actions = ctk.CTkFrame(droite, fg_color="transparent")
        ligne_actions.grid(row=4, column=0, sticky="ew", padx=8, pady=(0, 8))
        for _texte, _mode in (("Réutiliser les réglages", "reglages"),
                              ("Réutiliser la seed", "seed"),
                              ("Variante (nouvelle seed)", "variante")):
            ctk.CTkButton(ligne_actions, text=_texte, height=26,
                          command=lambda m=_mode: self._action_historique(m),
                          ).pack(side="left", padx=(0, 6))

        self._etat_boutons(False)

    # -------------------------------------------------------- réglages / persistance

    def _valeur_curseur(self, libelle, valeur, sauve):
        """Met à jour le libellé d'un curseur puis sauve la config."""
        libelle.configure(text=str(valeur))
        sauve()

    def _cler_resolution(self, texte_libelle):
        """Retourne (cle, largeur, hauteur) pour un libellé de la liste.

        Décodage par INDEX : la liste des menus est construite dans
        l'ordre exact de configuration.RESOLUTIONS (voir _construire_
        interface). Un décodage par préfixe est ambigu (« 1:1 » est un
        préfixe de « 1:1 (1024) ») et retombait sur le défaut 2048×2048.
        """
        cles = list(configuration.RESOLUTIONS.items())
        for i, (cle, (l, h)) in enumerate(cles):
            if texte_libelle.startswith(f"{cle}  ("):
                return cle, l, h
        # Repli : correspondance exacte sur les dimensions affichées.
        for cle, (l, h) in cles:
            if texte_libelle.endswith(f"({l}×{h})"):
                return cle, l, h
        return cles[0][0], *cles[0][1]

    def _changement_resolution(self, texte_libelle):
        cle, l, h = self._cler_resolution(texte_libelle)
        self._reglages["resolution"] = cle
        self.libelle_dimensions.configure(text=f"dimensions : {l} × {h} px")
        self._sauver_config()

    def _changement_seed(self):
        self.champ_seed.configure(
            state="disabled" if self.case_seed_aleatoire.get() else "normal")
        self._sauver_config()

    # ---------------------------------------------------- T2.3 : actions seed

    def _nouvelle_seed(self):
        """Bouton : tire une nouvelle seed, l'inscrit et désactive « aléatoire »."""
        import secrets
        self.case_seed_aleatoire.set(False)
        self.champ_seed.delete(0, "end")
        self.champ_seed.insert(0, str(secrets.randbelow(2 ** 31)))
        self.champ_seed.configure(state="normal")
        self._sauver_config()
        self._statut(f"Nouvelle seed : {self.champ_seed.get()}")

    def _copier_seed(self):
        """Bouton : copie la seed fixée, sinon la dernière seed utilisée."""
        seed = "" if self.case_seed_aleatoire.get() else self.champ_seed.get().strip()
        if not seed and self._derniere_seed is not None:
            seed = str(self._derniere_seed)
        if not seed:
            self._statut("Aucune seed à copier (lancez d'abord une génération).")
            return
        self.clipboard_clear()
        self.clipboard_append(seed)
        self._statut(f"Seed copiée : {seed}")

    def _copier_diagnostic(self):
        """Bouton « Copier le diagnostic » (étape 7) : versions, GPU/VRAM,
        réglages SANS le prompt, 30 dernières lignes d'erreurs.log."""
        try:
            memoire = self.moteur.memoire()
        except Exception:
            memoire = None
        texte = _texte_diagnostic(self._collecter_reglages(),
                                  _versions_installees(), _info_gpu(),
                                  memoire, _CHEMIN_LOG)
        self.clipboard_clear()
        self.clipboard_append(texte)
        self._statut("Diagnostic copié dans le presse-papiers "
                     "(à coller dans un rapport de bug).")

    def _verrouiller_seed(self):
        """Bouton : passe en seed fixée avec la valeur courante (ou la dernière)."""
        if self.case_seed_aleatoire.get():
            self.case_seed_aleatoire.set(False)
            if not self.champ_seed.get().strip():
                if self._derniere_seed is not None:
                    self.champ_seed.insert(0, str(self._derniere_seed))
                else:
                    self._nouvelle_seed()
                    return
        self.champ_seed.configure(state="normal")
        self._sauver_config()
        self._statut("Seed verrouillée.")

    def _collecter_reglages(self):
        """Lit les widgets et retourne le dict de réglages validé."""
        r = dict(self._reglages)
        r["prompt"] = self.texte_prompt.get("1.0", "end").strip()
        r["prompt_negatif"] = self.texte_negatif.get("1.0", "end").strip()
        cle, l, h = self._cler_resolution(self.option_resolution.get())
        r["resolution"] = cle
        r["largeur"], r["hauteur"] = l, h
        r["steps"] = int(float(self.curseur_steps.get()))
        r["cfg"] = float(self.curseur_cfg.get())
        r["nombre_images"] = int(float(self.curseur_nb.get()))
        if self.case_seed_aleatoire.get():
            r["seed"] = -1
        else:
            try:
                r["seed"] = int(float(self.champ_seed.get().strip() or "-1"))
            except ValueError:
                r["seed"] = -1
        r["seed_par_image"] = bool(self.case_seed_par_image.get())
        r["fond_transparent"] = bool(self.case_rgba.get())       # T4.1
        r["exporter_masque_alpha"] = bool(self.case_masque_alpha.get())  # T4.1
        r["offload"] = self.option_offload.get()
        r["liberer_inactif_min"] = _DELAIS_INACTIF.get(
            self.option_inactif.get(), 10)
        r["vram_max"] = self._reglages.get("vram_max", 0.92)
        r["encodeur_fp8_natif"] = bool(self.case_fp8_natif.get())
        r["quantisation"] = self.option_quant.get()
        r["scheduler"] = self.option_scheduler.get()
        try:
            r["shift"] = float(self.curseur_shift.get())
        except (ValueError, AttributeError):
            r["shift"] = 0.0
        r["vram_tiling"] = bool(self.case_tiling.get())
        # Libellé affiché -> repo HF via le dictionnaire d'association.
        r["vae_modele"] = VAES_DISPONIBLES.get(
            self.option_vae.get(), "aucun")
        r["transformer_modele"] = self.champ_modele_custom.get().strip()
        r["encodeur_modele"] = self.champ_encodeur_custom.get().strip()
        # LoRA : la liste vit dans self._reglages (Ajouter/Retirer la
        # peuplent) ; seule la force commune vient du slider.
        r["lora_force"] = float(self.curseur_lora_force.get())
        # Tâche 8 : persistance du choix LLM (serveur + modèle). « auto » et
        # « (aucun serveur) » sont enregistrés vides (repli premier_serveur).
        r["llm_serveur"] = "" if self.option_serveur_llm.get() == "auto" \
            else self.option_serveur_llm.get()
        r["llm_modele"] = "" if self.option_modele_llm.get() in (
            "(aucun serveur)",) else self.option_modele_llm.get()
        return configuration.valider(r)

    def _sauver_config(self):
        """Persiste les réglages courants dans config.json (silencieux)."""
        try:
            self._reglages = self._collecter_reglages()
            configuration.sauver(self._reglages)
        except Exception:
            pass  # une panne de disque ne doit pas bloquer l'interface

    def _parcourir_fichier(self, champ):
        """Bouton « … » des champs modèle/encodeur : boîte de dialogue native
        pour parcourir les disques et choisir un fichier (fichiers .safetensors
        uniques au format ComfyUI, convertis au chargement) ; le chemin choisi
        est inscrit dans le champ. La saisie libre (id de dépôt HF ou dossier
        local) reste possible. Annuler ne change rien."""
        dossier = os.path.dirname(champ.get().strip())
        fichier = filedialog.askopenfilename(
            title="Choisir le fichier du modèle",
            initialdir=dossier if os.path.isdir(dossier) else None)
        if fichier:
            champ.delete(0, "end")
            champ.insert(0, fichier)
            self._sauver_config()

    # ------------------------------------------------------------ LoRA (Paramètres)
    # Deux chargements possibles : « … » (fichier .safetensors local, ajouté
    # directement) ou saisie libre d'un id de dépôt HF puis « Ajouter ».
    # La liste est persistée dans self._reglages["lora_modeles"] ; tout
    # changement force le rechargement du modèle (moteur.doit_recharger).

    def _parcourir_lora(self):
        """Bouton « … » LoRA : premier chargement, choix d'un fichier local."""
        dossier = str(self._reglages.get("dossier_modele") or "")
        fichier = filedialog.askopenfilename(
            title="Choisir un fichier LoRA",
            filetypes=[("LoRA (safetensors)", "*.safetensors"),
                       ("Tous les fichiers", "*.*")],
            initialdir=dossier if os.path.isdir(dossier) else None)
        if fichier:
            self._ajouter_lora(fichier)

    def _ajouter_lora(self, chemin=None):
        """Ajoute le chemin choisi (ou saisi) à la liste des LoRA ; un
        doublon est ignoré. Persistance immédiate (config.json)."""
        src = (chemin if chemin is not None else self.champ_lora.get()).strip()
        if not src or src in (self._reglages.get("lora_modeles") or []):
            return
        self._reglages.setdefault("lora_modeles", []).append(src)
        self.champ_lora.delete(0, "end")
        self._rafraichir_liste_loras()
        self._sauver_config()

    def _retirer_lora(self, index):
        """Bouton « Retirer » d'une ligne : enlève le LoRA d'index."""
        loras = self._reglages.get("lora_modeles") or []
        if 0 <= index < len(loras):
            del loras[index]
            self._rafraichir_liste_loras()
            self._sauver_config()

    def _rafraichir_liste_loras(self):
        """Reconstruit la liste affichée (une ligne par LoRA, « Retirer »)."""
        for enfant in self.liste_loras.winfo_children():
            enfant.destroy()
        for i, src in enumerate(self._reglages.get("lora_modeles") or []):
            ligne = ctk.CTkFrame(self.liste_loras, fg_color="transparent")
            ligne.pack(fill="x")
            ctk.CTkLabel(ligne, text=src, anchor="w",
                         font=ctk.CTkFont(size=11)).pack(
                side="left", fill="x", expand=True)
            ctk.CTkButton(ligne, text="Retirer", width=60,
                          command=lambda i=i: self._retirer_lora(i)).pack(
                side="right")

    def _appliquer_fichier(self, donnees):
        """Charge un dict de réglages dans les widgets (démarrage / bouton)."""
        self._reglages = configuration.valider(dict(donnees))
        r = self._reglages
        self.texte_prompt.delete("1.0", "end")
        self.texte_prompt.insert("1.0", r["prompt"])
        self.texte_negatif.delete("1.0", "end")
        self.texte_negatif.insert("1.0", r["prompt_negatif"])
        self.option_resolution.set(f"{r['resolution']}  ({r['largeur']}×{r['hauteur']})")
        self.libelle_dimensions.configure(text=f"dimensions : {r['largeur']} × {r['hauteur']} px")
        self.curseur_steps.set(r["steps"])
        self.libelle_steps.configure(text=str(r["steps"]))
        self.curseur_cfg.set(r["cfg"])
        self.libelle_cfg.configure(text=str(r["cfg"]))
        self.curseur_nb.set(r["nombre_images"])
        self.libelle_nb.configure(text=str(r["nombre_images"]))
        self.case_seed_aleatoire.set(r["seed"] == -1)
        self.champ_seed.delete(0, "end")
        if r["seed"] != -1:
            self.champ_seed.insert(0, str(r["seed"]))
        self.champ_seed.configure(
            state="disabled" if r["seed"] == -1 else "normal")
        self.case_seed_par_image.set(bool(r.get("seed_par_image", False)))
        self.option_offload.set(r["offload"])
        if r.get("encodeur_fp8_natif", True):
            self.case_fp8_natif.select()
        else:
            self.case_fp8_natif.deselect()
        self.option_quant.set(r.get("quantisation", "auto"))
        _min = int(r.get("liberer_inactif_min", 10))
        self.option_inactif.set(next(
            (k for k, v in _DELAIS_INACTIF.items() if v == _min), "10 min"))
        self.option_scheduler.set(r.get("scheduler", "euler"))
        self.curseur_shift.set(float(r.get("shift", 0.0)))
        self.libelle_shift.configure(text=f"{float(r.get('shift', 0.0)):.1f}")
        self.case_tiling.set(r["vram_tiling"])
        self.case_rgba.set(bool(r.get("fond_transparent", False)))          # T4.1
        self.case_masque_alpha.set(bool(r.get("exporter_masque_alpha", False)))  # T4.1
        # Repo -> libellé (défaut : premier élément = "aucun (VAE officiel)").
        for _lib, _rep in VAES_DISPONIBLES.items():
            if _rep == r.get("vae_modele", "aucun"):
                self.option_vae.set(_lib)
                break
        else:
            self.option_vae.set(list(VAES_DISPONIBLES.keys())[0])
        for _champ, _cle in ((self.champ_modele_custom, "transformer_modele"),
                             (self.champ_encodeur_custom, "encodeur_modele")):
            _champ.delete(0, "end")
            if r.get(_cle):
                _champ.insert(0, r[_cle])
        # LoRA : force commune + liste (r["lora_modeles"] déjà dans r).
        self.curseur_lora_force.set(float(r.get("lora_force", 1.0)))
        self.libelle_lora_force.configure(
            text=f"{float(r.get('lora_force', 1.0)):.2f}")
        self._rafraichir_liste_loras()
        # Tâche 8 : préselectionne le serveur LLM (« auto » si vide). Le
        # modèle LLM n'est PAS set ici : le gestionnaire « llm_modeles » le
        # préselectionne après peuplement de la liste.
        self.option_serveur_llm.set(
            "auto" if not r.get("llm_serveur") else r["llm_serveur"])
        if self.case_rapide is not None:  # D10 : case absente sans Triton
            self.case_rapide.set(False)
            self.moteur.options_rapide(False)
        self._rafraichir_galerie()  # T1.3 : le dossier de sortie peut changer

    def _recharger_fichier(self):
        """Bouton : relit config.json depuis le disque et met à jour l'UI."""
        self._appliquer_fichier(configuration.charger())
        self._statut("Réglages rechargés depuis config.json.")

    # ------------------------------------------------------------- T2.4 : presets

    def _rafraichir_presets(self):
        self.option_presets.configure(values=list(configuration.charger_presets()))

    def _appliquer_presets_ui(self):
        nom = self.option_presets.get()
        preset = configuration.charger_presets().get(nom)
        if preset is None:
            self._statut(f"Preset inconnu : {nom}")
            return
        self._appliquer_fichier(configuration.appliquer_preset(preset, self._reglages))
        self._statut(f"Preset appliqué : {nom}")

    def _enregistrer_presets_ui(self):
        nom = _demander_texte("Enregistrer un preset", "Nom du preset :")
        if not nom or not nom.strip():
            return
        suffixe = _demander_texte(
            "Suffixe de prompt", "Suffixe ajouté au prompt (optionnel) :")
        configuration.sauver_preset(nom.strip(), self._reglages,
                                    suffixe_prompt=suffixe or "")
        self._rafraichir_presets()
        self.option_presets.set(nom.strip())
        self._statut(f"Preset enregistré : {nom.strip()}")

    def _supprimer_presets_ui(self):
        nom = self.option_presets.get()
        if not nom:
            return
        if messagebox.askyesno("Supprimer le preset", f"Supprimer « {nom} » ?"):
            configuration.supprimer_preset(nom)
            self._rafraichir_presets()
            self._statut(f"Preset supprimé : {nom}")

    # ------------------------------------------------- T3.1 : prompteur IA

    def _changer_serveur_llm(self, valeur):
        """Changement de serveur LLM (menu Parametres) : sauve le reglage
        puis resynchronise la liste des modeles du serveur choisi (Tache 8).
        `valeur` est transmise par CTkOptionMenu ; le thread relit
        self._reglages mis a jour par _sauver_config."""
        self._sauver_config()
        threading.Thread(target=self._thread_modeles_llm, daemon=True).start()

    def _thread_modeles_llm(self):
        """Thread de démarrage : préremplit la liste des modèles du serveur
        LLM local. Ne touche AUCUN widget ; silencieux si aucun serveur ne
        répond (critère T3.1 : message clair au CLIC, pas au démarrage).
        Tâche 8 : tient compte du serveur préféré (self._reglages) et poste
        le modèle préféré pour la préselection."""
        try:
            reglages = getattr(self, "_reglages", {})
            url = llm_local.resoudre_serveur(reglages.get("llm_serveur", ""),
                                             timeout=3)
            self.file.put(("llm_modeles", llm_local.lister_modeles(url),
                           reglages.get("llm_modele", "")))
        except llm_local.LlmError:
            pass  # pas de serveur LLM local : l'application reste fonctionnelle

    def _demarrer_llm(self):
        """Bouton « Améliorer le prompt » : instantané des widgets puis thread
        dédié (aucun appel bloquant dans le thread Tk)."""
        prompt = self.texte_prompt.get("1.0", "end").strip()
        if not prompt:
            self._statut("Prompteur IA : saisissez d'abord un prompt.")
            return
        if self._occupe:
            # Génération ou téléchargement en cours : partager la VRAM avec un
            # LLM local volumineux risquerait l'OOM ; on laisse finir.
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        self._llm_occupe = True
        # Pendant le LLM : bouton_generer coupé (pas de partage VRAM) et
        # bouton_annuler actif (annulation atteignable, DELAI_CHAT=300 s).
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_ameliorer.configure(state="disabled")
        self._statut("Prompteur IA : réflexion du modèle local…")
        threading.Thread(
            target=self._thread_llm,
            args=(prompt, self.option_modele_llm.get(),
                  self.option_style_llm.get(),
                  bool(self.case_traduire.get()),
                  self._reglages.get("llm_serveur", "")),
            daemon=True).start()

    def _thread_llm(self, prompt, modele, style, traduire=False, serveur=""):
        """Thread : appelle le LLM local. Ne lit AUCUN widget (l'instantané
        vient de _demarrer_llm) ; tout passe par self.file. L'annulation est
        vérifiée avant l'appel et sur le résultat (urllib non interruptible).
        T3.2 : `traduire` ajoute un premier appel FR->EN avant le style.
        Tâche 8 : `serveur` (clé de SERVEURS) est résolu par resoudre_serveur
        avec repli sur le premier serveur joignable."""
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            modeles = llm_local.lister_modeles(url)
            self.file.put(("llm_modeles", modeles, ""))  # rattrape une liste périmée
            if not modeles:
                raise llm_local.LlmError(f"Aucun modèle installé sur {url}.")
            if modele not in modeles:
                if len(modeles) != 1:
                    raise llm_local.LlmError(
                        f"Modèle « {modele} » introuvable sur le serveur "
                        f"(disponibles : {', '.join(modeles[:3])}).")
                modele = modeles[0]
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            utilisateur = prompt
            if traduire:
                utilisateur = llm_local.discuter(
                    url, modele, llm_local.SYSTEME_TRADUCTION, prompt,
                    annulation=self._annulation_llm)
                if self._annulation_llm.is_set():
                    self.file.put(("llm_annule",))
                    return
            texte = llm_local.discuter(
                url, modele, llm_local.systeme_de_style(style), utilisateur,
                annulation=self._annulation_llm)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_resultat", prompt, texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))

    def _demarrer_negatif(self):
        """Bouton « Suggérer un négatif » (T3.2) : même garde qu'« Améliorer
        le prompt », puis thread dédié."""
        prompt = self.texte_prompt.get("1.0", "end").strip()
        if not prompt:
            self._statut("Prompteur IA : saisissez d'abord un prompt.")
            return
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        self._llm_occupe = True
        self._etat_boutons(True)  # mêmes garde et annulation que _demarrer_llm
        self._annulation_llm.clear()
        self.bouton_negatif.configure(state="disabled")
        self._statut("Prompteur IA : suggestion du prompt négatif…")
        threading.Thread(target=self._thread_negatif,
                         args=(prompt, self.option_modele_llm.get(),
                               self._reglages.get("llm_serveur", "")),
                         daemon=True).start()

    def _thread_negatif(self, prompt, modele, serveur=""):
        """Thread T3.2 : suggestion de prompt négatif. Mêmes règles que
        _thread_llm (aucun widget lu, file uniquement, annulation vérifiée).
        Tâche 8 : `serveur` résolu par resoudre_serveur (repli inclus)."""
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            texte = llm_local.discuter(
                url, modele, llm_local.SYSTEME_NEGATIF, prompt,
                annulation=self._annulation_llm)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_negatif", texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))

    def _demarrer_modification(self):
        """« Modifier » (LLM local) : applique des instructions de
        changement au prompt en cours. Mêmes garde qu'« Améliorer le
        prompt » + instruction obligatoire ; le résultat passe par
        l'aperçu avant/après existant (llm_resultat), jamais un écrasement
        direct."""
        prompt = self.texte_prompt.get("1.0", "end").strip()
        if not prompt:
            self._statut("Prompteur IA : saisissez d'abord un prompt.")
            return
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        instruction = self.champ_instruction_llm.get().strip()
        if not instruction:
            self._statut("Prompteur IA : indiquez d'abord une instruction "
                         "de modification.")
            return
        self._llm_occupe = True
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_modifier_llm.configure(state="disabled")
        self._statut("Prompteur IA : modification du prompt…")
        threading.Thread(target=self._thread_modification,
                         args=(prompt, instruction,
                               self.option_modele_llm.get(),
                               self._reglages.get("llm_serveur", "")),
                         daemon=True).start()

    def _thread_modification(self, prompt, instruction, modele, serveur=""):
        """Thread : prompt + « REQUESTED CHANGES » vers SYSTEME_MODIFICATION.
        Mêmes règles que _thread_negatif (aucun widget lu, file uniquement,
        annulation vérifiée) ; poste llm_resultat pour réutiliser l'aperçu
        avant/après et son bouton « Appliquer ». Tâche 8 : `serveur` résolu
        par resoudre_serveur (repli inclus)."""
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            texte = llm_local.discuter(
                url, modele, llm_local.SYSTEME_MODIFICATION,
                f"{prompt}\n\nREQUESTED CHANGES: {instruction}",
                annulation=self._annulation_llm)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_resultat", prompt, texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))

    def _fin_llm(self):
        """Remet les boutons du prompteur à l'état normal (toujours appelé).
        Un seul message terminal par opération (l'état occupé partagé interdit
        les opérations concurrentes) : relâcher l'état et les boutons ici est
        sûr."""
        self._llm_occupe = False
        self._etat_boutons(False)
        self.bouton_ameliorer.configure(state="normal")
        self.bouton_negatif.configure(state="normal")
        self.bouton_modifier_llm.configure(state="normal")

    def _afficher_apercu_llm(self, avant, apres):
        """Aperçu avant/après du prompteur avec bouton « Appliquer »."""
        fenetre = ctk.CTkToplevel(self)
        fenetre.title("Prompteur IA — aperçu")
        fenetre.geometry("760x480")
        ctk.CTkLabel(fenetre, text="Avant", anchor="w").pack(
            fill="x", padx=8, pady=(8, 0))
        zone_avant = ctk.CTkTextbox(fenetre, height=120)
        zone_avant.pack(fill="x", padx=8)
        zone_avant.insert("1.0", avant)
        zone_avant.configure(state="disabled")
        ctk.CTkLabel(fenetre, text="Après (proposition)", anchor="w").pack(
            fill="x", padx=8, pady=(8, 0))
        zone_apres = ctk.CTkTextbox(fenetre, height=120)
        zone_apres.pack(fill="x", padx=8)
        zone_apres.insert("1.0", apres)
        zone_apres.configure(state="disabled")

        def appliquer():
            self.texte_prompt.delete("1.0", "end")
            self.texte_prompt.insert("1.0", apres)
            self._sauver_config()
            self._statut("Prompteur IA : prompt appliqué.")
            fenetre.destroy()

        ligne = ctk.CTkFrame(fenetre, fg_color="transparent")
        ligne.pack(pady=8)
        ctk.CTkButton(ligne, text="Appliquer", command=appliquer).pack(
            side="left", padx=6)
        ctk.CTkButton(ligne, text="Fermer", fg_color="#8a4b4b",
                      command=fenetre.destroy).pack(side="left", padx=6)

    # ------------------------------------------------- T3.3 : bibliothèque

    def _rafraichir_bibliotheque(self):
        """Relit prompts.json et resaisit les deux menus déroulants.
        Les favoris n'y entrent que tronqués et numérotés (_vue_favori) :
        une vue pleine élargirait le menu et chasserait les boutons."""
        d = prompts_lib.charger()
        vues = [_vue_favori(i, p) for i, p in enumerate(d["favoris"])]
        self.option_favoris.configure(values=vues or ["(aucun)"])
        self.option_favoris.set(vues[0] if vues else "(aucun)")
        noms = [s["nom"] for s in d["styles"]]
        self.option_styles.configure(values=noms or ["(aucun)"])
        self.option_styles.set(noms[0] if noms else "(aucun)")

    def _inserer_favori(self):
        """Insertion par clic : le favori sélectionné (vue tronquée) remplace
        le prompt par son texte COMPLET, retrouvé par numéro."""
        choix = self.option_favoris.get()
        if choix and choix != "(aucun)":
            p = _favori_choisi(choix, prompts_lib.charger()["favoris"])
            if p:
                self.texte_prompt.delete("1.0", "end")
                self.texte_prompt.insert("1.0", p)
                self._statut("Favori inséré dans le prompt.")

    def _ajouter_favori(self):
        """« ★ Favori » : le prompt courant rejoint les favoris."""
        p = self.texte_prompt.get("1.0", "end").strip()
        if not p:
            self._statut("Favori impossible : prompt vide.")
            return
        d = prompts_lib.charger()
        prompts_lib.ajouter_favori(d, p)
        prompts_lib.sauver(d)
        self._rafraichir_bibliotheque()
        self._statut("Prompt ajouté aux favoris.")

    def _texte_du_style(self):
        """Texte du style sélectionné au menu ; None + statut si aucun."""
        nom = self.option_styles.get()
        if not nom or nom == "(aucun)":
            self._statut("Aucun style : créez-en un via « Nouveau style ».")
            return None
        return next(s["texte"] for s in prompts_lib.charger()["styles"]
                    if s["nom"] == nom)

    def _ajouter_prefixe(self):
        """« Préfixe » : le style sélectionné passe en DÉBUT du prompt."""
        nom = self.option_styles.get()
        texte = self._texte_du_style()
        if texte is None:
            return
        courant = self.texte_prompt.get("1.0", "end").strip()
        self.texte_prompt.insert("1.0", texte + (" " if courant else ""))
        self._statut(f"Préfixe « {nom} » ajouté au prompt.")

    def _ajouter_suffixe(self):
        """« + suffixe » : ajoute le texte du style sélectionné au prompt."""
        nom = self.option_styles.get()
        texte = self._texte_du_style()
        if texte is None:
            return
        courant = self.texte_prompt.get("1.0", "end").strip()
        self.texte_prompt.insert(
            "end", (" " if courant else "") + texte)
        self._statut(f"Suffixe « {nom} » ajouté au prompt.")

    def _nouveau_style(self):
        """« Nouveau style… » : nom puis suffixe (deux dialogues texte),
        enregistrés."""
        nom = _demander_texte("Nouveau style", "Nom du style :")
        if not nom or not nom.strip():
            return
        texte = _demander_texte(
            "Nouveau style", f"Suffixe ajouté pour « {nom.strip()} » :")
        if not texte or not texte.strip():
            return
        d = prompts_lib.charger()
        prompts_lib.ajouter_style(d, nom.strip(), texte.strip())
        prompts_lib.sauver(d)
        self._rafraichir_bibliotheque()
        self._statut(f"Style « {nom.strip()} » enregistré.")

    # --------------------------------------------------- T2.1 : file d'attente

    def _ajouter_travail(self):
        """Bouton : fige les réglages courants dans un nouveau travail."""
        r = self._collecter_reglages()
        if not r["prompt"].strip():
            self._statut("Ajout à la file impossible : prompt vide.")
            return
        file_travaux.ajouter(self._file_travaux, file_travaux.creer_travail(r))
        file_travaux.sauver(self._file_travaux)
        self._rafraichir_file_travaux()
        self._statut(
            f"Travail ajouté à la file ({len(self._file_travaux)} au total).")

    def _lancer_file(self):
        """Bouton : exécute les travaux en attente, l'un après l'autre."""
        if self._occupe:
            self._statut("Une opération est déjà en cours.")
            return
        if not file_travaux.prochain(self._file_travaux):
            self._statut("Aucun travail en attente dans la file.")
            return
        self._occupe = True
        self._evenement_annule.clear()
        self._evenement_pause.clear()
        self.bouton_pause_file.configure(text="⏸ Pause")
        self._etat_boutons(True)
        self.barre_generation.set(0)
        self.libelle_generation.configure(text="file en cours…")
        # T2.6 : ETA totale avant lancement de la file.
        estimation = self._estimer_file()
        self._statut("File d'attente : génération en cours…" if estimation is None
                     else "File d'attente : durée estimée ~"
                     + self._duree_humaine(estimation) + "…")
        # Instantané : les ajouts/suppressions pendant l'exécution ne
        # perturbent pas la boucle du worker.
        threading.Thread(target=self._thread_file,
                         args=(list(self._file_travaux),), daemon=True).start()

    def _pause_file(self):
        """Bouton : suspend la file ENTRE deux travaux (pas interruption du
        travail déjà lancé)."""
        if self._evenement_pause.is_set():
            self._evenement_pause.clear()
            self.bouton_pause_file.configure(text="⏸ Pause")
            self._statut("File relancée.")
        else:
            self._evenement_pause.set()
            self.bouton_pause_file.configure(text="▶ Reprendre")
            self._statut("File en pause (effective avant le prochain travail).")

    def _annuler_tout(self):
        """Bouton : vide la file et arrête le worker éventuel."""
        if not self._file_travaux:
            return
        self._evenement_annule.set()
        self._evenement_pause.clear()
        try:
            self.moteur.annuler()
        except Exception:
            pass
        self._file_travaux.clear()
        file_travaux.sauver(self._file_travaux)
        self._rafraichir_file_travaux()
        self._statut("File annulée : tous les travaux ont été retirés.")

    def _rafraichir_file_travaux(self):
        """Redessine la liste des travaux (thread Tk uniquement)."""
        for enfant in self.zone_file.winfo_children():
            enfant.destroy()
        for i, t in enumerate(self._file_travaux):
            ligne = ctk.CTkFrame(self.zone_file, fg_color="transparent")
            ligne.pack(fill="x", pady=1)
            prompt = str(t["reglages"].get("prompt", ""))[:40]
            texte = f"{i + 1}. {prompt or '(sans prompt)'}  [{t['etat']}]"
            if t["etat"] == "echoue" and t.get("erreur"):
                texte += f" — {t['erreur'][:40]}"
            ctk.CTkLabel(ligne, text=texte, anchor="w").pack(
                side="left", expand=True, fill="x")
            ctk.CTkButton(ligne, text="↑", width=28,
                          command=lambda i=i: self._deplacer_travail(i, -1),
                          ).pack(side="left")
            ctk.CTkButton(ligne, text="↓", width=28,
                          command=lambda i=i: self._deplacer_travail(i, 1),
                          ).pack(side="left", padx=(2, 0))
            ctk.CTkButton(ligne, text="✕", width=28,
                          command=lambda i=i: self._retirer_travail(i),
                          ).pack(side="left", padx=(2, 0))

    def _deplacer_travail(self, i, vers):
        if self._occupe:
            self._statut("File en cours d'exécution : réordonnement indisponible.")
            return
        if file_travaux.deplacer(self._file_travaux, i, i + vers):
            file_travaux.sauver(self._file_travaux)
            self._rafraichir_file_travaux()

    def _retirer_travail(self, i):
        if self._occupe:
            self._statut("File en cours d'exécution : suppression indisponible.")
            return
        if file_travaux.retirer(self._file_travaux, i) is not None:
            file_travaux.sauver(self._file_travaux)
            self._rafraichir_file_travaux()
            self._statut("Travail retiré de la file.")

    # ------------------------------------------------------- T2.2 : lot de prompts

    def _importer_lot(self):
        """Bouton : dialogue « lot depuis une liste de prompts ». Chaque
        ligne (ou bloc) devient un travail de la file, avec options : N images
        par prompt, seed fixe/aléatoire, préfixe/suffixe communs (style) et
        variables {a|b} (tirage aléatoire ou produit cartésien)."""
        dlg = ctk.CTkToplevel(self)
        dlg.title("Lot depuis une liste de prompts")
        dlg.geometry("540x480")
        dlg.transient(self)
        dlg.grab_set()

        zone = ctk.CTkTextbox(dlg, height=200)
        zone.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        def depuis_txt():
            chemin = filedialog.askopenfilename(
                parent=dlg, title="Choisir un fichier .txt",
                filetypes=(("Fichier texte", "*.txt"),
                           ("Tous les fichiers", "*.*")))
            if not chemin:
                return
            try:
                with open(chemin, encoding="utf-8-sig") as f:  # BOM toléré
                    contenu = f.read()
            except (OSError, UnicodeDecodeError) as exc:
                messagebox.showerror("Import", f"Lecture impossible : {exc}",
                                     parent=dlg)
                return
            zone.delete("1.0", "end")
            zone.insert("1.0", contenu)

        ctk.CTkButton(dlg, text="Depuis .txt…", command=depuis_txt).pack(pady=(0, 6))

        ligne_fmt = ctk.CTkFrame(dlg, fg_color="transparent")
        ligne_fmt.pack(fill="x", padx=8)
        ctk.CTkLabel(ligne_fmt, text="format :").pack(side="left")
        mode_format = ctk.CTkOptionMenu(ligne_fmt, width=170, values=(
            "un prompt par ligne", "blocs (ligne vide)",
            "corpus numéroté ([n] …)"))
        mode_format.pack(side="left", padx=(4, 0))
        ctk.CTkLabel(ligne_fmt, text="images / prompt :").pack(side="left", padx=(12, 0))
        curseur_n = ctk.CTkSlider(ligne_fmt, from_=1, to=99, number_of_steps=98,
                                  width=120)
        curseur_n.set(1)
        curseur_n.pack(side="left", padx=(4, 0))
        libelle_n = ctk.CTkLabel(ligne_fmt, text="1")
        libelle_n.pack(side="left", padx=(4, 0))
        curseur_n.configure(command=lambda v: libelle_n.configure(text=str(int(float(v)))))

        ligne_opt = ctk.CTkFrame(dlg, fg_color="transparent")
        ligne_opt.pack(fill="x", padx=8, pady=(6, 0))
        case_aleatoire = ctk.CTkCheckBox(ligne_opt, text="seed aléatoire")
        if bool(self.case_seed_aleatoire.get()):
            case_aleatoire.set(True)
        case_aleatoire.pack(side="left")
        ctk.CTkLabel(ligne_opt, text="préfixe :").pack(side="left", padx=(12, 0))
        champ_prefixe = ctk.CTkEntry(ligne_opt, width=110)
        champ_prefixe.pack(side="left", padx=(4, 0))
        ctk.CTkLabel(ligne_opt, text="suffixe :").pack(side="left", padx=(6, 0))
        champ_suffixe = ctk.CTkEntry(ligne_opt, width=110)
        champ_suffixe.pack(side="left", padx=(4, 0))

        ligne_var = ctk.CTkFrame(dlg, fg_color="transparent")
        ligne_var.pack(fill="x", padx=8, pady=(6, 0))
        ctk.CTkLabel(ligne_var, text="variables {a|b} :").pack(side="left")
        mode_var = ctk.CTkOptionMenu(ligne_var, width=160, values=(
            "aucune", "tirage", "produit cartésien"))
        mode_var.pack(side="left", padx=(4, 0))

        def valider():
            texte = zone.get("1.0", "end").strip()
            # T3.3 : corpus « [n] description » -> numéro retiré, le lot
            # T2.2 consomme le résultat comme d'habitude.
            if mode_format.get() == "corpus numéroté ([n] …)":
                prompts = prompts_lib.depuis_corpus(texte)
            else:
                prompts = file_travaux.analyser_prompts(
                    texte, blocs=(mode_format.get() == "blocs (ligne vide)"))
            if not prompts:
                messagebox.showinfo("Lot", "Aucun prompt détecté dans la liste.",
                                    parent=dlg)
                return
            base = self._collecter_reglages()
            n = int(float(curseur_n.get()))
            prefixe = champ_prefixe.get()
            suffixe = champ_suffixe.get()
            tirage = mode_var.get() == "tirage"
            produit = mode_var.get() == "produit cartésien"
            ajoutes = 0
            for p in prompts:
                variantes = (file_travaux.produire_variables(p) if produit
                             else [file_travaux.tirer_variables(p) if tirage else p])
                for v in variantes:
                    r = dict(base)
                    r["prompt"] = prefixe + v + suffixe
                    r["nombre_images"] = n
                    if case_aleatoire.get():
                        r["seed"] = -1
                    file_travaux.ajouter(
                        self._file_travaux, file_travaux.creer_travail(r))
                    ajoutes += 1
            file_travaux.sauver(self._file_travaux)
            self._rafraichir_file_travaux()
            self._statut(f"Lot importé : {ajoutes} travail(s) ajouté(s) à la file.")
            dlg.destroy()

        ctk.CTkButton(dlg, text="Ajouter à la file",
                      command=valider).pack(pady=10)

    # ---------------------------------------------------------------- T2.5 : grille

    def _grille_xy(self):
        """Bouton : dialogue « grille de paramètres ». Fait varier 1 ou 2
        paramètres (steps, cfg, scheduler, shift, seed) ; chaque cellule est
        générée, son image unitaire enregistrée (fichiers + historique), et
        une planche annotée (Pillow) est assemblée à la fin. Estimation du
        temps total avant lancement (table de durée T2.6) ; confirmation si
        le total dépasse 10 minutes."""
        if self._occupe:
            self._statut("Une opération est déjà en cours.")
            return
        dlg = ctk.CTkToplevel(self)
        dlg.title("Grille de paramètres (XY)")
        dlg.geometry("560x230")
        dlg.transient(self)
        dlg.grab_set()

        ctk.CTkLabel(dlg, text="Valeurs séparées par des virgules "
                     "(ex. : 10,20,30). La base = réglages courants.",
                     anchor="w").pack(fill="x", padx=8, pady=(8, 4))

        ligne1 = ctk.CTkFrame(dlg, fg_color="transparent")
        ligne1.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(ligne1, text="paramètre 1 :", width=90,
                     anchor="w").pack(side="left")
        choix1 = ctk.CTkOptionMenu(ligne1, width=150, values=grille.PARAMETRES)
        choix1.set("steps")
        choix1.pack(side="left", padx=(4, 0))
        champ1 = ctk.CTkEntry(ligne1)
        champ1.insert(0, "10,20")
        champ1.pack(side="left", fill="x", expand=True, padx=(6, 0))

        ligne2 = ctk.CTkFrame(dlg, fg_color="transparent")
        ligne2.pack(fill="x", padx=8, pady=2)
        ctk.CTkLabel(ligne2, text="paramètre 2 :", width=90,
                     anchor="w").pack(side="left")
        choix2 = ctk.CTkOptionMenu(ligne2, width=150,
                                   values=("aucune",) + grille.PARAMETRES)
        choix2.pack(side="left", padx=(4, 0))
        champ2 = ctk.CTkEntry(ligne2)
        champ2.pack(side="left", fill="x", expand=True, padx=(6, 0))

        def valider():
            base = self._collecter_reglages()
            if not base["prompt"]:
                messagebox.showwarning(
                    "Grille", "Saisissez d'abord un prompt de description.",
                    parent=dlg)
                return
            import telechargement
            try:
                etat = telechargement.etat_modele(base)
            except Exception:
                etat = {"complet": False}
            if not etat.get("complet"):
                messagebox.showwarning(
                    "Grille",
                    "Les poids du modèle ne sont pas (entièrement) téléchargés.",
                    parent=dlg)
                return
            paires = [(choix1.get(), champ1.get().split(","))]
            if choix2.get() != "aucune":
                paires.append((choix2.get(), champ2.get().split(",")))
            try:
                cellules = grille.construire_cellules(base, paires)
            except ValueError as exc:
                messagebox.showerror("Grille", str(exc), parent=dlg)
                return
            # Estimation du temps total ; confirmation demandée si > 10 min.
            total, connue = 0.0, False
            for _, r in cellules:
                e = self._estimer_travail(r)
                if e is not None:
                    total += e
                    connue = True
            if connue and total > 600 and not messagebox.askyesno(
                    "Grille",
                    f"Temps estimé : ~{self._duree_humaine(total)} "
                    "(plus de 10 min).\nLancer quand même ?",
                    parent=dlg):
                return
            dlg.destroy()
            self.barre_generation.set(0)
            self.libelle_generation.configure(text="grille en cours…")
            self._occupe = True
            self._evenement_annule.clear()
            self._etat_boutons(True)
            self._statut(f"Grille : {len(cellules)} cellule(s) à générer."
                         + (f" Durée estimée : ~{self._duree_humaine(total)}"
                            if connue else ""))
            threading.Thread(target=self._thread_grille,
                             args=(cellules,), daemon=True).start()

        ctk.CTkButton(dlg, text="Estimer et lancer",
                      command=valider).pack(pady=10)

    def _thread_grille(self, cellules):
        """Worker T2.5 : génère les cellules une par une sur le même pipeline
        (rechargement seulement si doit_recharger), enregistre les images
        unitaires (_sauver_images : fichiers + historique), puis assemble la
        planche annotée. Ne touche AUCUN widget : tout passe par self.file.
        L'estimation totale (et la confirmation > 10 min) a déjà eu lieu dans
        _grille_xy ; pendant l'exécution, le statut suit cellule par cellule.
        Seule la 1re image d'une cellule entre sur la planche."""
        import moteur as module_moteur
        planche = []  # [(libellé, image)] : assemblée en une fois à la fin
        n = len(cellules)
        try:
            for k, (libelle, r) in enumerate(cellules, 1):
                if self._evenement_annule.is_set():
                    break
                self.file.put(("statut", f"Grille : cellule {k}/{n} ({libelle})…"))
                if not self.moteur.est_charge():
                    self.file.put(("statut", "Chargement du modèle…"))
                    self.moteur.charger(r, on_progression=lambda f, m: self.file.put(
                        ("chargement", f, m)))
                elif self.moteur.doit_recharger(r):
                    self.file.put(("statut", "Rechargement du modèle (réglage modifié)…"))
                    self.moteur.liberer()
                    self.moteur.charger(r, on_progression=lambda f, m: self.file.put(
                        ("chargement", f, m)))
                resultat = self.moteur.generer(
                    prompt=r["prompt"], prompt_negatif=r["prompt_negatif"],
                    largeur=r["largeur"], hauteur=r["hauteur"],
                    steps=r["steps"], cfg=r["cfg"], seed=r["seed"],
                    nombre_images=r["nombre_images"],
                    on_progres=lambda kk, nn: self.file.put(("etape", kk, nn)),
                    scheduler_nom=r.get("scheduler", "euler"),
                    shift=r.get("shift", 0.0),
                    seed_par_image=bool(r.get("seed_par_image", False)),
                    fond_transparent=bool(r.get("fond_transparent", False)),
                )
                self._sauver_images(resultat, r)  # images unitaires + historique
                if resultat.images:
                    planche.append((libelle, resultat.images[0]))
            if planche and not self._evenement_annule.is_set():
                dossier = cellules[0][1]["dossier_sortie"]
                os.makedirs(dossier, exist_ok=True)
                chemin = os.path.join(
                    dossier, f"grille_{datetime.now():%Y-%m-%d_%H%M%S}.png")
                grille.assembler_grille(planche, chemin)
                with Image.open(chemin) as im:  # aperçu de la planche assemblée
                    image = im.copy()
                self.file.put(("grille_finie", chemin, image,
                               f"Grille terminée : {len(planche)} cellule(s). "
                               f"Planche : {chemin}"))
            else:
                self.file.put(("grille_finie", "", None,
                               "Grille annulée." if self._evenement_annule.is_set()
                               else "Grille terminée (aucune image)."))
        except module_moteur.GenerationAnnulee:
            self.file.put(("grille_finie", "", None, "Grille interrompue."))
        except Exception as exc:
            self.file.put(("grille_finie", "", None, f"Grille échouée — {exc}"))

    # ------------------------------------------------------------- statut / file

    def _statut(self, texte):
        self.libelle_statut.configure(text=texte)

    def _traiter_file(self):
        """Vide la file des messages venus des threads (thread Tk uniquement)."""
        import moteur as module_moteur
        try:
            while True:
                self._traiter_element(self.file.get_nowait(), module_moteur)
        except queue.Empty:
            pass
        self.after(100, self._traiter_file)

    def _traiter_element(self, element, module_moteur):
        """Gère un message de la file selon son type."""
        genre = element[0]
        if genre == "statut":
            self._statut(element[1])
        elif genre == "tel":
            self.barre_telechargement.set(float(element[1]))
            self.libelle_telechargement.configure(text=element[2])
        elif genre == "chargement":
            # D7 : progression du CHARGEMENT du modele (distincte du canal
            # "tel" reserve au téléchargement). Meme barre (les deux
            # operations ne chevauchent jamais). I-1 : le message du moteur
            # (ex. raison du repli bf16) s'affiche s'il est porte ; sinon
            # libelle fige pour ne pas le confondre avec un téléchargement.
            self.barre_telechargement.set(float(element[1]))
            self.libelle_telechargement.configure(
                text=element[2] if len(element) > 2 else "Chargement du modèle")
        elif genre == "tel_fin":
            self.barre_telechargement.set(1.0)
            self.libelle_telechargement.configure(text="terminé")
            self._fin_operation("Modèle prêt.")
        elif genre == "etape":
            etape, total = element[1], element[2]
            self.barre_generation.set(total and etape / total)
            texte_etape = f"étape {etape}/{total}"
            # T2.6 : ETA pendant la génération (restant = total * (1 - avancée)).
            if self._estimation_totale_s and total:
                reste = self._estimation_totale_s * (1 - etape / total)
                texte_etape += f" — reste ~{self._duree_humaine(reste)}"
            self.libelle_generation.configure(text=texte_etape)
        elif genre == "fin":
            self._terminer_generation(*element[1:])
        elif genre == "annule":
            self._fin_operation("Opération annulée.")
        elif genre == "file_etat":
            # T2.1 : le worker a changé l'état d'un travail (file + statut).
            self._rafraichir_file_travaux()
        elif genre == "file_apercu":
            self._afficher_apercu(element[1])
        elif genre == "file_travail_fini":
            # Pas de _rafraichir_galerie ici : reconstruire toutes les
            # vignettes coute ~0.5 s par travail sur le thread Tk (UI figee) ;
            # la galerie est reconstruite une seule fois a file_termine.
            self._rafraichir_file_travaux()
            # T2.6 : ETA restante pendant la file (travaux encore en attente).
            texte = element[1]
            restante = self._estimer_file()
            if restante is not None:
                texte += f" Reste estimé : ~{self._duree_humaine(restante)}."
            self._statut(texte)
        elif genre == "file_termine":
            self._rafraichir_galerie()  # images de la file : une seule passe
            self._fin_operation(element[1])
        elif genre == "grille_finie":
            _, chemin, image, message = element
            if image is not None:
                self._afficher_apercu(image)
                self._rafraichir_galerie()  # images unitaires gravées par le worker
            self._fin_operation(message)
        elif genre == "llm_modeles":
            # T3.1 : liste des modèles du serveur LLM local (thread de
            # démarrage ou rattrapage pendant un clic) ; vide = ne rien faire.
            # Tâche 8 : 3-uplet (modeles, modele_prefere) ; préselectionne le
            # modèle préféré s'il est présent, sinon le seul modèle s'il y en a un.
            modeles = list(element[1])
            modele_prefere = element[2]
            if modeles:
                self.option_modele_llm.configure(values=modeles)
                if modele_prefere in modeles:
                    self.option_modele_llm.set(modele_prefere)
                elif len(modeles) == 1:
                    self.option_modele_llm.set(modeles[0])
        elif genre == "llm_resultat":
            self._fin_llm()
            self._afficher_apercu_llm(element[1], element[2])
            self._statut("Prompteur IA : proposition prête.")
        elif genre == "llm_erreur":
            # Critère T3.1 : message clair et PAS de fenêtre traceback -- le
            # reste de l'application n'est pas affecté.
            self._fin_llm()
            self._statut(f"Prompteur IA : {element[1]}")
            messagebox.showwarning("Prompteur IA", element[1])
        elif genre == "llm_annule":
            self._fin_llm()
            self._statut("Prompteur IA annulé.")
        elif genre == "llm_negatif":
            # T3.2 : la suggestion remplace le prompt négatif (Ruling enote).
            self._fin_llm()
            self.texte_negatif.delete("1.0", "end")
            self.texte_negatif.insert("1.0", element[1])
            self._sauver_config()
            self._statut("Prompteur IA : prompt négatif suggéré "
                         "(champ précédent remplacé).")
        elif genre == "erreur":
            self._gerer_erreur(element[1], module_moteur)

    def _fin_operation(self, message):
        """Reporte l'UI à l'état normal après un thread (toujours appelé)."""
        self._occupe = False
        self._evenement_annule.clear()
        self._estimation_totale_s = None  # T2.6 : l'ETA n'a plus d'objet
        self._etat_boutons(False)
        self._statut(message)

    def _etat_boutons(self, occupe):
        self.bouton_generer.configure(state="disabled" if occupe else "normal")
        self.bouton_annuler.configure(state="normal" if occupe else "disabled")

    # -------------------------------------------------------- threads de travail

    def _demarrer_telechargement(self):
        """Lance le téléchargement du modèle dans un thread daemon."""
        self._reglages = self._collecter_reglages()
        configuration.sauver(self._reglages)
        self._occupe = True
        self._evenement_annule.clear()
        self._etat_boutons(True)
        self._statut("Téléchargement du modèle…")
        threading.Thread(target=self._thread_telechargement, daemon=True).start()

    def _thread_telechargement(self):
        """Thread : téléchargement. Ne touche aucun widget (file + queue)."""
        import telechargement
        try:
            telechargement.telecharger(
                self._reglages,
                on_progression=lambda f, m: self.file.put(("tel", f, m)),
                annulation=self._evenement_annule)
            self.file.put(("tel_fin", ""))
        except telechargement.TelechargementAnnule:
            self.file.put(("annule",))
        except telechargement.ModeleDejaComplet:
            self.file.put(("tel_fin", ""))
        except telechargement.ErreurTelechargement as exc:
            self.file.put(("erreur", exc))
        except Exception as exc:  # réseau, disque, etc.
            self.file.put(("erreur", exc))

    # ------------------------------------------------------ T2.6 : ETA / durée

    @staticmethod
    def _duree_humaine(secondes):
        """Format lisible d'une durée estimée (« 45 s » ou « 1,3 min »)."""
        if secondes < 90:
            return f"{secondes:.0f} s"
        return f"{secondes / 60:.1f} min"

    def _estimer_travail(self, r):
        """Durée totale estimée (s) d'un travail d'après l'historique ; None
        si aucune donnée comparable (résolution, steps, offload) n'existe."""
        try:
            entrees = historique.Historique(r["dossier_sortie"]).lister()
        except Exception:
            return None
        moyenne = historique.duree_moyenne(
            entrees, r["largeur"], r["hauteur"], r["steps"],
            r.get("offload", ""))
        return moyenne * r["nombre_images"] if moyenne > 0 else None

    def _estimer_file(self):
        """Durée totale estimée des travaux « attente » de la file ; None si
        rien de comparable dans l'historique."""
        totale, connue = 0.0, False
        for t in self._file_travaux:
            if t.get("etat") == "attente":
                e = self._estimer_travail(t["reglages"])
                if e is not None:
                    totale += e
                    connue = True
        return totale if connue else None

    def _demarrer_generation(self):
        """Valide l'état (modèle présent ?), sauve la config, lance le thread."""
        import telechargement
        self._reglages = self._collecter_reglages()
        if not self._reglages["prompt"]:
            messagebox.showwarning("Prompt vide",
                                   "Saisissez d'abord un prompt de description.")
            return
        try:
            etat = telechargement.etat_modele(self._reglages)
        except Exception:
            etat = {"complet": False}
        if not etat.get("complet"):
            self._fin_generation_preparation()
            if messagebox.askyesno(
                    "Modèle absent",
                    "Les poids du modèle ne sont pas (entièrement) téléchargés.\n"
                    "Télécharger maintenant ? (quelques Go)"):
                self._demarrer_telechargement()
            return
        configuration.sauver(self._reglages)
        self.barre_generation.set(0)
        self.libelle_generation.configure(text="chargement du modèle…")
        self._occupe = True
        self._evenement_annule.clear()
        self._etat_boutons(True)
        self._statut("Génération… (peut durer plusieurs dizaines de secondes)")
        # Instantané des réglages + drapeau rapide : le thread ne lit AUCUN widget.
        # D10 : case absente quand Triton n'est pas installable.
        rapide = self.case_rapide is not None and bool(self.case_rapide.get())
        # Réglages RE-CUEILLIS au clic : les widgets sont encore lisibles
        # ici, et l'instantané évite tout accès widget depuis le thread.
        # (Sans cela, un réglage modifié après le dernier FocusOut ne
        # serait pas pris en compte.)
        self._reglages = self._collecter_reglages()
        # T2.6 : ETA avant lancement ; remplace le statut générique si l'historique
        # connaît déjà cette combinaison (résolution, steps, offload).
        self._estimation_totale_s = self._estimer_travail(self._reglages)
        if self._estimation_totale_s is not None:
            self._statut("Génération… durée estimée : ~"
                         + self._duree_humaine(self._estimation_totale_s))
        threading.Thread(target=self._thread_generation,
                         args=(dict(self._reglages), rapide), daemon=True).start()

    def _fin_generation_preparation(self):
        """Réinitialise l'état d'attente après un refus de téléchargement."""
        self._occupe = False
        self._etat_boutons(False)

    def _liberer_vram_llm(self, reglages):
        """Décharge (best effort) les modèles LLM qu'Ollama garde en VRAM
        avant une génération : les pics de débruit/décodage VAE d'un
        2048x2048 sinon saturent la carte quand un LLM local tourne en
        parallèle (message « Mémoire GPU insuffisante » signalé par
        l'utilisateur alors que le moniteur semblait mentir). Jamais
        bloquant : pas de serveur ou API inconnue = silencieux."""
        try:
            import llm_local
            url = llm_local.resoudre_serveur(
                str(reglages.get("llm_serveur", "") or ""))
            nb = llm_local.liberer_memoire(url)
            if nb:
                self.file.put(("statut", f"LLM local déchargé de la VRAM ({nb})."))
        except Exception:
            pass  # la génération prime sur le déchargement du LLM

    def _thread_generation(self, reglages, rapide):
        """Thread : chargement du modèle (1re fois) puis génération.

        Reçoit un instantané des réglages : ne lit aucun widget. Toute
        communication avec l'UI passe par la file ; les images sont
        sauvegardées ICI (avant transmission) et non dans le thread Tk.
        """
        r = reglages
        try:
            self._liberer_vram_llm(r)
            if not self.moteur.est_charge():
                self.file.put(("statut", "Chargement du modèle…"))
                # moteur.charger attend on_progression(fraction: float, message: str).
                # D7 : canal "chargement" (le canal "tel" est reserve au
                # téléchargement).
                self.moteur.charger(r, on_progression=lambda f, m: self.file.put(
                    ("chargement", f, m)))
            elif self.moteur.doit_recharger(r):
                # D3 : un réglage structurant (offload, VAE, tiling, dossier du
                # modèle) a changé depuis le dernier chargement : on libère puis
                # on recharge le pipeline AVANT de générer.
                self.file.put(("statut", "Rechargement du modèle (réglage modifié)…"))
                self.moteur.liberer()
                self.moteur.charger(r, on_progression=lambda f, m: self.file.put(
                    ("chargement", f, m)))
            if rapide:
                self.moteur.options_rapide(True)
            resultat = self.moteur.generer(
                prompt=r["prompt"],
                prompt_negatif=r["prompt_negatif"],
                largeur=r["largeur"],
                hauteur=r["hauteur"],
                steps=r["steps"],
                cfg=r["cfg"],
                seed=r["seed"],
                nombre_images=r["nombre_images"],
                on_progres=lambda k, n: self.file.put(("etape", k, n)),
                # D7 : plus de message "statut" a chaque step (cela ecrasait
                # le statut) ; « étape k/n » s'affiche deja via le canal
                # "etape", dans libelle_generation uniquement.
                scheduler_nom=r.get("scheduler", "euler"),
                shift=r.get("shift", 0.0),
                seed_par_image=bool(r.get("seed_par_image", False)),
                fond_transparent=bool(r.get("fond_transparent", False)),
            )
            chemins = self._sauver_images(resultat, r)
            self.file.put(("fin", resultat.images, chemins, r,
                           resultat.duree_s, resultat.seeds))
        except Exception as exc:  # exceptions moteur et inattendues, en file
            self.file.put(("erreur", exc))

    def _thread_file(self, travaux):
        """Worker T2.1 : exécute les travaux l'un après l'autre sur le même
        pipeline (rechargement seulement si doit_recharger). Ne touche AUCUN
        widget : tout passe par self.file ; les images sont sauvegardées ICI.
        Reçoit un INSTANTANÉ de la file (list(...)) : les ajouts/suppressions
        de l'utilisateur pendant l'exécution ne perturbent pas la boucle."""
        import time
        import moteur as module_moteur
        for t in travaux:
            if self._evenement_annule.is_set():
                break
            if t.get("etat") != "attente":
                continue
            # Pause : effective AVANT le prochain travail (pas interruption
            # du travail déjà lancé).
            while (self._evenement_pause.is_set()
                    and not self._evenement_annule.is_set()):
                time.sleep(0.1)
            if self._evenement_annule.is_set():
                break
            r = dict(t["reglages"])
            t["etat"] = "en_cours"
            t["erreur"] = ""
            self.file.put(("file_etat",))
            try:
                self._liberer_vram_llm(r)
                if not self.moteur.est_charge():
                    self.file.put(("statut", "Chargement du modèle…"))
                    self.moteur.charger(r, on_progression=lambda f, m: self.file.put(
                        ("chargement", f, m)))
                elif self.moteur.doit_recharger(r):
                    # D3 : même logique que _thread_generation, travail par
                    # travail : deux travaux compatbles partagent le pipeline.
                    self.file.put(("statut", "Rechargement du modèle (réglage modifié)…"))
                    self.moteur.liberer()
                    self.moteur.charger(r, on_progression=lambda f, m: self.file.put(
                        ("chargement", f, m)))
                resultat = self.moteur.generer(
                    prompt=r["prompt"], prompt_negatif=r["prompt_negatif"],
                    largeur=r["largeur"], hauteur=r["hauteur"],
                    steps=r["steps"], cfg=r["cfg"], seed=r["seed"],
                    nombre_images=r["nombre_images"],
                    on_progres=lambda k, n: self.file.put(("etape", k, n)),
                    scheduler_nom=r.get("scheduler", "euler"),
                    shift=r.get("shift", 0.0),
                    seed_par_image=bool(r.get("seed_par_image", False)),
                    fond_transparent=bool(r.get("fond_transparent", False)),
                )
                self._sauver_images(resultat, r)
                t["etat"] = "fait"
                self.file.put(("file_apercu",
                               resultat.images[0] if resultat.images else None))
                self.file.put(("file_travail_fini",
                               f"File : travail terminé en {resultat.duree_s:.1f}s."))
            except module_moteur.GenerationAnnulee:
                # Interrompu par « Annuler » : le travail redevient rejouable.
                t["etat"] = "attente"
                self.file.put(("file_travail_fini", "File : travail interrompu."))
                break
            except Exception as exc:
                t["etat"] = "echoue"
                t["erreur"] = str(exc)
                self.file.put(("file_travail_fini",
                               f"File : travail échoué — {exc}"))
            finally:
                # Pas de ("file_etat",) ici : chaque branche ci-dessus a deja
                # poste file_travail_fini, qui reconstruit la liste des
                # travaux (une reconstruction coute ~150 ms sur le thread Tk).
                file_travaux.sauver(self._file_travaux)
        message = ("File annulée." if self._evenement_annule.is_set()
                   else "File d'attente terminée.")
        self.file.put(("file_termine", message))

    def _annuler(self):
        """Bouton : signale l'annulation au moteur et au thread en cours."""
        self._evenement_annule.set()
        self._annulation_llm.set()  # T3.1 : aussi le prompteur LLM
        try:
            self.moteur.annuler()
        except Exception:
            pass
        self._statut("Annulation demandée…")

    # ------------------------------------------------- sauvegarde + aperçu + historique

    def _sauver_images(self, resultat, reglages):
        """Sauvegarde PNG (RGBA) + JSON de métadonnées. Appelé dans le thread
        de génération : aucun widget n'est touché.

        Choix documenté : les métadonnées sont écrites DEUX fois — gravées
        dans le PNG via PngInfo (lisibles par les viewers) et dans un fichier
        .json à côté (complet, lisible sans décodage PNG).

        D5 : la seed gravée est la seed RÉELLE utilisée pour l'image (jamais
        -1) ; la seed demandée (-1 = aléatoire) vit dans `seed_demandee`.
        """
        dossier = reglages["dossier_sortie"]
        horodatage = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        if reglages.get("sous_dossier_par_jour"):
            # T1.4 : sous-dossier journalier ; l'index historique reste a la
            # racine (sa reconstruction est recursive, cf. historique.py).
            dossier = os.path.join(dossier, horodatage[:10])
        os.makedirs(dossier, exist_ok=True)
        hist = historique.Historique(reglages["dossier_sortie"])
        base = {
            "prompt": reglages["prompt"],
            "prompt_negatif": reglages["prompt_negatif"],
            "seed_demandee": resultat.seed_demandee,
            "seed_aleatoire": resultat.seed_demandee == -1,
            "steps": reglages["steps"],
            "cfg": reglages["cfg"],
            "largeur": reglages["largeur"],
            "hauteur": reglages["hauteur"],
            "nombre_images": reglages["nombre_images"],
            "modele_id": reglages["modele_id"],
            "offload": reglages.get("offload", ""),  # T2.6 : clé de la table de durée
            "date": datetime.now().isoformat(timespec="seconds"),
            "generation_secondes": round(resultat.duree_s, 2),
        }
        chemins = []
        for i, image in enumerate(resultat.images, start=1):
            meta = dict(base)
            meta["seed"] = resultat.seeds[i - 1]
            # T1.4 : nom issu du modele configurable, sur pour Windows.
            nom = configuration.nom_fichier(
                reglages.get("nom_modele", configuration.DEFAUTS["nom_modele"]),
                horodatage, resultat.seeds[i - 1], reglages["prompt"])
            chemin = os.path.join(dossier, nom + ".png")
            compteur = 2
            while os.path.exists(chemin):  # meme seed regenerree : ne pas ecraser
                chemin = os.path.join(dossier, f"{nom}_{compteur}.png")
                compteur += 1
            infos = PngInfo()
            for cle, valeur in meta.items():
                infos.add_text(cle, str(valeur))
            # T4.1 : export PNG RGBA GARANTI. Le pipeline 2.1 rend deja du RGBA
            # (VAE 4 canaux, RECHERCHE.md §7.1), mais une image repassée en RVB
            # ailleurs (vignette, planche) ne doit jamais produire un PNG sans
            # canal alpha : on convertit sinon.
            if image.mode != "RGBA":
                image = image.convert("RGBA")
            image.save(chemin, format="PNG", pnginfo=infos)
            if reglages.get("exporter_masque_alpha"):
                # T4.1 : le masque alpha seul, en PNG de niveaux de gris, a
                # cote de l'image (utile comme decoupe pour un detourage).
                image.getchannel("A").save(
                    os.path.splitext(chemin)[0] + "_alpha.png", format="PNG")
            chemin_meta = chemin + ".json"
            with open(chemin_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            try:
                # T1.2 : index historique alimente a chaque generation.
                # Appelé dans le thread : historique.py est sans widget.
                hist.ajouter({"chemin": chemin, "reglages": meta,
                              "seed": resultat.seeds[i - 1],
                              "duree_s": resultat.duree_s,
                              "date": meta["date"]})
            except Exception:  # l'index est un confort : les images sont
                pass           # deja ecrites, une panne ici ne doit pas
                               # masquer une generation reussie
            chemins.append(chemin)
        return chemins

    def _terminer_generation(self, images, chemins, reglages, duree, seeds=None):
        """Thread Tk : affiche l'aperçu, rafraîchit la galerie, retour normal."""
        if seeds:
            self._derniere_seed = seeds[-1]  # T2.3 : « copier la seed »
        self._afficher_apercu(images[0] if images else None)
        self._rafraichir_galerie()  # l'index vient d'etre alimente par le worker
        self._fin_operation(
            f"Terminé : {len(chemins)} image(s) en {duree:.1f}s "
            f"→ {reglages['dossier_sortie']}")

    def _changer_fond_apercu(self):
        """Bouton « Fond : ... » (T4.1) : passe au fond suivant et redessine
        l'aperçu courant (s'il y en a un) sur le nouveau fond."""
        self._fond_apercu = FONDS_APERCU[
            (FONDS_APERCU.index(self._fond_apercu) + 1) % len(FONDS_APERCU)]
        self.bouton_fond.configure(text=f"Fond : {self._fond_apercu}")
        if self._derniere_apercu is not None:
            self._afficher_apercu(self._derniere_apercu)

    def _afficher_apercu(self, image):
        """Affiche une COPIE réduite (LANCZOS) sur le fond choisi (T4.1).
        L'image d'origine n'est ni redimensionnée ni détruite."""
        self.libelle_apercu.destroy()
        if image is None:
            self._derniere_apercu = None  # T4.1 : plus rien a redessiner
            self.libelle_apercu = ctk.CTkLabel(
                self.zone_apercu, text="(aucune image)",
                fg_color="transparent", text_color="#9a9aa2")
            self.libelle_apercu.pack(expand=True)
            return
        # L'aperçu remplit la hauteur de la zone : on dimensionne d'abord par la
        # hauteur, puis on borne par la largeur (l'image garde ses proportions).
        copie = image.copy()
        # update_idletasks force un DESSIN COMPLET de la fenetre (plusieurs
        # centaines de ms si la galerie est pleine) : ne le faire que tant
        # que la zone n'a pas ete positionnee ; ensuite winfo_* renvoient la
        # veritable geometrie sans forcer de redessin.
        if max(self.zone_apercu.winfo_height(),
               self.zone_apercu.winfo_width()) <= 1:
            self.update_idletasks()
        hauteur = max(self.zone_apercu.winfo_height(), 100)
        largeur = max(self.zone_apercu.winfo_width(), 100)
        echelle = min(hauteur / copie.height, largeur / copie.width)
        if echelle < 1:  # réduction uniquement, jamais d'agrandissement
            copie = copie.resize((max(1, int(copie.width * echelle)),
                                  max(1, int(copie.height * echelle))), Image.LANCZOS)
        if copie.mode != "RGBA":
            copie = copie.convert("RGBA")
        self._derniere_apercu = copie  # T4.1 : permet de redessiner sur un autre fond
        fond = _fond_apercu(copie.size, self._fond_apercu).convert("RGBA")
        fond.alpha_composite(copie)
        self._image_apercu = ctk.CTkImage(fond, size=fond.size)
        self.libelle_apercu = ctk.CTkLabel(self.zone_apercu, image=self._image_apercu,
                                           text="")
        self.libelle_apercu.grid(row=0, column=0, sticky="nsew")
        self.zone_apercu.grid_rowconfigure(0, weight=1)
        self.zone_apercu.grid_columnconfigure(0, weight=1)

    # ------------------------------------------------- T1.3 : galerie persistante

    def _rafraichir_galerie(self):
        """Relit l'index historique (filtres texte + favoris) et réaffiche la
        galerie par lots. Les miniatures sont ouvertes AU LOT AFFICHE, jamais
        en masse au demarrage (critere T1.3)."""
        dossier = self._reglages.get("dossier_sortie")
        self._entrees_galerie = (
            historique.Historique(dossier).lister(
                texte=self.champ_recherche.get().strip(),
                favoris=bool(self.case_favoris.get()))
            if dossier else [])
        self._lot_affiche = 0
        self._vider_galerie()
        self._afficher_lot()

    def _vider_galerie(self):
        for widget in self.galerie.winfo_children():
            widget.destroy()
        self._bouton_plus = None
        self._images_galerie = []  # images liberees avec les widgets
        self._historique_selection = -1

    def _afficher_lot(self):
        """Bouton « Afficher plus » : ajoute le lot suivant sans jamais
        reconstruire ce qui est deja affiché."""
        if self._bouton_plus is not None:
            self._bouton_plus.destroy()
            self._bouton_plus = None
        depart = self._lot_affiche
        entrees, self._lot_affiche, fini = _lot_suivant(
            self._entrees_galerie, depart)
        for rang, entree in enumerate(entrees):
            self._creer_cellule_galerie(entree, depart + rang)
        if not fini:
            self._bouton_plus = ctk.CTkButton(
                self.galerie, text="Afficher plus", height=26,
                command=self._afficher_lot)
            self._bouton_plus.grid(row=(self._lot_affiche + 2) // 3,
                                   column=0, columnspan=3, sticky="ew",
                                   padx=4, pady=4)

    def _creer_cellule_galerie(self, entree, numero):
        """Une cellule : miniature (creee a la demande), etoile favori,
        clic = selection + apercu, clic droit = corbeille, survol = resume
        des reglages dans la barre de statut."""
        chemin = entree["chemin"]
        hist = historique.Historique(self._reglages["dossier_sortie"])
        cellule = ctk.CTkFrame(self.galerie, corner_radius=6)
        cellule.grid(row=numero // 3, column=numero % 3, padx=3, pady=3)
        miniature = hist.creer_miniature(chemin)
        if miniature:
            image = ctk.CTkImage(Image.open(miniature), size=(112, 112))
            self._images_galerie.append(image)  # reference : pas de GC
            bouton = ctk.CTkButton(cellule, image=image, text="",
                                   width=116, height=116,
                                   fg_color="transparent")
        else:
            bouton = ctk.CTkButton(cellule, text="illisible", width=116,
                                   height=116, fg_color="transparent")
        bouton.configure(command=lambda c=chemin, n=numero:
                         self._selection_galerie(c, n))
        bouton.grid(row=0, column=0)
        etoile = ctk.CTkButton(cellule,
                               text="★" if entree.get("favori") else "☆",
                               width=26, height=22, fg_color="transparent")

        def basculer_favori(e=etoile, c=chemin, h=hist):
            etat = h.basculer_favori(c)
            if etat is not None:
                e.configure(text="★" if etat else "☆")

        etoile.configure(command=basculer_favori)
        etoile.grid(row=0, column=1, sticky="n")

        def menu_suppression(event, c=chemin):
            menu = Menu(self, tearoff=0)
            menu.add_command(label="Supprimer (corbeille)",
                             command=lambda: self._supprimer_galerie(c))
            menu.tk_popup(event.x_root, event.y_root)
            menu.grab_release()

        for widget in (cellule, bouton, etoile):
            widget.bind("<Enter>", lambda _e, r=entree: self._survol_galerie(r))
            widget.bind("<Button-3>", menu_suppression)

    def _selection_galerie(self, chemin, numero):
        """Clic sur une miniature : la selectionne (cible des boutons
        « réutiliser ») et affiche l'ORIGINAL en aperçu. Le double-clic
        (visionneuse) est differe a T5.1 : aucun binding pour l'instant."""
        self._historique_selection = numero
        try:
            self._afficher_apercu(Image.open(chemin))
            self._statut(f"Rechargé : {chemin}")
        except OSError:
            self._statut(f"Image illisible : {chemin}")

    def _survol_galerie(self, entree):
        """Survol : resume des reglages dans la barre de statut. Infobulle
        native absente de customtkinter 6.0.0 (pas de CTkToolTip)."""
        r = entree.get("reglages", {})
        self._statut(f"{r.get('prompt') or '(sans prompt)'} | "
                     f"seed {entree.get('seed')} | {entree.get('date', '')}")

    def _supprimer_galerie(self, chemin):
        """Clic droit > Supprimer : PNG + .json + miniature vers la corbeille
        (send2trash si dispo sinon _corbeille/, T1.1), puis galerie rafraîchie."""
        try:
            historique.Historique(self._reglages["dossier_sortie"]).supprimer(chemin)
            self._statut(f"Supprimé (corbeille) : {os.path.basename(chemin)}")
        except OSError:
            self._statut(f"Suppression impossible : {chemin}")
        self._rafraichir_galerie()

    # ------------------------------------------------- T1.2 : réutiliser / variante

    def _charger_reglages_image(self):
        """Bouton : choisit un PNG (boite de dialogue) et charge ses
        metadonnees dans les reglages. Pas de glisser-deposer : tkinterdnd2
        n'est pas installe et le plan le juge trop risqué (T1.2)."""
        chemin = filedialog.askopenfilename(
            parent=self, title="Charger les réglages d'une image",
            filetypes=[("Image PNG", "*.png")],
            initialdir=self._reglages.get("dossier_sortie") or None)
        if not chemin:
            return
        meta = historique.lire_meta(chemin)
        if not meta:
            self._statut(f"Aucune métadonnée lisible : {chemin}")
            return
        self._appliquer_meta(meta)
        self._statut(f"Réglages chargés depuis {os.path.basename(chemin)}")

    def _appliquer_meta(self, meta, **ecrase):
        """Fusionne les reglages deduits d'une meta dans les reglages
        courants, puis remplit l'UI. `ecrase` : surcharges ponctuelles
        (ex. seed=-1 pour une variante)."""
        fusion = dict(self._reglages)
        fusion.update(_reglages_depuis_meta(meta))
        fusion.update(ecrase)
        self._appliquer_fichier(fusion)

    def _action_historique(self, mode):
        """Boutons sous la galerie, appliques a la derniere image cliquee :
        « reglages » recharge tout, « seed » ne change que la seed (celle
        REELLEMENT utilisee pour cette image), « variante » recharge tout
        avec une seed aleatoire."""
        numero = self._historique_selection
        if not 0 <= numero < len(self._entrees_galerie):
            self._statut("Cliquez d'abord une image de la galerie.")
            return
        meta = historique.lire_meta(self._entrees_galerie[numero]["chemin"])
        if not meta:
            self._statut("Aucune métadonnée lisible pour cette image.")
            return
        if mode == "seed":
            seed = _entier(meta.get("seed"))
            if seed is None or seed < 0:
                seed = _entier(meta.get("seed_demandee"))
            if seed is None or seed < 0:
                self._statut("Seed non disponible pour cette image.")
                return
            self.case_seed_aleatoire.set(False)
            self.champ_seed.delete(0, "end")
            self.champ_seed.insert(0, str(seed))
            self.champ_seed.configure(state="normal")
            self._sauver_config()
            self._statut(f"Seed {seed} réutilisée.")
            return
        self._appliquer_meta(meta, **({"seed": -1} if mode == "variante" else {}))
        self._statut("Variante : mêmes réglages, seed aléatoire."
                     if mode == "variante" else "Réglages de l'image rechargés.")

    # ------------------------------------------------------------- mémoire / sortie

    def _rafraichir_memoire(self):
        """Rafraîchit le libellé VRAM toutes les 2 s ; masque le libellé si
        torch/CUDA n'est pas disponible (sans planter)."""
        self.after(2000, self._rafraichir_memoire)
        try:
            torch = _importer_torch()  # D9 : import mis en cache, pas dans la boucle
        except Exception:
            if not self._memoire_masque:
                self.libelle_memoire.configure(text="VRAM : torch non disponible")
                self._memoire_masque = True
            return
        try:
            if not torch.cuda.is_available():
                self.libelle_memoire.configure(text="VRAM : aucun GPU détecté")
                return
            self._decharger_si_inactif()
            m = self.moteur.memoire()
            self.libelle_memoire.configure(
                text=f"VRAM : {m['alloue_go']:.1f} Go alloué, "
                     f"{m['libre_go']:.1f} Go libre")
        except Exception:
            self.libelle_memoire.configure(text="VRAM : —")

    def _decharger_si_inactif(self):
        """Décharge le modèle (VRAM + RAM) après le délai d'inactivité choisi."""
        minutes = int(self._reglages.get("liberer_inactif_min", 10) or 0)
        if minutes <= 0 or self._occupe or not self.moteur.est_charge():
            return
        if self.moteur.inactif_depuis_s() >= minutes * 60:
            self.moteur.liberer()
            self._statut("Modèle déchargé (inactivité) : RAM et VRAM libérées, "
                         "rechargé à la prochaine génération.")

    def _liberer_memoire(self):
        """Bouton : libère la VRAM (le modèle sera rechargé à la demande)."""
        try:
            self.moteur.liberer()
            self._statut("Mémoire VRAM libérée (le modèle sera rechargé à la prochaine génération).")
        except Exception as exc:
            self._gerer_erreur(exc, self._importer_moteur())

    def _importer_moteur(self):
        import moteur
        return moteur

    def _ouvrir_dossier_sortie(self):
        """Ouvre le dossier de sortie dans l'explorateur Windows."""
        dossier = self._reglages["dossier_sortie"]
        try:
            os.makedirs(dossier, exist_ok=True)
            os.startfile(dossier)  # type: ignore[attr-defined]
        except OSError as exc:
            messagebox.showerror("Dossier de sortie", str(exc))

    # ------------------------------------------------------------ erreurs / fermeture

    def _gerer_erreur(self, exc, module_moteur):
        """Messages d'erreur VISIBLES et en français, jamais de plantage
        silencieux ; l'UI revient à l'état normal dans un finally, sauf si
        une opération a été relancée par le gestionnaire (téléchargement)."""
        operation_relancee = False
        try:
            if isinstance(exc, module_moteur.GenerationAnnulee):
                self._fin_operation("Génération annulée.")
            elif isinstance(exc, module_moteur.ModeleAbsentError):
                self._fin_operation("Modèle absent.")
                if messagebox.askyesno(
                        "Modèle absent",
                        "Le modèle n'est pas téléchargé (ou l'est incomplètement).\n"
                        "Télécharger maintenant ? (quelques Go)"):
                    self._demarrer_telechargement()
                    # Le thread de téléchargement reprend la main sur _occupe :
                    # le finally ne doit pas remettre l'UI au repos (revue finale).
                    operation_relancee = True
            elif isinstance(exc, module_moteur.MemoireSaturee):
                self._fin_operation("Mémoire GPU insuffisante.")
                # Le détail brut de torch (allocation tentée, VRAM libre au
                # moment de l'échec) est LA pièce qui explique l'écart avec
                # le moniteur : il va dans erreurs.log, jamais perdu.
                _ecrire_log(f"--- {datetime.now().isoformat(timespec='seconds')} ---\n"
                            + "".join(traceback.format_exception(exc)) + "\n")
                detail = str(exc.__cause__) if exc.__cause__ else str(exc)
                messagebox.showwarning(
                    "Mémoire GPU insuffisante",
                    "La VRAM a été épuisée pendant la génération "
                    "(détail complet dans erreurs.log).\n\n" + detail
                    + "\n\nFermez les applications qui utilisent le GPU "
                    "(LLM local, navigateur, jeux), baissez la résolution "
                    "ou activez le tuilage VAE.")
            elif isinstance(exc, module_moteur.ErreurCUDA):
                self._fin_operation("Erreur CUDA.")
                messagebox.showerror(
                    "Erreur CUDA",
                    "Problème de pilote ou de GPU.\n"
                    "Vérifiez le pilote NVIDIA (le plus récent possible) "
                    "et que la RTX 5090 est bien détectée.\n\n" + str(exc))
            elif type(exc).__name__ in ("ErreurTelechargement",) or "disk" in str(exc).lower():
                self._fin_operation("Échec du téléchargement.")
                messagebox.showerror(
                    "Téléchargement en erreur",
                    "Vérifiez la connexion réseau et l'espace disque.\n\n" + str(exc))
            else:
                self._fin_operation("Erreur inattendue (voir erreurs.log).")
                self._fenetre_traceback(exc)
        finally:
            # Le bouton retourne à l'état normal, SAUF si une opération a été
            # relancée ci-dessus : son thread possède _occupe jusqu'à sa fin.
            if self._occupe and not operation_relancee:
                self._fin_operation(self.libelle_statut.cget("text"))

    def _fenetre_traceback(self, exc):
        """Traceback complet : fenêtre de dialogue + fichier erreurs.log."""
        texte = "".join(traceback.format_exception(exc))
        _ecrire_log(f"--- {datetime.now().isoformat(timespec='seconds')} ---\n{texte}\n")
        fenetre = ctk.CTkToplevel(self)
        fenetre.title("Erreur inattendue")
        fenetre.geometry("640x420")
        zone = ctk.CTkTextbox(fenetre, font=ctk.CTkFont(family="Consolas", size=11))
        zone.pack(fill="both", expand=True, padx=8, pady=8)
        zone.insert("1.0", texte)
        zone.configure(state="disabled")
        ctk.CTkButton(fenetre, text="Fermer",
                      command=fenetre.destroy).pack(pady=(0, 8))

    def _fermer(self):
        """Fermeture : annule, libère la VRAM, sauve la config, détruit."""
        try:
            if self._occupe:
                self._evenement_annule.set()
                self.moteur.annuler()
            self.moteur.liberer()
        except Exception:
            pass
        self._sauver_config()
        self.destroy()
