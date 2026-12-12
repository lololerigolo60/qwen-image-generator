# -*- coding: utf-8 -*-
"""Interface graphique (CustomTkinter) du générateur Qwen-Image 2.1.

L'orchestration (file de messages, erreurs, fermeture) vit dans cette classe
`Application` ; les zones d'interface sont dans les modules ui_*.py (etapes
8a-8f).
Les opérations longues (téléchargement, chargement du modèle, génération)
tournent dans des `threading.Thread(daemon=True)` qui ne touchent JAMAIS
un widget : ils déposent des messages dans un `queue.Queue`, vidé par
`self.after` dans le thread principal (Tk est mono-thread).

NOTE : `import ui` exige le module `customtkinter` (et `Pillow`).
Sans lui, un RuntimeError explicite est levé au niveau du module.
"""
import importlib.util
import os
import queue
import threading
import traceback
from datetime import datetime
import tkinter as tk
from tkinter import messagebox

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

import configuration
import file_travaux

# Etape 8a : widgets extraits dans ui_widgets.py (code déplacé verbatim).
# Réexport ici : les tests font `ui.<nom>` (app.py n'importe que Application).
# __all__ : pyflakes 4.1.0 compte les noms listés comme utilisés, ce qui évite
# « imported but unused » pour BoutonImage/_images_bouton (seuls noms que le
# code restant de ui.py n'utilise pas directement ; vérifié empiriquement).
from ui_widgets import (BoutonImage, _MenuDeroulant,
                        _demander_texte, _fond_apercu, _favori_choisi,
                        _images_bouton, _vue_favori)

__all__ = ["BoutonImage", "_LOT_GALERIE", "_MenuDeroulant",
           "_demander_texte", "_fond_apercu", "_favori_choisi",
           "_images_bouton", "_lot_suivant", "_reglages_depuis_meta",
           "_vue_favori"]

# Etape 8b : zone Prompteur IA + bibliotheque (ui_prompteur.py).
from ui_prompteur import PrompteurMixin

# Etape 8c : file d'attente et dialogue de lot (ui_file.py).
from ui_file import FileMixin

# Etape 8d : galerie, historique et apercu (ui_galerie.py).
from ui_galerie import (GalerieMixin, _LOT_GALERIE, _lot_suivant,
                        _reglages_depuis_meta)

# Etape 8e : onglet Paramètres et presets (ui_parametres.py).
from ui_parametres import ParametresMixin

# Etape 8f : onglet Génération et threads (ui_generation.py).
from ui_generation import GenerationMixin

# Etape 14 : onglet Édition, génération conditionnée par images de référence
# (ui_edition.py).
from ui_edition import EditionMixin

# Dossier du script + fichier de log des erreurs inattendues (à côté du script).
_DOSSIER = os.path.dirname(os.path.abspath(__file__))
_CHEMIN_LOG = os.path.join(_DOSSIER, "erreurs.log")
# Rotation de erreurs.log a ~1 Mo (D9) : l'ancien contenu part dans
# erreurs.log.1 (remplace a chaque rotation), le log repart ensuite a zero.
_TAILLE_LOG_MAX = 1_000_000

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


class Application(GenerationMixin, EditionMixin, ParametresMixin, GalerieMixin, FileMixin, PrompteurMixin, ctk.CTk):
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
        # Etape 18 : chemins (normalises) des images « dans la planche
        # contact », bascules par le menu clic droit de la galerie.
        self._planche_selection = set()
        self._memoire_masque = False
        self._image_apercu = None  # garde la référence CTkImage (pas de GC)
        self._fond_apercu = "sombre"  # T4.1 : fond par défaut (comportement d'origine)

        # Le moteur est construit paresseusement (aucun appel bloquant).
        import moteur as module_moteur
        self.moteur = module_moteur.Moteur(self._reglages)

        self._construire_interface()
        self._appliquer_fichier(self._reglages)
        self.protocol("WM_DELETE_WINDOW", self._fermer)
        # Boucles de fond : vidage de la file + rafraîchissement mémoire GPU
        # + dossier surveillé entree/ (etape 30 ; voir _verifier_entree).
        self.after(100, self._traiter_file)
        self.after(2000, self._rafraichir_memoire)
        self.after(2000, self._verifier_entree)
        # Etape 31 : raccourcis clavier globaux. bind_all pour fonctionner
        # quel que soit le widget focalisé ; les handlers s'effacent pendant
        # qu'un menu déroulant est ouvert (ui_widgets.menus_ouverts).
        self.bind_all("<Control-Return>", self._raccourci_generer)
        self.bind_all("<Control-KP_Enter>", self._raccourci_generer)
        self.bind_all("<Escape>", self._raccourci_annuler)
        # T3.1 : préremplit la liste des modèles LLM locaux au démarrage
        # (silencieux si aucun serveur ne répond ; message clair au clic).
        threading.Thread(target=self._thread_modeles_llm, daemon=True).start()

    # ------------------------------------------------- Etape 31 : raccourcis

    def _raccourci_generer(self, evt=None):
        """Ctrl+Entrée : même point d'entrée que le bouton « Générer ».
        Inactif si une opération est déjà en cours ou un menu ouvert."""
        import ui_widgets
        if ui_widgets.menus_ouverts() or self._occupe:
            return "break"
        self._demarrer_generation()
        return "break"

    def _raccourci_annuler(self, evt=None):
        """Échap : annule l'opération en cours (même point que le bouton
        « Annuler » ; la file stoppée garde ses travaux restants). Menu
        déroulant ouvert : on ne casse pas, sa propre liaison Échap le
        ferme ensuite."""
        import ui_widgets
        if ui_widgets.menus_ouverts():
            return  # sans « break » : la liaison du menu s'exécute ensuite
        if self._occupe:
            self._annuler()
        return "break"

    # ------------------------------------------------------------- interface

    def _construire_interface(self):
        """Crée les widgets (aucun appel bloquant ici)."""
        # --- Etape 47 : les deux colonnes sont séparées par un panneau à
        # sash déplaçable à la souris (ctk 6.0 n'offre aucun widget « paned » ;
        # tk.PanedWindow stdlib, fond du thème pour la trough). Positions
        # mémorisées dans config.json (cf. _sauver_separateurs).
        self.pw_layout = tk.PanedWindow(
            self, orient="horizontal", sashwidth=6, bd=0,
            bg="gray14", sashrelief="flat")
        self.pw_layout.pack(fill="both", expand=True)
        # --- Colonne gauche : réglages -----------------------------------
        gauche = ctk.CTkFrame(self.pw_layout, corner_radius=8)
        # Etape 47 : la largeur ne fige plus la colonne (avant : width=760
        # verrouillée) ; c'est le sash qui la décide, minimum 480.
        self.pw_layout.add(gauche, minsize=480, padx=10, pady=10)
        # Onglets : « Génération » (réglages de la génération) et « Paramètres »
        # (réglages mémoire / modèles, déposés par les tâches suivantes).
        onglets = ctk.CTkTabview(gauche, corner_radius=0)
        onglets.pack(fill="both", expand=True)
        self.onglets = onglets  # Etape 15 : « Variation » bascule sur Édition
        s = ctk.CTkScrollableFrame(onglets.add("Génération"), corner_radius=0)
        s_param = ctk.CTkScrollableFrame(onglets.add("Paramètres"), corner_radius=0)
        s_edition = ctk.CTkScrollableFrame(onglets.add("Édition"), corner_radius=0)
        # Sans ce pack(), la frame enveloppante interne du CTkScrollableFrame
        # reste sans gestionnaire de géométrie : les pages d'onglets sont vides.
        s.pack(fill="both", expand=True)
        s_param.pack(fill="both", expand=True)
        s_edition.pack(fill="both", expand=True)
        self.schede = s
        self.schede_param = s_param

        # Etape 8f : onglet Génération (ui_generation.py). La zone appelle
        # elle-meme les sous-zones Prompteur et File, a leur place d'origine.
        self._construire_zone_generation(s)

        # Etape 8e : widgets de l'onglet Paramètres (ui_parametres.py).
        self._construire_zone_parametres(s_param)

        # Etape 14 : onglet Édition (ui_edition.py) : images de référence +
        # instruction ; la génération repasse par _demarrer_generation.
        self._construire_zone_edition(s_edition)

        # Etape 8d : colonne droite, apercu + galerie + historique (ui_galerie.py).
        self._construire_zone_galerie()

        # Etape 47 : sauvegarde des deux sashs a chaque relachement de
        # bouton ; retablissement des positions memorisees a la
        # cartographie (sash_place avant la 1ere cartographie ne tient pas :
        # d'ou le passage par <Map> + after_idle, timing sonde sous Tk).
        for pw in (self.pw_layout, self.pw_apercu):
            pw.bind("<ButtonRelease-1>", self._sauver_separateurs)
            pw.bind("<Map>", lambda e, p=pw: p.after_idle(
                self._appliquer_separateurs))

        self._etat_boutons(False)

    # ------------------------------------------------- Etape 47 : sashs

    def _sauver_separateurs(self, evt=None):
        """Memorise la position courante des deux separateurs (config.json)."""
        for cle, pw, axe in (("largeur_colonne_reglages", self.pw_layout, 0),
                             ("hauteur_apercu", self.pw_apercu, 1)):
            self._reglages[cle] = int(pw.sash_coord(0)[axe])
        self._sauver_config()

    def _appliquer_separateurs(self, evt=None):
        """Repose les separateurs aux positions memorisees (0 = moitie)."""
        for cle, pw, axe in (("largeur_colonne_reglages", self.pw_layout, 0),
                             ("hauteur_apercu", self.pw_apercu, 1)):
            v = int(self._reglages.get(cle) or 0)
            if not pw.winfo_ismapped():
                continue
            if v <= 0:
                v = pw.winfo_height() // 2  # 1er lancement : moitie/moitie
            pw.sash_place(0, v if axe == 0 else 0, 0 if axe == 0 else v)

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
        elif genre == "apercu_etape":
            # Etape 13 : vignette de l'apercu intermediaire pendant la
            # generation ; le drapeau n'est libere qu'APRES affichage (un
            # apercu en attente fait sauter les suivants, jamais empiles).
            self._afficher_apercu_etape(element[1])
            self._apercu_occupe = False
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
        elif genre == "llm_reecriture":
            # Etape 38 : réécriture i2i pour l'onglet Édition : même aperçu
            # avant/après, mais « Appliquer » cible champ_instruction.
            self._fin_llm()
            self._afficher_apercu_llm(element[1], element[2],
                                      appliquer=self._appliquer_reecriture)
            self._statut("Prompteur IA : proposition prête.")
        elif genre == "llm_descriptor":
            # Etape 41 : descripteur d'image : le texte va dans la fenêtre
            # de résultat sous le prompt (pas d'aperçu avant/après).
            # Correctif 12/12/2026 : la fenêtre est en lecture seule
            # (state="disabled") et insert() y est silencieusement perdu
            # (Tk 8.6, vérifié en live) : il faut la réactiver autour de
            # l'écriture, puis la remettre en lecture seule.
            self._fin_llm()
            self.zone_descriptor_resultat.configure(state="normal")
            self.zone_descriptor_resultat.delete("1.0", "end")
            self.zone_descriptor_resultat.insert("1.0", element[1])
            self.zone_descriptor_resultat.configure(state="disabled")
            self._statut("Descripteur : description prête.")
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
        elif genre == "llm_serie":
            # Etape 26 : série cohérente — aperçu (sujet constant + k
            # variations) puis « Ajouter à la file ».
            self._fin_llm()
            self._afficher_apercu_serie(element[1])
            self._statut("Prompteur IA : série prête.")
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
        # Etape 14 : l'onglet Édition a son propre bouton de génération
        # (ui_edition.py) ; getattr par sécurité d'ordre de construction.
        btn_edition = getattr(self, "bouton_edition", None)
        if btn_edition is not None:
            btn_edition.configure(state="disabled" if occupe else "normal")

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
