# -*- coding: utf-8 -*-
"""Onglet « Édition » (étape 14 du plan chronologique) : génération
conditionnée par 1 à 3 images de référence (glisser-déposer) + instruction.

Glisser-déposer : tkinterdnd2 (extension tkdnd, OLE2 sous Windows). Le paquet
fournit `require(tkroot)` précisément pour les frameworks qui gèrent leur racine
Tk eux-mêmes comme customtkinter (docstring TkinterDnD.py:301-316, lu dans la
version installée 0.7.0) ; CTk dérive de tkinter.Tk et chaque widget CTk dérive
de tkinter.Frame (CTkBaseClass), donc drop_target_register()/dnd_bind()
existent sur toute l'interface une fois tkinterdnd2 importé (les méthodes sont
posées sur tkinter.BaseWidget à l'import de TkinterDnD.py).

Le moteur reçoit les références en `images_ref` (moteur._generer) : la taille
de sortie est celle de la DERNIÈRE image arrondie à 32
(moteur.taille_sortie_reference, RECHERCHE.md §7.3/§13) et l'instruction
devient le prompt, pour que l'historique reste cohérent.
"""
import llm_local
import os
import prompts_lib
import threading
from tkinter import messagebox

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

try:
    import tkinterdnd2
except ImportError as exc:  # même motif que ci-dessus (lancer.bat installe tout)
    raise RuntimeError(
        "Le paquet « tkinterdnd2 » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

from PIL import Image

# Extensions acceptées au dépôt (PIL lit toutes ; le pipeline normalise la
# couleur, cf. pipeline_qwenimage21.py « convert("RGBA") »).
_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_NB_MAX = 3  # le plan limite l'édition à 1-3 images de référence


class EditionMixin:
    """Méthodes de l'onglet Édition (étape 14). Elles ne touchent que self.* ;
    la génération repasse par GenerationMixin._demarrer_generation."""

    def _construire_zone_edition(self, s_edition):
        self._images_edition = []     # PIL.Image : références gardées
        self._vignettes_edition = []  # références CTkImage (pas de GC)
        # require() vit dans TkinterDnD, pas réexporté par __init__.py (lu
        # dans la version installée 0.7.0 : seules les constantes + Tk y sont).
        tkinterdnd2.TkinterDnD.require(self)  # branche tkdnd sur la racine CTk

        self.zone_depot = ctk.CTkFrame(s_edition, height=90)
        self.zone_depot.pack(fill="x", padx=8, pady=(8, 4))
        self.zone_depot.pack_propagate(False)
        self.label_depot = ctk.CTkLabel(
            self.zone_depot,
            text="Glissez-déposez ici 1 à 3 images "
                 "(PNG, JPG, WEBP, BMP) ; la dernière définit la taille de sortie")
        self.label_depot.pack(expand=True)
        for widget in (self.zone_depot, self.label_depot):
            widget.drop_target_register(tkinterdnd2.DND_FILES)
            widget.dnd_bind("<<Drop>>", self._depot_images)

        self.ligne_images_edition = ctk.CTkFrame(s_edition)
        self.ligne_images_edition.pack(fill="x", padx=8, pady=4)

        self.label_compteur_edition = ctk.CTkLabel(s_edition, text="", anchor="w")
        self.label_compteur_edition.pack(fill="x", padx=10)

        ctk.CTkLabel(s_edition, text="Instruction", anchor="w").pack(
            fill="x", padx=8, pady=(8, 0))
        self.champ_instruction = ctk.CTkTextbox(s_edition, height=70)
        self.champ_instruction.pack(fill="x", padx=8)

        # Etape 38 : réécriture i2i (gabarit ComfyUI « Text (System Prompt) »,
        # mode id « reecriture_i2i ») : l'instruction devient un prompt
        # détaillé ; l'aperçu avant/après cible champ_instruction.
        ligne_actions_edition = ctk.CTkFrame(s_edition, fg_color="transparent")
        ligne_actions_edition.pack(pady=8)
        self.bouton_recrire = ctk.CTkButton(
            ligne_actions_edition, text="Réécrire le prompt", width=150,
            command=self._demarrer_reecriture)
        self.bouton_recrire.pack(side="left", padx=6)
        # bouton_edition : état coupé pendant la génération (_etat_boutons).
        self.bouton_edition = ctk.CTkButton(
            ligne_actions_edition, text="Générer (édition)",
            command=self._lancer_edition)
        self.bouton_edition.pack(side="left", padx=6)
        self._rafraichir_liste_edition()

    # ------------------------------------------------- dépôt / liste d'images

    def _depot_images(self, event):
        """Dépôt Windows (OLE2) : event.data liste les chemins déposés ;
        splitlist gère espaces/accolades (usage documenté de tkinterdnd2)."""
        ajoutes = 0
        for chemin in self.tk.splitlist(event.data):
            if len(self._images_edition) >= _NB_MAX:
                break
            if os.path.splitext(chemin)[1].lower() not in _EXTENSIONS:
                continue
            try:
                img = Image.open(chemin)
                img.load()  # lire le fichier maintenant, pas à la génération
            except Exception:
                messagebox.showwarning("Édition", "Image illisible : " + chemin)
                continue
            self._images_edition.append(img)
            ajoutes += 1
        if ajoutes:
            self._rafraichir_liste_edition()

    def _ajouter_reference(self, chemin):
        """Etape 15 : joint UNE image comme reference (bouton « Variation »
        de la galerie). Meme plafond et meme chargement que le depot ;
        bascule l'onglet pour la montrer. Renvoie True si ajoutee."""
        try:
            img = Image.open(chemin)
            img.load()
        except Exception:
            self._statut("Image illisible : " + chemin)
            return False
        if len(self._images_edition) >= _NB_MAX:
            self._statut(f"Deja {_NB_MAX} references : retirez-en une d'abord.")
            return False
        self._images_edition.append(img)
        self._rafraichir_liste_edition()
        if getattr(self, "onglets", None) is not None:
            self.onglets.set("Édition")
        self._statut("Variation : image ajoutee comme reference (onglet Edition).")
        return True

    def _retirer_image(self, index):
        del self._images_edition[index]
        self._rafraichir_liste_edition()

    def _tout_effacer_edition(self):
        self._images_edition = []
        self._rafraichir_liste_edition()

    def _rafraichir_liste_edition(self):
        for w in self.ligne_images_edition.winfo_children():
            w.destroy()
        self._vignettes_edition = []
        for i, img in enumerate(self._images_edition):
            ligne = ctk.CTkFrame(self.ligne_images_edition)
            ligne.pack(side="left", padx=4, pady=2)
            v = img.copy()
            v.thumbnail((64, 64))
            ref = ctk.CTkImage(v, size=v.size)
            self._vignettes_edition.append(ref)
            ctk.CTkLabel(ligne, image=ref, text="").pack(
                side="left", padx=(4, 2), pady=4)
            ctk.CTkButton(ligne, text="✕", width=22,
                          command=lambda i=i: self._retirer_image(i)).pack(
                side="left", padx=(0, 4))
        ctk.CTkButton(self.ligne_images_edition, text="Tout effacer",
                      command=self._tout_effacer_edition).pack(
            side="left", padx=4)
        self.label_compteur_edition.configure(
            text=f"{len(self._images_edition)}/{_NB_MAX} image(s) de "
                 "référence ; la dernière définit la taille de sortie")

    # ------------------------------------------------------------ génération

    def _lancer_edition(self):
        """Bouton « Générer (édition) » : l'instruction devient le prompt
        (historique/métadonnées cohérents) et les références partent dans le
        thread de génération existant (prompt_force / images_ref)."""
        if not self._images_edition:
            messagebox.showwarning("Édition", "Déposez d'abord 1 à 3 images.")
            return
        instruction = self.champ_instruction.get("1.0", "end").strip()
        if not instruction:
            messagebox.showwarning("Édition", "Saisissez d'abord une instruction.")
            return
        self._demarrer_generation(prompt_force=instruction,
                                  images_ref=list(self._images_edition))

    # ------------------------------------------------ réécriture i2i (etape 38)

    def _demarrer_reecriture(self):
        """Bouton « Réécrire le prompt » : l'instruction du champ devient un
        prompt détaillé via le gabarit i2i ComfyUI. Mêmes gardes que
        _demarrer_llm (état occupé partagé) ; le résultat passe par
        l'aperçu avant/après existant avec « Appliquer » ciblé sur
        champ_instruction (message llm_reecriture)."""
        instruction = self.champ_instruction.get("1.0", "end").strip()
        if not instruction:
            self._statut("Édition : saisissez d'abord une instruction.")
            return
        if self._occupe:
            self._statut("Édition : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Édition : opération déjà en cours.")
            return
        mode = next((m for m in prompts_lib.charger_modes()
                     if m["id"] == "reecriture_i2i"), None)
        if mode is None:
            self._statut("Réécriture impossible : mode « reecriture_i2i » "
                         "absent de modes_prompts.json.")
            return
        self._llm_occupe = True
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_recrire.configure(state="disabled")
        self._statut("Édition : réécriture i2i en cours…")
        threading.Thread(
            target=self._thread_reecriture,
            args=(instruction, self.option_modele_llm.get(),
                  self._reglages.get("llm_serveur", ""), mode["systeme"]),
            daemon=True).start()

    def _thread_reecriture(self, instruction, modele, serveur="",
                           systeme=""):
        """Thread : réécriture i2i vers le LLM local. Mêmes règles que
        _thread_negatif (aucun widget lu, file uniquement, annulation
        vérifiée) ; poste llm_reecriture (instruction d'origine + texte
        réécrit) pour l'aperçu avant/après ciblé champ_instruction."""
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            texte = llm_local.discuter(url, modele, systeme, instruction,
                                       annulation=self._annulation_llm)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_reecriture", instruction, texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))

    def _appliquer_reecriture(self, texte):
        """« Appliquer » de l'aperçu de réécriture : écrit le prompt détaillé
        dans champ_instruction et sauvegarde la configuration."""
        self.champ_instruction.delete("1.0", "end")
        self.champ_instruction.insert("1.0", texte)
        self._sauver_config()
        self._statut("Édition : instruction réécrite appliquée.")