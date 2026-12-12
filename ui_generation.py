# -*- coding: utf-8 -*-
"""Onglet Génération et threads, extraits de ui.py (etape 8f du plan
chronologique). Code déplacé verbatim : comportement inchangé, hormis trois
imports paresseux documentés en tête des méthodes concernées (ui.py importe
ce module en tête ; un import en tête serait circulaire).

Contenu : construction de l'onglet Génération (prompt, négatif, résolution,
curseurs, seed, scheduler, presets, barres, boutons, statuts ; la zone
appelle elle-même les sous-zones Prompteur et File, à leur place d'origine),
grille T2.5, threads de travail (téléchargement, génération), ETA T2.6 et
mémoire/sortie.
"""
import os
import threading
from datetime import datetime
from tkinter import messagebox

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

import configuration
import grille
import historique
import prompts_lib
from ui_prompteur import SENTINELLE_DESCRIPTOR  # étape 42 : pas de cycle (ui_prompteur n'importe pas ui_generation)
from PIL import Image


def _titres_modes_descripteur():
    """Etape 42 : titres des modes éligibles au descripteur d'image
    (les 13 : « texte » + « image ») ; le gabarit i2i est réservé à
    « Réécrire le prompt » (onglet Édition) et en est exclu."""
    return [m["titre"] for m in prompts_lib.charger_modes()
            if m["type"] in ("texte", "image")]


class GenerationMixin:
    """Onglet Génération et threads. Mélangé dans Application (ui.py) : les
    méthodes appelées mais non définies ici (file de messages, erreurs,
    presets, galerie...) vivent dans Application ou les autres mixins."""

    def _construire_zone_generation(self, s):
        """Construit l'onglet Génération dans le frame `s`. Ordre de création
        strictement celui d'avant 8f : les sous-zones Prompteur et File sont
        appelées ici, à leur place d'origine, pour ne rien réordonner."""
        from ui import SCHEDULEURS, _triton_disponible  # import paresseux : voir la docstring
        ctk.CTkLabel(s, text="Prompt", anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.texte_prompt = ctk.CTkTextbox(s, height=110)
        self.texte_prompt.pack(fill="x", padx=8)
        self.texte_prompt.bind("<FocusOut>", lambda e: self._sauver_config())

        # Etapes 41-42 : descripteur d'image (prompt de description fin
        # dédié ou mode créatif comme angle de description) ; résultat
        # dans une fenêtre sous le bloc, copiable dans le prompt ou non.
        self._chemin_descriptor = ""
        ctk.CTkLabel(s, text="Descripteur d'image", anchor="w",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=8,
                                                     pady=(8, 0))
        ligne_descriptor = ctk.CTkFrame(s, fg_color="transparent")
        ligne_descriptor.pack(fill="x", padx=8, pady=(2, 0))
        self.bouton_choisir_descriptor = ctk.CTkButton(
            ligne_descriptor, text="Choisir une image…", width=140,
            command=self._choisir_image_descriptor)
        self.bouton_choisir_descriptor.pack(side="left")
        self.option_mode_descriptor = ctk.CTkOptionMenu(
            ligne_descriptor,
            values=[SENTINELLE_DESCRIPTOR] + _titres_modes_descripteur(),
            width=200)
        self.option_mode_descriptor.pack(side="left", padx=(6, 0))
        self.bouton_descriptor = ctk.CTkButton(
            ligne_descriptor, text="Décrire", width=100,
            command=self._demarrer_descriptor)
        self.bouton_descriptor.pack(side="left", padx=(6, 0))
        self.zone_descriptor_resultat = ctk.CTkTextbox(
            s, height=70, state="disabled")
        self.zone_descriptor_resultat.pack(fill="x", padx=8, pady=(4, 0))
        self.bouton_copier_descriptor = ctk.CTkButton(
            s, text="Copier dans le prompt", width=170,
            command=self._copier_descriptor)
        self.bouton_copier_descriptor.pack(anchor="w", padx=8, pady=(2, 4))

        ctk.CTkLabel(
            s, anchor="w",
            text="Prompt négatif (actif uniquement si CFG > 1)",
            font=ctk.CTkFont(size=12),
        ).pack(fill="x", padx=8, pady=(8, 0))
        self.texte_negatif = ctk.CTkTextbox(s, height=70)
        self.texte_negatif.pack(fill="x", padx=8)
        self.texte_negatif.bind("<FocusOut>", lambda e: self._sauver_config())

        # T3.1/T3.2/T3.3 : zone Prompteur IA + bibliotheque (ui_prompteur.py, etape 8b).
        self._construire_zone_prompteur(s)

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
        # Etape 22 : meilleur de N — garder les k mieux notees par le juge.
        self.curseur_k, self.libelle_k = ligne_plage(
            "Garder les k mieux notées (0 = off)", 0, 8)
        self.curseur_k.configure(command=lambda v: self._valeur_curseur(
            self.libelle_k, int(float(v)), self._sauver_config))
        # Etape 13 : apercu intermediaire pendant la generation (0 = off).
        self.curseur_apercu, self.libelle_apercu = ligne_plage(
            "Aperçu pendant la génération (tous les N pas, 0 = off)", 0, 20)
        self.curseur_apercu.configure(command=lambda v: self._valeur_curseur(
            self.libelle_apercu, int(float(v)), self._sauver_config))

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

        # T2.1 : zone File d'attente (ui_file.py, etape 8c).
        self._construire_zone_file(s)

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
        # Etape 13 : vignette de l'apercu intermediaire (pendant la generation).
        self.label_apercu_etape = ctk.CTkLabel(s, text="")
        self.label_apercu_etape.pack(fill="x", padx=8)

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

    def _choisir_image_descriptor(self):
        """Bouton « Choisir une image… » du descripteur (étape 42) :
        boîte de dialogue fichier ; chemin instantané (le thread ne lit
        jamais les widgets). Pas de glisser-déposer (ruling ui_galerie
        T1.2)."""
        from tkinter import filedialog  # import paresseux : convention du module
        chemin = filedialog.askopenfilename(
            parent=self, title="Choisir une image à décrire",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")],
            initialdir=self._reglages.get("dossier_sortie") or None)
        if chemin:
            self._chemin_descriptor = chemin
            self._statut(f"Descripteur : image choisie "
                         f"({os.path.basename(chemin)}).")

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

    def _demarrer_generation(self, prompt_force=None, images_ref=None):
        """Valide l'état (modèle présent ?), sauve la config, lance le thread.

        Etape 14 : l'onglet Édition appelle ce même point d'entrée avec
        prompt_force (l'instruction devient le prompt, validé/sauvé/gravé
        comme les autres) et images_ref (références PIL envoyées au moteur).
        """
        import telechargement
        self._reglages = self._collecter_reglages()
        # Etape 14 : l'instruction remplace le prompt du champ Génération.
        if prompt_force is not None:
            self._reglages["prompt"] = prompt_force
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
        # Étape 12 : alerte VRAM si l'estimation dépasse le budget vram_max
        # (RECHERCHE.md §11.3 : bouton principal uniquement ; avertir sans
        # bloquer — « non » et « aucune résolution ne tient » laissent passer).
        import moteur  # paresseux : ui.py importe ce module en tête
        verdict = moteur.avertissement_vram(self._reglages)
        if verdict is not None:
            message, sug = verdict
            if sug is not None:
                l, h = configuration.RESOLUTIONS[sug]
                if messagebox.askyesno(
                        "VRAM", message + "\n\nPasser à « " + sug + " » ("
                        + str(l) + "×" + str(h) + ") et continuer ?"):
                    libelle = f"{sug}  ({l}×{h})"
                    self.option_resolution.set(libelle)
                    self._changement_resolution(libelle)
                    self._reglages = self._collecter_reglages()
            else:
                messagebox.showwarning("VRAM", message + "\n\nContinuer quand même ?")
        configuration.sauver(self._reglages)
        self.barre_generation.set(0)
        self.libelle_generation.configure(text="chargement du modèle…")
        self.label_apercu_etape.configure(image="", text="")  # Etape 13
        self._apercu_occupe = False  # Etape 13 : nouvel apercu attendu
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
        # Etape 14 : re-appliquée après le re-cueil (sinon l'instruction
        # de l'onglet Édition serait écrasée par le champ Génération vide).
        if prompt_force is not None:
            self._reglages["prompt"] = prompt_force
        # T2.6 : ETA avant lancement ; remplace le statut générique si l'historique
        # connaît déjà cette combinaison (résolution, steps, offload).
        self._estimation_totale_s = self._estimer_travail(self._reglages)
        if self._estimation_totale_s is not None:
            self._statut("Génération… durée estimée : ~"
                         + self._duree_humaine(self._estimation_totale_s))
        # Etape 14 : images_ref voyage en 3e argument (hors instantané des
        # réglages : ce dict est persisté dans config.json, or des PIL.Image
        # n'y sont pas sérialisables).
        threading.Thread(target=self._thread_generation,
                         args=(dict(self._reglages), rapide, images_ref),
                         daemon=True).start()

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

    def _thread_generation(self, reglages, rapide, images_ref=None):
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
            # Etape 23 : les parametres vivent dans kw_generer pour que la
            # verification du texte puisse RELANCER la generation avec une
            # nouvelle seed (meme parametres, seed remplacee).
            kw_generer = dict(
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
                # Etape 13 : apercu intermediaire (0 = off) ; le drapeau
                # _apercu_occupe evite d'empiler les apercus non affiches.
                on_apercu=self._envoyer_apercu,
                apercu_n=int(r.get("apercu_tous_n_pas", 5)),
                # Etape 14 : None = chemin d'origine, aucune cle `image`
                # envoyée au pipeline (cf. moteur._generer).
                images_ref=images_ref,
            )
            resultat = self.moteur.generer(**kw_generer)
            resultat = self._verifier_texte_et_relancer(resultat, r, kw_generer)
            # Etape 16 : les references partent dans les metadonnees (PNG +
            # .json) ; les autres appelants (grille, file de travaux) n'en
            # ont pas et gardent le defaut None.
            chemins = self._sauver_images(resultat, r, images_ref)
            self._meilleur_de_n(chemins, r)  # Etape 22 : meilleur de N
            self.file.put(("fin", resultat.images, chemins, r,
                           resultat.duree_s, resultat.seeds))
        except Exception as exc:  # exceptions moteur et inattendues, en file
            self.file.put(("erreur", exc))

    def _meilleur_de_n(self, chemins, r):
        """Etape 22 « meilleur de N » : note chaque image avec le juge
        vision (llm_local.noter_image, etape 21), garde les k mieux notees
        et MARQUE le verdict dans le .json lateral de chaque image ("note" :
        score, remarques, gardee) — les autres sont marquees, JAMAIS
        supprimees. Appelee dans le thread worker APRES la generation : le
        juge et le moteur ne tournent jamais en meme temps, et la VRAM du
        LLM est dechargee a la fin (comme le thread « Décrire », etape 20).
        k <= 0 (off), n <= 1 ou k >= n : aucun appel LLM."""
        k = int(r.get("garder_k", 0) or 0)
        n = len(chemins)
        if k <= 0 or n <= 1 or k >= n:
            return
        import json
        import llm_local
        try:
            url = llm_local.resoudre_serveur(str(r.get("llm_serveur", "") or ""))
        except llm_local.LlmError as exc:
            self.file.put(("statut", f"Meilleur de N : {exc}"))
            return
        notes = []
        try:
            self.file.put(("statut", f"Meilleur de N : {n} images à noter par "
                                     f"le juge vision ({k} à garder)."))
            for chemin in chemins:
                if self._evenement_annule.is_set():
                    return  # annule : rien n'est marque, rien n'est supprime
                notes.append(llm_local.noter_image(
                    chemin, r["prompt"], url=url,
                    annulation=self._evenement_annule,
                    modele=str(r.get("llm_modele", "") or "")))
        except llm_local.LlmError as exc:
            if not self._evenement_annule.is_set():
                self.file.put(("statut", f"Meilleur de N : juge indisponible — {exc}"))
            return  # pas de verdict partiel : les images sont saines sur disque
        finally:
            llm_local.liberer_memoire(url)
        # Selection deterministe : top k par score, a score egal l'ordre de
        # generation (tri stable sur -score).
        rangs = sorted(range(n), key=lambda i: -notes[i]["score"])
        gardees = set(rangs[:k])
        for i, chemin in enumerate(chemins):
            try:
                meta = historique.lire_meta(chemin)
                meta["note"] = {"score": notes[i]["score"],
                                "remarques": notes[i]["remarques"],
                                "gardee": i in gardees}
                with open(chemin + ".json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
            except OSError:
                pass  # marquage perdu : les images sont deja sur le disque
        self.file.put(("statut", f"Meilleur de N : {k} image(s) gardée(s), "
                                 f"{n - k} marquée(s) — rien n'a été supprimé."))

    def _verifier_texte_et_relancer(self, resultat, r, kw_generer):
        """Etape 23 « verifier le texte des affiches » : le juge vision
        relit le texte rendu et le compare au texte demande (segments cites
        du prompt, convention du style « affiche / texte ») ; si le texte
        est incorrect, relance la generation avec UNE nouvelle seed, au
        plus 2 fois. Appelee dans le thread worker AVANT _sauver_images :
        les lots echoues ne touchent jamais le disque. Sans citation dans
        le prompt : aucun appel LLM. Une image conforme suffit (lot accepte) ;
        juge indisponible ou annulation : lot courant conserve, sans relance.
        Renvoie le resultat FINAL a sauvegarder."""
        import secrets

        import llm_local
        cites = llm_local.extraire_texts_cites(r.get("prompt", ""))
        if not cites or not resultat.images:
            return resultat
        try:
            url = llm_local.resoudre_serveur(str(r.get("llm_serveur", "") or ""))
        except llm_local.LlmError as exc:
            self.file.put(("statut", f"Verification du texte : {exc}"))
            return resultat
        try:
            for relance in range(3):  # generation initiale + 2 relances max
                if self._evenement_annule.is_set():
                    break
                conforme = self._phase_verif_texte(resultat, r, cites, url)
                if conforme is not False:
                    if conforme is True:
                        self.file.put(("statut",
                                       "Verification du texte : rendu conforme."))
                    break  # None : juge indisponible ou annule (deja signe)
                if relance == 2:
                    self.file.put(("statut", "Verification du texte : texte "
                                             "toujours incorrect apres 2 "
                                             "relances — derniere generation "
                                             "conservee."))
                    break
                self.file.put(("statut", f"Verification du texte : texte "
                                         f"incorrect, relance {relance + 1}/2 "
                                         f"avec une nouvelle seed…"))
                llm_local.liberer_memoire(url)  # LLM sort de la VRAM : le
                # moteur genere seul (motif _liberer_vram_llm).
                kw_generer = dict(kw_generer, seed=secrets.randbelow(2 ** 31))
                resultat = self.moteur.generer(**kw_generer)
        finally:
            llm_local.liberer_memoire(url)
        return resultat

    def _phase_verif_texte(self, resultat, r, cites, url):
        """Une phase de verification (etape 23) : True si AU MOINS une
        image du lot est conforme (lot accepte, arret anticipe a la 1re
        conformite), False si toutes sont non conformes (relance), None si
        le juge est indisponible (LlmError) ou annule (LlmAnnulee) : le lot
        courant est alors conserve, sans relance. Les images sont verifiees
        AVANT sauvegarde via des PNG temporaires : un lot echoue ne pollue
        ni le disque ni l'historique."""
        import tempfile

        import llm_local
        try:
            with tempfile.TemporaryDirectory() as dossier:
                for i, image in enumerate(resultat.images):
                    if self._evenement_annule.is_set():
                        return None
                    chemin = os.path.join(dossier, f"verif{i}.png")
                    image.save(chemin, format="PNG")
                    verdict = llm_local.verifier_texte_affiche(
                        chemin, cites, r.get("prompt", ""), url=url,
                        annulation=self._evenement_annule,
                        modele=str(r.get("llm_modele", "") or ""))
                    if verdict["conforme"]:
                        return True
            return False
        except llm_local.LlmAnnulee:
            return None
        except llm_local.LlmError as exc:
            if not self._evenement_annule.is_set():
                self.file.put(("statut", f"Verification du texte : juge "
                                         f"indisponible — {exc}"))
            return None

    def _envoyer_apercu(self, img):
        """Etape 13 : thread de generation -> file UI. Non bloquant : si le
        precedent apercu n'est pas encore affiche, celui-ci est saute (la
        generation continue ; file.put ne bloque jamais)."""
        if getattr(self, "_apercu_occupe", False):
            return
        self._apercu_occupe = True
        self.file.put(("apercu_etape", img))

    def _afficher_apercu_etape(self, image):
        """Etape 13 : thread Tk : affiche la vignette pendant la generation.
        La reference CTkImage est conservee (sans cela le GC détruirait
        l'image affichee, cf. ui_galerie._afficher_apercu)."""
        self._image_apercu_etape = ctk.CTkImage(image, size=image.size)
        self.label_apercu_etape.configure(image=self._image_apercu_etape, text="")

    def _annuler(self):
        """Bouton : signale l'annulation au moteur et au thread en cours."""
        self._evenement_annule.set()
        self._annulation_llm.set()  # T3.1 : aussi le prompteur LLM
        try:
            self.moteur.annuler()
        except Exception:
            pass
        self._statut("Annulation demandée…")

    # ------------------------------------------------------------- mémoire / sortie

    def _rafraichir_memoire(self):
        """Rafraîchit le libellé VRAM toutes les 2 s ; masque le libellé si
        torch/CUDA n'est pas disponible (sans planter)."""
        self.after(2000, self._rafraichir_memoire)
        try:
            from ui import _importer_torch  # import paresseux : voir la docstring du module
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
