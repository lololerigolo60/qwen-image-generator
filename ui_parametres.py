# -*- coding: utf-8 -*-
"""Onglet Paramètres, réglages, LoRA et presets, extraits de ui.py (etape 8e
du plan chronologique). Code déplacé verbatim : comportement inchangé, sauf
deux imports paresseux (voir _copier_diagnostic et _enregistrer_presets_ui) :
ui.py importe ce module en tête, un import en tête serait circulaire.

Contenu : handlers curseurs/résolution/seed, collecte et sauvetage des réglages
dans config.json, modèles custom, LoRA, presets. Mélangé dans Application
(ui.py), qui garde l'orchestration et la file de messages.
"""
import os
from tkinter import filedialog, messagebox

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

import configuration
import llm_local

# VAE communautaire "texture-fix" : corrige les coutures de tuiles dans les
# textures (défaut connu de Qwen-Image 2.1). "aucun" = VAE officiel.
VAES_DISPONIBLES = {
    "aucun (VAE officiel)": "aucun",
    "texture-fix (madebyollin)": "madebyollin/texture-fix-vae-for-qwen-image-2.1",
}


_DELAIS_INACTIF = {"jamais": 0, "2 min": 2, "5 min": 5, "10 min": 10,
                   "30 min": 30}


class ParametresMixin:
    """Methodes liees a l'onglet Parametres, aux reglages, au LoRA et aux
    presets (etape 8e). Elles ne touchent que self.* : les attributs sont
    crees par Application.__init__ et _construire_interface (ui.py) ; les
    methodes d'Application ou des autres mixins se resoutent a l'execution.
    """

    def _construire_zone_parametres(self, s_param):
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
        from ui import _CHEMIN_LOG, _info_gpu, _texte_diagnostic, _versions_installees  # import paresseux : ui.py importe ce module en tête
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
        r["garder_k"] = int(float(self.curseur_k.get()))  # Etape 22
        r["apercu_tous_n_pas"] = int(float(self.curseur_apercu.get()))  # Et.13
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
        # Etape 22 : meilleur de N (0 = off), synchro manuelle comme au-dessus.
        self.curseur_k.set(r.get("garder_k", 0))
        self.libelle_k.configure(text=str(r.get("garder_k", 0)))
        # Etape 13 : apercu intermediaire (slider .set ne declenche pas la
        # commande -> le libelle est sincronise a la main, comme au-dessus).
        self.curseur_apercu.set(r.get("apercu_tous_n_pas", 5))
        self.libelle_apercu.configure(text=str(r.get("apercu_tous_n_pas", 5)))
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
        import ui  # accès d'attribut à l'appel : les tests patchent ui._demander_texte
        nom = ui._demander_texte("Enregistrer un preset", "Nom du preset :")
        if not nom or not nom.strip():
            return
        suffixe = ui._demander_texte(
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
