# -*- coding: utf-8 -*-
"""Zone « Prompteur IA » (LLM local) et bibliothèque de prompts/styles :
extraction de ui.py (etape 8b du plan chronologique).

Les 17 methodes sont deplacees verbatim, sauf `_nouveau_style` qui passe par
`ui._demander_texte` (acces d'attribut a l'appel, import paresseux) pour que
les tests qui font `monkeypatch.setattr(ui, "_demander_texte", ...)` restent
valables sans modification. La zone de construction (T3.1/T3.2/T3.3) est
extraite en `_construire_zone_prompteur`, appelee par `_construire_interface`.
`Application(PrompteurMixin, ctk.CTk)` : les appels `ui.Application.<methode>`
des tests fonctionnent inchanges.
"""
import threading

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

import file_travaux
import llm_local
import prompts_lib

from ui_widgets import _MenuDeroulant, _favori_choisi, _vue_favori

# Etape 41 : entrée par défaut du menu du descripteur d'image ; associée
# à llm_local.SYSTEME_DESCRIPTION_FIN (description fine dédiée).
SENTINELLE_DESCRIPTOR = "(aucun)"


class PrompteurMixin:
    """Methodes du prompteur LLM et de la bibliotheque, melees dans
    Application (ui.py). `self` est l'Application : les methodes voisines
    (_statut, _etat_boutons, _sauver_config...) se resolvent par le MRO."""

    def _construire_zone_prompteur(self, s):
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
        # Etape 36 : modes créatifs (gabarits ComfyUI, modes_prompts.json).
        # Etape 37 : les modes « image » sont désormais au menu aussi (ils
        # s'appliquent sur l'image sélectionnée de la galerie) ; la ligne est
        # pleine comme les autres.
        ligne_modes = ctk.CTkFrame(s, fg_color="transparent")
        ligne_modes.pack(fill="x", padx=8, pady=(4, 0))
        ctk.CTkLabel(ligne_modes, text="Mode créatif :", anchor="w").pack(
            side="left")
        modes_texte = [m["titre"] for m in prompts_lib.charger_modes()
                       if m["type"] in ("texte", "image")]
        self.option_mode_creatif = ctk.CTkOptionMenu(
            ligne_modes, values=modes_texte or ["(aucun)"], width=200)
        self.option_mode_creatif.pack(side="left", padx=(6, 0))
        self.bouton_mode_creatif = ctk.CTkButton(
            ligne_modes, text="Appliquer le mode", width=140,
            command=self._demarrer_mode)
        self.bouton_mode_creatif.pack(side="left", padx=(6, 0))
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
        # Etape 26 : série cohérente : depuis UNE idée, k prompts (bloc
        # sujet constant + une variation par plan), aperçu puis « Ajouter à
        # la file ». Seed commune optionnelle (même seed pour tous).
        ligne_serie = ctk.CTkFrame(s, fg_color="transparent")
        ligne_serie.pack(fill="x", padx=8, pady=(4, 0))
        self.champ_idee_serie = ctk.CTkEntry(
            ligne_serie,
            placeholder_text="idée de série : ex. « un robot jardinier "
                             "dans une ville future »")
        self.champ_idee_serie.pack(side="left", fill="x", expand=True,
                                   padx=(0, 6))
        self.curseur_k_serie = ctk.CTkSlider(ligne_serie, from_=2, to=8,
                                             number_of_steps=6, width=90)
        self.curseur_k_serie.set(4)
        self.curseur_k_serie.pack(side="left", padx=(0, 6))
        self.case_seed_commune_serie = ctk.CTkCheckBox(
            ligne_serie, text="seed commune", width=105)
        self.case_seed_commune_serie.pack(side="left", padx=(0, 6))
        self.bouton_serie = ctk.CTkButton(ligne_serie, text="Série",
                                          width=70,
                                          command=self._demarrer_serie)
        self.bouton_serie.pack(side="left")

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

    def _demarrer_mode(self):
        """Bouton « Appliquer le mode » (étape 36) : le mode créatif
        sélectionné remplace le style du prompteur par son gabarit ComfyUI.
        Mêmes gardes que _demarrer_llm ; le résultat passe par l'aperçu
        avant/après existant (llm_resultat)."""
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
        titre = self.option_mode_creatif.get()
        mode = next((m for m in prompts_lib.charger_modes()
                     if m["titre"] == titre), None)
        if mode is None:
            self._statut("Mode créatif introuvable : modes_prompts.json "
                         "absent ou incomplet.")
            return
        if mode["type"] == "image":
            numero = self._historique_selection
            if not 0 <= numero < len(self._entrees_galerie):
                self._statut("Cliquez d'abord une image de la galerie.")
                return
        self._llm_occupe = True
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_mode_creatif.configure(state="disabled")
        if mode["type"] == "image":
            self._statut(f"Prompteur IA : analyse « {titre} » (le premier "
                         "appel peut charger le modèle vision, ~1 min)…")
            modele = self.option_modele_llm.get()  # bug 12/12/2026 : modèle
            if modele == "(aucun serveur)":        # des paramètres, lu au clic
                modele = ""
            threading.Thread(
                target=self._thread_description,
                args=(self._entrees_galerie[numero]["chemin"], prompt,
                      self._reglages.get("llm_serveur", ""), modele,
                      mode["systeme"]),
                daemon=True).start()
            return
        self._statut(f"Prompteur IA : mode « {titre} »…")
        threading.Thread(
            target=self._thread_llm,
            args=(prompt, self.option_modele_llm.get(), "", False,
                  self._reglages.get("llm_serveur", ""), mode["systeme"]),
            daemon=True).start()

    def _thread_llm(self, prompt, modele, style, traduire=False, serveur="",
                    systeme=""):
        """Thread : appelle le LLM local. Ne lit AUCUN widget (l'instantané
        vient de _demarrer_llm) ; tout passe par self.file. L'annulation est
        vérifiée avant l'appel et sur le résultat (urllib non interruptible).
        T3.2 : `traduire` ajoute un premier appel FR->EN avant le style.
        Tâche 8 : `serveur` (clé de SERVEURS) est résolu par resoudre_serveur
        avec repli sur le premier serveur joignable.
        `systeme` (étape 36) : surcharge du prompt système, prime sur le
        style."""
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
                url, modele,
                (systeme or llm_local.systeme_de_style(style)), utilisateur,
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

    # ------------------------------- etape 26 : « Série » (LLM texte)

    def _demarrer_serie(self):
        """Bouton « Série » : depuis UNE idée, k prompts d'une série
        cohérente (bloc sujet constant + une variation par plan). Mêmes
        gardes que le reste du prompteur + idée obligatoire ; le résultat
        passe par l'aperçu de série (« Ajouter à la file »), jamais un
        écrasement direct du prompt."""
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        idee = self.champ_idee_serie.get().strip()
        if not idee:
            self._statut("Prompteur IA : saisissez d'abord une idée de série.")
            return
        self._llm_occupe = True
        self._etat_boutons(True)  # mêmes garde et annulation que _demarrer_llm
        self._annulation_llm.clear()
        self.bouton_serie.configure(state="disabled")
        self._statut("Prompteur IA : création de la série…")
        threading.Thread(target=self._thread_serie,
                         args=(idee,
                               int(round(float(self.curseur_k_serie.get()))),
                               self.option_modele_llm.get(),
                               self._reglages.get("llm_serveur", "")),
                         daemon=True).start()

    def _thread_serie(self, idee, k, modele, serveur=""):
        """Thread : generer_serie (JSON strict validé). Mêmes règles que
        _thread_negatif (aucun widget lu, file uniquement, annulation
        vérifiée) ; poste llm_serie pour l'aperçu de série. Modèle TEXTE :
        aucune VRAM à décharger (contrairement à _thread_description)."""
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            serie = llm_local.generer_serie(url, modele, idee, k,
                                            annulation=self._annulation_llm)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_serie", serie))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))

    def _afficher_apercu_serie(self, serie):
        """Aperçu de la série : sujet constant + les k variations ;
        « Ajouter à la file » crée un travail par prompt."""
        fenetre = ctk.CTkToplevel(self)
        fenetre.title("Prompteur IA — série")
        fenetre.geometry("760x480")
        ctk.CTkLabel(fenetre, text="Sujet constant", anchor="w").pack(
            fill="x", padx=8, pady=(8, 0))
        zone_sujet = ctk.CTkTextbox(fenetre, height=80)
        zone_sujet.pack(fill="x", padx=8)
        zone_sujet.insert("1.0", serie["sujet"])
        zone_sujet.configure(state="disabled")
        ctk.CTkLabel(
            fenetre, text=f"Variations ({len(serie['prompts'])})",
            anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        zone_prompts = ctk.CTkTextbox(fenetre)
        zone_prompts.pack(fill="both", expand=True, padx=8)
        zone_prompts.insert(
            "1.0", "\n".join(f"{i + 1}. {p}"
                             for i, p in enumerate(serie["prompts"])))
        zone_prompts.configure(state="disabled")

        def ajouter():
            self._ajouter_serie_a_la_file(serie)
            fenetre.destroy()

        ligne = ctk.CTkFrame(fenetre, fg_color="transparent")
        ligne.pack(pady=8)
        ctk.CTkButton(ligne, text="Ajouter à la file",
                      command=ajouter).pack(side="left", padx=6)
        ctk.CTkButton(ligne, text="Fermer", fg_color="#8a4b4b",
                      command=fenetre.destroy).pack(side="left", padx=6)

    def _ajouter_serie_a_la_file(self, serie):
        """Un travail par prompt de la série, sur la base des réglages
        courants (_collecter_reglages). Option seed commune : cochée, tous
        les travaux partagent la seed du champ ; sinon -1 (aléatoire par
        prompt)."""
        base = self._collecter_reglages()
        seed_commune = None
        if self.case_seed_commune_serie.get():
            try:
                seed_commune = int(float(self.champ_seed.get().strip()))
            except ValueError:
                seed_commune = -1
        for p in serie["prompts"]:
            r = dict(base)
            r["prompt"] = p
            r["seed"] = seed_commune if seed_commune is not None else -1
            file_travaux.ajouter(self._file_travaux,
                                 file_travaux.creer_travail(r))
        file_travaux.sauver(self._file_travaux)
        self._rafraichir_file_travaux()
        self._statut(f"Série ajoutée : {len(serie['prompts'])} travail(s) "
                     f"à la file.")

    # ------------------------------------- etape 20 : « Décrire » (vision)

    def _demarrer_description(self):
        """Bouton « Décrire » (galerie) : décrit l'image sélectionnée (dernier
        clic) avec un modèle vision local. Mêmes gardes que les autres
        opérations LLM + sélection obligatoire ; le résultat passe par
        l'aperçu avant/après existant (llm_resultat), jamais d'écrasement
        direct du prompt."""
        numero = self._historique_selection
        if not 0 <= numero < len(self._entrees_galerie):
            self._statut("Cliquez d'abord une image de la galerie.")
            return
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        self._llm_occupe = True
        # Pas de partage VRAM pendant le LLM vision (même garde que le
        # reste du prompteur) ; le premier appel peut charger le modèle (~1 min).
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_decrire.configure(state="disabled")
        self._statut("Prompteur IA : description de l'image (le premier "
                     "appel peut charger le modèle vision, ~1 min)…")
        modele = self.option_modele_llm.get()  # bug 12/12/2026 : modèle
        if modele == "(aucun serveur)":        # des paramètres, lu au clic
            modele = ""
        threading.Thread(
            target=self._thread_description,
            args=(self._entrees_galerie[numero]["chemin"],
                  self.texte_prompt.get("1.0", "end").strip(),
                  self._reglages.get("llm_serveur", ""), modele),
            daemon=True).start()

    def _thread_description(self, chemin, prompt_avant, serveur="",
                            modele="", systeme=""):
        """Thread : decrire_image vers le modèle vision éligible ; la VRAM
        est déchargée ensuite (ruling RECHERCHE section 18 : le modèle chargé
        ne doit pas rester en mémoire). Mêmes règles que _thread_modification
        (aucun widget lu, file uniquement, annulation vérifiée) ; poste
        llm_resultat pour réutiliser l'aperçu avant/après et « Appliquer ».
        `systeme` (étape 37) : gabarit d'analyse des modes « image ».
        `modele` (correctif 12/12/2026) : modèle choisi dans les paramètres,
        lu au clic par l'appelant."""
        url = None
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            texte = llm_local.decrire_image(
                chemin, url=url, annulation=self._annulation_llm,
                systeme=systeme, modele=modele)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_resultat", prompt_avant, texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))
        finally:
            if url is not None:
                llm_local.liberer_memoire(url)  # best effort, ne lève jamais

    def _demarrer_descriptor(self):
        """Bouton « Décrire » du descripteur d'image (étape 41) : décrit
        l'image choisie (fichier) avec le mode sélectionné comme angle de
        description, ou avec le prompt de description fin par défaut.
        Mêmes gardes que _demarrer_decrire ; le résultat passe par le
        genre « llm_descriptor » (fenêtre dédiée, jamais d'écrasement
        direct du prompt)."""
        if not self._chemin_descriptor:
            self._statut("Descripteur : choisissez d'abord une image.")
            return
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        titre = self.option_mode_descriptor.get()
        if titre == SENTINELLE_DESCRIPTOR:
            systeme = llm_local.SYSTEME_DESCRIPTION_FIN
        else:
            mode = next((m for m in prompts_lib.charger_modes()
                         if m["titre"] == titre), None)
            if mode is None:
                self._statut("Mode créatif introuvable : modes_prompts.json "
                             "absent ou incomplet.")
                return
            systeme = mode["systeme"]
        self._llm_occupe = True
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_descriptor.configure(state="disabled")
        # Correctif 12/12/2026 : le modèle choisi dans les paramètres prime
        # sur la sélection mécanique (lus au clic, comme les autres ops LLM) ;
        # « (aucun serveur) » = aucun modèle choisi (même repli que les
        # réglages enregistrés).
        modele = self.option_modele_llm.get()
        if modele == "(aucun serveur)":
            modele = ""
        self._statut(f"Descripteur : analyse « {titre} » (le premier appel "
                     "peut charger le modèle vision, ~1 min)…")
        threading.Thread(
            target=self._thread_descriptor,
            args=(self._chemin_descriptor,
                  self._reglages.get("llm_serveur", ""), modele, systeme),
            daemon=True).start()

    def _thread_descriptor(self, chemin, serveur="", modele="", systeme=""):
        """Thread du descripteur (étape 41) : même pattern que
        _thread_description (aucun widget lu, file uniquement, annulation
        vérifiée, VRAM rendue en finally) mais poste « llm_descriptor »
        (texte seul) : le résultat va dans la fenêtre dédiée du
        descripteur, pas dans l'aperçu avant/après.
        `modele` (correctif 12/12/2026) : modèle des paramètres, transmis à
        decrire_image (vide = sélection mécanique)."""
        url = None
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            texte = llm_local.decrire_image(
                chemin, url=url, annulation=self._annulation_llm,
                systeme=systeme, modele=modele)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_descriptor", texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))
        finally:
            if url is not None:
                llm_local.liberer_memoire(url)  # best effort, ne lève jamais

    def _copier_descriptor(self):
        """Bouton « Copier dans le prompt » (étape 41) : remplace le prompt
        par le résultat du descripteur (mêmes règles que « Appliquer » et
        le prompt négatif : remplacement, prompt ré-éditable ensuite).
        Résultat vide : statut, aucune écriture."""
        texte = self.zone_descriptor_resultat.get("1.0", "end").strip()
        if not texte:
            self._statut("Descripteur : rien à copier, décrivez d'abord "
                         "une image.")
            return
        self.texte_prompt.delete("1.0", "end")
        self.texte_prompt.insert("1.0", texte)
        self._sauver_config()
        self._statut("Descripteur : résultat copié dans le prompt "
                     "(champ précédent remplacé).")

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
        self.bouton_decrire.configure(state="normal")
        self.bouton_serie.configure(state="normal")
        self.bouton_mode_creatif.configure(state="normal")
        self.bouton_recrire.configure(state="normal")   # etape 38
        self.bouton_descriptor.configure(state="normal")   # etape 41

    def _afficher_apercu_llm(self, avant, apres, appliquer=None):
        """Aperçu avant/après du prompteur avec bouton « Appliquer ».
        `appliquer` (étape 38) : cible personnalisée — si fourni, « Appliquer »
        l'appelle avec le texte APRÈS au lieu d'écrire dans texte_prompt."""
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

        def valider():
            if appliquer is not None:
                appliquer(apres)
                fenetre.destroy()
                return
            self.texte_prompt.delete("1.0", "end")
            self.texte_prompt.insert("1.0", apres)
            self._sauver_config()
            self._statut("Prompteur IA : prompt appliqué.")
            fenetre.destroy()

        ligne = ctk.CTkFrame(fenetre, fg_color="transparent")
        ligne.pack(pady=8)
        ctk.CTkButton(ligne, text="Appliquer", command=valider).pack(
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
        import ui  # acces d'attribut a l'appel : les tests patchent ui._demander_texte
        nom = ui._demander_texte("Nouveau style", "Nom du style :")
        if not nom or not nom.strip():
            return
        texte = ui._demander_texte(
            "Nouveau style", f"Suffixe ajouté pour « {nom.strip()} » :")
        if not texte or not texte.strip():
            return
        d = prompts_lib.charger()
        prompts_lib.ajouter_style(d, nom.strip(), texte.strip())
        prompts_lib.sauver(d)
        self._rafraichir_bibliotheque()
        self._statut(f"Style « {nom.strip()} » enregistré.")
