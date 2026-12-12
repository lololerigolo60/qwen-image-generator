# -*- coding: utf-8 -*-
"""File d'attente de travaux et dialogue de lot, extraits de ui.py (etape 8c
du plan chronologique). Code déplacé verbatim : comportement inchangé.

Contenu : la zone « File d'attente de générations » (_construire_zone_file,
appelée par _construire_interface dans ui.py), les méthodes de gestion de la
file (T2.1), le dialogue « lot depuis une liste de prompts » (T2.2) et le
worker _thread_file. Mélangé dans Application (ui.py), qui garde
l'orchestration et la file de messages.
"""
import threading
from tkinter import filedialog, messagebox

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc


import file_travaux
import prompts_lib


class FileMixin:
    """File d'attente (T2.1) et lot de prompts (T2.2), mélangées dans
    Application (ui.py). Les méthodes ne touchent que self.* ; les attributs
    (_file_travaux, zone_file, boutons, événements) sont créés par
    Application.__init__ et _construire_interface, comme avant le déplacement.
    """

    def _construire_zone_file(self, s):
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
        variables {a|b} / wildcards __nom__ (tirage aléatoire ou produit
        cartésien ; wildcards lus dans wildcards/nom.txt)."""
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
        ctk.CTkLabel(ligne_var, text="variables {a|b} / wildcards __nom__ :").pack(side="left")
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
            mode = mode_var.get()
            # E24 : tout est décliné d'abord (wildcards __nom__ comprises),
            # puis confirmation au-delà du seuil, puis ajout.
            nouveaux = []
            try:
                for p in prompts:
                    for v in file_travaux.decliner_prompt(p, mode):
                        r = dict(base)
                        r["prompt"] = prefixe + v + suffixe
                        r["nombre_images"] = n
                        if case_aleatoire.get():
                            r["seed"] = -1
                        nouveaux.append(file_travaux.creer_travail(r))
            except ValueError as exc:  # wildcard inconnu ou vide
                messagebox.showerror("Lot", str(exc), parent=dlg)
                return
            if len(nouveaux) > file_travaux.SEUIL_CONFIRMATION_LOT \
                    and not messagebox.askyesno(
                            "Lot", f"{len(nouveaux)} travaux vont être ajoutés "
                            f"(au-delà de {file_travaux.SEUIL_CONFIRMATION_LOT})."
                            f" Continuer ?", parent=dlg):
                return
            for t in nouveaux:
                file_travaux.ajouter(self._file_travaux, t)
            file_travaux.sauver(self._file_travaux)
            self._rafraichir_file_travaux()
            self._statut(f"Lot importé : {len(nouveaux)} travail(s) ajouté(s) à la file.")
            dlg.destroy()

        ctk.CTkButton(dlg, text="Ajouter à la file",
                      command=valider).pack(pady=10)

    # ------------------------------------------------- Etape 30 : entree/

    def _verifier_entree(self):
        """Dossier surveillé : les .txt de entree/ deviennent des travaux de
        la file (déplacés dans entree/traites/ par surveille.ingerer).
        Tourne sur le thread Tk (after) : aucune course avec le redraw de la
        file. Le worker de la file tenant un instantané (see _lancer_file),
        un dépôt pendant une génération en cours attendra le lancement
        suivant ; le statut le signale."""
        import surveille
        n = surveille.ingerer(surveille.CHEMIN_ENTREE, self._file_travaux,
                              self._collecter_reglages())
        if n:
            file_travaux.sauver(self._file_travaux)
            self._rafraichir_file_travaux()
            self._statut(
                f"Dossier surveillé : {n} travail(s) ajouté(s) depuis "
                f"entree/ (lancés par « Lancer la file »).")
        self.after(2000, self._verifier_entree)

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
                # Etape 23 : parametres dans kw_generer pour la verification
                # du texte (relance avec une nouvelle seed, meme motif que
                # _thread_generation).
                kw_generer = dict(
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
                resultat = self.moteur.generer(**kw_generer)
                resultat = self._verifier_texte_et_relancer(resultat, r, kw_generer)
                chemins = self._sauver_images(resultat, r)
                self._meilleur_de_n(chemins, r)  # Etape 22 : meilleur de N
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
