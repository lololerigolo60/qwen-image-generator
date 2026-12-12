# -*- coding: utf-8 -*-
"""Galerie persistante, historique et aperçu, extraits de ui.py (etape 8d du
plan chronologique). Code déplacé verbatim : comportement inchangé.

Contenu : la sauvegarde des images (_sauver_images), l'aperçu de la dernière
image et le choix de son fond, la galerie par lots, les boutons « réutiliser
les réglages / la seed / variante » de l'historique, et les helpers de
métadonnées (_entier, _reglages_depuis_meta, _lot_suivant). Mélangé dans
Application (ui.py), qui garde l'orchestration et la file de messages.
"""
import hashlib
import json
import os
from datetime import datetime
from tkinter import Menu, filedialog, simpledialog

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

import comparateur
import configuration
import historique
import planche

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ui_widgets import FONDS_APERCU, _fond_apercu


# T1.3 : la galerie se charge par lots (60 miniatures au depart, le reste
# a la demande) : critere « 1000 entrees, < 1 s d'affichage initial ».
_LOT_GALERIE = 60


def _lot_suivant(entrees, deja_affichees, lot=_LOT_GALERIE):
    """Lot de chargement paresseux de la galerie : les `lot` entrees
    suivant `deja_affichees`. Renvoie (lot, nouveau_deja_affichees, fini)."""
    fin = min(deja_affichees + lot, len(entrees))
    return entrees[deja_affichees:fin], fin, fin >= len(entrees)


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


class GalerieMixin:
    """Methodes liees a la galerie, a l'historique et a l'apercu (etape 8d).
    Elles ne touchent que self.* : les attributs sont crees par
    Application.__init__ et _construire_interface (ui.py) ; les methodes
    d'Application ou des autres mixins se resoutent a l'execution.
    """

    def _construire_zone_galerie(self):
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
        droite.grid_rowconfigure(2, weight=0)  # barre recherche / tag / favoris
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
        # Etape 32 : filtre par tag (correspondance exacte, cf. historique.py).
        self.champ_tag = ctk.CTkEntry(barre, placeholder_text="tag…")
        self.champ_tag.grid(row=0, column=1, padx=(0, 6))
        self.champ_tag.bind("<Return>", lambda _e: self._rafraichir_galerie())
        self.case_favoris = ctk.CTkCheckBox(barre, text="favoris")
        self.case_favoris.grid(row=0, column=2)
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
        # Etape 15 : « Variation » (autre chose que « Variante » ci-dessus) :
        # l'image selectionnee part comme reference dans l'onglet Edition.
        ctk.CTkButton(ligne_actions, text="Variation (réf. édition)", height=26,
                      command=self._variation_selection,
                      ).pack(side="left", padx=(0, 6))
        # Etape 20 : « Décrire » l'image selectionnee avec un modele vision
        # local ; la proposition passe par l'apercu avant/apres du prompteur.
        self.bouton_decrire = ctk.CTkButton(ligne_actions, text="Décrire",
                                            height=26,
                                            command=self._demarrer_description)
        self.bouton_decrire.pack(side="left", padx=(0, 6))
        # Etape 17 : comparateur A/B (image selectionnee = A, fichier choisi
        # en dialogue = B) : zoom synchronise et curseur de revelation.
        ctk.CTkButton(ligne_actions, text="Comparateur A/B", height=26,
                      command=self._comparer_selection,
                      ).pack(side="left", padx=(0, 6))
        # Etape 18 : planche contact (ZIP) de la selection « clic droit ».
        ctk.CTkButton(ligne_actions, text="Planche contact (ZIP)", height=26,
                      command=self._exporter_planche,
                      ).pack(side="left", padx=(0, 6))

    # ------------------------------------------------- sauvegarde + aperçu + historique

    def _sauver_images(self, resultat, reglages, images_ref=None):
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
        if images_ref:
            # Etape 16 : chemins + empreintes des images de reference, graves
            # (PNG tEXt + .json) pour rejouer la meme generation. Valeur =
            # chaine JSON (compatible PngInfo.add_text) ; empreinte = sha256
            # des donnees pixels reellement passees au moteur.
            base["references"] = json.dumps(
                [{"chemin": getattr(im, "filename", "") or "",
                  "empreinte": hashlib.sha256(im.tobytes()).hexdigest()}
                 for im in images_ref],
                ensure_ascii=False)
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
        """Relit l'index historique (filtres texte + tag + favoris) et réaffiche la
        galerie par lots. Les miniatures sont ouvertes AU LOT AFFICHE, jamais
        en masse au demarrage (critere T1.3)."""
        dossier = self._reglages.get("dossier_sortie")
        self._entrees_galerie = (
            historique.Historique(dossier).lister(
                texte=self.champ_recherche.get().strip(),
                favoris=bool(self.case_favoris.get()),
                tag=self.champ_tag.get().strip())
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
            menu.add_command(label="Inclure / retirer de la planche",
                             command=lambda: self._basculer_planche(c))
            # Etape 32 : editer les tags de l'image (filtre galerie).
            menu.add_command(label="Tags : définir…",
                             command=lambda: self._definir_tags(c))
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
        """Survol : resume des reglages dans la barre de statut (tags si
        present, etape 32). Infobulle native absente de customtkinter
        6.0.0 (pas de CTkToolTip)."""
        r = entree.get("reglages", {})
        texte = (f"{r.get('prompt') or '(sans prompt)'} | "
                 f"seed {entree.get('seed')} | {entree.get('date', '')}")
        if entree.get("tags"):
            texte += " | tags : " + ", ".join(entree["tags"])
        self._statut(texte)

    def _definir_tags(self, chemin):
        """Clic droit > « Tags : définir… » (etape 32) : saisie separée par
        des virgules, PRE-REMPLIE avec les tags courants ; la liste est
        remplacee (normalisation cote historique.definir_tags)."""
        actuel = ""
        cible = historique._normaliser(chemin)
        for e in self._entrees_galerie:
            if historique._normaliser(e.get("chemin", "")) == cible:
                actuel = ", ".join(e.get("tags", []))
                break
        brut = simpledialog.askstring(
            "Tags", "Tags de l'image (séparés par des virgules) :",
            parent=self, initialvalue=actuel)
        if brut is None:
            return  # dialogue annule : rien ne change
        tags = [t.strip() for t in brut.split(",")]
        hist = historique.Historique(self._reglages["dossier_sortie"])
        ecrits = hist.definir_tags(chemin, tags)
        if ecrits is not None:
            self._statut(f"Tags mis à jour : {', '.join(ecrits) or '(aucun)'}")
        self._rafraichir_galerie()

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

    def _variation_selection(self):
        """Bouton « Variation » (etape 15) : l'image de la galerie
        selectionnee (dernier clic) part comme reference dans l'onglet
        Edition (etape 14), qui bascule et attend l'instruction."""
        numero = self._historique_selection
        if not 0 <= numero < len(self._entrees_galerie):
            self._statut("Cliquez d'abord une image de la galerie.")
            return
        self._ajouter_reference(self._entrees_galerie[numero]["chemin"])

    def _comparer_selection(self):
        """Bouton « Comparateur A/B » (etape 17) : A = image de la galerie
        selectionnee, B = fichier choisi en dialogue. Le choix et le dialogue
        restent ici ; comparateur.FenetreComparateur ne recoit que deux PIL."""
        numero = self._historique_selection
        if not 0 <= numero < len(self._entrees_galerie):
            self._statut("Cliquez d'abord une image de la galerie.")
            return
        chemin_a = self._entrees_galerie[numero]["chemin"]
        chemin_b = filedialog.askopenfilename(
            parent=self, title="Seconde image (B)",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp")])
        if not chemin_b:
            return  # dialogue annule
        try:
            im_a = Image.open(chemin_a)
            im_a.load()
            im_b = Image.open(chemin_b)
            im_b.load()
        except Exception:
            self._statut("Image illisible pour le comparateur A/B.")
            return
        comparateur.FenetreComparateur(self, im_a, im_b)
        self._statut("Comparateur A/B ouvert (molette = zoom, glisser = curseur).")

    def _basculer_planche(self, chemin):
        """Clic droit > « Inclure / retirer de la planche » (etape 18) :
        bascule l'image dans la selection exportee par « Planche contact »."""
        cle = historique._normaliser(chemin)
        if cle in self._planche_selection:
            self._planche_selection.discard(cle)
        else:
            self._planche_selection.add(cle)
        self._statut(f"{len(self._planche_selection)} image(s) dans la "
                     "planche contact.")

    def _exporter_planche(self):
        """Bouton « Planche contact (ZIP) » (etape 18) : exporte la selection
        (menu clic droit) en ZIP : originaux, planche annotée, manifeste."""
        # ponytail: export synchrone (bloque l'UI) ; worker seulement si cela
        # saccade sur des centaines d'images.
        selection = [e for e in self._entrees_galerie
                     if historique._normaliser(e["chemin"])
                     in self._planche_selection]
        if not selection:
            self._statut("Planche vide : clic droit sur une image > "
                         "« Inclure / retirer de la planche ».")
            return
        chemin = filedialog.asksaveasfilename(
            parent=self, title="Export planche contact (ZIP)",
            defaultextension=".zip", filetypes=[("Archive ZIP", "*.zip")],
            initialfile="planche.zip")
        if not chemin:
            return  # dialogue annule
        try:
            planche.exporter_planche(selection, chemin)
        except (OSError, ValueError):
            self._statut("Export planche contact impossible.")
            return
        self._statut(f"Planche contact exportee : {len(selection)} image(s) "
                     f"-> {chemin}")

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
