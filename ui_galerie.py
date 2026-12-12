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
import tkinter as tk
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

from ui_widgets import _fond_apercu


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
        # Etape 47 : la colonne droite est un panneau du sash horizontal
        # (pw_layout, cree dans ui.py) ; a l'interieur, un sash vertical
        # separe l'apercu du bloc galerie (positions memorisees, cf.
        # _sauver_separateurs dans ui.py).
        droite = ctk.CTkFrame(self.pw_layout, corner_radius=8)
        self.pw_layout.add(droite, minsize=480, padx=10, pady=10)

        self.pw_apercu = tk.PanedWindow(
            droite, orient="vertical", sashwidth=6, bd=0,
            bg="gray14", sashrelief="flat")
        self.pw_apercu.pack(fill="both", expand=True, padx=4, pady=2)
        # Panneau haut : l'apercu natif deplacable (etape 46).
        pane_haut = tk.Frame(self.pw_apercu, bg="gray14")
        self.pw_apercu.add(pane_haut, minsize=60)
        # Etape 46 : titre et bouton de fond retires (a la demande) ; le fond
        # sombre fixe rend la transparence (canal alpha RGBA) lisible.
        self.zone_apercu = ctk.CTkScrollableFrame(pane_haut, fg_color="#212126")
        self.zone_apercu.pack(fill="both", expand=True)
        self._libelle_apercu = ctk.CTkLabel(
            self.zone_apercu, text="Aucune image pour l'instant",
            fg_color="transparent", text_color="#9a9aa2")
        self._libelle_apercu.grid(row=0, column=0)
        self._libelle_apercu.bind("<MouseWheel>", self._molette_defile)

        # Panneau bas : titre + barre de recherche + galerie + actions.
        pane_bas = tk.Frame(self.pw_apercu, bg="gray14")
        # Etape 46 : minsize = place pour 3 lignes de miniatures (pitch
        # ~122 px) + titre/barre/actions (153 px mesures, test associe).
        self.pw_apercu.add(pane_bas, minsize=520)
        ctk.CTkLabel(pane_bas, text="Galerie (sessions précédentes comprises)",
                     anchor="w").pack(anchor="w", padx=8, pady=(8, 0))
        barre = ctk.CTkFrame(pane_bas, fg_color="transparent")
        barre.pack(fill="x", padx=8, pady=(4, 0))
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

        # T1.2 : actions sur l'entree de galerie selectionnee (dernier clic).
        # Etape 46 : « Réutiliser la seed », « Variante (nouvelle seed) »,
        # « Variation (réf. édition) » et « Décrire » retires a la demande
        # (redites : la seed se regle dans l'onglet Génération, les images
        # de l'onglet Édition se depilent, le descripteur vit dans l'onglet
        # Génération).
        ligne_actions = ctk.CTkFrame(pane_bas, fg_color="transparent")
        ligne_actions.pack(side="bottom", fill="x", padx=8, pady=(0, 8))
        ctk.CTkButton(ligne_actions, text="Réutiliser les réglages", height=26,
                      command=self._action_historique,
                      ).pack(side="left", padx=(0, 6))
        # Etape 17 : comparateur A/B (image selectionnee = A, fichier choisi
        # en dialogue = B) : zoom synchronise et curseur de revelation.
        ctk.CTkButton(ligne_actions, text="Comparateur A/B", height=26,
                      command=self._comparer_selection,
                      ).pack(side="left", padx=(0, 6))
        # Etape 18 : planche contact (ZIP) de la selection « clic droit ».
        ctk.CTkButton(ligne_actions, text="Planche contact (ZIP)", height=26,
                      command=self._exporter_planche,
                      ).pack(side="left", padx=(0, 6))
        # La galerie remplit la cavite restante (entre la barre et les
        # actions placees en bas du panneau).
        self.galerie = ctk.CTkScrollableFrame(pane_bas, fg_color="transparent")
        self.galerie.pack(fill="both", expand=True)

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

    def _afficher_apercu(self, image):
        """Affiche l'image en TAILLE NATIVE sur le fond sombre (etape 46 :
        la reduction est supprimee, la zone est deplacable et la molette
        défile ; l'image d'origine n'est ni redimensionnee ni detruite)."""
        self._libelle_apercu.destroy()
        if image is None:
            self._libelle_apercu = ctk.CTkLabel(
                self.zone_apercu, text="(aucune image)",
                fg_color="transparent", text_color="#9a9aa2")
            self._libelle_apercu.pack(expand=True)
            self._libelle_apercu.bind("<MouseWheel>", self._molette_defile)
            return
        copie = image if image.mode == "RGBA" else image.convert("RGBA")
        fond = _fond_apercu(copie.size, self._fond_apercu).convert("RGBA")
        fond.alpha_composite(copie)
        self._image_apercu = ctk.CTkImage(fond, size=fond.size)
        self._libelle_apercu = ctk.CTkLabel(self.zone_apercu, image=self._image_apercu,
                                           text="")
        self._libelle_apercu.grid(row=0, column=0, sticky="nsew")
        self._libelle_apercu.bind("<MouseWheel>", self._molette_defile)

    def _molette_defile(self, evt):
        """Etape 46 : la molette defile la zone deplacable sous le pointeur
        (apercu natif, galerie) par pas de 120 px, au lieu des ~20 px du
        gestionnaire global ctk ; « break » empeche le double defilement.
        Les bind ctk tombent sur les widgets internes (canvas/label) : on
        remonte au CTkScrollableFrame maitre pour defiler SON canevas."""
        widget = evt.widget
        while widget is not None and not isinstance(widget, ctk.CTkScrollableFrame):
            widget = getattr(widget, "master", None)
        if widget is None:
            return
        canevas = widget._parent_canvas
        if canevas.yview() != (0.0, 1.0):
            canevas.yview_scroll(int(-evt.delta), "units")
        return "break"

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
            widget.bind("<MouseWheel>", self._molette_defile)  # etape 46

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

    def _appliquer_meta(self, meta):
        """Fusionne les reglages deduits d'une meta dans les reglages
        courants, puis remplit l'UI."""
        fusion = dict(self._reglages)
        fusion.update(_reglages_depuis_meta(meta))
        self._appliquer_fichier(fusion)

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

    def _action_historique(self):
        """Bouton « Réutiliser les réglages » : recharge tous les reglages
        de la derniere image cliquee (etape 46 : les modes « seed » et
        « variante » sont retires a la demande)."""
        numero = self._historique_selection
        if not 0 <= numero < len(self._entrees_galerie):
            self._statut("Cliquez d'abord une image de la galerie.")
            return
        meta = historique.lire_meta(self._entrees_galerie[numero]["chemin"])
        if not meta:
            self._statut("Aucune métadonnée lisible pour cette image.")
            return
        self._appliquer_meta(meta)
        self._statut("Réglages de l'image rechargés.")
