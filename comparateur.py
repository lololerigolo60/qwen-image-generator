# -*- coding: utf-8 -*-
"""Comparateur A/B (etape 17 du plan chronologique) : deux images, zoom
synchronise et curseur de revelation. Deux modes : « cote a cote » (A a
gauche du separateur, B a droite) et « reveal » (superposees : A visible a
gauche du curseur, B a droite — le curseur « revele » A sur B).

Rendu : UN seul canvas tkinter + UNE image PIL recomposee a chaque redraw
(A et B mises a l'echelle, posees dans des zones transparentes, combinees
par un masque blanc a gauche du separateur via Image.composite). Un seul
facteur de zoom pour A et B : le « zoom synchronise » est structurel.

 ponytail: recomposition complete a chaque evennement (molette/glisse) —
 acceptable a la resolution du viewport ; tuiles incrementales seulement si
 cela saccade sur de grandes images. Pas de pan : le zoom center l'image.
"""
import tkinter

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

from PIL import Image, ImageDraw, ImageTk

_ZOOM_MIN = 0.25
_ZOOM_MAX = 4.0
_ZOOM_PAS = 1.25
_LIMITE_REVELATION = 0.05  # le curseur ne touche pas les bords du canvas
_FOND = (21, 21, 25, 255)  # meme teinte que zone_apercu de la galerie


class FenetreComparateur:
    """Fenêtre de comparaison A/B. `parent` = la racine Tk de l'app ;
    `image_a` / `image_b` = PIL (rouvertes depuis les fichiers, comme le
    reste de l'UI). Fermeture : bouton croix -> _fermer (debIND la molette
    liee a toute l'application)."""

    def __init__(self, parent, image_a, image_b):
        self.image_a = image_a
        self.image_b = image_b
        self.mode = "cote_a_cote"       # ou "reveal"
        self._zoom = 1.0
        self._x_revelation = 0.5        # fraction de la largeur du canvas
        self._photo = None              # reference au PhotoImage (anti-GC)
        self._fen = ctk.CTkToplevel(parent)
        self._fen.title("Comparateur A/B")
        self._fen.geometry("960x640")
        barre = ctk.CTkFrame(self._fen)
        barre.pack(fill="x", padx=6, pady=6)
        self._bouton_mode = ctk.CTkButton(
            barre, text="Mode : côte à côte", command=self._basculer_mode)
        self._bouton_mode.pack(side="left")
        self._etiquette = ctk.CTkLabel(barre, text="")
        self._etiquette.pack(side="left", padx=10)
        self._canvas = tkinter.Canvas(self._fen, background="#151519",
                                      highlightthickness=0)
        self._canvas.pack(fill="both", expand=True)
        # molette : zoom des DEUX images ; clic/glisse : deplace le curseur
        self._fen.bind_all("<MouseWheel>", self._molette)
        self._canvas.bind("<Button-1>", self._deplacer_revelation)
        self._canvas.bind("<B1-Motion>", self._deplacer_revelation)
        self._canvas.bind("<Configure>", lambda _e: self._redessiner())
        self._fen.protocol("WM_DELETE_WINDOW", self._fermer)
        self._redessiner()

    # ------------------------------------------------------------- evenements

    def _molette(self, event):
        self._zoomer(_ZOOM_PAS if event.delta > 0 else 1 / _ZOOM_PAS)

    def _zoomer(self, facteur):
        self._zoom = min(_ZOOM_MAX, max(_ZOOM_MIN, self._zoom * facteur))
        self._redessiner()

    def _deplacer_revelation(self, event):
        self._position_revelation(event.x / max(1, self._canvas.winfo_width()))

    def _position_revelation(self, fraction):
        self._x_revelation = min(1 - _LIMITE_REVELATION,
                                 max(_LIMITE_REVELATION, fraction))
        self._redessiner()

    def _basculer_mode(self):
        self.mode = "reveal" if self.mode == "cote_a_cote" else "cote_a_cote"
        self._bouton_mode.configure(
            text="Mode : " + ("côte à côte" if self.mode == "cote_a_cote"
                              else "révélation"))
        self._redessiner()

    def _fermer(self):
        self._fen.unbind_all("<MouseWheel>")  # liee a toute l'application
        self._fen.destroy()

    # ------------------------------------------------------------------ rendu

    def _dispositions(self, largeur, hauteur, x_div):
        """(facteur_a, facteur_b, pos_a, pos_b). Zoom 1.0 = image adaptee a
        sa zone ; « reveal » partage echelle ET position entre A et B
        (alignement pixel a pixel)."""
        if self.mode == "reveal":
            f = min(largeur / self.image_a.width,
                    hauteur / self.image_a.height) * self._zoom
            return f, f, self._centrer(f, self.image_a, 0, largeur, hauteur), \
                self._centrer(f, self.image_a, 0, largeur, hauteur)
        fa = min(x_div / self.image_a.width,
                 hauteur / self.image_a.height) * self._zoom
        fb = min((largeur - x_div) / self.image_b.width,
                 hauteur / self.image_b.height) * self._zoom
        return (fa, fb,
                self._centrer(fa, self.image_a, 0, x_div, hauteur),
                self._centrer(fb, self.image_b, x_div, largeur, hauteur))

    @staticmethod
    def _centrer(facteur, image, x0, x1, hauteur):
        w = int(image.width * facteur)
        h = int(image.height * facteur)
        return (x0 + (x1 - x0 - w) // 2, (hauteur - h) // 2)

    @staticmethod
    def _taille(facteur, image):
        return (max(1, int(round(image.width * facteur))),
                max(1, int(round(image.height * facteur))))

    def _redessiner(self):
        largeur = self._canvas.winfo_width()
        hauteur = self._canvas.winfo_height()
        if largeur < 20 or hauteur < 20:
            return  # canvas pas encore mappe
        x_div = int(round(self._x_revelation * largeur))
        fa, fb, pos_a, pos_b = self._dispositions(largeur, hauteur, x_div)
        # reduction = LANCZOS, agrandissement = BILINEAR (rapide, suffisant)
        a = self.image_a.resize(self._taille(fa, self.image_a),
                                resample=(Image.Resampling.LANCZOS
                                          if fa <= 1.0
                                          else Image.Resampling.BILINEAR))
        b = self.image_b.resize(self._taille(fb, self.image_b),
                                resample=(Image.Resampling.LANCZOS
                                          if fb <= 1.0
                                          else Image.Resampling.BILINEAR))
        zone_a = Image.new("RGBA", (largeur, hauteur), (0, 0, 0, 0))
        zone_a.paste(a, pos_a, a)
        zone_b = Image.new("RGBA", (largeur, hauteur), (0, 0, 0, 0))
        zone_b.paste(b, pos_b, b)
        # masque : blanc a gauche du separateur -> A gagne cette zone
        masque = Image.new("L", (largeur, hauteur), 0)
        ImageDraw.Draw(masque).rectangle([0, 0, x_div, hauteur], fill=255)
        composite = Image.composite(zone_a, zone_b, masque)
        fond = Image.new("RGBA", (largeur, hauteur), _FOND)
        fond.paste(composite, (0, 0), composite)
        self._photo = ImageTk.PhotoImage(fond)
        self._canvas.delete("all")
        self._canvas.create_image(largeur // 2, hauteur // 2, image=self._photo)
        self._canvas.create_line(x_div, 0, x_div, hauteur,
                                 fill="#ffffff", width=2)
        self._etiquette.configure(
            text=f"zoom {round(self._zoom * 100)} % ; molette = zoom, "
                 "glisser = curseur")