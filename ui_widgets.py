# -*- coding: utf-8 -*-
"""Widgets réutilisables de l'interface, extraits de ui.py (etape 8a du plan
chronologique). Code déplacé verbatim : comportement inchangé.

Contenu : _demander_texte, vues/choix des favoris, _MenuDeroulant, le bloc
BoutonImage (boutons peints dans le PNG) et les fonds d'aperçu. ui.py
réexporte ces noms pour les tests.
"""
import os
import re

try:
    import customtkinter as ctk
except ImportError as exc:  # dépendance manquante -> message lisible
    raise RuntimeError(
        "Le paquet « customtkinter » n'est pas installé. "
        "Exécutez lancer.bat (crée l'environnement et installe les dépendances)."
    ) from exc

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

# Même dossier que ui.py : _CHEMIN_BOUTON pointe vers assets/ à côté du
# script, comme avant le déplacement.
_DOSSIER = os.path.dirname(os.path.abspath(__file__))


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


# Etape 31 : compte des menus deroulants ouverts. Les raccourcis globaux
# de l'application (Ctrl+Entrée = générer, Échap = annuler ; cf. ui.py)
# s'effacent tant qu'un menu en est a un, pour ne pas voler ses touches.
_menus_ouverts = 0


def menus_ouverts() -> int:
    return _menus_ouverts


class _MenuDeroulant:
    """Remplace CTkOptionMenu : la liste defile a la molette dans une
    fenetre pop-up. Les menus Tk n'ont pas de defilement (aucune notion
    de molette ni de hauteur limitee) ; 153 styles debordent l'ecran.
    API limitee au necessaire : configure(values=...), set(), get().
    Etape 31 : navigation clavier dans la liste (fleches haut/bas,
    Entree = choisir l'entree du curseur, Echap = fermer sans choisir).
    # ponytail: defilement vers le curseur approché (rangées uniformes,
    # fractions i/n) ; suffit tant que les entrees ont la meme hauteur."""

    _LARGEUR_LISTE = 400
    _HAUTEUR_LISTE_MAX = 300
    _TOUCHES = ("<Up>", "<Down>", "<Return>", "<Escape>")  # etape 31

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

        self._boutons = []
        for v in self._valeurs:
            b = ctk.CTkButton(liste, text=v, anchor="w", height=26,
                              command=lambda v=v: self._choisir(v))
            b.pack(fill="x", padx=2, pady=1)
            b.bind("<MouseWheel>", molette)
            self._boutons.append(b)
        liste.bind("<MouseWheel>", molette)
        self._liste = liste
        # Etape 31 : navigation clavier. bind_all comme pour le clic-hors :
        # le menu est modal, les touches doivent agir quel que soit le
        # widget focalisé ; les handlers renvoient « break » pour que les
        # raccourcis globaux de l'app (ui.py) ne se déclenchent pas.
        self._curseur = (self._valeurs.index(self._choix)
                         if self._choix in self._valeurs else 0)
        self._fenetre = fen
        fen.bind_all("<Button-1>", self._cliquille_hors)
        for seq, geste in zip(self._TOUCHES, (self._touche_haut,
                                              self._touche_bas,
                                              self._touche_entrer,
                                              self._touche_echap)):
            fen.bind_all(seq, geste)
        self._survoler()
        global _menus_ouverts
        _menus_ouverts += 1

    def _cliquille_hors(self, evt):
        """Ferme au clic en dehors de la pop-up ET du bouton qui l'ouvre
        (sinon le relachement sur le bouton la rouvrirait immediatement)."""
        w = evt.widget
        while w is not None:
            if w is self._fenetre or w is self.bouton:
                return
            w = getattr(w, "master", None)
        self._fermer()

    # ------------------------------------------------- Etape 31 : clavier

    def _survoler(self):
        """Bordure autour de l'entrée du curseur + défilement si elle est
        hors de la vue."""
        n = len(self._valeurs)
        if not n:
            return
        can = self._liste._parent_canvas
        for i, b in enumerate(self._boutons):
            actif = i == self._curseur
            b.configure(border_width=2 if actif else 0)
            if actif:
                b.configure(border_color="#d76b2f")  # lisible clair/sombre
                d, f = can.yview()
                if self._curseur / n < d:
                    can.yview_moveto(self._curseur / n)
                elif (self._curseur + 1) / n > f:
                    can.yview_moveto((self._curseur + 1) / n - (f - d))

    def _touche_haut(self, evt):
        if self._valeurs:
            self._curseur = max(0, self._curseur - 1)
            self._survoler()
        return "break"

    def _touche_bas(self, evt):
        if self._valeurs:
            self._curseur = min(len(self._valeurs) - 1, self._curseur + 1)
            self._survoler()
        return "break"

    def _touche_entrer(self, evt):
        if self._valeurs:
            self._choisir(self._valeurs[self._curseur])
        return "break"

    def _touche_echap(self, evt):
        self._fermer()
        return "break"

    def _fermer(self):
        if self._fenetre is None:
            return
        self._fenetre.unbind_all("<Button-1>")
        for seq in self._TOUCHES:
            self._fenetre.unbind_all(seq)
        self._fenetre.destroy()
        self._fenetre = None
        global _menus_ouverts
        _menus_ouverts -= 1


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