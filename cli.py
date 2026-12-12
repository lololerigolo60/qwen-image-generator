#!/usr/bin/env python3
"""Etape 27 : CLI headless.

Usage :
    python cli.py --prompt "un chat" [--steps N] [--res CLE] [--n N]
                  [--out DOSSIER]
    python cli.py --file file_travaux.json

Reutilise `configuration` (reglages valides, nom_fichier) et `file_travaux`
(mode --file) ; le moteur n'est importe QU'a l'interieur des fonctions :
`import cli` ne charge ni Tk ni torch (critere du plan, teste en
sous-processus dans tests/test_cli.py).

Codes de sortie : 0 succes ; 1 erreur (prompt vide, fichier absent, modele
absent...) ; 2 OOM (moteur.MemoireSaturee) ; 3 annulation
(moteur.GenerationAnnulee ou Ctrl+C).

--file : chaque travail du JSON est genere a la suite, sur le meme moteur
(rechargement si doit_recharger) ; le premier echec arrete tout (code
associe). Les etats du fichier ne sont pas modifies : la file reste
possedee par l'application.
"""
import argparse
import os
import sys
from datetime import datetime

import configuration
import file_travaux

CODE_OK, CODE_ERREUR, CODE_OOM, CODE_ANNULE = 0, 1, 2, 3


def _parser():
    p = argparse.ArgumentParser(
        description="Generateur d'images en ligne de commande (headless).")
    p.add_argument("--prompt", help="prompt de generation")
    p.add_argument("--steps", type=int, help="nombre d'etapes (1-100)")
    p.add_argument("--res", metavar="CLE",
                   help="cle de resolution (ex. 1:1, 4:3, 16:9)")
    p.add_argument("--n", type=int, help="nombre d'images (1-8)")
    p.add_argument("--out", metavar="DOSSIER", help="dossier de sortie")
    p.add_argument("--file", metavar="JSON",
                   help="fichier de travaux (format file_travaux.json)")
    return p


def _construire_reglages(argv, base):
    """Applique les surcharges CLI sur la base (config enregistree) puis
    valide (configuration.valider recalcule largeur/hauteur depuis la
    resolution ; une cle inconnue leve ValueError)."""
    args = _parser().parse_args(argv)
    r = dict(base)
    if args.prompt is not None:
        r["prompt"] = args.prompt
    if args.steps is not None:
        r["steps"] = args.steps
    if args.res is not None:
        # valider() retombe SILENCIEUSEMENT sur la resolution par defaut si la
        # cle est inconnue : au CLI (borne de confiance), on leve plutot une
        # erreur explicite listant les cles acceptees.
        configuration.resoudre_resolution(args.res)
        r["resolution"] = args.res
    if args.n is not None:
        r["nombre_images"] = args.n
    if args.out is not None:
        r["dossier_sortie"] = args.out
    return configuration.valider(r)


def _sauver(resultat, reglages):
    """Ecrit les PNG (nom issu de configuration.nom_fichier, comme l'UI) et
    affiche chemin + seed REELLE par image.

    ponytail: CLI headless = PNG seuls (pas de PngInfo, pas de .json later,
    pas d'index historique) ; ajouter le litteral _sauver_images de l'UI si
    la sortie CLI doit etre relue par la galerie.
    """
    dossier = reglages["dossier_sortie"]
    horodatage = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if reglages.get("sous_dossier_par_jour"):
        dossier = os.path.join(dossier, horodatage[:10])
    os.makedirs(dossier, exist_ok=True)
    chemins = []
    for i, image in enumerate(resultat.images):
        nom = configuration.nom_fichier(
            reglages.get("nom_modele", configuration.DEFAUTS["nom_modele"]),
            horodatage, resultat.seeds[i], reglages["prompt"])
        chemin = os.path.join(dossier, nom + ".png")
        compteur = 2
        while os.path.exists(chemin):  # meme seed regenerree : ne pas ecraser
            chemin = os.path.join(dossier, f"{nom}_{compteur}.png")
            compteur += 1
        image.save(chemin, format="PNG")
        print(f"{chemin}  seed={resultat.seeds[i]}")
        chemins.append(chemin)
    return chemins


def _generer_et_sauver(moteur_, reglages):
    resultat = moteur_.generer(
        prompt=reglages["prompt"], prompt_negatif=reglages["prompt_negatif"],
        largeur=reglages["largeur"], hauteur=reglages["hauteur"],
        steps=reglages["steps"], cfg=reglages["cfg"], seed=reglages["seed"],
        nombre_images=reglages["nombre_images"],
        scheduler_nom=reglages.get("scheduler", "euler"),
        shift=reglages.get("shift", 0.0),
        seed_par_image=bool(reglages.get("seed_par_image", False)),
        fond_transparent=bool(reglages.get("fond_transparent", False)))
    return _sauver(resultat, reglages)


def _un(argv):
    """Mode simple : un travail depuis la config enregistree + surcharges."""
    import moteur  # import paresseux : voir docstring du module
    r = _construire_reglages(argv, configuration.charger())
    if not str(r.get("prompt", "")).strip():
        print("Aucun prompt : utilisez --prompt (ou --file).", file=sys.stderr)
        return CODE_ERREUR
    print("Chargement du modèle…")
    m = moteur.Moteur(r)
    m.charger(r)
    _generer_et_sauver(m, r)
    return CODE_OK


def _fichier(chemin):
    """Mode --file : chaque travail du JSON, meme moteur, premier echec = stop."""
    import moteur
    travaux = file_travaux.charger(chemin)
    if not travaux:
        print(f"Aucun travail dans {chemin!r}.", file=sys.stderr)
        return CODE_ERREUR
    m = None
    for i, t in enumerate(travaux, 1):
        r = configuration.valider(t.get("reglages") or {})
        print(f"[{i}/{len(travaux)}] {str(r.get('prompt', ''))[:70]}")
        if m is None:
            m = moteur.Moteur(r)
        if not m.est_charge():
            m.charger(r)
        elif m.doit_recharger(r):
            m.liberer()
            m.charger(r)
        _generer_et_sauver(m, r)
    return CODE_OK


def _code_pour(exc):
    import moteur
    if isinstance(exc, moteur.MemoireSaturee):
        print(f"OOM : {exc}", file=sys.stderr)
        return CODE_OOM
    if isinstance(exc, moteur.GenerationAnnulee):
        print("Generation annulee.", file=sys.stderr)
        return CODE_ANNULE
    print(f"Echec : {exc}", file=sys.stderr)
    return CODE_ERREUR


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    try:
        if args.file:
            return _fichier(args.file)
        return _un(argv)
    except KeyboardInterrupt:
        print("Annule (Ctrl+C).", file=sys.stderr)
        return CODE_ANNULE
    except Exception as exc:  # moteur.* (OOM, annulation) et inattendues
        return _code_pour(exc)


if __name__ == "__main__":
    sys.exit(main())