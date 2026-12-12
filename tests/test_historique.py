# Tests T1.1 : module historique (index JSON Lines, miniatures .thumb.jpg,
# corbeille, reconstruction depuis PNG+JSON). Sans customtkinter ni torch ;
# tout dans tmp_path.

import json
import os

from PIL import Image
from PIL.PngImagePlugin import PngInfo

import historique

# Metadonnees au format ecrit par ui.py::_sauver_images (T0.5).
META = {"prompt": "un chat", "prompt_negatif": "", "seed_demandee": -1,
        "seed_aleatoire": True, "steps": 40, "cfg": 1.0, "largeur": 1024,
        "hauteur": 1024, "nombre_images": 1, "modele_id": "Qwen/Qwen-Image-2.1",
        "date": "2026-12-07T12:00:00", "generation_secondes": 12.5, "seed": 42}


def _ecrire_png(chemin, meta=None, couleur=(200, 30, 30, 255), taille=(8, 8)):
    """Cree un vrai PNG RGBA avec chunks tEXt (comme _sauver_images)."""
    im = Image.new("RGBA", taille, couleur)
    infos = PngInfo()
    for cle, val in (meta or {}).items():
        infos.add_text(cle, str(val))
    im.save(chemin, format="PNG", pnginfo=infos)
    return str(chemin)


def _ecrire_lateral(chemin, meta):
    with open(chemin + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def _lignes_index(dossier):
    with open(os.path.join(str(dossier), "index.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def test_ajouter_cree_index_et_miniature(tmp_path):
    """ajouter() : une ligne JSON (chemin, reglages, seed, favori, tags) et
    une miniature .thumb.jpg creee a cote (~256 px max)."""
    png = _ecrire_png(tmp_path / "a.png", META)
    h = historique.Historique(str(tmp_path))

    e = h.ajouter({"chemin": png, "reglages": dict(META), "seed": 42,
                   "duree_s": 12.5, "date": "2026-12-07T12:00:00"})

    lignes = _lignes_index(tmp_path)
    assert len(lignes) == 1
    entree = lignes[0]
    assert entree["chemin"] == png
    assert entree["reglages"]["prompt"] == "un chat"
    assert entree["seed"] == 42
    assert entree["favori"] is False
    assert entree["tags"] == []
    mini = entree["miniature"]
    assert mini and os.path.isfile(mini)
    with Image.open(mini) as im:
        assert 0 < max(im.size) <= 256


def test_lister_tri_et_filtres(tmp_path):
    """lister() : tri par date (desc/asc) + filtres texte (prompt) et favoris."""
    ancien = _ecrire_png(tmp_path / "b.png", META, couleur=(10, 20, 30, 255))
    recent = _ecrire_png(tmp_path / "c.png", META, couleur=(40, 50, 60, 255))
    h = historique.Historique(str(tmp_path))
    h.ajouter({"chemin": ancien, "reglages": {"prompt": "un chat"},
               "date": "2026-12-01T10:00:00"})
    h.ajouter({"chemin": recent, "reglages": {"prompt": "un chien"},
               "date": "2026-12-05T10:00:00"})
    h.basculer_favori(recent)

    assert [os.path.basename(e["chemin"]) for e in h.lister()] == ["c.png", "b.png"]
    assert [os.path.basename(e["chemin"]) for e in h.lister(ordre="asc")] == ["b.png", "c.png"]
    assert [os.path.basename(e["chemin"]) for e in h.lister(texte="chat")] == ["b.png"]
    assert [os.path.basename(e["chemin"]) for e in h.lister(favoris=True)] == ["c.png"]


def test_basculer_favori_persiste(tmp_path):
    """basculer_favori() : bascule, puis l'etat est relu par une nouvelle
    instance (l'index est persistent, pas en memoire)."""
    png = _ecrire_png(tmp_path / "a.png", META)
    h = historique.Historique(str(tmp_path))
    h.ajouter({"chemin": png, "reglages": {}})

    assert h.basculer_favori(png) is True
    assert historique.Historique(str(tmp_path)).lister()[0]["favori"] is True
    assert h.basculer_favori(png) is False
    assert historique.Historique(str(tmp_path)).lister()[0]["favori"] is False


def test_supprimer_vers_corbeille(tmp_path):
    """supprimer(corbeille=True) : PNG + .json + miniature partent dans
    _corbeille/ (send2trash absent ici), l'entree quitte l'index.
    corbeille=False : suppression directe."""
    a = _ecrire_png(tmp_path / "a.png", META)
    _ecrire_lateral(a, META)
    b = _ecrire_png(tmp_path / "b.png", META)
    h = historique.Historique(str(tmp_path))
    h.ajouter({"chemin": a, "reglages": dict(META)})
    h.ajouter({"chemin": b, "reglages": dict(META)})

    h.supprimer(a)  # corbeille=True par defaut

    assert not os.path.exists(a)
    assert not os.path.exists(a + ".json")
    assert os.path.isfile(os.path.join(str(tmp_path), "_corbeille", "a.png"))
    assert [os.path.basename(e["chemin"]) for e in h.lister()] == ["b.png"]

    h.supprimer(b, corbeille=False)
    assert not os.path.exists(b)
    assert h.lister() == []


def test_reconstruire_depuis_png_et_json(tmp_path):
    """reconstruire() : index absent -> reconstruit depuis les PNG ; le .json
    lateral prime sur les chunks tEXt ; les valeurs tEXt (chaines) sont
    reconverties en types natifs."""
    a = _ecrire_png(tmp_path / "a.png", META)  # tEXt seul
    meta_b = dict(META, prompt="un chien", seed=7)
    b = _ecrire_png(tmp_path / "b.png", dict(META, prompt="tEXt ignore"))
    _ecrire_lateral(b, meta_b)

    h = historique.Historique(str(tmp_path))
    entrees = h.reconstruire()

    assert len(entrees) == 2
    par_nom = {os.path.basename(e["chemin"]): e for e in entrees}
    assert par_nom["a.png"]["reglages"]["prompt"] == "un chat"
    assert par_nom["a.png"]["seed"] == 42          # "42" tEXt -> int
    assert par_nom["a.png"]["reglages"]["seed_aleatoire"] is True
    assert par_nom["a.png"]["favori"] is False
    assert par_nom["b.png"]["reglages"]["prompt"] == "un chien"  # .json lateral
    assert os.path.isfile(os.path.join(str(tmp_path), "index.jsonl"))


def test_ajouter_reconstruit_index_absent(tmp_path):
    """Premier lancement : l'index n'existe pas encore mais des PNG d'une
    session precedente sont sur le disque ; ajouter() ne doit pas les faire
    disparaitre de la galerie (reconstruction avant append)."""
    _ecrire_png(tmp_path / "vieux.png", META)
    nouveau = _ecrire_png(tmp_path / "neuf.png", META)
    h = historique.Historique(str(tmp_path))
    h.ajouter({"chemin": nouveau, "reglages": {}})
    noms = sorted(os.path.basename(e["chemin"]) for e in h.lister())
    assert noms == ["neuf.png", "vieux.png"]


def test_reconstruire_recursive_ignore_corbeille(tmp_path):
    """T1.4 : les PNG de sous-dossiers journaliers sont indexes par
    l'historique de la racine ; les fichiers de _corbeille/ (images
    supprimees) ne sont PAS re-indexes."""
    _ecrire_png(tmp_path / "racine.png", META)
    sous = tmp_path / "2026-12-07"
    sous.mkdir()
    _ecrire_png(sous / "dans_sous_dossier.png", META)
    corbeille = tmp_path / "_corbeille"
    corbeille.mkdir()
    _ecrire_png(corbeille / "supprime.png", META)

    h = historique.Historique(str(tmp_path))
    noms = sorted(os.path.basename(e["chemin"]) for e in h.reconstruire())
    assert noms == ["dans_sous_dossier.png", "racine.png"]


def test_index_corrompu_reconstruit_sans_exception(tmp_path):
    """Un index.jsonl illisible ne fait jamais planter lister() : il est
    reconstruit depuis les PNG presents."""
    _ecrire_png(tmp_path / "a.png", META)
    (tmp_path / "index.jsonl").write_bytes(b"{pas du json\xfe\xff")

    h = historique.Historique(str(tmp_path))
    entrees = h.lister()

    assert len(entrees) == 1
    assert entrees[0]["reglages"]["prompt"] == "un chat"


# -- T2.6 : table de durée moyenne pour l'ETA ------------------------------

def test_duree_moyenne_cible_resolution_steps_offload():
    """La moyenne ne combine que les entrées du MÊME (résolution, steps,
    offload) ; aucune correspondance -> 0.0 (l'UI affichera « inconnue »)."""
    entrees = [
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 20,
                      "offload": "cpu"}, "duree_s": 10.0},
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 20,
                      "offload": "cpu"}, "duree_s": 20.0},
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 30,
                      "offload": "cpu"}, "duree_s": 99.0},
        {"reglages": {"largeur": 512, "hauteur": 512, "steps": 20,
                      "offload": "sequentiel"}, "duree_s": 5.0},
    ]
    assert historique.duree_moyenne(entrees, 1024, 1024, 20, "cpu") == 15.0
    assert historique.duree_moyenne(entrees, 1024, 1024, 20, "sequentiel") == 0.0
    assert historique.duree_moyenne(entrees, 2048, 2048, 20, "cpu") == 0.0


def test_duree_moyenne_repli_generation_secondes_et_ignorance_des_zeros():
    """Entrées reconstruites depuis les chunks tEXt : valeurs en chaînes,
    durée dans reglages.generation_secondes ; duree_s <= 0 est ignorée."""
    entrees = [
        {"reglages": {"largeur": "1024", "hauteur": "1024", "steps": "20",
                      "offload": "cpu", "generation_secondes": 30.0}},
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 20,
                      "offload": "cpu"}, "duree_s": 0.0},
    ]
    assert historique.duree_moyenne(entrees, 1024, 1024, 20, "cpu") == 30.0


def test_duree_moyenne_ramenee_par_image():
    """Revue finale (Important) : duree_s couvre l'APPEL ENTIER (toutes les
    images) ; la moyenne doit être ramenée au niveau PAR IMAGE (divisée par
    reglages.nombre_images), sinon l'UI la re-multiplie dans _estimer_travail
    et toutes les ETA deviennent N fois trop élevées. Absent/invalide/<=0
    compte pour 1 image."""
    entrees = [
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 20,
                      "offload": "cpu", "nombre_images": 4}, "duree_s": 40.0},
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 20,
                      "offload": "cpu"}, "duree_s": 10.0},
        {"reglages": {"largeur": 1024, "hauteur": 1024, "steps": 20,
                      "offload": "cpu", "nombre_images": 0}, "duree_s": 10.0},
    ]
    # (40/4 + 10/1 + 10/1) / 3 = 10.0 (au lieu de 20.0 sans la division).
    assert historique.duree_moyenne(entrees, 1024, 1024, 20, "cpu") == 10.0


# -- Etape 32 : tags (migration douce, filtre, definir_tags) --------------

def _ecrire_index_brut(dossier, lignes):
    with open(os.path.join(str(dossier), "index.jsonl"), "w", encoding="utf-8") as f:
        for l in lignes:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")


def test_migration_douce_anciennes_lignes(tmp_path):
    """Anciennes lignes (cle tags absente, mauvais type, elements sales) :
    normalisees en LECTURE sans reecriter le fichier (migration douce) ; la
    prochaine ecriture habituelle grave les formes propres."""
    # chemins ABSOLUS : _normaliser() compare des chemins absolus.
    _ecrire_index_brut(tmp_path, [
        {"chemin": str(tmp_path / "a.png"), "date": "2026-12-01T10:00:00"},
        {"chemin": str(tmp_path / "b.png"), "date": "2026-12-02T10:00:00",
         "tags": "chat"},                                             # chaine
        {"chemin": str(tmp_path / "c.png"), "date": "2026-12-03T10:00:00",
         "tags": [" x ", "x", "", 5]},                                # elements sales
    ])
    h = historique.Historique(str(tmp_path))
    par = {os.path.basename(e["chemin"]): e for e in h.lister()}
    assert par["a.png"]["tags"] == []
    assert par["b.png"]["tags"] == []
    assert par["c.png"]["tags"] == ["x", "5"]  # 5 converti, doublon vide
    # lecture seule : le fichier brut n'est pas reecrit (migration douce)
    brut = (tmp_path / "index.jsonl").read_text(encoding="utf-8")
    assert '"tags": "chat"' in brut
    # une ecriture ultérieure (ici un favori) grave les formes normalisees
    h.basculer_favori(str(tmp_path / "a.png"))
    assert [e["tags"] for e in _lignes_index(tmp_path)] == [[], [], ["x", "5"]]


def test_lister_filtre_tag(tmp_path):
    """lister(tag=...) : correspondance exacte, insensible a la casse ;
    filtre vide = pas de filtre."""
    h = historique.Historique(str(tmp_path))
    a = _ecrire_png(tmp_path / "a.png", META)
    b = _ecrire_png(tmp_path / "b.png", META, couleur=(1, 2, 3, 255))
    h.ajouter({"chemin": a, "reglages": {}, "tags": ["chat", "animal"],
               "date": "2026-12-01T10:00:00"})
    h.ajouter({"chemin": b, "reglages": {}, "tags": ["chien"],
               "date": "2026-12-02T10:00:00"})
    assert [os.path.basename(e["chemin"])
            for e in h.lister(tag="Chat")] == ["a.png"]
    assert [os.path.basename(e["chemin"])
            for e in h.lister(tag="")] == ["b.png", "a.png"]


def test_definir_tags(tmp_path):
    """definir_tags() : fixe (et normalise) les tags d'une entree, persistes
    ; chemin inconnu de l'index -> None."""
    png = _ecrire_png(tmp_path / "a.png", META)
    h = historique.Historique(str(tmp_path))
    h.ajouter({"chemin": png, "reglages": {}})

    assert h.definir_tags(png, [" chat ", "chat", "", "animal"]) == ["chat", "animal"]
    assert historique.Historique(str(tmp_path)).lister()[0]["tags"] == ["chat", "animal"]
    assert h.definir_tags(png, []) == []  # remise a zero
    assert h.definir_tags(str(tmp_path / "inconnu.png"), ["x"]) is None