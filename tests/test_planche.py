# -*- coding: utf-8 -*-
"""Etape 18 : planche contact. Export ZIP (stdlib zipfile) d'une selection
d'historique : PNG originaux + planche annotée (grille.assembler_grille) +
manifeste planche.json (prompt, seed, date). Analyses pures, tmp_path."""
import io
import json
import zipfile

import pytest
from PIL import Image

import planche


def _entree(chemin, prompt="un chat", seed=123):
    return {"chemin": str(chemin), "reglages": {"prompt": prompt},
            "seed": seed, "date": "2026-12-11T10:00:00"}


def test_exporter_planche_zip_complet(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.new("RGBA", (40, 30), "red").save(a)
    Image.new("RGBA", (30, 40), "blue").save(b)
    dest = tmp_path / "sortie.zip"
    planche.exporter_planche([_entree(a), _entree(b, "chien", 7)], str(dest))
    with zipfile.ZipFile(dest) as z:
        noms = z.namelist()
        assert "planche.png" in noms and "planche.json" in noms
        assert "a.png" in noms and "b.png" in noms
        man = json.loads(z.read("planche.json"))
        assert [m["prompt"] for m in man] == ["un chat", "chien"]
        assert [m["seed"] for m in man] == [123, 7]
        assert [m["fichier"] for m in man] == ["a.png", "b.png"]
        # la planche annotée est bien une planche (2 cellules de 256 px)
        with Image.open(io.BytesIO(z.read("planche.png"))) as pim:
            assert pim.size == (512, 276)


def test_exporter_planche_vide_erreur(tmp_path):
    with pytest.raises(ValueError):
        planche.exporter_planche([], str(tmp_path / "x.zip"))


def test_exporter_planche_collision_de_noms(tmp_path):
    # meme nom de fichier dans deux sous-dossiers journaliers : renommee
    # de facon deterministe, le manifeste reste coherent avec le ZIP.
    d1 = tmp_path / "j1"
    d2 = tmp_path / "j2"
    d1.mkdir()
    d2.mkdir()
    a = d1 / "x.png"
    b = d2 / "x.png"
    Image.new("RGB", (10, 10), "red").save(a)
    Image.new("RGB", (10, 10), "blue").save(b)
    dest = tmp_path / "c.zip"
    planche.exporter_planche([_entree(a), _entree(b)], str(dest))
    with zipfile.ZipFile(dest) as z:
        man = json.loads(z.read("planche.json"))
        assert man[0]["fichier"] != man[1]["fichier"]
        assert all(m["fichier"] in z.namelist() for m in man)