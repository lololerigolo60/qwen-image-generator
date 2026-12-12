# -*- coding: utf-8 -*-
"""Etape 22 « Meilleur de N » (PLAN_CHRONOLOGIQUE.md) : générer N images,
garder les k mieux notées par le juge vision (llm_local.noter_image, étape
21), MARQUER les autres dans le .json latéral — jamais supprimées. Le juge
tourne après la génération, dans le thread worker : LLM et moteur ne
tournent jamais en même temps, la VRAM du LLM est déchargée à la fin.

Le juge est doublé (aucune génération ni inférence réelle, règle du plan) ;
les images sont de faux PNG + .json latéral comme ceux écrits par
_sauver_images."""
import json
import os
import queue
import threading
from types import SimpleNamespace

import pytest

import llm_local
import ui


class _FauxApp:
    """Ce que _meilleur_de_n touche : la file de messages et l'événement
    d'annulation (Application réel fourni par les autres tests)."""

    def __init__(self):
        self.file = queue.Queue()
        self._evenement_annule = threading.Event()

    def statuts(self):
        return [e[1] for e in list(self.file.queue) if e and e[0] == "statut"]


def _images(tmp_path, n):
    """n faux PNG avec .json latéral (format écrit par _sauver_images)."""
    chemins = []
    for i in range(n):
        chemin = str(tmp_path / f"img{i}.png")
        with open(chemin, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\nfaux-contenu")
        with open(chemin + ".json", "w", encoding="utf-8") as f:
            json.dump({"prompt": "un chat", "seed": i}, f)
        chemins.append(chemin)
    return chemins


def _notes(chemins):
    out = []
    for c in chemins:
        with open(c + ".json", encoding="utf-8") as f:
            out.append(json.load(f).get("note"))
    return out


@pytest.fixture
def juge(monkeypatch):
    """Juge fictif : scores préchargés (un par appel), erreur optionnelle à
    partir du rang `erreurs_apres` ; note les déchargements de VRAM."""
    etat = SimpleNamespace(scores=[], appels=[], url="http://llm.local",
                           erreurs_apres=None, liberees=[], modeles=[])

    def noter(image, prompt, url=None, timeout=llm_local.DELAI_CHAT,
              annulation=None, modele=""):
        etat.appels.append(image)
        etat.modeles.append(modele)
        if (etat.erreurs_apres is not None
                and len(etat.appels) > etat.erreurs_apres):
            raise llm_local.LlmError("panne du juge")
        return etat.scores.pop(0)

    monkeypatch.setattr(llm_local, "noter_image", noter)
    monkeypatch.setattr(llm_local, "resoudre_serveur", lambda *a, **k: etat.url)
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url, timeout=llm_local.DELAI_LISTE:
                        etat.liberees.append(url))
    return etat


def test_garder_k_zero_ou_absent_aucun_appel(tmp_path, juge):
    chemins = _images(tmp_path, 3)
    app = _FauxApp()
    ui.Application._meilleur_de_n(app, chemins, {"prompt": "p", "garder_k": 0})
    ui.Application._meilleur_de_n(app, chemins, {"prompt": "p"})  # clé absente
    assert juge.appels == []
    assert juge.liberees == []  # pas de LLM : rien à décharger
    assert all(n is None for n in _notes(chemins))


def test_k_superieur_ou_egal_a_n_aucun_appel(tmp_path, juge):
    chemins = _images(tmp_path, 3)
    ui.Application._meilleur_de_n(_FauxApp(), chemins,
                                  {"prompt": "p", "garder_k": 3})
    assert juge.appels == []
    assert all(n is None for n in _notes(chemins))


def test_top_k_garde_les_autres_marques_rien_supprime(tmp_path, juge):
    juge.scores = [{"score": 3.0, "remarques": ""},
                   {"score": 9.0, "remarques": "net"},
                   {"score": 5.0, "remarques": ""},
                   {"score": 7.0, "remarques": "belle lumière"}]
    chemins = _images(tmp_path, 4)
    app = _FauxApp()
    ui.Application._meilleur_de_n(app, chemins,
                                  {"prompt": "un chat", "garder_k": 2})
    assert juge.appels == chemins  # chaque image notée, dans l'ordre
    notes = _notes(chemins)
    assert [n["gardee"] for n in notes] == [False, True, False, True]
    assert notes[1]["score"] == 9.0 and notes[1]["remarques"] == "net"
    assert all(os.path.isfile(c) for c in chemins)  # jamais supprimées
    with open(chemins[0] + ".json", encoding="utf-8") as f:
        assert json.load(f)["seed"] == 0  # méta existante conservée
    assert juge.liberees == ["http://llm.local"]  # VRAM déchargée une fois
    assert any("Meilleur de N" in s for s in app.statuts())


def test_egalite_de_scores_l_ordre_de_generation_garde(tmp_path, juge):
    juge.scores = [{"score": 5.0, "remarques": ""}] * 3
    chemins = _images(tmp_path, 3)
    ui.Application._meilleur_de_n(_FauxApp(), chemins,
                                  {"prompt": "p", "garder_k": 2})
    assert [n["gardee"] for n in _notes(chemins)] == [True, True, False]


def test_erreur_du_juge_aucune_image_marquee(tmp_path, juge):
    juge.scores = [{"score": 1.0, "remarques": ""}]
    juge.erreurs_apres = 0  # erreur dès le 1er appel
    chemins = _images(tmp_path, 3)
    app = _FauxApp()
    ui.Application._meilleur_de_n(app, chemins,
                                  {"prompt": "p", "garder_k": 2})
    assert all(n is None for n in _notes(chemins))
    assert any("juge indisponible" in s for s in app.statuts())
    assert juge.liberees == ["http://llm.local"]  # déchargée même en erreur


def test_serveur_llm_absent_aucun_marquage(tmp_path, monkeypatch):
    def absent(*a, **k):
        raise llm_local.LlmError("aucun serveur")
    monkeypatch.setattr(llm_local, "resoudre_serveur", absent)
    chemins = _images(tmp_path, 3)
    app = _FauxApp()
    ui.Application._meilleur_de_n(app, chemins, {"prompt": "p", "garder_k": 2})
    assert all(n is None for n in _notes(chemins))
    assert any("Meilleur de N" in s for s in app.statuts())  # saut explique


def test_annulation_arrete_le_notage_sans_marquer(tmp_path, monkeypatch):
    app = _FauxApp()
    chemins = _images(tmp_path, 3)
    etat = SimpleNamespace(liberees=[])

    def noter(image, prompt, url=None, timeout=llm_local.DELAI_CHAT,
              annulation=None, modele=""):
        app._evenement_annule.set()
        raise llm_local.LlmAnnulee("annulée")

    monkeypatch.setattr(llm_local, "noter_image", noter)
    monkeypatch.setattr(llm_local, "resoudre_serveur", lambda *a, **k: "u")
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url, timeout=llm_local.DELAI_LISTE:
                        etat.liberees.append(url))
    ui.Application._meilleur_de_n(app, chemins, {"prompt": "p", "garder_k": 2})
    assert all(n is None for n in _notes(chemins))
    assert etat.liberees == ["u"]  # LLM déchargé même annulé


def test_modele_des_parametres_atteint_le_juge(tmp_path, juge):
    """Bug 12/12/2026 : « meilleur de N » doit noter avec le modèle choisi
    dans les paramètres (r["llm_modele"]), pas la sélection mécanique."""
    juge.scores = [{"score": 5.0, "remarques": ""}] * 3
    chemins = _images(tmp_path, 3)
    ui.Application._meilleur_de_n(_FauxApp(), chemins,
                                  {"prompt": "p", "garder_k": 2,
                                   "llm_modele": "gemma4:31b"})
    assert juge.modeles == ["gemma4:31b"] * 3