# -*- coding: utf-8 -*-
"""Tests etape 26 : série cohérente par LLM (sans UI réelle ni GPU).

Le double HTTP _Serveur est réutilisé depuis test_llm_local (même
mécanisme : mini serveur 127.0.0.1 stdlib). Les tests d'UI doublent
threading.Thread et les widgets (SimpleNamespace), comme test_ui.py."""

import json
import queue
import threading
from types import SimpleNamespace

import pytest

from tests.test_llm_local import _Serveur


def _chat(content):
    return {"/api/chat": (200, {"message": {"content": content}})}


# ------------------------------------------------- llm_local : generer_serie

def test_generer_serie_json_valide():
    """JSON strict valide : le dictionnaire {"sujet", "prompts"} est rendu
    tel quel ; le system prompt est SYSTEME_SERIE, l'idée et le N transmis."""
    import llm_local

    serie = {"sujet": "un robot jardinier",
             "prompts": ["un robot jardinier au lever du soleil",
                         "un robot jardinier la nuit sous la pluie"]}
    with _Serveur(_chat(json.dumps(serie))) as s:
        r = llm_local.generer_serie(s.url, "m", "mon idée", 2, timeout=5)
    assert r == serie
    corps = s.corps_recus[0]
    assert corps["messages"][0]["content"] == llm_local.SYSTEME_SERIE
    assert "mon idée" in corps["messages"][1]["content"]
    assert "N: 2" in corps["messages"][1]["content"]


def test_generer_serie_fence_toleree():
    """Dérive de format courante tolérée : objet JSON dans des clotures de
    code (même tolérance que _parser_note)."""
    import llm_local

    brut = '```json\n{"sujet": "s", "prompts": ["a", "b"]}\n```'
    with _Serveur(_chat(brut)) as s:
        r = llm_local.generer_serie(s.url, "m", "idée", 2, timeout=5)
    assert r["prompts"] == ["a", "b"]


def test_generer_serie_mauvais_nombre_erreur():
    """Le modèle doit rendre EXACTEMENT k prompts : un de moins -> LlmError
    (jamais une série tronquée ajoutée à la file)."""
    import llm_local

    with _Serveur(_chat('{"sujet": "s", "prompts": ["a"]}')) as s:
        with pytest.raises(llm_local.LlmError):
            llm_local.generer_serie(s.url, "m", "idée", 2, timeout=5)


def test_generer_serie_sujet_vide_erreur():
    import llm_local

    with _Serveur(_chat('{"sujet": "   ", "prompts": ["a", "b"]}')) as s:
        with pytest.raises(llm_local.LlmError):
            llm_local.generer_serie(s.url, "m", "idée", 2, timeout=5)


def test_generer_serie_sans_json_erreur():
    import llm_local

    with _Serveur(_chat("pas de json ici")) as s:
        with pytest.raises(llm_local.LlmError):
            llm_local.generer_serie(s.url, "m", "idée", 2, timeout=5)


# ------------------------------------------- ui_prompteur : thread « Série »

def _faux_app_thread():
    app = SimpleNamespace()
    app.file = queue.Queue()
    app._annulation_llm = threading.Event()
    return app


def test_thread_serie_poste_llm_serie(monkeypatch):
    """Succès : le thread poste (« llm_serie », série) sur la file, sans
    lire de widget (l'instantané vient de _demarrer_serie)."""
    import llm_local
    import ui_prompteur

    app = _faux_app_thread()
    attendu = {"sujet": "un robot", "prompts": ["a", "b"]}
    monkeypatch.setattr(llm_local, "resoudre_serveur",
                        lambda s, timeout=3: "http://x")
    monkeypatch.setattr(llm_local, "generer_serie",
                        lambda url, m, idee, k, annulation=None: attendu)

    ui_prompteur.PrompteurMixin._thread_serie(app, "idée", 2, "m")

    assert app.file.get() == ("llm_serie", attendu)


def test_thread_serie_erreur_poste_llm_erreur(monkeypatch):
    import llm_local
    import ui_prompteur

    app = _faux_app_thread()

    def boom(url, m, idee, k, annulation=None):
        raise llm_local.LlmError("serveur mort")

    monkeypatch.setattr(llm_local, "resoudre_serveur",
                        lambda s, timeout=3: "http://x")
    monkeypatch.setattr(llm_local, "generer_serie", boom)

    ui_prompteur.PrompteurMixin._thread_serie(app, "idée", 2, "m")

    assert app.file.get() == ("llm_erreur", "serveur mort")


# --------------------------------- ui_prompteur : gardes de _demarrer_serie

def _app_serie(monkeypatch, idee="un robot jardinier", occupe=False,
               llm_occupe=False):
    """Faux self pour _demarrer_serie ; Thread doublé (aucun vrai thread,
    aucun appel réseau possible), comme _faux_app_llm_occupe de test_ui.py."""
    import ui

    lances = []

    class _FauxThread:
        def __init__(self, target=None, args=(), daemon=None):
            lances.append(args)

        def start(self):
            pass

    monkeypatch.setattr(ui.threading, "Thread", _FauxThread)
    statuts = []
    app = SimpleNamespace(
        _occupe=occupe, _llm_occupe=llm_occupe, _reglages={},
        _statut=statuts.append,
        _annulation_llm=threading.Event(),
        _etat_boutons=lambda *a: None,
        champ_idee_serie=SimpleNamespace(get=lambda: idee),
        curseur_k_serie=SimpleNamespace(get=lambda: 4.0),
        bouton_serie=SimpleNamespace(configure=lambda **k: None),
        option_modele_llm=SimpleNamespace(get=lambda: "m1"),
        _thread_serie=lambda *a: None,
    )
    return app, lances, statuts


def test_demarrer_serie_garde_occupe(monkeypatch):
    """Génération OU autre opération LLM en cours : refus par statut, aucun
    thread (même état occupé partagé que le reste du prompteur)."""
    import ui

    for kwargs in ({"occupe": True}, {"llm_occupe": True}):
        app, lances, statuts = _app_serie(monkeypatch, **kwargs)
        ui.Application._demarrer_serie(app)
        assert lances == [], kwargs
        assert statuts, kwargs


def test_demarrer_serie_idee_vide_refus(monkeypatch):
    import ui

    app, lances, statuts = _app_serie(monkeypatch, idee="  ")
    ui.Application._demarrer_serie(app)
    assert lances == []
    assert statuts


def test_demarrer_serie_ok_lance(monkeypatch):
    """Départ réussi : pose l'état occupé, coupe bouton_generer
    (_etat_boutons(True)) et lance UN thread avec l'instantané (idée, k)."""
    import ui

    app, lances, _ = _app_serie(monkeypatch)
    etats = []
    app._etat_boutons = lambda occupe: etats.append(occupe)

    ui.Application._demarrer_serie(app)

    assert len(lances) == 1
    assert lances[0][0] == "un robot jardinier" and lances[0][1] == 4
    assert app._llm_occupe is True
    assert etats == [True]


# --------------------- ui_prompteur : « Ajouter à la file » depuis l'aperçu

def _app_file(monkeypatch, seed_commune=False, seed_texte="-1"):
    import file_travaux

    monkeypatch.setattr(file_travaux, "sauver", lambda f, chemin=None: "")
    return SimpleNamespace(
        _collecter_reglages=lambda: {"prompt": "x", "seed": 7,
                                     "nombre_images": 2},
        _file_travaux=[],
        case_seed_commune_serie=SimpleNamespace(get=lambda: seed_commune),
        champ_seed=SimpleNamespace(get=lambda: seed_texte),
        _rafraichir_file_travaux=lambda: None,
        _statut=lambda m: None,
    )


def test_ajouter_serie_a_la_file_un_travail_par_prompt(monkeypatch):
    """Sans seed commune : un travail par prompt, base courante conservée,
    seed -1 (aléatoire) sur chacun."""
    import ui_prompteur

    app = _app_file(monkeypatch)
    ui_prompteur.PrompteurMixin._ajouter_serie_a_la_file(
        app, {"sujet": "s", "prompts": ["a", "b", "c"]})

    assert len(app._file_travaux) == 3
    assert [t["reglages"]["prompt"] for t in app._file_travaux] \
        == ["a", "b", "c"]
    assert all(t["reglages"]["seed"] == -1 for t in app._file_travaux)
    assert all(t["reglages"]["nombre_images"] == 2
               for t in app._file_travaux)


def test_ajouter_serie_seed_commune(monkeypatch):
    """Seed commune cochée : TOUS les travaux partagent la seed du champ
    (option « seed commune » du plan)."""
    import ui_prompteur

    app = _app_file(monkeypatch, seed_commune=True, seed_texte="42")
    ui_prompteur.PrompteurMixin._ajouter_serie_a_la_file(
        app, {"sujet": "s", "prompts": ["a", "b"]})

    assert [t["reglages"]["seed"] for t in app._file_travaux] == [42, 42]


def test_ajouter_serie_seed_commune_invalide_erreur(monkeypatch):
    """Champ seed invalide avec la case cochée : repli -1 (aléatoire),
    jamais de crash ni de travail sans seed."""
    import ui_prompteur

    app = _app_file(monkeypatch, seed_commune=True, seed_texte="bidon")
    ui_prompteur.PrompteurMixin._ajouter_serie_a_la_file(
        app, {"sujet": "s", "prompts": ["a"]})

    assert app._file_travaux[0]["reglages"]["seed"] == -1


# ------------------------------------------------------- ui.py : dispatch

def test_dispatch_llm_serie_finuit_puis_apercu():
    """Le message terminal llm_serie relâche l'état occupé (_fin_llm) puis
    ouvre l'aperçu de la série, comme llm_resultat."""
    import ui

    appels = []
    app = SimpleNamespace(
        _fin_llm=lambda: appels.append("fin"),
        _afficher_apercu_serie=lambda s: appels.append(("apercu", s)),
        _statut=lambda m: appels.append("statut"),
    )
    serie = {"sujet": "s", "prompts": ["a"]}

    ui.Application._traiter_element(app, ("llm_serie", serie), None)

    assert appels[0] == "fin"
    assert appels[1] == ("apercu", serie)