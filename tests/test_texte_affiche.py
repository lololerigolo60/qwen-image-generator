# -*- coding: utf-8 -*-
"""Etape 23 « Verifier le texte des affiches » (PLAN_CHRONOLOGIQUE.md) : le
juge vision relit le texte rendu, le compare au texte demande (guillemets du
prompt) et relance la generation avec UNE nouvelle seed au plus 2 fois si le
texte est incorrect. Le tout dans le thread worker, AVANT _sauver_images :
les lots echoues ne touchent jamais le disque.

Le juge est double (aucune generation ni infereence reelle, regle du plan) ;
les « images » sont des doubles avec .save() comme PIL.Image, le moteur un
compteur d'appels a generer."""
import queue
import secrets
import threading
from types import SimpleNamespace

import pytest

import llm_local
import ui_generation


class _FausseImage:
    """Ce que _phase_verif_texte touche d'une PIL.Image : .save(chemin)."""

    def save(self, chemin, format=None):
        with open(chemin, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\nfaux-contenu")


class _FauxMoteur:
    """Compte les appels a generer et journalise dans l'ordre reel."""

    def __init__(self, journal):
        self.journal = journal
        self.appels = []

    def generer(self, **kw):
        self.journal.append("generer")
        self.appels.append(kw.get("seed"))
        n = int(kw.get("nombre_images", 1))
        return SimpleNamespace(images=[_FausseImage() for _ in range(n)],
                               seeds=list(range(n)), duree_s=1.0,
                               seed_demandee=-1)


class _FauxApp(ui_generation.GenerationMixin):
    """Ce que _verifier_texte_et_relancer touche : la file de messages,
    l'evenement d'annulation et le moteur (seulement pour les relances)."""

    def __init__(self, moteur):
        self.file = queue.Queue()
        self._evenement_annule = threading.Event()
        self.moteur = moteur

    def statuts(self):
        return [e[1] for e in list(self.file.queue) if e and e[0] == "statut"]


@pytest.fixture
def verif(monkeypatch):
    """Juge fictif : conformites prechargees (une par appel), erreur
    optionnelle a partir du rang `erreurs_apres` ; journalise les
    verifications, dechargements VRAM et generations dans l'ordre reel."""
    etat = SimpleNamespace(conformes=[], appels=[], url="http://llm.local",
                           journal=[], liberees=[], erreurs_apres=None,
                           modeles=[])

    def verifier(image, cites, prompt="", url=None, timeout=llm_local.DELAI_CHAT,
                 annulation=None, modele=""):
        etat.journal.append("verif")
        etat.appels.append(image)
        etat.modeles.append(modele)
        if (etat.erreurs_apres is not None
                and len(etat.appels) > etat.erreurs_apres):
            raise llm_local.LlmError("panne du juge")
        return {"conforme": etat.conformes.pop(0), "texte_lu": "",
                "remarques": ""}

    def liberer(url, timeout=llm_local.DELAI_LISTE):
        etat.liberees.append(url)
        etat.journal.append("libere")
        return 0

    monkeypatch.setattr(llm_local, "verifier_texte_affiche", verifier)
    monkeypatch.setattr(llm_local, "resoudre_serveur", lambda *a, **k: etat.url)
    monkeypatch.setattr(llm_local, "liberer_memoire", liberer)
    return etat


def _reglages(prompt="affiche « Bonjour »", n=1, seed=123):
    return dict(prompt=prompt, prompt_negatif="", largeur=64, hauteur=64,
                steps=4, cfg=1.0, seed=seed, nombre_images=n)


def test_sans_citation_aucun_appel_juge(verif):
    """Pas de guillemets dans le prompt : aucun texte demande a verifier,
    aucun appel LLM, resultat renvoye tel quel."""
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)
    kw = _reglages(prompt="un chat noir", seed=-1)
    resultat = moteur.generer(**kw)
    assert ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw) is resultat
    # Seul le journal de la generation initiale : ni verification, ni LLM.
    assert verif.appels == [] and verif.journal == ["generer"]


def test_texte_conforme_aucune_relance(verif):
    """Le juge valide le texte : lot accepte, aucune regénération."""
    verif.conformes = [True]
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)
    kw = _reglages()
    resultat = moteur.generer(**kw)
    assert ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw) is resultat
    assert len(verif.appels) == 1
    assert moteur.appels == [123]  # pas de relance
    assert verif.liberees == ["http://llm.local"]  # VRAM rendue en finally
    assert any("conforme" in s for s in app.statuts())


def test_texte_incorrect_relance_2_fois_puis_arret(verif, monkeypatch):
    """Toujours incorrect : generation initiale + 2 relances AU MAX avec une
    nouvelle seed chacune, puis le dernier lot est conserve."""
    verif.conformes = [False] * 3
    semences = iter([777, 888])
    monkeypatch.setattr(secrets, "randbelow", lambda n: next(semences))
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)
    kw = _reglages()
    resultat = moteur.generer(**kw)
    final = ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw)
    assert moteur.appels == [123, 777, 888]  # 1 generation + 2 relances max
    assert final is not resultat  # le DERNIER lot est conserve
    assert len(verif.appels) == 3
    # La VRAM du LLM est dechargee AVANT chaque relance (moteur sans LLM en
    # parallele) et une derniere fois a la fin.
    assert verif.journal == ["generer", "verif", "libere", "generer",
                             "verif", "libere", "generer", "verif", "libere"]
    assert any("2 relances" in s for s in app.statuts())


def test_une_seule_image_conforme_suffit(verif):
    """Lot de N images : des qu'une image est conforme, le lot est accepte
    (arret anticipe, pas de relance)."""
    verif.conformes = [False, True, True]
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)
    kw = _reglages(n=3, seed=5)
    resultat = moteur.generer(**kw)
    assert ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw) is resultat
    assert len(verif.appels) == 2  # 2e image conforme : 3e jamais verifyee
    assert moteur.appels == [5]


def test_erreur_du_juge_lot_courant_conserve(verif):
    """Juge en panne : aucune relance, statut explicite, le lot courant part
    en sauvegarde."""
    verif.conformes = [False]
    verif.erreurs_apres = 0  # panne des le 1er appel
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)
    kw = _reglages()
    resultat = moteur.generer(**kw)
    assert ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw) is resultat
    assert moteur.appels == [123]
    assert any("juge indisponible" in s for s in app.statuts())


def test_serveur_llm_absent_sans_relance(monkeypatch):
    def absent(*a, **k):
        raise llm_local.LlmError("aucun serveur")
    monkeypatch.setattr(llm_local, "resoudre_serveur", absent)
    moteur = _FauxMoteur([])
    app = _FauxApp(moteur)
    kw = _reglages()
    resultat = moteur.generer(**kw)
    assert ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw) is resultat
    assert moteur.appels == [123]


def test_annulation_arrete_sans_relance(verif, monkeypatch):
    """Annulation pendant la verification : pas de relance, le lot courant
    est rendu (comme l'etape 22 : l'annulation n'est pas une erreur)."""
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)

    def verifier(image, cites, prompt="", url=None, timeout=llm_local.DELAI_CHAT,
                 annulation=None, modele=""):
        app._evenement_annule.set()
        raise llm_local.LlmAnnulee("annulee")

    monkeypatch.setattr(llm_local, "verifier_texte_affiche", verifier)
    kw = _reglages()
    resultat = moteur.generer(**kw)
    assert ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw) is resultat
    assert moteur.appels == [123]


def test_modele_des_parametres_atteint_le_juge(verif):
    """Bug 12/12/2026 : la vérification du texte doit utiliser le modèle
    choisi dans les paramètres (r["llm_modele"]), pas la sélection
    mécanique."""
    verif.conformes = [True]
    moteur = _FauxMoteur(verif.journal)
    app = _FauxApp(moteur)
    kw = _reglages()
    kw["llm_modele"] = "gemma4:31b"
    resultat = moteur.generer(**kw)
    ui_generation.GenerationMixin._verifier_texte_et_relancer(
        app, resultat, kw, kw)
    assert verif.modeles == ["gemma4:31b"]