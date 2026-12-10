# Tests du téléchargement (revue finale) : snapshot_download doublé, aucune
# connexion réseau ; tout dans tmp_path.
import threading

import huggingface_hub

import telechargement


def _mode_incomplet(monkeypatch, tmp_path):
    """etat_modele/dossier_modele doublés : dossier temporaire jamais complet."""
    monkeypatch.setattr(
        telechargement, "etat_modele",
        lambda r: {"complet": False, "manquant": ["x"], "octets": 0})
    monkeypatch.setattr(telechargement, "dossier_modele", lambda r: str(tmp_path))


def test_relance_refusee_pendant_worker_orphelin(monkeypatch, tmp_path):
    """Revue finale (Important) : après annulation, le worker daemon peut
    survivre à telecharger() ; une relance ne doit PAS lancer un second
    snapshot_download concurrent sur le même dossier (deux écritures sur les
    mêmes fichiers). Elle est refusée avec une erreur française claire."""
    _mode_incomplet(monkeypatch, tmp_path)
    demarre, libere = threading.Event(), threading.Event()

    def _faux_snapshot(**kw):
        demarre.set()
        libere.wait(timeout=10)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _faux_snapshot)
    reglages = {"dossier_modele": str(tmp_path)}
    annulation = threading.Event()

    def premier():
        try:
            telechargement.telecharger(reglages, annulation=annulation)
        except telechargement.TelechargementAnnule:
            pass  # attendu : annulation pendant que le worker vit encore

    t1 = threading.Thread(target=premier)
    t1.start()
    assert demarre.wait(timeout=5), "le worker snapshot_download n'a pas démarré"
    annulation.set()  # -> TelechargementAnnule ; le worker orphelin reste vivant
    t1.join(timeout=10)
    assert not t1.is_alive()

    # Relance pendant que l'orphelin vit : doit être refusée immédiatement.
    resultat = {}

    def relance():
        try:
            telechargement.telecharger(reglages)
            resultat["etat"] = "passe"
        except telechargement.ErreurTelechargement:
            resultat["etat"] = "refus"

    t2 = threading.Thread(target=relance, daemon=True)
    t2.start()
    t2.join(timeout=5)
    try:
        assert resultat.get("etat") == "refus", (
            "la relance doit être refusée tant que le worker orphelin vit "
            "(second snapshot_download concurrent sur le même dossier)")
    finally:
        libere.set()  # libère les workers pour que pytest se termine proprement