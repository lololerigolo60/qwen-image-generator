"""Etape 28 : API HTTP locale (serveur.py).

Stdlib uniquement (http.server), 127.0.0.1 seulement, jeton exigé. Le
Moteur est doublé (_FauxMoteur réutilisé depuis tests/test_cli.py) :
aucune génération réelle. Les requêtes passent par urllib contre le
vrai serveur démarré sur un port éphémère (port=0).
"""
import json
import time
import urllib.error
import urllib.request

import configuration
import file_travaux
import moteur
import pytest

from tests.test_cli import _FauxMoteur

JETON = "jeton-test"


@pytest.fixture
def faux_moteur(monkeypatch):
    _FauxMoteur.erreur = None
    _FauxMoteur.instances.clear()
    monkeypatch.setattr(moteur, "Moteur", _FauxMoteur)
    yield _FauxMoteur
    _FauxMoteur.erreur = None


@pytest.fixture
def serveur(faux_moteur, tmp_path):
    import serveur as module_serveur
    srv = module_serveur.ServeurAPI(jeton=JETON, port=0,
                                    chemin_file=str(tmp_path / "file.json"))
    srv.demarrer()
    try:
        yield srv
    finally:
        srv.arreter()


def _req(port, methode, chemin, jeton=JETON, corps=None):
    url = f"http://127.0.0.1:{port}{chemin}"
    donnees = json.dumps(corps).encode("utf-8") if corps is not None else None
    req = urllib.request.Request(url, data=donnees, method=methode)
    if jeton is not None:
        req.add_header("X-Jeton", jeton)
    try:
        with urllib.request.urlopen(req, timeout=10) as rep:
            return rep.status, rep.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _etat(srv):
    code, corps = _req(srv.port, "GET", "/etat")
    assert code == 200
    return json.loads(corps)


def _attendre_fin(srv, tid, timeout=10):
    """Attend (via GET /etat, en noir-boîte) que le travail tid se termine."""
    fin = time.time() + timeout
    while time.time() < fin:
        t = _etat(srv)["travaux"][tid - 1]
        if t["etat"] in ("fait", "echoue"):
            return t
        time.sleep(0.05)
    raise AssertionError(f"travail {tid} jamais terminé")


# ------------------------------------------------------------- sécurité

def test_serveur_boucle_fermee(serveur):
    assert serveur._httpd.server_address[0] == "127.0.0.1"


def test_toutes_les_routes_exigent_le_jeton(serveur, tmp_path):
    pour = {"prompt": "a", "dossier_sortie": str(tmp_path)}
    for jeton in (None, "mauvais"):
        assert _req(serveur.port, "POST", "/generer", jeton=jeton,
                    corps=pour)[0] == 401
        assert _req(serveur.port, "GET", "/etat", jeton=jeton)[0] == 401
        assert _req(serveur.port, "POST", "/annuler", jeton=jeton)[0] == 401
        assert _req(serveur.port, "GET", "/images/1", jeton=jeton)[0] == 401


def test_jeton_accepte_en_parametre_url(serveur, tmp_path):
    code, _ = _req(serveur.port, "POST",
                   f"/generer?jeton={JETON}",
                   jeton=None,
                   corps={"prompt": "a", "dossier_sortie": str(tmp_path)})
    assert code == 200


# ------------------------------------------------------------- POST /generer

def test_generer_ajoute_un_travail(serveur, tmp_path):
    code, corps = _req(serveur.port, "POST", "/generer",
                       corps={"prompt": "un chat", "steps": 5,
                              "dossier_sortie": str(tmp_path)})
    assert code == 200
    tid = json.loads(corps)["id"]
    assert tid == 1
    travaux = file_travaux.charger(serveur.chemin_file)
    assert len(travaux) == 1
    assert travaux[0]["reglages"]["prompt"] == "un chat"
    assert travaux[0]["reglages"]["steps"] == 5


def test_generer_prompt_vide_refuse(serveur):
    code, _ = _req(serveur.port, "POST", "/generer", corps={"prompt": "  "})
    assert code == 400


def test_generer_corps_invalide_refuse(serveur):
    req = urllib.request.Request(
        f"http://127.0.0.1:{serveur.port}/generer", data=b"pas du json",
        method="POST", headers={"X-Jeton": JETON,
                                "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as rep:
            assert rep.status == 400
    except urllib.error.HTTPError as exc:
        assert exc.code == 400


# ------------------------------------------------------------- GET /etat

def test_etat_reflete_la_file(serveur, tmp_path):
    _req(serveur.port, "POST", "/generer",
         corps={"prompt": "a", "dossier_sortie": str(tmp_path)})
    etat = _etat(serveur)
    assert etat["occupe"] in (True, False)
    assert etat["travaux"][0]["id"] == 1
    assert etat["travaux"][0]["prompt"] == "a"


# --------------------------------------------------------- POST /annuler

def test_annuler_appelle_le_moteur_courant(serveur):
    double = _FauxMoteur({})
    double.annule = False
    double.annuler = lambda: setattr(double, "annule", True)
    serveur._moteur_courant = double
    code, _ = _req(serveur.port, "POST", "/annuler")
    assert code == 200
    assert double.annule


def test_annuler_sans_moteur_repond_ok(serveur):
    code, _ = _req(serveur.port, "POST", "/annuler")
    assert code == 200


# --------------------------------------------------------- GET /images/<id>

def test_image_servie_apres_generation(serveur, tmp_path):
    out = tmp_path / "sortie"
    # nombre_images force a 1 : POST /generer fusionne la config enregistree
    # de la machine (configuration.charger()), qui peut demander plusieurs
    # images -- le test verifierait alors 2 PNG et non 1.
    code, corps = _req(serveur.port, "POST", "/generer",
                       corps={"prompt": "a", "dossier_sortie": str(out),
                              "nombre_images": 1})
    tid = json.loads(corps)["id"]
    assert _attendre_fin(serveur, tid)["etat"] == "fait"
    code, corps = _req(serveur.port, "GET", f"/images/{tid}")
    assert code == 200
    assert corps[:4] == b"\x89PNG"
    assert len([f for f in out.iterdir() if f.suffix == ".png"]) == 1


def test_image_inconnue_404(serveur):
    assert _req(serveur.port, "GET", "/images/999")[0] == 404
    assert _req(serveur.port, "GET", "/images/pas-un-nombre")[0] == 404


# ------------------------------------------------- une génération à la fois

def test_une_generation_a_la_fois(serveur, tmp_path, monkeypatch):
    """Deux travaux déposés d'affilée : le double compte les générations
    qui se chevauchent ; le worker du serveur est un seul thread, donc
    jamais plus d'une à la fois (invariant documenté de l'étape 28)."""
    compteur = {"actifs": 0, "max": 0}
    original = _FauxMoteur.generer

    def generer_suivi(self, **kw):
        compteur["actifs"] += 1
        compteur["max"] = max(compteur["max"], compteur["actifs"])
        time.sleep(0.05)
        try:
            return original(self, **kw)
        finally:
            compteur["actifs"] -= 1

    monkeypatch.setattr(_FauxMoteur, "generer", generer_suivi)
    for nom in ("a", "b"):
        code, _ = _req(serveur.port, "POST", "/generer",
                       corps={"prompt": nom, "dossier_sortie": str(tmp_path)})
        assert code == 200
    assert _attendre_fin(serveur, 1)["etat"] == "fait"
    assert _attendre_fin(serveur, 2)["etat"] == "fait"
    assert compteur["max"] == 1


# ------------------------------------------------ cle de config api_jeton

def test_cle_api_jeton_defaut_et_aller_retour(tmp_path):
    assert configuration.valider({})["api_jeton"] == ""
    chemin = str(tmp_path / "config.json")
    r = configuration.valider({"api_jeton": "abc123"})
    assert r["api_jeton"] == "abc123"
    configuration.sauver(r, chemin)
    assert configuration.charger(chemin)["api_jeton"] == "abc123"