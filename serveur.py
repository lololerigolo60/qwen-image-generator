#!/usr/bin/env python3
"""Etape 28 : API HTTP locale.

Stdlib uniquement (http.server), 127.0.0.1 SEULEMENT (le hôte n'est pas
paramétrable : l'API ne doit jamais s'exposer au réseau). Le jeton vit
dans config.json (cle « api_jeton », configuration.py) ; absent au
premier lancement, il est généré puis persisté.

Routes (toutes refusées sans jeton, 401) :
    POST /generer        {"prompt": "...", ...surcharges de reglages}
                         -> {"id": n} (travail ajoute a la file)
    GET  /etat           {"occupe": bool, "travaux": [{"id","etat","prompt","erreur"}]}
    POST /annuler        demande l'arret de la generation en cours
    GET  /images/<id>    PNG de la premiere image du travail n (200,
                         image/png) ; 404 si inconnu / pas encore genere.

Meme file de travaux que l'application (file_travaux.json) : UN worker
unique la consomme, donc une generation a la fois par construction.
L'identifiant d'un travail = sa position 1-based dans la file au moment
ou il a ete ajoute ; la table id -> images est en MEMOIRE (les travaux
survivent aux redemarrages via file_travaux._nettoyer, qui remet
« en_cours » en « attente », mais pas les chemins d'images).

Usage : python serveur.py [--port 8765]
"""
import argparse
import json
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import configuration
import file_travaux

_HOTE = "127.0.0.1"  # jamais ailleurs (cf. docstring)
_PORTE_DEFAUT = 8765
_IMAGE = re.compile(r"^/images/(\d+)$")


class ServeurAPI:
    """File de travaux + worker unique + serveur HTTP local."""

    def __init__(self, jeton="", host=_HOTE, port=0, chemin_file=None):
        self.jeton = str(jeton or "")
        self.host = host
        self.port = port
        self.chemin_file = chemin_file  # None = file_travaux.CHEMIN_FILE
        self._file = file_travaux.charger(chemin_file)
        self._verrou = threading.Lock()
        self._eve = threading.Event()   # reveille le worker apres un POST
        self._arret = threading.Event()
        self._occupe = False
        self._moteur_courant = None     # pour POST /annuler
        self._images = {}               # id (int) -> [chemins PNG]
        self._httpd = None
        self._worker = None

    # ------------------------------------------------------------- cycle de vie

    def demarrer(self):
        self._httpd = ThreadingHTTPServer((self.host, self.port),
                                          self._construire_handler())
        self.port = self._httpd.server_address[1]
        threading.Thread(target=self._httpd.serve_forever, daemon=True,
                         name="api-http").start()
        self._worker = threading.Thread(target=self._boucle_travail,
                                        daemon=True, name="api-worker")
        self._worker.start()
        return self

    def arreter(self):
        self._arret.set()
        self._eve.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._worker is not None:
            self._worker.join(timeout=10)

    # ------------------------------------------------------------------ worker

    def _persister(self):
        """Sauve la file SANS JAMAIS tuer le worker : un échec transitoire
        (Windows : lecteur tenant le fichier pendant os.replace) est
        rattrapé ici ; l'état en mémoire fait foi et sera re-persiste au
        cycle suivant. Le POST /generer (thread HTTP) sauve, lui, en
        direct : une panne doit y remonter en 500."""
        try:
            file_travaux.sauver(self._file, self.chemin_file)
        except OSError:
            pass

    def _boucle_travail(self):
        """Worker UNIQUE : consomme la file (etat « attente »), un travail a
        la fois. Réutilise le moteur comme le CLI (rechargement si
        doit_recharger, sauvegarde via cli._generer_et_sauver)."""
        import cli
        import moteur as module_moteur  # import paresseux (torch)
        m = None
        while not self._arret.is_set():
            idx = None
            with self._verrou:
                for i, t in enumerate(self._file):
                    if t.get("etat") == "attente":
                        idx = i
                        break
                if idx is not None:
                    r = configuration.valider(
                        dict(self._file[idx].get("reglages") or {}))
                    self._file[idx]["etat"] = "en_cours"
                    self._file[idx]["erreur"] = ""
                    self._occupe = True
            if idx is None:
                # ponytail: sondage 0,5 s + reveil par POST /generer (le
                # dossier surveille de l'etape 30 vit cote application).
                self._eve.wait(0.5)
                self._eve.clear()
                continue
            tid = idx + 1
            try:
                if m is None:
                    m = module_moteur.Moteur(r)
                if not m.est_charge():
                    m.charger(r)
                elif m.doit_recharger(r):
                    m.liberer()
                    m.charger(r)
                with self._verrou:
                    self._moteur_courant = m
                chemins = cli._generer_et_sauver(m, r)
                with self._verrou:
                    self._images[tid] = chemins
                    self._file[idx]["etat"] = "fait"
                self._persister()
            except Exception as exc:  # OOM, annulation, modèle absent...
                with self._verrou:
                    self._file[idx]["etat"] = "echoue"
                    self._file[idx]["erreur"] = str(exc)
                self._persister()
            finally:
                with self._verrou:
                    self._occupe = False
                    self._moteur_courant = None
        if m is not None:
            m.liberer()

    # ----------------------------------------------------------------- HTTP

    def _construire_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # pas de log par requete dans la console

            def _envoi(self, code, corps=b"", ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(corps)))
                self.end_headers()
                if corps:
                    self.wfile.write(corps)

            def _json(self, code, donnees):
                self._envoi(code, json.dumps(donnees, ensure_ascii=False)
                            .encode("utf-8"))

            def _jeton_ok(self):
                # Jeton par parametre d'URL (?jeton=..., pratique pour les
                # navigateurs) OU par entete X-Jeton. Jeton serveur vide =
                # tout est refuse (main() garantit non vide en usage reel).
                if not srv.jeton:
                    return False
                brut = parse_qs(urlsplit(self.path).query).get("jeton", [None])[0]
                if brut is None:
                    brut = self.headers.get("X-Jeton")
                return (isinstance(brut, str)
                        and secrets.compare_digest(brut, srv.jeton))

            def do_POST(self):
                chemin = urlsplit(self.path).path
                if not self._jeton_ok():
                    return self._json(401, {"erreur": "jeton manquant ou invalide"})
                n = int(self.headers.get("Content-Length", 0) or 0)
                brut = self.rfile.read(n) if n else b""
                if chemin == "/generer":
                    try:
                        corps = json.loads(brut or b"{}")
                    except ValueError:
                        return self._json(400, {"erreur": "JSON invalide"})
                    if not isinstance(corps, dict):
                        return self._json(400, {"erreur": "corps attendu : objet"})
                    prompt = str(corps.get("prompt", "") or "").strip()
                    if not prompt:
                        return self._json(400, {"erreur": "prompt requis"})
                    # Surcharges plates appliquees sur la config enregistree ;
                    # valider() ignore les cles inconnues et borne tout.
                    r = configuration.valider({**configuration.charger(),
                                               **corps})
                    with srv._verrou:
                        file_travaux.ajouter(srv._file,
                                             file_travaux.creer_travail(r))
                        tid = len(srv._file)
                        file_travaux.sauver(srv._file, srv.chemin_file)
                    srv._eve.set()
                    return self._json(200, {"id": tid, "etat": "attente"})
                if chemin == "/annuler":
                    with srv._verrou:
                        m = srv._moteur_courant
                    if m is not None:
                        m.annuler()
                    return self._json(200, {"ok": True})
                self._json(404, {"erreur": "route inconnue"})

            def do_GET(self):
                chemin = urlsplit(self.path).path
                if not self._jeton_ok():
                    return self._json(401, {"erreur": "jeton manquant ou invalide"})
                if chemin == "/etat":
                    with srv._verrou:
                        travaux = [{"id": i + 1, "etat": t.get("etat", ""),
                                    "prompt": str(
                                        (t.get("reglages") or {}).get("prompt", ""))[:80],
                                    "erreur": str(t.get("erreur", ""))}
                                   for i, t in enumerate(srv._file)]
                        occupe = srv._occupe
                    return self._json(200, {"occupe": occupe,
                                            "travaux": travaux})
                m = _IMAGE.match(chemin)
                if m:
                    import os
                    with srv._verrou:
                        chemins = list(srv._images.get(int(m.group(1)), []))
                    if chemins and os.path.exists(chemins[0]):
                        with open(chemins[0], "rb") as f:
                            return self._envoi(200, f.read(), ctype="image/png")
                    return self._json(404, {"erreur": "image inconnue ou "
                                                      "pas encore generee"})
                self._json(404, {"erreur": "route inconnue"})

        return Handler


# ------------------------------------------------------- jeton et point d'entree

def jeton_depuis_config():
    """Jeton persiste dans config.json ; absent au premier lancement, il est
    genere (secrets.token_hex) puis sauvegarde par le programme (jamais une
    edition manuelle : regle permanente du plan)."""
    cfg = configuration.charger()
    jeton = str(cfg.get("api_jeton", "") or "")
    if not jeton:
        jeton = secrets.token_hex(16)
        cfg["api_jeton"] = jeton
        configuration.sauver(cfg)
    return jeton


def main(argv=None):
    p = argparse.ArgumentParser(description="API HTTP locale (127.0.0.1).")
    p.add_argument("--port", type=int, default=_PORTE_DEFAUT)
    args = p.parse_args(argv)
    jeton = jeton_depuis_config()
    srv = ServeurAPI(jeton=jeton, port=args.port).demarrer()
    print(f"API sur http://{srv.host}:{srv.port} (127.0.0.1 seulement)")
    print(f"Jeton : {jeton}")
    print("Ctrl+C pour arreter.")
    try:
        while not srv._arret.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.arreter()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())