"""Etape 29 : client de demonstration pour l'API HTTP locale (serveur.py).

Usage :
    .venv/Scripts/python.exe client_demo.py --prompt "un chat"
        [--url http://127.0.0.1:8765] [--jeton JETON] [--out FICHIER]

Sequence de demo : POST /generer, attente de la fin via GET /etat, puis
telechargement de GET /images/<id>. Le jeton par defaut est relu dans
config.json (cle api_jeton, generee et persistee par le serveur au
premier lancement). Stdlib seule, aucun import lourd. Codes de sortie :
0 succes, 1 toute erreur (jeton vide, refus 4xx, travail echoue,
serveur injoignable, delai depasse).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import configuration

_URL_DEFAUT = "http://127.0.0.1:8765"
_ATTENTE_MAX_S = 1800


def _json(url, methode, jeton, corps=None):
    donnees = json.dumps(corps).encode("utf-8") if corps is not None else None
    req = urllib.request.Request(url, data=donnees, method=methode)
    req.add_header("X-Jeton", jeton)
    with urllib.request.urlopen(req, timeout=15) as rep:
        return json.loads(rep.read())


def _binaire(url, jeton):
    req = urllib.request.Request(url)
    req.add_header("X-Jeton", jeton)
    with urllib.request.urlopen(req, timeout=120) as rep:
        return rep.read()


def main(argv=None):
    p = argparse.ArgumentParser(description="Client de demonstration de l'API locale")
    p.add_argument("--prompt", required=True)
    p.add_argument("--url", default=_URL_DEFAUT)
    p.add_argument("--jeton", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    jeton = a.jeton or configuration.charger().get("api_jeton") or ""
    if not jeton:
        print("Pas de jeton : lancez d'abord le serveur (il ecrit api_jeton "
              "dans config.json), ou passez --jeton.", file=sys.stderr)
        return 1

    try:
        rep = _json(a.url + "/generer", "POST", jeton, {"prompt": a.prompt})
    except urllib.error.HTTPError as exc:
        print(f"Refus ({exc.code}) : {exc.read().decode('utf-8', 'replace')}",
              file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Serveur injoignable ({a.url}) : {exc}", file=sys.stderr)
        return 1

    tid = int(rep["id"])
    print(f"Travail {tid} en file ; attente de la generation…")

    fin = time.time() + _ATTENTE_MAX_S
    try:
        while time.time() < fin:
            t = _json(a.url + "/etat", "GET", jeton)["travaux"][tid - 1]
            if t["etat"] in ("fait", "echoue"):
                break
            time.sleep(1.0)
        else:
            print("Delai d'attente depasse.", file=sys.stderr)
            return 1
        if t["etat"] == "echoue":
            print(f"Echec : {t.get('erreur')}", file=sys.stderr)
            return 1
        donnees = _binaire(f"{a.url}/images/{tid}", jeton)
    except urllib.error.HTTPError as exc:
        print(f"Erreur API ({exc.code})", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Reseau : {exc}", file=sys.stderr)
        return 1

    out = a.out or f"demo_{tid}.png"
    with open(out, "wb") as f:
        f.write(donnees)
    print(f"Pret : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())