"""Etape 29 : client de demonstration pour l'API (client_demo.py).

Reutilise les fixtures de tests/test_serveur.py (vrai serveur sur port
ephemere, Moteur double) : le client est teste en noir-boite via main().
configuration.charger est dubbe pour isoler la sortie et fournir un
jeton de test par defaut.
"""
import subprocess
import sys

import configuration
import pytest

from tests.test_cli import RACINE
from tests.test_serveur import JETON, faux_moteur, serveur  # noqa: F401


def test_import_client_sans_torch_ni_tk():
    code = ("import client_demo, sys; "
            "lourds = [m for m in ('torch', 'customtkinter', 'tkinter', "
            "'diffusers') if m in sys.modules]; "
            "sys.exit(1 if lourds else 0)")
    proc = subprocess.run([sys.executable, "-c", code], cwd=RACINE)
    assert proc.returncode == 0


@pytest.fixture
def sortie(monkeypatch, tmp_path):
    dossier = tmp_path / "sortie"
    monkeypatch.setattr(configuration, "charger",
                        lambda: {"api_jeton": JETON,
                                 "dossier_sortie": str(dossier)})
    return dossier


def test_demo_complet_telecharge_l_image(serveur, sortie):
    import client_demo
    url = f"http://127.0.0.1:{serveur.port}"
    out = str(sortie / "demo.png")
    rc = client_demo.main(["--prompt", "chat", "--url", url, "--out", out])
    assert rc == 0
    with open(out, "rb") as f:
        assert f.read(4) == b"\x89PNG"


def test_jeton_invalide_refuse(serveur, sortie):
    import client_demo
    url = f"http://127.0.0.1:{serveur.port}"
    rc = client_demo.main(["--prompt", "chat", "--url", url,
                           "--jeton", "mauvais"])
    assert rc == 1


def test_serveur_absent_code_erreur():
    import client_demo
    rc = client_demo.main(["--prompt", "chat", "--url",
                           "http://127.0.0.1:1", "--jeton", JETON])
    assert rc == 1