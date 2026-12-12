"""Etape 27 : CLI headless (cli.py).

Critere du plan : « import cli ne charge ni Tk ni torch » — teste en
SOUS-PROCESSUS (conftest importe torch dans le processus pytest, donc
dans le processus courant le test serait toujours faux).

Le Moteur est double (monkeypatch de moteur.Moteur) : aucune generation
reelle, conformement a la regle du plan.
"""
import json
import os
import subprocess
import sys

import configuration
import file_travaux
import moteur
import pytest
from PIL import Image

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------- critere : import propre

def test_import_cli_sans_torch_ni_tk():
    """Le sous-processus importe cli (depuis la racine du depot) puis verifie
    que ni torch, ni customtkinter, ni tkinter, ni diffusers ne sont charges."""
    code = ("import cli, sys; "
            "lourds = [m for m in ('torch', 'customtkinter', 'tkinter', "
            "'diffusers') if m in sys.modules]; "
            "sys.exit(1 if lourds else 0)")
    proc = subprocess.run([sys.executable, "-c", code], cwd=RACINE,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ------------------------------------------------------------- doubles

class _FauxMoteur:
    """Double de moteur.Moteur : meme contrat (est_charge / charger /
    doit_recharger / liberer / generer), aucune VRAM. `erreur` = exception
    levee par generer (pour tester les codes de sortie)."""
    erreur = None
    instances = []

    def __init__(self, reglages):
        self.reglages = dict(reglages)
        self.charge = False
        _FauxMoteur.instances.append(self)

    def est_charge(self):
        return self.charge

    def charger(self, r, on_progression=None):
        self.charge = True
        self.reglages = dict(r)

    def doit_recharger(self, r):
        return False

    def liberer(self):
        self.charge = False

    def annuler(self):
        pass

    def generer(self, **kw):
        if _FauxMoteur.erreur is not None:
            raise _FauxMoteur.erreur
        n = int(kw.get("nombre_images", 1))
        return moteur.ResultatGeneration(
            images=[Image.new("RGBA", (8, 8)) for _ in range(n)],
            seeds=[123] * n, duree_s=0.1, seed_demandee=int(kw.get("seed", -1)))


@pytest.fixture
def faux_moteur(monkeypatch):
    _FauxMoteur.erreur = None
    _FauxMoteur.instances.clear()
    monkeypatch.setattr(moteur, "Moteur", _FauxMoteur)
    yield _FauxMoteur
    _FauxMoteur.erreur = None


def _reglages_min(prompt="un chat", **surcharge):
    r = configuration.valider({"prompt": prompt, "resolution": "1:1", **surcharge})
    return r


# ------------------------------------------------------- construction reglages

def test_construire_reglages_surcharge_cli():
    """--prompt / --steps / --res / --n / --out surchargent la config
    enregistree, puis valider() recalcule largeur/hauteur (16:9 = 2048x1152
    non : cf. RESOLUTIONS ; on verifie la cohérence, pas une valeur figee)."""
    import cli
    r = cli._construire_reglages(
        ["--prompt", "p", "--steps", "10", "--res", "4:3", "--n", "2",
         "--out", "dossier_test"], configuration.charger())
    assert r["prompt"] == "p"
    assert r["steps"] == 10
    assert r["nombre_images"] == 2
    assert r["resolution"] == "4:3"
    assert r["dossier_sortie"] == "dossier_test"
    assert (r["largeur"], r["hauteur"]) == configuration.resoudre_resolution("4:3")


def test_res_inconnue_erreur():
    import cli
    with pytest.raises(ValueError):
        cli._construire_reglages(["--res", "21:9"], configuration.charger())


# ------------------------------------------------------------------ codes de sortie

def test_run_succes_code_0_et_images_ecrites(faux_moteur, tmp_path, capsys):
    import cli
    code = cli.main(["--prompt", "un chat", "--out", str(tmp_path),
                     "--n", "2", "--res", "1:1"])
    assert code == 0
    pngs = [f for f in os.listdir(tmp_path) if f.endswith(".png")]
    assert len(pngs) == 2
    assert "123" in capsys.readouterr().out  # seeds reelles affichees


def test_run_oom_code_non_zero(faux_moteur, tmp_path):
    import cli
    faux_moteur.erreur = moteur.MemoireSaturee("VRAM épuisée")
    code = cli.main(["--prompt", "x", "--out", str(tmp_path)])
    assert code != 0


def test_run_generation_annulee_code_non_zero(faux_moteur, tmp_path):
    import cli
    faux_moteur.erreur = moteur.GenerationAnnulee()
    code = cli.main(["--prompt", "x", "--out", str(tmp_path)])
    assert code != 0


def test_run_keyboard_interrupt_code_non_zero(faux_moteur, tmp_path,
                                              monkeypatch):
    import cli
    faux_moteur.erreur = KeyboardInterrupt()
    code = cli.main(["--prompt", "x", "--out", str(tmp_path)])
    assert code != 0


def test_prompt_vide_refuse_sans_fichier(faux_moteur, tmp_path):
    import cli
    code = cli.main(["--prompt", "   ", "--out", str(tmp_path)])
    assert code != 0


# ---------------------------------------------------------------- mode --file

def test_file_travaux_traite_chaque_travail(faux_moteur, tmp_path):
    import cli
    out = str(tmp_path / "sortie")
    travaux = [
        file_travaux.creer_travail(_reglages_min("a", dossier_sortie=out)),
        file_travaux.creer_travail(_reglages_min("b", dossier_sortie=out)),
    ]
    chemin = tmp_path / "t.json"
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(travaux, f)
    code = cli.main(["--file", str(chemin)])
    assert code == 0
    assert len([f for f in os.listdir(out) if f.endswith(".png")]) == 2


def test_file_travaux_erreur_un_travail_code_non_zero(faux_moteur, tmp_path):
    import cli
    out = str(tmp_path / "sortie")
    travaux = [file_travaux.creer_travail(_reglages_min("a", dossier_sortie=out))]
    chemin = tmp_path / "t.json"
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(travaux, f)
    faux_moteur.erreur = moteur.MemoireSaturee("OOM")
    code = cli.main(["--file", str(chemin)])
    assert code != 0


def test_file_absent_code_non_zero(faux_moteur, tmp_path):
    import cli
    code = cli.main(["--file", str(tmp_path / "inexistant.json")])
    assert code != 0