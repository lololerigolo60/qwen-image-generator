# Tests de la lecture/ecriture de config.json (T0.1, PLAN_AGENT.md §2 D1/D2).
import json

import pytest

import configuration


JEU_COMPLET = {
    "modele_id": "Qwen/Qwen-Image-2.1",
    "dossier_modele": "M",
    "dossier_sortie": "S",
    "chemin_modele": "",
    "prompt": "un chat pixelise",
    "prompt_negatif": "flou",
    "resolution": "1:1 (1024)",
    "steps": 30,
    "cfg": 7.5,
    "seed": 1234,
    "nombre_images": 2,
    "garder_k": 2,
    "offload": "sequentiel",
    "vram_tiling": False,
    "scheduler": "beta",
    "shift": 3.0,
    "vae_modele": "madebyollin/texture-fix-vae-for-qwen-image-2.1",
    "transformer_modele": "mon-groupe/mon-qwen-image-custom",
    "encodeur_modele": "",
}


def _defauts_finalises():
    return configuration._finaliser(dict(configuration.DEFAUTS))


def test_aller_retour_sauver_charger_conserve_tout(tmp_path):
    """D1/D2 : aucun reglage ne doit etre perdu, tronque ou ignore au reload."""
    fichier = tmp_path / "config.json"
    configuration.sauver(JEU_COMPLET, str(fichier))
    lu = configuration.charger(str(fichier))
    assert lu["cfg"] == 7.5              # pas tronque a 7.0 (D1)
    assert lu["scheduler"] == "beta"     # conserve, pas ejecte au defaut (D2)
    assert lu["shift"] == 3.0            # conserve (D2)
    assert lu["seed"] == 1234
    assert lu["prompt"] == "un chat pixelise"
    assert lu["prompt_negatif"] == "flou"
    assert lu["resolution"] == "1:1 (1024)"
    assert lu["offload"] == "sequentiel"
    assert lu["vram_tiling"] is False
    assert lu["vae_modele"] == JEU_COMPLET["vae_modele"]
    assert lu["transformer_modele"] == "mon-groupe/mon-qwen-image-custom"
    assert lu["encodeur_modele"] == ""  # vide = composant officiel, conserve
    assert lu["steps"] == 30
    assert lu["nombre_images"] == 2
    assert lu["garder_k"] == 2  # etape 22 : meilleur de N
    assert (lu["largeur"], lu["hauteur"]) == (1024, 1024)


def test_charger_idempotent_via_valider(tmp_path):
    """Critere PLAN_AGENT T0.1 : valider(charger(f)) == charger(f)."""
    fichier = tmp_path / "config.json"
    configuration.sauver(JEU_COMPLET, str(fichier))
    assert configuration.valider(configuration.charger(str(fichier))) == \
        configuration.charger(str(fichier))


def test_charger_fichier_absent_vide_ou_corrompu_vaut_defauts(tmp_path):
    absent = tmp_path / "rien.json"
    assert configuration.charger(str(absent)) == _defauts_finalises()

    vide = tmp_path / "vide.json"
    vide.write_text("", encoding="utf-8")
    assert configuration.charger(str(vide)) == _defauts_finalises()

    casse = tmp_path / "casse.json"
    casse.write_text("{pas du json", encoding="utf-8")
    assert configuration.charger(str(casse)) == _defauts_finalises()

    liste = tmp_path / "liste.json"
    liste.write_text("[1, 2]", encoding="utf-8")
    assert configuration.charger(str(liste)) == _defauts_finalises()


def test_garder_k_defaut_zero_et_clamp():
    """Etape 22 : cle « garder_k » (0 = off) — défaut + validation typée
    (règle des nouvelles cles : DEFAUTS + valider + aller-retour)."""
    assert configuration.DEFAUTS["garder_k"] == 0
    assert configuration.valider({"garder_k": -3})["garder_k"] == 0
    assert configuration.valider({"garder_k": 99})["garder_k"] == 8
    assert configuration.valider({"garder_k": 4})["garder_k"] == 4
    assert configuration.valider({"garder_k": True})["garder_k"] == 0  # bool rejeté


def test_nom_fichier_sur_pour_windows():
    """T1.4 : placeholders du modele remplaces ({date}, {seed}, {prompt10}),
    caracteres interdits Windows remplaces, longueur tronquee, pas d'espace
    ni de point en fin de nom (interdits par NTFS)."""
    nom = configuration.nom_fichier(
        "{date}_{seed}_{prompt10}", "2026-12-07_143000", 42, "a chat: b*c?")
    assert nom == "2026-12-07_42_a chat_ b_"  # ":" et "*" -> "_", [:10]
    long = configuration.nom_fichier(
        "{date}_{seed}_{prompt10}", "2026-12-07_143000", 42, "x" * 200)
    assert len(long) <= 120
    vide = configuration.nom_fichier(
        "{date}_{seed}_{prompt10}", "2026-12-07_143000", 42, "")
    assert vide.endswith("sans-prompt")
    point = configuration.nom_fichier("{date}_{prompt10}",
                                      "2026-12-07_143000", 42, "fin.")
    assert point == "2026-12-07_fin"  # point final retire


def test_nom_fichier_caracteres_de_controle_remplaces():
    """Bug 12/12/2026 (production, traceback utilisateur) : un prompt dont
    les 10 premiers caracteres contiennent un saut de ligne (reponse LLM
    collee telle quelle, ex. JSON en tete ; un prompt multiligne banal
    suffit) gardait le « \\n » dans le nom -> OSError Errno 22 a
    l'ouverture du PNG. Les caracteres de controle doivent devenir « _ »,
    comme les caracteres interdits Windows."""
    nom = configuration.nom_fichier("{seed}_{prompt10}",
                                    "2026-12-12_101112", 42, 'a\nb"c')
    assert nom == "42_a_b_c"


def test_aller_retour_conserve_nom_modele_et_sous_dossier(tmp_path):
    """T1.4 : les cles nom_modele / sous_dossier_par_jour survivent a un
    aller-retour sauver -> charger ; defauts conformes au plan."""
    assert configuration.DEFAUTS["nom_modele"] == "{date}_{seed}_{prompt10}"
    assert configuration.DEFAUTS["sous_dossier_par_jour"] is False
    jeu = dict(JEU_COMPLET, nom_modele="img_{date}_{seed}",
               sous_dossier_par_jour=True)
    fichier = tmp_path / "config.json"
    configuration.sauver(jeu, str(fichier))
    lu = configuration.charger(str(fichier))
    assert lu["nom_modele"] == "img_{date}_{seed}"
    assert lu["sous_dossier_par_jour"] is True


# ------------------------------------------------- T2.4 : presets nommes

def test_presets_defauts_livres_avec_leurs_cles():
    """T2.4 : les presets livres (« Rapide (brouillon) », « Qualité »,
    « Anti-stries (beta) ») existent sans fichier presets.json et portent
    toutes les cles du plan (resolution, steps, cfg, scheduler, shift, VAE,
    offload, suffixe de prompt, prompt negatif)."""
    presets = configuration.charger_presets()
    for nom in ("Rapide (brouillon)", "Qualité", "Anti-stries (beta)"):
        assert nom in presets, nom
    for preset in presets.values():
        for cle in ("resolution", "steps", "cfg", "scheduler", "shift",
                    "vae_modele", "offload", "suffixe_prompt", "prompt_negatif"):
            assert cle in preset, cle


def test_preset_comfy_21_libre():
    """Etape 40 : preset calqué sur le KSampler du workflow ComfyUI
    Qwen_image_2.1_031126.json ([seed, fixed, 25, 1, euler, simple])."""
    presets = configuration.charger_presets()
    p = presets["ComfyUI 2.1"]
    assert p["resolution"] == "1:1"
    assert p["steps"] == 25
    assert p["cfg"] == 1.0
    assert p["scheduler"] == "euler"
    assert p["shift"] == 0.0


def test_presets_aller_retour_sauver_puis_supprimer(tmp_path):
    """T2.4 : un preset enregistre n'ecrase pas les presets livres ; la
    suppression d'un preset livre persiste (le fichier porte l'ensemble
    complet des presets des la premiere modification)."""
    chemin = str(tmp_path / "presets.json")
    assert "Mon preset" not in configuration.charger_presets(chemin)
    configuration.sauver_preset("Mon preset", JEU_COMPLET, chemin)
    lus = configuration.charger_presets(chemin)
    assert lus["Mon preset"]["steps"] == 30
    assert lus["Mon preset"]["scheduler"] == "beta"
    assert "Rapide (brouillon)" in lus  # les livres sont conserves
    configuration.supprimer_preset("Rapide (brouillon)", chemin)
    assert "Rapide (brouillon)" not in configuration.charger_presets(chemin)
    assert "Mon preset" in configuration.charger_presets(chemin)


def test_presets_fichier_corrompu_vaut_les_presets_livres(tmp_path):
    """T2.4 : presets.json absent / illisible -> les presets livres, jamais
    d'exception (meme contrat que config.json)."""
    absent = configuration.charger_presets(str(tmp_path / "rien.json"))
    assert absent == configuration.PRESETS_DEFAUT
    casse = tmp_path / "presets.json"
    casse.write_text("{pas du json", encoding="utf-8")
    assert configuration.charger_presets(str(casse)) == configuration.PRESETS_DEFAUT
    liste = tmp_path / "liste.json"
    liste.write_text("[1, 2]", encoding="utf-8")
    assert configuration.charger_presets(str(liste)) == configuration.PRESETS_DEFAUT


def test_appliquer_preset_fusionne_et_ajoute_le_suffixe_au_prompt():
    """T2.4 : appliquer un preset remplace ses cles, ajoute suffixe_prompt
    au prompt courant et laisse le reste (seed, dossier, ...) intact."""
    reglages = {"prompt": "un chat", "prompt_negatif": "", "steps": 40,
                "cfg": 1.0, "resolution": "1:1", "seed": 7,
                "dossier_sortie": "S"}
    preset = {"resolution": "4:3", "steps": 20, "cfg": 2.0,
              "scheduler": "beta", "shift": 1.5, "vae_modele": "aucun",
              "offload": "cpu", "suffixe_prompt": " en aquarelle",
              "prompt_negatif": "flou"}
    r = configuration.appliquer_preset(preset, reglages)
    assert r["resolution"] == "4:3"
    assert r["steps"] == 20
    assert r["scheduler"] == "beta" and r["shift"] == 1.5
    assert r["prompt"] == "un chat en aquarelle"
    assert r["prompt_negatif"] == "flou"
    assert r["seed"] == 7 and r["dossier_sortie"] == "S"


# --------------------------------------- T2.3 : reglage seed_par_image

def test_valider_seed_par_image():
    """T2.3 : la cle booléenne seed_par_image survit a un aller-retour ;
    une valeur non booléenne retombe sur le défaut (False)."""
    assert configuration.DEFAUTS["seed_par_image"] is False
    assert configuration.valider({"seed_par_image": True})["seed_par_image"] is True
    assert configuration.valider({})["seed_par_image"] is False
    assert configuration.valider({"seed_par_image": "oui"})["seed_par_image"] is False


def test_charger_ignorant_cles_inconnues_et_mauvais_types(tmp_path):
    fichier = tmp_path / "config.json"
    fichier.write_text(json.dumps({
        "cle_inconnue": 42,
        "steps": "beaucoup",
        "cfg": "environ sept",
        "seed": None,
        "resolution": "42:9",
        "offload": "turbo",
        "scheduler": "invente",
        "shift": "beaucoup",
        "vram_tiling": "peut-etre",
    }), encoding="utf-8")
    assert configuration.charger(str(fichier)) == _defauts_finalises()


# --------------------------------------- Tâche 1 : quantisation / llm_*

def test_nouvelles_cles_defauts_et_validation(tmp_path):
    """Quantisation native fp4/fp8 et choix du serveur LLM local : defauts,
    validation (valeur inconnue -> defaut) et aller-retour sauver/charger."""
    d = configuration.valider({})
    assert d["quantisation"] == "auto"
    assert d["llm_serveur"] == ""
    assert d["llm_modele"] == ""
    # valeurs invalides -> défaut (C4)
    assert configuration.valider({"quantisation": "int4"})["quantisation"] == "auto"
    assert configuration.valider({"quantisation": 7})["quantisation"] == "auto"
    assert configuration.valider({"llm_serveur": None})["llm_serveur"] == ""
    # aller-retour : les clés survivent à sauver/charger (R1)
    jeu = dict(JEU_COMPLET, quantisation="fp4", llm_serveur="Ollama",
               llm_modele="llama3")
    fichier = tmp_path / "config.json"
    configuration.sauver(jeu, str(fichier))
    lu = configuration.charger(str(fichier))
    assert lu["quantisation"] == "fp4"
    assert lu["llm_serveur"] == "Ollama"
    assert lu["llm_modele"] == "llama3"


def test_cles_t41_transparence():
    """T4.1 : les deux clés du mode RGBA sont des booléens, défaut False,
    et toute valeur non booléenne retombe sur le défaut."""
    d = configuration.valider({})
    assert d["fond_transparent"] is False
    assert d["exporter_masque_alpha"] is False
    assert configuration.valider({"fond_transparent": True})["fond_transparent"] is True
    assert configuration.valider({"fond_transparent": 1})["fond_transparent"] is False
    assert configuration.valider({"exporter_masque_alpha": None})["exporter_masque_alpha"] is False


# ------------------------- Étape 6 : cohérence de toutes les clés

@pytest.mark.parametrize("cle", sorted(configuration.DEFAUTS))
def test_cohesion_defaut_validateur_aller_retour(cle, tmp_path):
    """Étape 6 du plan chronologique : chaque clé de configuration.py a un
    défaut, un validateur, et survit à un aller-retour config.json.

    Paramétré sur TOUTES les clés de DEFAUTS : les tests au-dessus ne
    couvrent que des clés historiques (8 clés n'avaient aucun test
    d'aller-retour). Une clé ajoutée à DEFAUTS sans validation correcte
    fait échouer ce test tant qu'elle n'est pas gérée.
    """
    # 1. Défaut : la clé absente de la config reçoit sa valeur par défaut.
    valide = configuration.valider({})
    assert valide[cle] == configuration.DEFAUTS[cle]
    # 2. Validateur : None est de mauvais type pour tous les types utilisés
    #    (str, int, float, bool, list) -> la clé doit retomber sur son défaut.
    assert configuration.valider({cle: None})[cle] == configuration.DEFAUTS[cle]
    # 3. Aller-retour : la valeur validée survit à sauver -> charger.
    chemin = str(tmp_path / "config.json")
    configuration.sauver(valide, chemin)
    assert configuration.charger(chemin)[cle] == configuration.DEFAUTS[cle]


# ------------------------- Étape 13 : aperçu intermédiaire

def test_valider_apercu_tous_n_pas_borne_et_defaut():
    """Réglage « tous les N pas » : entier 0-50 (0 = off), défaut 5 ;
    toute autre valeur retombe sur le défaut (règle permanente : nouvelle
    clé = défaut + validation de type ; l'aller-retour est couvert par
    test_cohesion_defaut_validateur_aller_retour, paramétré sur DEFAUTS)."""
    assert configuration.valider({})["apercu_tous_n_pas"] == 5
    assert configuration.valider({"apercu_tous_n_pas": 0})["apercu_tous_n_pas"] == 0
    assert configuration.valider({"apercu_tous_n_pas": -3})["apercu_tous_n_pas"] == 0
    assert configuration.valider({"apercu_tous_n_pas": 999})["apercu_tous_n_pas"] == 50
    assert configuration.valider({"apercu_tous_n_pas": True})["apercu_tous_n_pas"] == 5
    assert configuration.valider({"apercu_tous_n_pas": "sept"})["apercu_tous_n_pas"] == 5
