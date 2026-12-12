# Configuration du générateur d'images (Qwen-Image-2.1).
# Standard library only : aucun import de customtkinter / torch / diffusers.
import json
import os

# Dossier du script, en absolu.
_DOSSIER = os.path.dirname(os.path.abspath(__file__))

# Résolutions officielles supportées : clé ratio -> (largeur, hauteur), multiples de 16.
RESOLUTIONS: dict[str, tuple[int, int]] = {
    # Formats officiels (défauts du dépôt Qwen-Image-2.1), ~2 MP.
    "1:1": (2048, 2048),
    "4:3": (2400, 1792),
    "3:4": (1792, 2400),
    "3:2": (2528, 1696),
    "2:3": (1696, 2528),
    "16:9": (2752, 1536),
    "9:16": (1536, 2752),
    # Variantes plus basses (~1 MP), même ratios : génération plus rapide,
    # moins de VRAM. Toujours des multiples de 16 (contrainte du VAE).
    "1:1 (1024)": (1024, 1024),
    "4:3 (1024)": (1200, 896),
    "3:4 (1024)": (896, 1200),
    "3:2 (1024)": (1264, 848),
    "2:3 (1024)": (848, 1264),
    "16:9 (1024)": (1360, 768),
    "9:16 (1024)": (768, 1360),
}

# Valeurs par défaut de l'application.
# seed = -1 -> aléatoire ; offload : "cpu" | "sequentiel" | "aucun".
DEFAUTS: dict = {
    "modele_id": "Qwen/Qwen-Image-2.1",
    "dossier_modele": os.path.join(_DOSSIER, "modeles"),
    "dossier_sortie": os.path.join(_DOSSIER, "sortie_images"),
    "chemin_modele": "",
    "prompt": "",
    "prompt_negatif": "",
    "resolution": "1:1",
    "steps": 40,
    "cfg": 1.0,
    "seed": -1,
    "seed_par_image": False,  # T2.3 : True -> une graine distincte par image
    "nombre_images": 1,
    "garder_k": 0,  # Etape 22 : meilleur de N — garder les k mieux notees (0 = off)
    "apercu_tous_n_pas": 5,  # Etape 13 : apercu pendant la generation (0 = off)
    "offload": "cpu",
    "vram_tiling": True,
    "scheduler": "euler",   # "euler" | "beta" (sigmas beta, anti-stries) |
                            # "euler_stochastique" (bruit ré-injecté, type er_sde)
                            # | "euler_animate" (pas constants, style vidéo)
                            # | "heun" (ordre 2 : deux passes par étape,
                            #           détails fins, temps de calcul ~2x)
    "shift": 0.0,           # décalage sigmas FlowMatch ; 0 = automatique
    # VAE communautaire "texture-fix" : "aucun" (VAE officiel du dépôt) ou
    # un repo HF contenant un VAE compatible (ex. texture-fix pour supprimer
    # les coutures de tuiles dans les textures).
    "vae_modele": "aucun",
    # Modeles personnalises (meme principe que vae_modele) : vide = composant
    # officiel du dépôt Qwen/Qwen-Image-2.1. Sinon, id d'un dépôt HF OU
    # chemin d'un dossier local, chargé à la place du composant officiel :
    # transformer_modele = le modèle custom (QwenImage21Transformer2DModel),
    # encodeur_modele = l'encodeur de texte (Qwen3VLForConditionalGeneration).
    "transformer_modele": "",
    "encodeur_modele": "",
    # LoRA fusionnes dans le transformer au chargement du modele : liste de
    # chemins de fichiers .safetensors locaux OU d'ids de depot HF (deux
    # chargements possibles, cf. l'onglet Paramètres). Vide = aucun LoRA.
    # lora_force : multiplicateur commun (0 = LoRA inoffensifs).
    "lora_modeles": [],
    "lora_force": 1.0,
    # T1.4 : nommage des fichiers + sous-dossier par jour optionnel.
    "nom_modele": "{date}_{seed}_{prompt10}",
    "sous_dossier_par_jour": False,
    # Mémoire : décharge le modèle (VRAM + ~30 Go de RAM) après N minutes
    # d'inactivité ; 0 = jamais. vram_max : part de la VRAM utilisable par
    # l'appli (le reste reste au bureau Windows).
    "liberer_inactif_min": 10,
    # Encodeur fp8_scaled gardé en fp8 en mémoire (-8 Go) ; False = ancien
    # chemin (déquantifié en bf16 au chargement).
    "encodeur_fp8_natif": True,
    "vram_max": 0.92,
    # Quantisation native : "auto" | "aucune" | "fp8" | "fp4".
    "quantisation": "auto",
    # T4.1 : mode transparence RGBA. fond_transparent prefixe le preambule
    # officiel au prompt (moteur.PREAMBLE_RGBA) ; exporter_masque_alpha ecrit
    # en plus le canal alpha seul (PNG de niveaux de gris) a cote de l'image.
    "fond_transparent": False,
    "exporter_masque_alpha": False,
    # Serveur LLM local force (cle de llm_local.SERVEURS) ; "" = premier
    # serveur qui répond. Modele LLM preselectionne ; "" = aucun.
    "llm_serveur": "",
    "llm_modele": "",
    # Etape 28 : jeton de l'API HTTP locale (serveur.py) ; "" = généré au
    # premier lancement du serveur, puis persisté ici.
    "api_jeton": "",
    # Etape 47 : positions mémorisées des deux séparateurs de l'interface
    # (px) : sash horizontal (colonnes réglages / aperçu+galerie) et sash
    # vertical (apercu / galerie) ; hauteur 0 = répartition par défaut.
    "largeur_colonne_reglages": 760,
    "hauteur_apercu": 0,
}

# Chemin du fichier de configuration, à côté du script.
CHEMIN_CONFIG = os.path.join(_DOSSIER, "config.json")


def resoudre_resolution(cle: str) -> tuple[int, int]:
    """Retourne (largeur, hauteur) pour une clé de RESOLUTIONS."""
    if cle not in RESOLUTIONS:
        connus = ", ".join(sorted(RESOLUTIONS))
        raise ValueError(f"Résolution inconnue : {cle!r} (clés acceptées : {connus})")
    return RESOLUTIONS[cle]


def charger(chemin: str | None = None) -> dict:
    """Charge la config (JSON) et la nettoie via valider().

    Fichier absent / vide / corrompu -> simples défauts. Clés inconnues ignorées.
    Un seul chemin de validation : valider() est utilise ici comme par l'UI,
    donc aucune clé n'est perdue, tronquée ou rejetée silencieusement (D1/D2).
    """
    fichier = chemin if chemin is not None else CHEMIN_CONFIG
    try:
        with open(fichier, "r", encoding="utf-8") as f:
            brut = json.load(f)
    except (OSError, ValueError):
        brut = {}
    return valider(brut if isinstance(brut, dict) else {})


def valider(reglages: dict) -> dict:
    """Retourne un nouveau dict nettoyé, borné et complet."""
    r = dict(DEFAUTS)
    # Copie défensive : la liste par défaut ne doit JAMAIS être mutée par
    # l'appelant (r["lora_modeles"].append(...) muterait DEFAUTS).
    r["lora_modeles"] = list(DEFAUTS["lora_modeles"])
    if not isinstance(reglages, dict):
        return _finaliser(r)
    for cle in (
        "modele_id", "dossier_modele", "dossier_sortie",
        "chemin_modele", "prompt", "prompt_negatif",
        "transformer_modele", "encodeur_modele", "llm_serveur", "llm_modele",
        "api_jeton",  # Etape 28 : jeton de l'API HTTP (serveur.py)
    ):
        v = reglages.get(cle)
        # Cle absente ou nulle -> on garde le défaut (jamais de "" involontaire).
        r[cle] = v if isinstance(v, str) else r[cle]
    for cle, (mini, maxi) in (("steps", (1, 100)), ("nombre_images", (1, 8)),
                           ("garder_k", (0, 8)),
                           # Etape 47 : séparateurs de l'interface (px).
                           ("largeur_colonne_reglages", (480, 1200)),
                           ("hauteur_apercu", (0, 1500))):
        v = reglages.get(cle)
        if isinstance(v, bool):
            v = r[cle]
        r[cle] = int(min(maxi, max(mini, v))) if isinstance(v, int) else r[cle]
    v = reglages.get("cfg")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        r["cfg"] = float(min(20.0, max(0.0, v)))
    v = reglages.get("seed")
    if isinstance(v, int) and not isinstance(v, bool):
        r["seed"] = max(-1, v)
    res = reglages.get("resolution")
    r["resolution"] = res if isinstance(res, str) and res in RESOLUTIONS else DEFAUTS["resolution"]
    off = reglages.get("offload")
    r["offload"] = off if off in ("cpu", "sequentiel", "aucun") else DEFAUTS["offload"]
    q = reglages.get("quantisation")
    r["quantisation"] = q if q in ("auto", "aucune", "fp8", "fp4") else DEFAUTS["quantisation"]
    v = reglages.get("vram_tiling")
    r["vram_tiling"] = bool(v) if isinstance(v, bool) else DEFAUTS["vram_tiling"]
    v = reglages.get("seed_par_image")  # T2.3
    r["seed_par_image"] = bool(v) if isinstance(v, bool) else DEFAUTS["seed_par_image"]
    sch = reglages.get("scheduler")
    r["scheduler"] = sch if sch in ("euler", "beta", "euler_stochastique",
                                    "euler_animate", "heun") else DEFAUTS["scheduler"]
    v = reglages.get("shift")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        r["shift"] = float(min(12.0, max(0.0, v)))
    v = reglages.get("vae_modele")
    r["vae_modele"] = v.strip() if isinstance(v, str) and v.strip() else "aucun"
    v = reglages.get("nom_modele")  # T1.4 : modele de nom configurable
    r["nom_modele"] = v.strip() if isinstance(v, str) and v.strip() else DEFAUTS["nom_modele"]
    v = reglages.get("sous_dossier_par_jour")
    r["sous_dossier_par_jour"] = bool(v) if isinstance(v, bool) else DEFAUTS["sous_dossier_par_jour"]
    v = reglages.get("encodeur_fp8_natif")
    r["encodeur_fp8_natif"] = (bool(v) if isinstance(v, bool)
                               else DEFAUTS["encodeur_fp8_natif"])
    for cle in ("fond_transparent", "exporter_masque_alpha"):  # T4.1
        v = reglages.get(cle)
        r[cle] = bool(v) if isinstance(v, bool) else DEFAUTS[cle]
    v = reglages.get("liberer_inactif_min")
    r["liberer_inactif_min"] = (int(min(240, max(0, v))) if isinstance(v, int)
                                and not isinstance(v, bool)
                                else DEFAUTS["liberer_inactif_min"])
    v = reglages.get("apercu_tous_n_pas")  # Etape 13 : 0 = off, 1-50 pas
    r["apercu_tous_n_pas"] = (int(min(50, max(0, v))) if isinstance(v, int)
                              and not isinstance(v, bool)
                              else DEFAUTS["apercu_tous_n_pas"])
    v = reglages.get("vram_max")
    r["vram_max"] = (float(min(1.0, max(0.5, v)))
                     if isinstance(v, (int, float)) and not isinstance(v, bool)
                     else DEFAUTS["vram_max"])
    v = reglages.get("lora_modeles")
    if isinstance(v, list):
        r["lora_modeles"] = [str(x).strip() for x in v
                             if isinstance(x, str) and str(x).strip()]
    v = reglages.get("lora_force")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        r["lora_force"] = float(min(2.0, max(0.0, v)))
    return _finaliser(r)


_CARACTERES_INTERDITS_WINDOWS = '\\/:*?"<>|'
# Bug 12/12/2026 : les caracteres de controle (\n, \r, \t, NUL...) ne sont
# pas « interdits Windows » au sens de la liste ci-dessus, mais cassent
# open() (Errno 22) : un prompt multiligne ou une reponse LLM colleee
# telle quelle peut en contenir. Traduits en « _ » comme les autres.
_TABLE_SANS_CONTROLE = {i: "_" for i in range(32)}
_TABLE_SANS_CONTROLE[127] = "_"
_LONGUEUR_NOM_MAX = 120  # laisse de la marge dans le chemin (limite Windows : 260)


def nom_fichier(modele, horodatage, seed, prompt):
    """Nom de base (sans extension) d'un fichier genere, sur pour Windows.

    T1.4 : remplace les placeholders du modele — {date} (AAAA-MM-JJ),
    {seed}, {prompt10} (10 premiers caracteres du prompt, « sans-prompt »
    si vide) — puis caracter interdits -> « _ », troncature, et retire
    espaces/points finaux (interdits par NTFS). Les placeholders inconnus
    sont laisses tels quels : le modele est au choix de l'utilisateur.
    Correctif 12/12/2026 : les caracteres de controle le sont aussi.
    """
    nom = (modele.replace("{date}", horodatage[:10])
                  .replace("{seed}", str(seed))
                  .replace("{prompt10}", prompt[:10] if prompt else "sans-prompt"))
    for interdit in _CARACTERES_INTERDITS_WINDOWS:
        nom = nom.replace(interdit, "_")
    nom = nom.translate(_TABLE_SANS_CONTROLE)
    return nom[:_LONGUEUR_NOM_MAX].rstrip(" .")


def _finaliser(donnees: dict) -> dict:
    """Ajoute largeur/hauteur cohérentes avec la résolution choisie."""
    largeur, hauteur = resoudre_resolution(donnees["resolution"])
    donnees["largeur"] = largeur
    donnees["hauteur"] = hauteur
    return donnees


def sauver(donnees: dict, chemin: str | None = None) -> str:
    """Écrit la config en JSON (indent 2, accents préservés) ; retourne le chemin."""
    fichier = chemin if chemin is not None else CHEMIN_CONFIG
    dossier = os.path.dirname(fichier)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    with open(fichier, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False)
    return fichier


# ------------------------------------------------- T2.4 : presets nommés
# Un preset = 9 clés (resolution, steps, cfg, scheduler, shift, vae_modele,
# offload, suffixe_prompt, prompt_negatif). presets.json porte l'ENSEMBLE
# complet des presets dès la première modification : supprimer un preset
# livré persiste ; fichier absent/corrompu -> les presets livrés, jamais
# d'exception (même contrat que config.json). « Transparence RGBA » arrive
# avec le canal alpha (T4.1, PLAN_AGENT.md).
PRESETS_DEFAUT: dict[str, dict] = {
    "Rapide (brouillon)": {
        "resolution": "1:1 (1024)", "steps": 20, "cfg": 1.0,
        "scheduler": "euler", "shift": 0.0, "vae_modele": "aucun",
        "offload": "cpu", "suffixe_prompt": "", "prompt_negatif": "",
    },
    "Qualité": {
        "resolution": "1:1", "steps": 60, "cfg": 1.0,
        "scheduler": "euler", "shift": 0.0, "vae_modele": "aucun",
        "offload": "cpu", "suffixe_prompt": "", "prompt_negatif": "",
    },
    "Haute fidélité (heun)": {
        "resolution": "1:1", "steps": 30, "cfg": 1.0,
        "scheduler": "heun", "shift": 0.0, "vae_modele": "aucun",
        "offload": "cpu", "suffixe_prompt": "", "prompt_negatif": "",
    },
    "Anti-stries (beta)": {
        "resolution": "1:1", "steps": 40, "cfg": 1.0,
        "scheduler": "beta", "shift": 0.0, "vae_modele": "aucun",
        "offload": "cpu", "suffixe_prompt": "", "prompt_negatif": "",
    },
    "ComfyUI 2.1": {
        "resolution": "1:1", "steps": 25, "cfg": 1.0,
        "scheduler": "euler", "shift": 0.0, "vae_modele": "aucun",
        "offload": "cpu", "suffixe_prompt": "", "prompt_negatif": "",
    },
}

_CLES_PRESET = ("resolution", "steps", "cfg", "scheduler", "shift",
                "vae_modele", "offload", "suffixe_prompt", "prompt_negatif")

CHEMIN_PRESETS = os.path.join(_DOSSIER, "presets.json")


def _lire_presets(chemin: str) -> dict:
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            brut = json.load(f)
    except (OSError, ValueError):
        brut = None
    if not isinstance(brut, dict):
        return {nom: dict(p) for nom, p in PRESETS_DEFAUT.items()}
    return {str(nom): dict(p) for nom, p in brut.items() if isinstance(p, dict)}


def _ecrire_presets(presets: dict, chemin: str) -> None:
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2, ensure_ascii=False)


def charger_presets(chemin: str | None = None) -> dict:
    """Retourne {nom: preset} ; les presets livrés si fichier absent/corrompu."""
    return _lire_presets(chemin if chemin is not None else CHEMIN_PRESETS)


def sauver_preset(nom: str, reglages: dict, chemin: str | None = None,
                  suffixe_prompt: str = "") -> None:
    """Enregistre (ou remplace) un preset à partir des réglages courants.

    suffixe_prompt n'est pas un réglage : il est passé à part par l'UI
    (dialogue d'enregistrement) et gravé dans le preset.
    """
    fichier = chemin if chemin is not None else CHEMIN_PRESETS
    presets = _lire_presets(fichier)
    presets[str(nom)] = {
        cle: str(suffixe_prompt) if cle == "suffixe_prompt" else reglages.get(cle)
        for cle in _CLES_PRESET
    }
    _ecrire_presets(presets, fichier)


def supprimer_preset(nom: str, chemin: str | None = None) -> None:
    """Supprime un preset (y compris un preset livré) de façon persistante."""
    fichier = chemin if chemin is not None else CHEMIN_PRESETS
    presets = _lire_presets(fichier)
    presets.pop(str(nom), None)
    _ecrire_presets(presets, fichier)


def appliquer_preset(preset: dict, reglages: dict) -> dict:
    """Fusionne un preset dans les réglages courants ; suffixe_prompt est
    ajouté au prompt. Les clés hors preset (seed, dossiers, ...) sont intactes."""
    r = dict(reglages)
    for cle in _CLES_PRESET:
        valeur = preset.get(cle)
        if cle == "suffixe_prompt":
            if valeur:
                r["prompt"] = str(r.get("prompt", "")) + str(valeur)
            continue
        if valeur is not None:
            r[cle] = valeur
    return r
