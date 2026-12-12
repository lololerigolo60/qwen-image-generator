# -*- coding: utf-8 -*-
"""Moteur d'inférence Qwen-Image-2.1 (torch + diffusers, SANS customtkinter).

torch est importé au niveau du module (classe ``LinearQuant``) ; l'import de
diffusers reste différé dans ``Moteur.charger`` pour que le module reste
importable sans diffusers.
"""

import gc
import os
import secrets
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn as nn

import telechargement


# ------------------------------------------------------------------ mémoire OS

def _rendre_ram_a_windows():
    """Rend à Windows les pages RAM libérées par Python/torch.

    Sans cela, après liberer() le processus garde son « working set » (des
    dizaines de Go) : Windows pagine alors les autres applications. No-op
    hors Windows ; tolérant à toute erreur."""
    if os.name != "nt":
        return
    try:
        import ctypes
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.EmptyWorkingSet(h)
    except Exception:
        pass


def vider_memoire(rendre_ram=True):
    """gc + cache CUDA (+ working set Windows). Sûr à appeler souvent."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if rendre_ram:
        _rendre_ram_a_windows()


def configurer_processus():
    """Garde Windows réactif pendant les calculs lourds : priorité BELOW_NORMAL
    et threads CPU de torch limités (laisse 2 cœurs au système). Idempotent."""
    try:
        if os.name == "nt":
            import ctypes
            BELOW_NORMAL = 0x00004000
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(h, BELOW_NORMAL)
    except Exception:
        pass
    try:
        import torch
        n = os.cpu_count() or 4
        torch.set_num_threads(max(2, n - 2))
    except Exception:
        pass


# ------------------------------------------------- étape 12 : estimation de VRAM

_GO = 1024 ** 3
# Poids en octets, liste de fichiers HF vérifiée (RECHERCHE.md §1/§11).
_POIDS_O = {"transformer": 14_230_284_408,   # bf16, 2 shards
            "encodeur": 17_516_282_488,      # bf16 Qwen3-VL, 4 shards
            "encodeur_fp8": 8_758_141_244,   # fp8 natif : 1 octet/poids
            "vae": 1_350_989_512}
# Pic de débruitage/décodage proportionnel aux pixels (ESTIMÉ, RECHERCHE §11.2).
_K_PAR_MPX = 7.0


def estimation_vram_gib(largeur, hauteur, reglages):
    """Estimation de la VRAM (Gio) d'une génération : pic de poids chargés
    (dépend du mode d'offload) + pic proportionnel aux pixels. Estimation
    grossière d'alerte précoce, pas une garantie (RECHERCHE.md §11)."""
    r = reglages or {}
    encodeur = _POIDS_O["encodeur_fp8" if r.get("encodeur_fp8_natif", True)
                        else "encodeur"]
    if r.get("offload", "cpu") == "aucun":
        poids = _POIDS_O["transformer"] + encodeur + _POIDS_O["vae"]
    else:  # « cpu »/« sequentiel » : seul le plus gros composant est en VRAM
        poids = max(_POIDS_O["transformer"], encodeur)
    mpx = int(largeur) * int(hauteur) / 1_000_000
    return poids / _GO + _K_PAR_MPX * mpx


def resolution_suggeree(largeur, hauteur, reglages, budget_gib):
    """Clé de RESOLUTIONS la plus grande (en pixels, strictement inférieure à
    la résolution courante) dont l'estimation tient dans le budget ; None si
    aucune ne tient (l'estimation étant monotone en pixels, RECHERCHE §11.2)."""
    import configuration  # paresseux : moteur reste independent de l'UI
    actuelle = int(largeur) * int(hauteur)
    candidates = [(l * h, cle)
                  for cle, (l, h) in configuration.RESOLUTIONS.items()
                  if l * h < actuelle
                  and estimation_vram_gib(l, h, reglages) <= budget_gib]
    return max(candidates)[1] if candidates else None


def avertissement_vram(reglages):
    """Verdict VRAM avant génération (étape 12). None = rien signaler (pas de
    CUDA, ou estimation dans le budget). Sinon (message, cle) où cle est la
    résolution inférieure conseillée (None si aucune ne tient)."""
    r = reglages or {}
    try:
        if not torch.cuda.is_available():
            return None
        totale = torch.cuda.get_device_properties(0).total_memory / _GO
    except Exception:
        return None  # sonde impossible : ne pas bloquer la génération
    largeur, hauteur = int(r.get("largeur", 0)), int(r.get("hauteur", 0))
    if largeur <= 0 or hauteur <= 0:
        return None
    fraction = float(min(1.0, max(0.5, r.get("vram_max", 0.92))))
    budget = totale * fraction
    estimee = estimation_vram_gib(largeur, hauteur, r)
    if estimee <= budget:
        return None
    message = (f"Génération {largeur}×{hauteur} : ~{estimee:.0f} Go de VRAM "
               f"estimés (poids chargés + pic de décodage proportionnel aux "
               f"pixels), budget ~{budget:.0f} Go (vram_max {fraction:.2f} "
               f"sur {totale:.0f} Go). Risque d'OOM ; le repli tiling sera "
               "plus lent.")
    return message, resolution_suggeree(largeur, hauteur, r, budget)


# Etape 14 : multiple des cotes du pipeline Qwen-Image 2.1 : vae_scale_factor
# (16, pipeline installe :207) x 2. Le pipeline arrondi lui-meme height/width a
# ce multiple (:640-642) et check_inputs exige la divisibilite (:396-398).
_MULTIPLE_TAILLE_PX = 32


def taille_sortie_reference(images):
    """(largeur, hauteur) d'une generation conditionnee par des images de
    reference (etape 14) : format de la DERNIERE image, arrondi INFERIEUR au
    multiple de 32 (identique au pipeline), plancher 32 px (images tres
    petites). RECHERCHE.md §7.3/§13."""
    w, h = images[-1].size
    return (max(_MULTIPLE_TAILLE_PX,
                int(w) // _MULTIPLE_TAILLE_PX * _MULTIPLE_TAILLE_PX),
            max(_MULTIPLE_TAILLE_PX,
                int(h) // _MULTIPLE_TAILLE_PX * _MULTIPLE_TAILLE_PX))


class ModeleAbsentError(Exception):
    """Les poids du modèle ne sont pas (complètement) présents en local."""


class ErreurCUDA(Exception):
    """CUDA indisponible ou non fonctionnel."""


class MemoireSaturee(Exception):
    """VRAM épuisée (OOM) pendant la génération."""


class GenerationAnnulee(Exception):
    """L'utilisateur a demandé l'arrêt de la génération."""


# Haute résolution : au-dessus de ce seuil en pixels (tous les formats ~4,2 MP
# dont 2048x2048), le décodage VAE SANS tuiles demande plusieurs Go d'un coup
# (OBSERVÉ en réel : OOM au F.normalize fp32, double génération via le repli
# de _appeler_avec_repli). Le tiling est donc FORCÉ dès la première passe.
# Seuil calé entre les variantes ~1,05 MP (« (1024) ») et les formats 2K.
SEUIL_HAUTE_RES_PX = 2_000_000

# Tuiles anti-coutures : le tiling par défaut de diffusers (256 px, pas 192 px)
# ne recouvre que 64 px et laisse des traces verticales visibles dans les
# textures (réglage recommandé par la communauté pour les gros modèles).
# 512 px de tuile avec pas 256 px => 256 px de recouvrement (mélange linéaire
# sur la moitié de la tuile), valeurs multiples de 16 (compression spatiale
# du VAE Qwen-Image 2.1). VAE déjà chargé en bf16 (dérive de contraste évitée).
TUILE_ANTI_COUTURE_PX = 512
PAS_ANTI_COUTURE_PX = 256

# T4.1 : préambule officiel RGBA, prefixe au prompt quand le reglage
# « fond transparent » est actif (meme chaine que le style LLM
# « rgba (transparence) », llm_local.py). Le pipeline 2.1 n'a PAS
# d'interrupteur RGBA : le canal alpha est structurel (VAE 4 canaux,
# RECHERCHE.md §7.1). Effet du preambule sur l'alpha : NON VÉRIFIÉ
# (une vraie génération avec/sans serait nécessaire pour l'établir).
PREAMBLE_RGBA = "This is an RGBA image with transparency. "


@dataclass
class ResultatGeneration:
    """Résultat de `Moteur.generer` (D5) : images, seeds RÉELLES, durée.

    `seeds` contient une entrée par image : la graine réellement passée au
    torch.Generator (jamais -1). `seed_demandee` est la valeur soumise par
    l'utilisateur (-1 = aléatoire), conservée à part pour information.
    """
    images: list
    seeds: list
    duree_s: float
    seed_demandee: int


def _charger_vae_alternatif(reglages, on_progression=None):
    """Charge un VAE alternatif (texture-fix) ou retourne None.

    Le repo doit contenir config.json + diffusion_pytorch_model.safetensors
    au format AutoencoderKLQwenImage21 (cas du VAE "texture-fix" de
    madebyollin). from_pretrained(gère le téléchargement/mise en cache.
    """
    rep = str(reglages.get("vae_modele") or "").strip()
    if not rep or rep.lower() == "aucun":
        return None
    import torch
    from diffusers import AutoencoderKLQwenImage21
    if on_progression:
        on_progression(0.04, f"Chargement du VAE alternatif ({rep})…")
    return AutoencoderKLQwenImage21.from_pretrained(
        rep, torch_dtype=torch.bfloat16)


def _deplier_gate_up(poids):
    """Poids d'un fichier unique ComfyUI -> clés diffusers : chaque
    « …img_mlp.gate_up.weight » fusionne gate+proj (2×N lignes) ; on le
    recoupe en « …img_mlp.gate_layer.weight » (1re moitié) et
    « …img_mlp.proj.weight » (2e moitié). Conversion vérifiée exactement
    égale aux tenseurs du modèle officiel."""
    for cle in [c for c in poids if c.endswith("img_mlp.gate_up.weight")]:
        valeur = poids.pop(cle)
        moitie = valeur.shape[0] // 2
        prefix = cle[: -len("img_mlp.gate_up.weight")]
        poids[prefix + "img_mlp.gate_layer.weight"] = valeur[:moitie]
        poids[prefix + "img_mlp.proj.weight"] = valeur[moitie:]
    return poids


def _dequantiser_fp8(poids):
    """Fichier unique ComfyUI « fp8_scaled » : chaque marqueur
    « …comfy_quant » signale un poids F8_E4M3 dont la vraie valeur est
    « poids.float() * …weight_scale » (échelle scalaire F32, convention
    ComfyUI). On déquantifie en bf16 et on retire les clés de quantification
    (sinon transformers les ignore silencieusement et les poids fp8 versés
    bruts donnent une image de bruit)."""
    import torch
    for cle in [c for c in poids if c.endswith(".comfy_quant")]:
        base = cle[: -len(".comfy_quant")]
        valeur = poids.get(base + ".weight")
        echelle = poids.get(base + ".weight_scale")
        if (valeur is not None and echelle is not None
                and valeur.dtype == torch.float8_e4m3fn):
            poids[base + ".weight"] = (valeur.float() * echelle).to(torch.bfloat16)
        poids.pop(cle, None)
        poids.pop(base + ".weight_scale", None)
    return poids


_LUT_FP4 = None


def _dequantiser_nvfp4(poids):
    """Fichier unique ComfyUI « nvfp4 » : chaque matrice quantifiée stocke
    ses poids en FP4 E2M1 (2 par octet uint8, l'élément PAIR dans le nibble
    HAUT), ses échelles de bloc (16 éléments le long de K) en fp8_e4m3 dans
    l'agencement « blocked » de cuBLAS (to_blocked de comfy/float.py) et une
    échelle globale F32 (…weight_scale_2). Déquantification
    w = fp4 * échelle_bloc * globale en bf16 ; retourne le dictionnaire
    inchangé s'il ne contient aucun nvfp4. Vérifié sur qwen_image_2.1_nvfp4
    (relative_rmse ~0.094, conforme à son manifeste)."""
    import torch
    cles = [c for c in poids if c.endswith(".weight_scale_2")]
    if not cles:
        return poids
    global _LUT_FP4
    if _LUT_FP4 is None:
        _LUT_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    for cle in cles:
        base = cle[: -len(".weight_scale_2")]
        w = poids.pop(base + ".weight")
        s_phys = poids.pop(base + ".weight_scale")
        globale = poids.pop(cle).item()
        poids.pop(base + ".comfy_quant", None)
        n, k = w.shape[0], w.shape[1] * 2
        nb, nc = (n + 127) // 128, (k // 16 + 3) // 4
        # Inverse de to_blocked : agencement blocked -> échelle logique [n, k/16].
        s = (s_phys.view(torch.float8_e4m3fn).float().flatten()
             .reshape(nb * nc, 32, 4, 4).transpose(1, 2)
             .reshape(nb, nc, 128, 4).permute(0, 2, 1, 3)
             .reshape(nb * 128, nc * 4)[:n, : k // 16])
        fp4 = _LUT_FP4[torch.stack([(w >> 4).long(), (w & 0xF).long()], -1)
                       .reshape(n, k)]
        poids[base + ".weight"] = (
            fp4 * s.repeat_interleave(16, dim=1) * globale).to(torch.bfloat16)
    return poids


def detecter_format_quant(poids):
    """Format de quantification d'un fichier unique ComfyUI d'après ses clés
    safetensors : « …weight_scale_2 » présent -> nvfp4, sinon « …comfy_quant »
    présent -> fp8, sinon « aucun ». Mêmes marqueurs que
    _dequantiser_nvfp4 / _dequantiser_fp8. Pur (aucun GPU, aucun torch)."""
    if any(c.endswith(".weight_scale_2") for c in poids):
        return "nvfp4"
    if any(c.endswith(".comfy_quant") for c in poids):
        return "fp8"
    return "aucun"


def chemin_quantification(format_fichier, reglages, capacites):
    """Chemin de calcul au chargement : « natif » (GEMM quantifié direct) si
    le format du fichier et les capacités du GPU permettent ce qui est
    demandé par « quantisation », sinon « bf16 » (déquantification puis
    calcul en bf16). Pur (aucun GPU, aucun torch)."""
    demande = reglages["quantisation"]
    if format_fichier == "aucun" or demande == "aucune":
        return "bf16"
    if demande == "auto":
        demande = "fp4" if format_fichier == "nvfp4" else "fp8"
    format_attendu = "nvfp4" if demande == "fp4" else "fp8"
    return ("natif" if format_fichier == format_attendu and capacites[demande]
            else "bf16")


def capacites_depuis_cap(cap):
    """Capacités GEMM quantifié déduites de la capacité de l'appareil.
    Pur (testable sans GPU) : fp8 tensor-wise demande sm_89+, le fp4
    block-wise 1x16 Blackwell (sm_100/sm_120)."""
    return {"fp8": cap[0] * 10 + cap[1] >= 89, "fp4": cap[0] >= 10}


def _canaire_fp8():
    """Canaire : petit GEMM fp8 tensor-wise reel (a [16,64] e4m3, b [64,32]
    en colonnes, échelles fp32 1.0, sortie bf16, fait F2). False sur toute
    exception (C3 : jamais de plantage dur)."""
    try:
        import torch
        a = torch.ones(16, 64, device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.ones(32, 64, device="cuda", dtype=torch.float8_e4m3fn).t()
        un = torch.ones((), device="cuda")
        out = torch._scaled_mm(a, b, un, un, out_dtype=torch.bfloat16)
        return out.shape == (16, 32)
    except Exception:
        return False


def _canaire_fp4():
    """Canaire : petit GEMM fp4 « Blockwise 1x16 » (nvfp4) réel (a uint8
    [16,32] vu en float4_e2m1fn_x2, b uint8 [32,32] vu pareil et transposé
    (colonnes), K/2=32 pour K=64 ; échelles fp8_e4m3 APLAINES de 512
    éléments (128x4 paddé, valeurs 1.0), sortie bf16, fait F4). False sur
    toute exception (C3)."""
    try:
        import torch
        un = torch.ones(512, device="cuda")
        sa = un.to(torch.float8_e4m3fn).contiguous()
        sb = un.to(torch.float8_e4m3fn).contiguous()
        a = torch.zeros(16, 32, device="cuda",
                        dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        b = torch.zeros(32, 32, device="cuda",
                        dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        out = torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.bfloat16)
        return out.shape == (16, 32)
    except Exception:
        return False


_sonde_cachee = None


def sonder_quant():
    """Canaires réels torch._scaled_mm + capacités ; mémoïsé. Sans CUDA :
    {"fp8": False, "fp4": False, "gpu": None}. Un canaire en échec désarme
    le format concerné (C3 : repli bf16, jamais de plantage)."""
    global _sonde_cachee
    if _sonde_cachee is not None:
        return _sonde_cachee
    import torch
    if not torch.cuda.is_available():
        _sonde_cachee = {"fp8": False, "fp4": False, "gpu": None}
        return _sonde_cachee
    cap = torch.cuda.get_device_capability(0)
    base = capacites_depuis_cap(cap)
    if base["fp8"]:
        base["fp8"] = _canaire_fp8()
    if base["fp4"]:
        base["fp4"] = _canaire_fp4()
    _sonde_cachee = {"fp8": base["fp8"], "fp4": base["fp4"],
                     "gpu": torch.cuda.get_device_name(0)}
    return _sonde_cachee


def _codes_fp4(v):
    """v fp32 [.., K] (~[-6, 6]) -> codes 4 bits vers la LUT F5
    (_LUT_FP4 : index 0-7 les magnitudes, bit 3 le signe), arrondi au plus
    proche (seuils aux milieux des niveaux)."""
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
                       device=v.device)
    idx = torch.bucketize(v.abs(), mid)
    return idx + 8 * (v < 0)


def _paqueter_fp4(v):
    """v fp32 [.., K] (~[-6, 6]) -> uint8 [.., K/2] : 2 poids fp4 par
    octet, l'élément PAIR dans le nibble HAUT (convention F5 de
    _dequantiser_nvfp4)."""
    c = _codes_fp4(v)
    return ((c[..., 0::2] << 4) | c[..., 1::2]).to(torch.uint8)


def _echelles_logiques(s_phys, n, kc):
    """Agencement « blocked » cuBLAS -> échelles logiques [n, kc] (kc = K/16).
    Répète l'inverse de to_blocked de _dequantiser_nvfp4 (retrouvable par
    contenu dans cette fonction)."""
    nb, nc = (n + 127) // 128, (kc + 3) // 4
    return (s_phys.view(torch.float8_e4m3fn).float().flatten()
            .reshape(nb * nc, 32, 4, 4).transpose(1, 2)
            .reshape(nb, nc, 128, 4).permute(0, 2, 1, 3)
            .reshape(nb * 128, nc * 4)[:n, :kc])


def _echelles_bloquees(s_logiques):
    """Échelles logiques [n, K/16] fp32 -> agencement « blocked » cuBLAS
    paddé 128x4 (valeurs de padding non pertinentes) APLAINI en fp8_e4m3
    contigu : la forme que torch._scaled_mm nvfp4 attend et l'inverse exact
    de l'agencement défait par _dequantiser_nvfp4 (round-trip fixé par
    test)."""
    n, kc = s_logiques.shape
    nb, nc = (n + 127) // 128, (kc + 3) // 4
    pad = s_logiques.new_zeros(nb * 128, nc * 4)
    pad[:n, :kc] = s_logiques
    return (pad.view(nb, 128, nc, 4)      # ligne logique i décomposée i = b*32+a
            .permute(0, 2, 1, 3)          # -> [nb, nc, 128, 4]
            .reshape(nb * nc, 128, 4)
            .view(nb * nc, 4, 32, 4)      # offset blocked = a*16 + b*4 + c
            .permute(0, 2, 1, 3)          # -> [nb*nc, a, b, c]
            .reshape(-1)
            .to(torch.float8_e4m3fn)
            .contiguous())


def _decouper_gate_up(base, w):
    """(base, poids) -> liste de (base_sortie, morceau) : un « …img_mlp.
    gate_up » fusionné (2N lignes) donne (« …img_mlp.gate_layer », 1re
    moitié) et (« …img_mlp.proj », 2e moitié) ; sinon [(base, w)]. La
    découpe porte sur les lignes DÉJÀ empaquetées : le K est compressé par
    octet, les lignes sont indépendantes."""
    if base.endswith("img_mlp.gate_up"):
        prefix = base[: -len("img_mlp.gate_up")]
        moitie = w.shape[0] // 2
        return [(prefix + "img_mlp.gate_layer", w[:moitie]),
                (prefix + "img_mlp.proj", w[moitie:])]
    return [(base, w)]


def _vers_poids_natifs(poids, format_fichier):
    """Convertit les groupes quantifiés d'un dictionnaire d'états ComfyUI en
    la forme des tampons LinearQuant : clés « <base>.poids », « <base>.echelle »
    et (nvfp4) « <base>.echelle_bloc », pour que load_state_dict(strict=True)
    verse dans les tampons du LinearQuant remplacé. « modules » associe chaque
    chemin de module (ex. « blocks.0.img_mlp.gate_layer ») à son format
    LinearQuant (« fp8 » / « fp4 » ; format_fichier est « fp8 » / « nvfp4 »
    d'après detecter_format_quant). La découpe gate_up se fait sur les lignes
    déjà empaquetées et, en nvfp4, les échelles logiques sont dépaisées
    (_echelles_logiques), coupées en deux puis re-bloquées par moitié
    (_echelles_bloquees) : la déquantification F5 de chaque moitié est
    EXACTEMENT la moitié de celle du tenseur fusionné (R5). Les autres clés
    du dictionnaire ne sont pas converties ; l'entrée n'est pas mutée."""
    natifs = {}
    modules = {}
    if format_fichier == "fp8":
        for cle in [c for c in poids if c.endswith(".comfy_quant")]:
            base = cle[: -len(".comfy_quant")]
            w = poids[base + ".weight"]
            ech = poids[base + ".weight_scale"].float().reshape(())
            for sortie, morceau in _decouper_gate_up(base, w):
                natifs[sortie + ".poids"] = morceau
                natifs[sortie + ".echelle"] = ech
                modules[sortie] = "fp8"
    elif format_fichier == "nvfp4":
        for cle in [c for c in poids if c.endswith(".weight_scale_2")]:
            base = cle[: -len(".weight_scale_2")]
            w = poids[base + ".weight"]            # uint8 [N, K/2]
            n, k2 = w.shape
            kc = k2 * 2 // 16
            s_log = _echelles_logiques(poids[base + ".weight_scale"], n, kc)
            ech = poids[cle].float().reshape(())
            for j, (sortie, w_m) in enumerate(_decouper_gate_up(base, w)):
                s_m = s_log[j * w_m.shape[0]:(j + 1) * w_m.shape[0]]
                natifs[sortie + ".poids"] = w_m
                natifs[sortie + ".echelle"] = ech
                natifs[sortie + ".echelle_bloc"] = _echelles_bloquees(s_m)
                modules[sortie] = "fp4"
    else:
        raise ValueError(f"format de fichier inconnu : {format_fichier!r}")
    return natifs, modules


class LinearQuant(nn.Module):
    """Linear à GEMM quantifié natif (torch._scaled_mm), format « fp8 »
    (tensor-wise, échelle ComfyUI weight_scale) ou « fp4 » (nvfp4 « Blockwise
    1x16 » : poids fp4 empaquetés F5 + échelles de bloc blocked + échelle
    globale weight_scale_2). Tampons register_buffer : suivent .to(device)
    (R3). Le format est validé au chargement par les canaires de
    sonder_quant (C3) : le forward ne se replie pas à chaud."""

    def __init__(self, format):
        super().__init__()
        if format not in ("fp8", "fp4"):
            raise ValueError(f"format LinearQuant inconnu : {format!r}")
        self.format = format
        dtype_poids = torch.float8_e4m3fn if format == "fp8" else torch.uint8
        self.register_buffer("poids", torch.empty(0, dtype=dtype_poids))
        self.register_buffer("echelle", torch.empty((), dtype=torch.float32))
        if format == "fp4":
            self.register_buffer("echelle_bloc",
                                 torch.empty(0, dtype=torch.float8_e4m3fn))

    def verser(self, poids, echelle, echelle_bloc=None):
        """Remplit les tampons vides avec les tenseurs convertis par
        _vers_poids_natifs (déjà au bon endroit ; réaffecte les tampons
        enregistrés, R3)."""
        self.poids = poids
        self.echelle = echelle
        if echelle_bloc is not None:
            self.echelle_bloc = echelle_bloc

    def forward(self, x):
        forme = x.shape
        x2 = x.reshape(-1, forme[-1])
        if self.format == "fp8":
            # Activation quantifiée à la volée, tensor-wise : s = amax/448.
            s = torch.clamp(x2.float().abs().max() / 448.0,
                            min=torch.finfo(torch.float32).tiny)
            a8 = (x2.float() / s).to(torch.float8_e4m3fn)
            # Poids [N,K] passé en colonnes (vue sans copie), échelles
            # scalaires fp32 (F2).
            out = torch._scaled_mm(a8, self.poids.t(), s, self.echelle,
                                   out_dtype=torch.bfloat16)
        else:
            # Activation quantifiée à la volée en fp4, échelles de bloc 16
            # (conventions F5), puis GEMM « Blockwise 1x16 » (F4).
            k = x2.shape[1]
            xb = x2.float().view(-1, k // 16, 16)
            sa = (xb.abs().amax(-1) / 6.0).clamp(max=448.0)
            sa = sa.to(torch.float8_e4m3fn).float()  # grille e4m3 appliquée
            denom = torch.where(sa > 0, sa, torch.ones_like(sa))
            a = _paqueter_fp4(x2.float() / denom.repeat_interleave(16, 1))
            out = torch._scaled_mm(
                a.view(torch.float4_e2m1fn_x2),
                self.poids.view(torch.float4_e2m1fn_x2).t(),
                _echelles_bloquees(sa), self.echelle_bloc,
                out_dtype=torch.bfloat16)
            out = out * self.echelle  # échelle globale des poids (F5)
        return out.reshape(*forme[:-1], out.shape[-1])


def _cles_encodeur_officiel(poids):
    """Clés d'un fichier unique ComfyUI -> clés transformers : le modèle de
    langue y est plat (« model.X ») au lieu de « model.language_model.X » ;
    visuels (« model.visual.* »), clés déjà imbriquées et tête de sortie
    sont conservés tels quels."""
    return {
        ("model.language_model." + c[len("model."):]
         if c.startswith("model.")
         and not c.startswith(("model.language_model.", "model.visual."))
         else c): v
        for c, v in poids.items()
    }


def _raison_repli(format_fichier, demande, sonde):
    """Raison française du repli bf16 alors que le fichier est quantisé
    (C3 : le message de progression la nomme). Toute exception est avalée :
    au pire « GPU sans support natif »."""
    if demande == "aucune":
        return "mode « quantisation » sur aucune"
    # « auto » suit le format du fichier (même résolution que
    # chemin_quantification) : nvfp4 -> fp4, sinon fp8. La raison nomme alors
    # le format effectif, pas « auto ».
    mode = demande
    if demande == "auto":
        mode = "fp4" if format_fichier == "nvfp4" else "fp8"
    attendu = "nvfp4" if mode == "fp4" else "fp8"
    if format_fichier != attendu:
        return f"fichier en {format_fichier}, mode demandé {demande}"
    if not sonde.get(mode):
        try:
            base = capacites_depuis_cap(torch.cuda.get_device_capability(0))
        except Exception:
            base = {}
        if not base.get(mode):
            return f"GPU sans support natif {mode}"
        return f"canaire {mode} en échec"
    return "quantisation native indisponible"


def _charger_transformer_natif(config, poids, format_fichier):
    """Construit le transformer depuis `config` en gardant les Linear
    quantifiés en mémoire native (LinearQuant : GEMM torch._scaled_mm, poids
    fp8/fp4 tels quels en VRAM). Les tampons LinearQuant portent les noms
    produits par _vers_poids_natifs (« <module>.poids », « <module>.echelle »,
    « <module>.echelle_bloc ») ; le reste des poids est plié (gate_up) puis
    versé strictement avec. Lève une exception sur tout problème : l'appelant
    retombe alors sur le chemin bf16 (C3)."""
    from diffusers import QwenImage21Transformer2DModel
    from diffusers.models.modeling_utils import no_init_weights

    natifs, modules = _vers_poids_natifs(poids, format_fichier)
    # Clés des groupes quantifiés (poids + échelles + marqueurs) : remplacées
    # par les tampons LinearQuant, donc exclues du dictionnaire versé tel quel.
    marqueur = ".weight_scale_2" if format_fichier == "nvfp4" else ".comfy_quant"
    cles_groupe = set()
    for cle in poids:
        if cle.endswith(marqueur):
            base = cle[: -len(marqueur)]
            cles_groupe.update((base + ".weight", base + ".weight_scale",
                                base + ".weight_scale_2", base + ".comfy_quant"))
    reste = _deplier_gate_up({c: v for c, v in poids.items()
                              if c not in cles_groupe})
    dtype_avant = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with no_init_weights():
            modele = QwenImage21Transformer2DModel.from_config(config)
    finally:
        torch.set_default_dtype(dtype_avant)
    for chemin_module, fmt in modules.items():
        lin = modele.get_submodule(chemin_module)
        if not isinstance(lin, nn.Linear):
            raise RuntimeError(f"{chemin_module} n'est pas un Linear")
        parent_nom, _, nom = chemin_module.rpartition(".")
        parent = modele.get_submodule(parent_nom) if parent_nom else modele
        lq = LinearQuant(fmt)
        lq.verser(natifs[chemin_module + ".poids"],
                  natifs[chemin_module + ".echelle"],
                  natifs.get(chemin_module + ".echelle_bloc"))
        setattr(parent, nom, lq)
    sd = dict(reste)
    sd.update(natifs)
    modele.load_state_dict(sd, strict=True)
    return modele


def _charger_transformer_alternatif(reglages, on_progression=None):
    """Charge le modèle custom (transformer) ou retourne None.

    transformer_modele : id d'un dépôt HF, chemin d'un dossier local OU
    d'un fichier .safetensors unique (format ComfyUI, converti ; bf16 ou
    nvfp4, déquantifié en bf16 au chargement) ou gardé quantifié natif via
    torch._scaled_mm si reglages["quantisation"] le permet ; vide ->
    transformer officiel du dépôt. Même contrat que _charger_vae_alternatif.
    Un LoRA actif (reglages["lora_modeles"]) impose le chemin bf16 : la
    fusion W += force·B@A n'est pas possible sur les tampons quantifiés.
    """
    src = str(reglages.get("transformer_modele") or "").strip()
    if not src:
        return None
    import torch
    from diffusers import QwenImage21Transformer2DModel
    if on_progression:
        on_progression(0.05, f"Chargement du modèle custom ({src})…")
    if os.path.isfile(src):
        # Fichier unique : from_pretrained exige un config.json à côté des
        # poids. On construit donc le modèle depuis la config du modèle
        # officiel de base, on déplie les poids fusionnés et on les verse
        # strictement. no_init_weights + dtype bf16 : allocation sans
        # initialisation (pas de fp32 aléatoire) ; les tenseurs calculés
        # à l'init (rope) restent réels et en float32, comme au chargement
        # officiel (vérifié par sonde).
        # Un fichier quantifié (fp8/fp4) est GARDÉ en mémoire native si le
        # mode « quantisation » le permet et que le GPU le supporte (sonde) ;
        # sinon déquantifié en bf16 avec message de repli (C3 : jamais de
        # plantage dur, le repli nomme sa raison).
        import json
        from diffusers.models.modeling_utils import no_init_weights
        from safetensors.torch import load_file
        with open(os.path.join(telechargement.dossier_modele(reglages),
                               "transformer", "config.json"),
                  encoding="utf-8") as f:
            config = json.load(f)
        poids = load_file(src)
        format_fichier = detecter_format_quant(poids)
        demande = reglages.get("quantisation") or "aucune"
        sonde = sonder_quant()
        chemin = chemin_quantification(
            format_fichier, {"quantisation": demande}, sonde)
        # LoRA actif : la fusion (W += force * B @ A) exige un vrai poids
        # « .weight » bf16 ; les tampons quantifiés (LinearQuant) ne sont pas
        # fusionnables -> repli bf16 forcé (message nommé ci-dessous).
        loras = [str(x).strip() for x in (reglages.get("lora_modeles") or [])
                 if str(x).strip()]
        if chemin == "natif" and not loras:
            try:
                modele = _charger_transformer_natif(config, poids,
                                                    format_fichier)
            except Exception as e:
                if on_progression:
                    on_progression(
                        0.4, f"Quantisation native indisponible ({e}) : "
                             "déquantification bf16")
                vider_memoire(rendre_ram=False)
            else:
                if on_progression:
                    on_progression(
                        0.5, f"Transformer quantifié natif "
                             f"({format_fichier}) en VRAM")
                return modele
        elif format_fichier != "aucun" and on_progression:
            raison = ("LoRA actif : fusion dans les poids bf16" if loras
                      else _raison_repli(format_fichier, demande, sonde))
            on_progression(
                0.4, "Quantisation native indisponible ("
                     f"{raison}) : déquantification bf16")
        poids = _deplier_gate_up(_dequantiser_fp8(_dequantiser_nvfp4(poids)))
        dtype_avant = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with no_init_weights():
                modele = QwenImage21Transformer2DModel.from_config(config)
        finally:
            torch.set_default_dtype(dtype_avant)
        modele.load_state_dict(poids, strict=True)
        return modele
    return QwenImage21Transformer2DModel.from_pretrained(
        src, torch_dtype=torch.bfloat16)


# ---------------------------------------------------------------------- LoRA
# Les LoRA (onglet « Paramètres ») sont FUSIONNÉS dans les poids bf16 du
# transformer au chargement du modèle : W += force * (B @ A). Pas de
# dépendance peft : la récupération ET la conversion des clés (formats
# diffusers / ComfyUI « lora_unet_ », alpha intégré) sont déléguées à
# diffusers (QwenImageLoraLoaderMixin.lora_state_dict, sans peft).
# Conséquence assumée : un transformer quantifié natif (LinearQuant, poids
# fp8/fp4 sans « .weight ») n'est pas fusionnable -> _charger_transformer_
# alternatif force alors le chemin bf16 quand un LoRA est actif.


def _fusionner_lora(modele, etat, force):
    """Fusionne un état LoRA (clés déjà converties par diffusers) dans les
    poids du transformer : pour chaque module, W += force * (B @ A) en bf16
    (produit calculé en fp32). L'alpha est déjà intégré par diffusers ; un
    « .alpha » subsistant (fichier non converti) est replié ici (alpha/rang).
    Les clés « *.diff » (deltas directs de poids, ex. norms QK du LoRA turbo
    officiel) sont fusionnées telles quelles : W += force * diff.
    Les clés « text_encoder.* » sont ignorées (LoRA de DiT uniquement).
    Retourne (appliqués, manqués) : manqués = clés ciblées non fusionnées
    (module absent, forme incohérente, B manquant)."""
    import torch
    cles = {}
    for cle, valeur in etat.items():
        for prefixe in ("transformer.", "diffusion_model."):
            if cle.startswith(prefixe):
                cle = cle[len(prefixe):]
                break
        if cle.startswith("text_encoder."):
            continue
        cles[cle] = valeur
    # Paires A/B par module cible, dans les deux conventions de suffixe.
    modules = {}
    for cle in sorted(cles):
        for suffixe_a, suffixe_b in ((".lora_A.weight", ".lora_B.weight"),
                                     (".lora_down.weight", ".lora_up.weight")):
            if cle.endswith(suffixe_a):
                modules[cle[: -len(suffixe_a)]] = (suffixe_a, suffixe_b)
                break
    appliqués, manqués = 0, []
    for base, (suffixe_a, suffixe_b) in modules.items():
        a = cles[base + suffixe_a]
        cle_b = base + suffixe_b
        b = cles.get(cle_b)
        if b is None:
            manqués.append(base + suffixe_a)
            continue
        try:
            poids = getattr(modele.get_submodule(base), "weight", None)
        except AttributeError:
            poids = None  # module absent du transformer
        if (not torch.is_tensor(poids)
                or b.shape[0] != poids.shape[0] or a.shape[1] != poids.shape[1]
                or b.shape[1] != a.shape[0]):
            manqués.append(base + suffixe_a)
            continue
        echelle = 1.0
        alpha = cles.get(base + ".alpha")
        if torch.is_tensor(alpha):
            echelle = float(alpha.item()) / float(a.shape[0])
        with torch.no_grad():
            poids.data.add_(((b.float() @ a.float()) * (force * echelle))
                            .to(poids.dtype))
        appliqués += 1
    # Clés « *.diff » : delta direct du poids du module cible (pas de A/B).
    for cle in sorted(cles):
        if not cle.endswith(".diff"):
            continue
        base, delta = cle[: -len(".diff")], cles[cle]
        try:
            poids = getattr(modele.get_submodule(base), "weight", None)
        except AttributeError:
            poids = None
        if not torch.is_tensor(poids) or tuple(poids.shape) != tuple(delta.shape):
            manqués.append(cle)
            continue
        with torch.no_grad():
            poids.data.add_((delta.float() * force).to(poids.dtype))
        appliqués += 1
    return appliqués, manqués


def _scinder_gate_up(etat):
    """Scinde les paires « img_mlp.gate_up » (gate+proj FUSIONNÉS dans les
    checkpoints ComfyUI, 2×N lignes) en deux paires « img_mlp.gate_layer »
    (1re moitié) et « img_mlp.proj » (2e moitié) : c'est la structure du
    transformer Qwen-Image-2.1, et la même convention que _deplier_gate_up
    (vérifiée contre les tenseurs officiels). Le LoRA turbo officiel
    Qwen-Image-2.1 l'utilise ; sans scission, ses 32 paires ne fusionnent
    pas (module absent). Sinon : état inchangé."""
    suffixe = ".img_mlp.gate_up.lora_A.weight"
    cles_a = [k for k in etat if k.endswith(suffixe)]
    if not cles_a:
        return etat
    etat = dict(etat)
    for cle_a in cles_a:
        prefix = cle_a[: -len(suffixe)]
        cle_b = prefix + ".img_mlp.gate_up.lora_B.weight"
        b = etat.get(cle_b)
        if b is None:
            continue  # paire incohérente : laissée telle quelle (comptée manquée)
        a = etat.pop(cle_a)
        etat.pop(cle_b)
        moitie = b.shape[0] // 2
        for sous, morceaux in (("gate_layer", b[:moitie]), ("proj", b[moitie:])):
            etat[f"{prefix}.img_mlp.{sous}.lora_A.weight"] = a
            etat[f"{prefix}.img_mlp.{sous}.lora_B.weight"] = morceaux
    return etat


def _etat_lora(src):
    """Charge et convertit un LoRA (fichier local ou dépôt HF) au format
    diffusers, prêt pour _fusionner_lora. Deux tolérances :
    - clés « *.diff » que le convertisseur de diffusers ne connaît pas (le
      LoRA turbo officiel Qwen-Image-2.1 en contient 65, deltas de norms
      quasi nuls) : elles y font lever une ValueError (« state_dict should
      be empty »). Pour un fichier local, elles sont écartées avant
      conversion puis rendues avec l'état (fusion directe W += force*diff).
    - paires « img_mlp.gate_up » fusionnées : scindées (_scinder_gate_up).
    Dépôt HF : conversion directe (les clés « .diff » y font remonter
    l'erreur diffusers telle quelle)."""
    from diffusers import QwenImage21Pipeline
    if os.path.isfile(src):
        from safetensors.torch import load_file
        brut = load_file(src)
        diffs = {k: v for k, v in brut.items() if k.endswith(".diff")}
        if diffs:
            pairs = {k: v for k, v in brut.items() if not k.endswith(".diff")}
            etat = {**QwenImage21Pipeline.lora_state_dict(pairs), **diffs}
        else:
            etat = QwenImage21Pipeline.lora_state_dict(src)
    else:
        etat = QwenImage21Pipeline.lora_state_dict(src)
    return _scinder_gate_up(etat)


def _appliquer_loras(pipe, reglages, on_progression=None):
    """Fusionne tous les LoRA de reglages["lora_modeles"] dans le transformer
    du pipeline (AVANT l'offload : poids encore sur le CPU). Chaque entrée est
    un fichier .safetensors local OU un id de dépôt HF. Lève une exception si
    un LoRA ne fusionne AUCUN module (format incompatible)."""
    loras = [str(x).strip() for x in (reglages.get("lora_modeles") or [])
             if str(x).strip()]
    if not loras:
        return
    force = float(reglages.get("lora_force", 1.0))
    for src in loras:
        nom = os.path.basename(src.replace("\\", "/").rstrip("/")) or src
        if on_progression:
            on_progression(0.55, f"Chargement du LoRA ({nom})…")
        etat = _etat_lora(src)
        appliqués, manqués = _fusionner_lora(pipe.transformer, etat, force)
        if appliqués == 0:
            raise RuntimeError(
                f"Aucun module du transformer ne correspond au LoRA « {nom} » "
                f"({len(manqués)} clés non fusionnées, ex. {manqués[:2]}). "
                "Format incompatible (attendu : LoRA Qwen-Image).")
        if on_progression:
            on_progression(
                0.58, f"LoRA « {nom} » fusionné ({appliqués} modules"
                + (f", {len(manqués)} ignorés)" if manqués else ")"))


_FP8_LINEAR = None


def _fp8_linear_cls():
    """Classe Fp8Linear (définie à la demande : torch n'est pas importé avant)."""
    global _FP8_LINEAR
    if _FP8_LINEAR is None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class Fp8Linear(nn.Module):
            """Linear à poids fp8_e4m3 + échelle scalaire (ComfyUI fp8_scaled).

            Le poids reste en fp8 (1 octet/poids) ; seule la couche en cours
            de calcul est déquantifiée (temporaire). Le poids est stocké en
            uint8 (vue) : un `.to(bfloat16)` du modèle ne le convertit donc
            jamais, seul le device change. L'échelle est un float Python."""

            def __init__(self, w_fp8, echelle, biais, in_features, out_features):
                super().__init__()
                self.in_features = in_features
                self.out_features = out_features
                self.register_buffer(
                    "poids_u8", w_fp8.view(torch.uint8), persistent=False)
                self.echelle = float(echelle)
                self.bias = (None if biais is None else
                             nn.Parameter(biais.detach(), requires_grad=False))

            def forward(self, x):
                w = self.poids_u8.view(torch.float8_e4m3fn)
                w = (w.to(torch.float32) * self.echelle).to(x.dtype)
                b = None if self.bias is None else self.bias.to(x.dtype)
                return F.linear(x, w, b)

            def extra_repr(self):
                return (f"in_features={self.in_features}, "
                        f"out_features={self.out_features}, fp8=True")

        _FP8_LINEAR = Fp8Linear
    return _FP8_LINEAR


def _garde_fou_encodeur(poids, dossier_te):
    """Rejette tout de suite un encodeur de mauvaise dimension (un 4B
    échouerait après ~7 min de chargement complet)."""
    import json
    with open(os.path.join(dossier_te, "config.json"), encoding="utf-8") as f:
        hidden_officiel = json.load(f)["text_config"]["hidden_size"]
    emb = poids.get("model.language_model.embed_tokens.weight")
    if emb is not None and emb.shape[-1] != hidden_officiel:
        raise ModeleAbsentError(
            _MESSAGE_ENCODEUR + f" Détail : hidden {emb.shape[-1]} ≠ "
                                f"{hidden_officiel} attendu.")


_MESSAGE_ENCODEUR = (
    "encodeur incompatible avec le pipeline Qwen-Image-2.1 : "
    "seul un Qwen3-VL 8B (même dimension que l'officiel, bf16 ou "
    "fp8_scaled) convient ; un fichier 4B a d'autres dimensions. "
    "Laissez le champ vide pour l'encodeur officiel.")


def _charger_encodeur_fp8_natif(src, dossier_te):
    """Encodeur « fp8_scaled » chargé SANS déquantification globale.

    Les Linear quantifiés (marqueur « …comfy_quant ») sont remplacés par
    Fp8Linear : leurs poids restent en fp8 (~8 Go au lieu de ~16 Go en bf16).
    Retourne None si le fichier ne contient aucune couche fp8_scaled (le
    chemin classique s'applique) ; lève une exception en cas de problème
    (l'appelant retombe alors sur le chemin classique)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration
    try:  # transformers >= 5
        from transformers.initialization import no_init_weights
    except ImportError:  # transformers 4.x
        from transformers.modeling_utils import no_init_weights

    poids = _cles_encodeur_officiel(load_file(src))
    suffixe = ".comfy_quant"
    bases = [c[: -len(suffixe)] for c in poids if c.endswith(suffixe)]
    if not bases:
        return None
    _garde_fou_encodeur(poids, dossier_te)

    config = AutoConfig.from_pretrained(dossier_te)
    with no_init_weights():
        try:
            modele = Qwen3VLForConditionalGeneration._from_config(
                config, dtype=torch.bfloat16)
        except TypeError:  # transformers plus ancien
            modele = Qwen3VLForConditionalGeneration._from_config(
                config, torch_dtype=torch.bfloat16)

    Fp8Linear = _fp8_linear_cls()
    remplaces = 0
    for base in bases:
        w = poids.get(base + ".weight")
        echelle = poids.get(base + ".weight_scale")
        marqueur = poids.pop(base + suffixe)
        del marqueur
        if w is None or echelle is None:
            raise RuntimeError(f"couche fp8 incomplète : {base}")
        poids.pop(base + ".weight_scale")
        if w.dtype != torch.float8_e4m3fn or echelle.numel() != 1:
            # Cas atypique (poids non fp8, échelle par ligne) : déquantifié
            # comme avant, pour cette seule couche.
            if w.dtype == torch.float8_e4m3fn:
                poids[base + ".weight"] = (w.float() * echelle).to(torch.bfloat16)
            continue
        lin = modele.get_submodule(base)
        if not isinstance(lin, torch.nn.Linear):
            raise RuntimeError(f"{base} n'est pas un Linear")
        biais = poids.pop(base + ".bias", None)
        if biais is not None:
            biais = biais.to(torch.bfloat16)
        elif lin.bias is not None:
            raise RuntimeError(f"biais manquant pour {base}")
        parent_nom, _, nom = base.rpartition(".")
        parent = modele.get_submodule(parent_nom) if parent_nom else modele
        setattr(parent, nom, Fp8Linear(
            poids.pop(base + ".weight"), echelle.item(), biais,
            lin.in_features, lin.out_features))
        del lin  # libère le poids bf16 d'origine au fur et à mesure
        remplaces += 1

    resultat = modele.load_state_dict(poids, strict=False)
    del poids
    manquantes = [k for k in resultat.missing_keys if k != "lm_head.weight"]
    if manquantes:
        raise RuntimeError(f"poids manquants : {manquantes[:5]}")
    if "lm_head.weight" in resultat.missing_keys:
        modele.tie_weights()
    modele.eval()
    modele.requires_grad_(False)
    print(f"[moteur] Encodeur fp8 natif : {remplaces} couches gardées en fp8 "
          f"({len(resultat.unexpected_keys)} clés ignorées).")
    return modele


def _charger_encodeur_alternatif(reglages, on_progression=None):
    """Charge l'encodeur de texte custom ou retourne None.

    encodeur_modele : même convention que transformer_modele (dépôt HF,
    dossier local, fichier .safetensors unique ou vide = officiel). Le
    processor (tokenizer) officiel du dépôt est conservé : un encodeur
    custom est un Qwen3-VL affin sur la même base (vocabulaire identique).
    """
    src = str(reglages.get("encodeur_modele") or "").strip()
    if not src:
        return None
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    if on_progression:
        on_progression(0.06, f"Chargement de l'encodeur custom ({src})…")
    if os.path.isfile(src):
        # Fichier unique : config officielle du sous-dossier text_encoder/
        # de la base + poids reindexés ; from_pretrained(config=…,
        # state_dict=…) les verse sans rien réécrire au disque.
        import json
        from safetensors.torch import load_file
        dossier_te = os.path.join(telechargement.dossier_modele(reglages),
                                  "text_encoder")
        if reglages.get("encodeur_fp8_natif", True):
            # Chemin économe : poids fp8 conservés (~8 Go de RAM/VRAM en
            # moins). Tout échec -> repli silencieux sur le chemin classique.
            try:
                modele = _charger_encodeur_fp8_natif(src, dossier_te)
                if modele is not None:
                    return modele
            except ModeleAbsentError:
                raise
            except Exception as e:
                print(f"[moteur] Encodeur fp8 natif indisponible ({e}) ; "
                      "chargement classique (déquantifié en bf16).")
                vider_memoire(rendre_ram=False)
        poids = _cles_encodeur_officiel(_dequantiser_fp8(load_file(src)))
        _garde_fou_encodeur(poids, dossier_te)
        try:
            # None en positionnel : pas de depot/dossier de poids, la config
            # et les poids viennent de nos deux arguments (strategie documentee
            # « config + state_dict » de from_pretrained).
            return Qwen3VLForConditionalGeneration.from_pretrained(
                None, config=dossier_te, state_dict=poids,
                dtype=torch.bfloat16)
        except Exception as e:
            raise ModeleAbsentError(
                _MESSAGE_ENCODEUR + f" Détail : {str(e)[:200]}") from e
    return Qwen3VLForConditionalGeneration.from_pretrained(
        src, torch_dtype=torch.bfloat16)


_HEUN_CLASSE = None


def _classe_heun():
    """FlowMatchHeunDiscreteScheduler compatible avec QwenImage21Pipeline.

    La classe native (diffusers) n'accepte que set_timesteps(steps, device),
    alors que le pipeline passe sigmas et mu (retrieve_timesteps) -> ValueError.
    Le sous-classe ci-dessous refait le calendrier natif (grille uniforme puis
    double visite des sigmas : deux passes modèle par étape, ordre 2) en
    ajoutant le décalage exponentiel (mu) identique au scheduler Euler
    officiel ; si use_dynamic_shifting est False (shift manuel > 0), mu est
    ignoré et le décalage constant config.shift s'applique. Import diffusers
    différé (contrat d'import du module)."""
    global _HEUN_CLASSE
    if _HEUN_CLASSE is None:
        import math

        from diffusers import FlowMatchHeunDiscreteScheduler

        class _HeunQwen(FlowMatchHeunDiscreteScheduler):
            def set_timesteps(self, num_inference_steps=None, device=None,
                              sigmas=None, mu=None, **kwargs):
                T = int(self.config.num_train_timesteps)
                if sigmas is not None:
                    sig = torch.as_tensor(sigmas, dtype=torch.float32)
                    num_inference_steps = int(sig.shape[0])
                else:
                    # Grille native de Heun (uniforme entre sigma_max/sigma_min).
                    sig = torch.linspace(float(self.sigma_max),
                                         float(self.sigma_min),
                                         num_inference_steps)
                if (bool(self.config.get("use_dynamic_shifting", False))
                        and mu is not None):
                    # Décalage exponentiel (identique à _time_shift_exponential
                    # de FlowMatchEulerDiscreteScheduler) : s'adapte à la
                    # résolution via mu calculé par le pipeline.
                    e = math.exp(float(mu))
                    sig = e / (e + (1.0 / sig - 1.0))
                else:
                    s = float(self.config.shift)
                    sig = s * sig / (1 + (s - 1) * sig)
                sig = sig.to(dtype=torch.float32, device=device)
                ts = sig * T
                # Ordre 2 : chaque sigmas (hors premier) est visité deux fois.
                ts = torch.cat([ts[:1], ts[1:].repeat_interleave(2)])
                self.timesteps = ts.to(device=device)
                sig0 = torch.cat([sig, torch.zeros(1, device=sig.device)])
                self.sigmas = torch.cat([sig0[:1], sig0[1:-1].repeat_interleave(2),
                                         sig0[-1:]])
                self.prev_derivative = None
                self.dt = None
                self._step_index = None
                self._begin_index = None
                self.num_inference_steps = num_inference_steps

        _HEUN_CLASSE = _HeunQwen
    return _HEUN_CLASSE


class Moteur:
    """Chargement du pipeline, génération, annulation, libération VRAM."""

    def __init__(self, reglages: dict):
        self.reglages = dict(reglages) if isinstance(reglages, dict) else dict()
        self._pipe = None
        self._annuler = threading.Event()
        self._travail = 0              # >0 : chargement/génération en cours
        self._t_dernier = time.monotonic()
        self._verrou_travail = threading.Lock()

    # ------------------------------------------------------------------ état

    def est_charge(self) -> bool:
        return self._pipe is not None

    def doit_recharger(self, reglages) -> bool:
        """True si `reglages` diffère sur un point STRUCTURANT (mémoire/VAE/
        dossier du modèle) des réglages avec quoi le moteur a été chargé.
        steps/cfg/seed/prompt s'appliquent à chaud : jamais de rechargement."""
        cles = ("offload", "vae_modele", "vram_tiling",
                "dossier_modele", "chemin_modele",
                "transformer_modele", "encodeur_modele", "encodeur_fp8_natif",
                "quantisation", "lora_modeles", "lora_force")
        frais = reglages if isinstance(reglages, dict) else {}
        return any(self.reglages.get(cle) != frais.get(cle) for cle in cles)

    def _debut_travail(self):
        with self._verrou_travail:
            self._travail += 1

    def _fin_travail(self):
        with self._verrou_travail:
            self._travail = max(0, self._travail - 1)
            self._t_dernier = time.monotonic()

    def inactif_depuis_s(self):
        """Secondes d'inactivité du moteur ; 0.0 s'il travaille ou n'est pas chargé."""
        if self._pipe is None or self._travail > 0:
            return 0.0
        return time.monotonic() - self._t_dernier

    @property
    def device(self):
        """Device du pipeline APRÈS chargement (déplacé par l'offload), sinon None."""
        if self._pipe is None:
            return None
        try:
            dev = self._pipe.device
        except Exception:
            return None
        # Offload «sequentiel» : diffusers met les composants sur «meta» (les
        # poids réels vivent dans les hooks accelerate) et pipe.device rend
        # alors meta, que torch.Generator refuse («META device type not an
        # accelerator»). Le calcul a lieu sur le GPU : CUDA est garanti
        # disponible (charger() lève ErreurCUDA sinon).
        if getattr(dev, "type", None) == "meta" and torch.cuda.is_available():
            return torch.device("cuda")
        return dev

    # ---------------------------------------------------------------- charge

    def charger(self, reglages, on_progression=None) -> None:
        self._debut_travail()
        try:
            self._charger(reglages, on_progression)
        finally:
            vider_memoire()
            self._fin_travail()

    def _charger(self, reglages, on_progression=None) -> None:
        # D3 : les réglages sont REÇUS à chaque chargement (plus de figeage
        # utile : l'UI passe l'instantané frais, les changements structurants
        # sont détectés par doit_recharger).
        self.reglages = dict(reglages) if isinstance(reglages, dict) else dict()
        reglages = self.reglages
        etat = telechargement.etat_modele(reglages)
        if not etat["complet"]:
            manquants = ", ".join(etat["manquant"][:6])
            plus = "…" if len(etat["manquant"]) > 6 else ""
            raise ModeleAbsentError(
                "Le modèle n'est pas téléchargé en local (un téléchargement est "
                f"nécessaire). Fichiers manquants : {manquants}{plus}. "
                "Utilisez telechargement.telecharger(...) avant de charger le moteur."
            )

        import torch
        if not torch.cuda.is_available():
            raise ErreurCUDA(
                "CUDA n'est pas disponible : impossible de charger le modèle "
                "Qwen-Image-2.1. Vérifiez le pilote NVIDIA et l'installation "
                "de torch avec support CUDA (wheel cu128)."
            )
        from diffusers import QwenImage21Pipeline

        # Windows : laisser de la VRAM au bureau (DWM) et empêcher le pilote de
        # déborder dans la RAM « partagée » (très lent) : on plafonne torch, un
        # dépassement devient un OOM propre (MemoireSaturee) au lieu d'un gel.
        configurer_processus()
        try:
            fraction = float(reglages.get("vram_max", 0.92))
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, max(0.5, fraction)))
        except Exception:
            pass

        def _progres(f, m):
            if on_progression:
                on_progression(f, m)

        _progres(0.05, "Chargement du pipeline Qwen-Image-2.1 (~31 Go)…")
        # from_pretrained accepte directement le dossier local s'il contient
        # model_index.json (c'est le format écrit par snapshot_download).
        dossier = telechargement.dossier_modele(reglages)
        # VAE alternatif éventuel (téléchargé/mis en cache par from_pretrained).
        try:
            vae = _charger_vae_alternatif(reglages, _progres)
        except Exception as e:
            raise ModeleAbsentError(
                "Impossible de charger le VAE alternatif (réseau ou repo "
                f"invalide) : {e}"
            ) from e
        # Modeles personnalises eventuels (modele custom et/ou encodeur) :
        # charges AVANT from_pretrained et passes en kwargs -> le
        # sous-dossier officiel correspondant n'est pas lu au disque
        # (diffusers 0.43 : passed_class_obj, pipeline_utils.py from_pretrained).
        try:
            transformer = _charger_transformer_alternatif(reglages, _progres)
        except ModeleAbsentError:
            raise  # message déjà explicite (fichier incompatible, etc.)
        except Exception as e:
            raise ModeleAbsentError(
                "Impossible de charger le modèle custom (dépôt/dossier "
                f"invalide ou réseau KO) : {e}"
            ) from e
        vider_memoire(rendre_ram=False)  # libère le dict de poids du transformer
        try:
            encodeur = _charger_encodeur_alternatif(reglages, _progres)
        except ModeleAbsentError:
            raise  # message déjà explicite (fichier incompatible, etc.)
        except Exception as e:
            raise ModeleAbsentError(
                "Impossible de charger l'encodeur custom (dépôt/dossier "
                f"invalide ou réseau KO) : {e}"
            ) from e
        vider_memoire(rendre_ram=False)  # libère le dict fp8 de l'encodeur
        # ATTENTION : dans diffusers 0.43, from_pretrained(vae=None) ne
        # charge PAS le VAE du dépôt — il laisse self.vae à None. On ne
        # passe donc vae= que si un VAE alternatif a été chargé, et on
        # remplace le VAE après coup dans ce cas (chemin officiel du README
        # texture-fix : construire pipe d'abord, puis pipe.vae = vae).
        kw_pipe = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
        if vae is not None:
            kw_pipe["vae"] = vae
        if transformer is not None:
            kw_pipe["transformer"] = transformer
        if encodeur is not None:
            kw_pipe["text_encoder"] = encodeur
        try:
            # Le VAE alternatif est TOUJOURS posé après coup (pipe.vae = ...),
            # jamais passé à from_pretrained : dans diffusers 0.43, un kwarg
            # vae non-None peut être écrasé/ignoré par load_sub_model.
            pipe = QwenImage21Pipeline.from_pretrained(
                dossier,
                **kw_pipe,
            )
            if vae is not None:
                pipe.vae = vae
        except Exception as e:
            if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
                raise MemoireSaturee(
                    "Mémoire épuisée pendant le chargement ; relancez avec un "
                    "offload séquentiel (réglage « offload » = « séquentiel »)."
                ) from e
            raise

        # Garde-fou D4 : le pipeline doit TOUJOURS avoir un VAE (sinon
        # AttributeError sur self.vae.dtype pendant la génération). from_pretrained
        # charge le sous-dossier vae/ selon model_index.json, mais on vérifie et
        # on rattrape explicitement. Posé AVANT l'offload : enable_model_cpu_offload
        # découvre les composants à l'activation, l'assignation est donc prise en
        # compte (vérifié dans diffusers 0.43 : pipeline_utils.py load_sub_model /
        # enable_model_cpu_offload).
        if getattr(pipe, "vae", None) is None:
            sous_dossier_vae = os.path.join(dossier, "vae")
            if not os.path.isdir(sous_dossier_vae):
                raise ModeleAbsentError(
                    "Le modèle local est incomplet : sous-dossier « vae » absent "
                    f"({sous_dossier_vae}). Le pipeline ne peut pas démarrer sans "
                    "VAE ; relancez le téléchargement du modèle."
                )
            from diffusers import AutoencoderKLQwenImage21
            pipe.vae = AutoencoderKLQwenImage21.from_pretrained(
                dossier, subfolder="vae", torch_dtype=torch.bfloat16
            )

        # LoRA (onglet « Paramètres ») : fusionnés dans les poids bf16 du
        # transformer AVANT l'offload (poids encore sur le CPU). Un LoRA actif
        # impose le chemin bf16 : _charger_transformer_alternatif y soustrait
        # la quantisation native. RuntimeError (LoRA incompatible) remonte tel
        # quel : le message français est déjà explicite.
        _appliquer_loras(pipe, reglages, _progres)

        _progres(0.6, "Application de l'offload mémoire…")
        try:
            self._appliquer_offload(pipe, reglages["offload"], on_progression)
        except Exception as e:
            if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
                _progres(0.65, "Repli : offload séquentiel après OOM…")
                pipe.enable_sequential_cpu_offload()
            else:
                raise

        # Qualité : le VAE (1,35 Go) et le text-encoder tiennent largement en
        # VRAM (mesuré : ~25 Go utilisés / 32 Go). Les laisser sur le GPU évite
        # les allers-retours CPU et les coutures de tuiles visibles dans les
        # textures. Seul le transformer (14 Go) est réellement déchargé quand
        # l'offload est actif.
        try:
            vae = getattr(pipe, "vae", None)
            if vae is not None and hasattr(vae, "to") and reglages["offload"] != "aucun":
                vae.to(torch.device("cuda"))
        except Exception:
            pass  # défensif : si le déplacement échoue, l'offload global suffit

        # (Le tiling du VAE n'est plus réglé ici : c'est _regler_tiling_vae,
        # appelée avant CHAQUE appel pipeline, qui en est la source unique.)
        self._pipe = pipe
        # L'app a SA propre barre de progression (ui.barre_generation +
        # libelle_generation « étape k/n ») : on coupe le tqdm console de
        # diffusers, qui coexistait avec elle et divergeait (scheduler d'ordre
        # 2 « heun » : sa barre plafonnait a ~50 % alors que l'UI montait).
        pipe.set_progress_bar_config(disable=True)
        _progres(1.0, "Modèle chargé.")

    def _appliquer_offload(self, pipe, mode, on_progression):
        import torch
        if mode == "cpu":
            pipe.enable_model_cpu_offload()
            # (Le tiling est désactivé dans ce mode : voir
            # _regler_tiling_vae, qui ne l'active que hors offload « cpu ».)
        elif mode == "sequentiel":
            pipe.enable_sequential_cpu_offload()
        else:  # "aucun"
            # Transfert EXPLICITE vers CUDA : pipe.device est trompeur ici
            # (from_pretrained charge sur CPU et .device rend le device du
            # premier module), pipe.to(pipe.device) était un no-op silencieux.
            # CUDA est garanti disponible : charger() lève ErreurCUDA avant.
            pipe.to("cuda")

    # ---------------------------------------------------------------- générer

    def _construire_scheduler(self, nom, shift):
        """Reconstruit le scheduler FlowMatch selon les réglages.

        "euler"         -> comportement officiel : décalage dynamique des
                          sigmas selon la taille d'image (shift = base_shift,
                          shift > 0 force un décalage constant).
        "euler_animate" -> mu fixe (pas de décalage dynamique), style animation.
        "heun"          -> Heun (ordre 2) : deux passes modèle par étape
                          (détails fins, temps de calcul ~2x) ; classe
                          compatible pipeline fournie par _classe_heun().
        Retourne None si le nom est inconnu (on garde le scheduler du modèle).
        """
        from diffusers import FlowMatchEulerDiscreteScheduler
        nom = str(nom or "euler")
        shift = float(shift or 0.0)
        try:
            base = self._pipe.scheduler
        except Exception:
            # Pas de pipeline chargé (ou attribut absent) : on repart des
            # valeurs par défaut de la classe (le "simple" officiel de la
            # communauté : shift 1.0, pas de décalage dynamique).
            base = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        if nom == "euler":
            # Comportement officiel : la config du scheduler du modèle est
            # recopiée telle quelle (base_shift, max_shift, shift_terminal,
            # max_image_seq_len... sont ceux du modèle, PAS les défauts de
            # classe). Seule une clé privée (_use_default_values) est écartée.
            cfg = {k: v for k, v in base.config.items()
                   if not k.startswith("_")}
            if shift > 0:
                # Décalage constant manuel : remplace le décalage dynamique
                # (en mode dynamique, set_timesteps ignore self.shift).
                cfg["use_dynamic_shifting"] = False
                cfg["shift"] = shift
            return FlowMatchEulerDiscreteScheduler.from_config(cfg)
        if nom == "beta":
            # Sigmas beta : repartition du débruitage vers la fin de génération.
            # Recommandé par la communauté Qwen-Image contre les stries
            # verticales (équivalent ComfyUI "beta"). Le couple anti-stries
            # documenté est use_beta_sigmas + décalage dynamique officiel
            # (base_shift=0.5, max_shift=0.9).
            cfg = dict(base.config)
            cfg.update({
                "use_beta_sigmas": True,
                "use_dynamic_shifting": True,
                "base_shift": 0.5,
                "max_shift": 0.9,
            })
            if shift > 0:
                # Décalage constant manuel : remplace le décalage dynamique.
                cfg["use_dynamic_shifting"] = False
                cfg["shift"] = shift
            # IMPORTANT : from_config ne transmet PAS use_beta_sigmas (il est
            # exclu de la config officielle) -> on construit explicitement.
            return FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=int(cfg.get("num_train_timesteps", 1000)),
                shift=float(cfg.get("shift", 1.0)),
                use_dynamic_shifting=bool(cfg.get("use_dynamic_shifting", True)),
                base_shift=float(cfg.get("base_shift", 0.5)),
                max_shift=float(cfg.get("max_shift", 0.9)),
                use_beta_sigmas=True,
            )
        if nom == "euler_stochastique":
            # Équivalent approximatif de er_sde : bruit ré-injecté à chaque
            # pas (rendu plus "détaillé"/naturel, moins reproductible).
            # Même copie de la config officielle que « euler » (revue finale).
            cfg = {k: v for k, v in base.config.items()
                   if not k.startswith("_")}
            if shift > 0:
                cfg["use_dynamic_shifting"] = False
                cfg["shift"] = shift
            cfg["stochastic_sampling"] = True
            return FlowMatchEulerDiscreteScheduler.from_config(cfg)
        if nom == "euler_animate":
            return FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=int(base.config.get("num_train_timesteps", 1000)),
                shift=shift if shift > 0 else 1.0,
                use_dynamic_shifting=False,
            )
        if nom == "heun":
            # Heun (ordre 2) : deux passes modèle par étape -> meilleures
            # textures fines ; classe native incompatible avec les appels
            # set_timesteps(sigmas=..., mu=...) du pipeline (cf. _classe_heun).
            cfg = dict(base.config)
            sch = _classe_heun()(
                num_train_timesteps=int(cfg.get("num_train_timesteps", 1000)),
                shift=shift if shift > 0 else 1.0,
            )
            # Le pipeline calcule mu à partir de ces clés avec ses défauts
            # diffusers (max_image_seq_len 4096, max_shift 1.15) : sans elles
            # la courbe des sigmas différerait de celle du scheduler officiel
            # en 2K. use_dynamic_shifting : True = décalage exponentiel (mu),
            # False = shift constant manuel.
            sch.register_to_config(
                use_dynamic_shifting=shift <= 0,
                **{c: cfg[c] for c in ("base_image_seq_len",
                                       "max_image_seq_len",
                                       "base_shift", "max_shift") if c in cfg})
            return sch
        return None

    def generer(self, *args, **kwargs):
        self._debut_travail()
        try:
            return self._generer(*args, **kwargs)
        finally:
            # Rend la VRAM mise en cache par l'allocateur (le bureau Windows
            # en a besoin) sans toucher aux poids ; coût négligeable.
            vider_memoire(rendre_ram=False)
            self._fin_travail()

    def _regler_tiling_vae(self, kw):
        """Règle le tiling du VAE POUR CHAQUE génération (source unique,
        appelée avant tout appel pipeline) :
        - haute résolution (>= SEUIL_HAUTE_RES_PX) : tiling FORCÉ avec les
          tuiles anti-coutures, pour que le décodage tienne en VRAM dès la
          première passe (plus d'OOM, donc plus de double génération) ;
        - sinon : le réglage utilisateur vram_tiling s'applique, hors
          offload « cpu » (les tuiles laissent une ligne de jonction visible
          dans les textures ; la carte décode entier quand la mémoire le
          permet)."""
        vae = getattr(self._pipe, "vae", None)
        if vae is None or not hasattr(vae, "enable_tiling"):
            return
        try:
            pixels = int(kw.get("width") or 0) * int(kw.get("height") or 0)
        except (TypeError, ValueError):
            return
        if pixels >= SEUIL_HAUTE_RES_PX:
            vae.enable_tiling(TUILE_ANTI_COUTURE_PX, TUILE_ANTI_COUTURE_PX,
                              PAS_ANTI_COUTURE_PX, PAS_ANTI_COUTURE_PX)
        elif self.reglages.get("vram_tiling") and self.reglages.get("offload") != "cpu":
            vae.enable_tiling()
        else:
            # Pas de disable_tiling() dans diffusers : use_tiling est l'attribut
            # direct consulté par le VAE à chaque décodage.
            vae.use_tiling = False

    def _appeler_avec_repli(self, kw):
        """Appel pipeline avec repli anti-OOM (étape 10) : le pipeline est
        appelé en LATENTS (output_type="latent") et le décodage VAE se fait
        à part (_decoder_latents), pour qu'un OOM pendant le décodage ne
        refasse JAMAIS les steps. OOM pendant le débruitage : on sort du
        bloc except (l'exception et sa traceback, qui retiennent des tenseurs
        de l'appel échoué, sont détruites), on vide les réserves CUDA, on
        remet la graine sur sa seed initiale (contrat D5), on active le
        tiling du VAE et on retente UNE fois. Un second OOM remonte à
        l'appelant (MemoireSaturee). Le tiling est (ré)appliqué AVANT le
        premier appel via _regler_tiling_vae : en haute résolution, le repli
        ne sert plus que de filet de sécurité."""
        self._regler_tiling_vae(kw)
        try:
            sortie = self._pipe(**kw)
        except torch.cuda.OutOfMemoryError:
            pass
        else:
            return SimpleNamespace(images=self._decoder_latents(sortie.images, kw))
        print("[moteur] OOM pendant la génération : repli (tiling VAE + "
              "libération des réserves CUDA), nouvelle tentative.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        g = kw.get("generator")
        if g is not None:
            kw = dict(kw, generator=torch.Generator(device=g.device)
                      .manual_seed(g.initial_seed()))
        vae = getattr(self._pipe, "vae", None)
        if vae is not None and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        sortie = self._pipe(**kw)
        return SimpleNamespace(images=self._decoder_latents(sortie.images, kw))

    def _decoder_latents(self, latents, kw):
        """Étape 10 : décode à PART les latents paquetés rendus par le
        pipeline (output_type="latent") et retourne des images PIL.
        Reproduit exactement le décodage du pipeline installe (diffusers
        0.43.0, RECHERCHE §9.2) : déballage, dtype, dénormalisation,
        décodage VAE, postprocess. Un OOM PENDANT le décodage active le
        tiling et re-décode SEUL, UNE fois : les steps ne sont pas refaits.
        Un second OOM remonte à l'appelant (MemoireSaturee)."""
        pipe = self._pipe
        vae = pipe.vae
        # _unpack_latents (installe :421-426) : latents paquetés (B, L, C),
        # remoulés en 5D (B, C, T=1, h, w) avec la formule de l'installe.
        lot, _, canaux = latents.shape
        hauteur = 2 * (int(kw["height"]) // (pipe.vae_scale_factor * 2))
        largeur = 2 * (int(kw["width"]) // (pipe.vae_scale_factor * 2))
        latents = latents.transpose(1, 2).reshape(
            lot, canaux, 1, hauteur, largeur).to(vae.dtype)
        # Dénormalisation de l'encodage VAE (installe :842-852).
        latents_mean = (
            torch.tensor(vae.config.latents_mean)
            .view(1, vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            torch.tensor(vae.config.latents_std)
            .view(1, vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents * latents_std + latents_mean
        # no_grad OBLIGATOIRE : ce décodage a lieu HORS du @torch.no_grad()
        # du pipeline (le pipeline rend des latents ; le décodage est séparé,
        # étape 10) et les poids du VAE chargé par from_pretrained gardent
        # requires_grad=True (diffusers 0.43.0 ne les désactive pas) : sans
        # ceci, decode() rend un tenseur à grad et le postprocess diffusers
        # (.numpy()) plante « Can't call numpy() on Tensor that requires
        # grad » (crash constaté en production le 12/12, erreurs.log).
        try:
            with torch.no_grad():
                image = vae.decode(latents, return_dict=False)[0][:, :, 0]
        except torch.cuda.OutOfMemoryError:
            print("[moteur] OOM pendant le décodage VAE : repli (tiling + "
                  "libération des réserves CUDA), re-décodage SEUL (les "
                  "steps ne sont pas refaits).")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            with torch.no_grad():
                image = vae.decode(latents, return_dict=False)[0][:, :, 0]
        return pipe.image_processor.postprocess(image, output_type="pil")

    def _generer(self, prompt, prompt_negatif, largeur, hauteur, steps, cfg,
                seed, nombre_images, on_progres=None, on_etape=None,
                scheduler_nom="euler", shift=0.0, seed_par_image=False,
                fond_transparent=False, on_apercu=None, apercu_n=0,
                images_ref=None):
        if self._pipe is None:
            raise ModeleAbsentError("Le modèle n'est pas chargé (appelez charger()).")
        import torch

        t0 = time.perf_counter()
        self._annuler.clear()
        device = self.device if self.device is not None else "cuda"
        # D5 : la graine réellement utilisée est TOUJOURS fixée ici, même pour
        # seed = -1 (tirage AVANT l'appel via secrets) : elle est rendue par
        # image et gravée dans les fichiers, donc chaque image est rejouable.
        seed_demandee = int(seed) if seed is not None else -1
        seed_reelle = seed_demandee if seed_demandee >= 0 else secrets.randbelow(2 ** 31)

        if fond_transparent and not prompt.startswith(PREAMBLE_RGBA):
            # T4.1 : préambule prefixé ICI (pas dans les réglages) : le prompt
            # grave dans le PNG/JSON reste celui de l'utilisateur. Pas de
            # doublon si le style LLM « rgba » l'a deja ajoute.
            prompt = PREAMBLE_RGBA + prompt

        # Etape 14 : generation conditionnee par images de reference
        # (RECHERCHE §7.3/§13) : `image=` au pipeline, et taille de sortie =
        # derniere reference arrondie a 32. Le pipeline passe devant sa propre
        # deduction quand height/width sont explicites (:633-634 « height =
        # height or calculated_height »), d'ou le recalcul ici pour que le
        # decodage/aperçu restent cohérents.
        if images_ref:
            images_ref = list(images_ref)
            largeur, hauteur = taille_sortie_reference(images_ref)

        kwargs = dict(
            prompt=prompt,
            height=int(hauteur),
            width=int(largeur),
            num_inference_steps=int(steps),
            num_images_per_prompt=int(nombre_images),
            output_type="latent",
        )
        if images_ref:
            kwargs["image"] = images_ref

        # ---- Scheduler : QwenImage21Pipeline.__call__ ne prend PAS d'argument
        # "scheduler" (contrairement aux pipelines SD) : on remplace donc le
        # scheduler du pipeline charge. "euler" = config d'origine -> no-op.
        # set_timesteps(...) sera ensuite appelé par le pipeline avec nos
        # kwargs, donc le scheduler reconstruit est bien utilisé.
        scheduler = self._construire_scheduler(scheduler_nom, shift)
        if scheduler is not None:
            self._pipe.scheduler = scheduler
        # Le negative prompt est ignoré par le modèle si true_cfg_scale <= 1 :
        # on ne le transmet donc que lorsque le CFG est réellement > 1.
        cfg = float(cfg)
        if cfg > 1.0:
            kwargs["true_cfg_scale"] = cfg
            if prompt_negatif:
                kwargs["negative_prompt"] = prompt_negatif

        if seed_par_image:
            # T2.3 : une graine par image (base, base+1, ...) : un appel
            # pipeline par image, chaque image individuellement reproductible.
            # La progression est globale : k*steps + pas, sur nombre*steps.
            nombre = int(nombre_images)
            images, seeds = [], []
            try:
                for k in range(nombre):
                    graine = seed_reelle + k
                    kw = dict(
                        kwargs,
                        generator=torch.Generator(device=device).manual_seed(graine),
                        num_images_per_prompt=1,
                        callback_on_step_end=self._callback_pas(
                            int(steps),
                            None if on_progres is None
                            else (lambda i, n, k=k: on_progres(k * n + i, nombre * n)),
                            on_etape,
                            on_apercu, int(apercu_n), int(hauteur), int(largeur),
                        ),
                    )
                    resultat = self._appeler_avec_repli(kw)
                    images.extend(resultat.images)
                    seeds.extend([graine] * len(resultat.images))
            except torch.cuda.OutOfMemoryError as e:
                raise MemoireSaturee(
                    "Mémoire VRAM épuisée pendant la génération. Réduisez la "
                    "résolution ou le nombre d'images, puis relancez."
                ) from e
            return ResultatGeneration(
                images=images,
                seeds=seeds,
                duree_s=time.perf_counter() - t0,
                seed_demandee=seed_demandee,
            )

        kwargs["generator"] = torch.Generator(device=device).manual_seed(seed_reelle)
        kwargs["callback_on_step_end"] = self._callback_pas(
            int(steps), on_progres, on_etape,
            on_apercu, int(apercu_n), int(hauteur), int(largeur)
        )
        try:
            resultat = self._appeler_avec_repli(kwargs)
        except torch.cuda.OutOfMemoryError as e:
            raise MemoireSaturee(
                "Mémoire VRAM épuisée pendant la génération. Réduisez la "
                "résolution ou le nombre d'images, puis relancez."
            ) from e

        images = list(resultat.images)
        return ResultatGeneration(
            images=images,
            seeds=[seed_reelle] * len(images),
            duree_s=time.perf_counter() - t0,
            seed_demandee=seed_demandee,
        )

    def _callback_pas(self, steps, on_progres, on_etape, on_apercu=None,
                      apercu_n=0, hauteur=0, largeur=0):
        # Signature imposee par diffusers : callback_on_step_end(pipe, i, t, kwargs).
        etats = {"dernier": -1}  # Etape 13 : dedup des apercus (Heun 2N-1).
        def _cb(pipe, i, t, step_tensors_dict=None):
            if self._annuler.is_set():
                raise GenerationAnnulee("Génération annulée par l'utilisateur.")
            # Total REEL = nombre d'iterations du scheduler, pas le
            # nombre d'etapes demande : Heun (ordre 2) visite chaque
            # sigmas deux fois (2N-1 timesteps pour N steps). Avec
            # « steps », la barre atteignait 100 % a mi-parcours puis
            # figeait pendant la 2e passe. Fallback « steps » si le
            # scheduler n'est pas joignable (tests : pipe=None).
            total = steps
            try:
                ts = getattr(getattr(pipe, "scheduler", None), "timesteps", None)
                if ts is not None and len(ts) > 0:
                    total = len(ts)
            except Exception:
                pass
            if on_progres:
                try:
                    on_progres(min(i + 1, total), total)
                except Exception:
                    pass
            if on_etape:
                try:
                    on_etape(i, t)
                except Exception:
                    pass
            # Etape 13 : apercu intermediaire. « Logique » = pas reellement
            # franchi (i * steps // total) : sous Heun deux iterations
            # partagent la meme frontiere -> la dedup n'emet qu'un apercu
            # par frontiere, et la logique 0 (bruit pur) est sautee.
            # Decodage synchrone (RECHERCHE §7.2) : une seule image du lot,
            # vignette 256 px ; toute erreur est avalée (l'apercu ne casse
            # jamais la generation).
            if (on_apercu and apercu_n > 0
                    and isinstance(step_tensors_dict, dict)
                    and "latents" in step_tensors_dict):
                try:
                    logique = min(i * steps // total, steps - 1)
                    if (logique > 0 and logique % apercu_n == 0
                            and logique != etats["dernier"]):
                        etats["dernier"] = logique
                        img = self._decoder_latents(
                            step_tensors_dict["latents"][:1],
                            {"height": hauteur, "width": largeur})[0]
                        img.thumbnail((256, 256))
                        on_apercu(img)
                except Exception:
                    pass
            # Le pipeline fait callback_outputs.pop(...) : un dict est attendu.
            return {}
        return _cb

    def annuler(self):
        """Demande l'arrêt de la génération en cours (testé à chaque step)."""
        self._annuler.set()

    # ---------------------------------------------------------------- libérer

    def liberer(self) -> None:
        """Libère le pipeline et la VRAM ; sûr à appeler en répété / sans modèle."""
        try:
            pipe, self._pipe = self._pipe, None
            if pipe is not None:
                try:
                    # Retire les hooks accelerate (références circulaires qui
                    # retiennent les poids en RAM tant que gc ne passe pas).
                    pipe.maybe_free_model_hooks()
                    pipe.remove_all_hooks()
                except Exception:
                    pass
            del pipe
            gc.collect()
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                ipc = getattr(torch.cuda, "ipc_collect", None)
                if callable(ipc):
                    try:
                        ipc()
                    except Exception:
                        pass
            _rendre_ram_a_windows()
        finally:
            self._annuler.clear()

    # ---------------------------------------------------------------- mémoire

    def memoire(self) -> dict:
        """État VRAM en Go : allouée, réservée, libre ; zéros si CUDA indisponible."""
        zéro = {"alloue_go": 0.0, "reserve_go": 0.0, "libre_go": 0.0}
        try:
            import torch
            if not torch.cuda.is_available():
                return zéro
            Go = 1024 ** 3
            libre, _total = torch.cuda.mem_get_info()
            return {
                "alloue_go": round(torch.cuda.memory_allocated() / Go, 3),
                "reserve_go": round(torch.cuda.memory_reserved() / Go, 3),
                "libre_go": round(libre / Go, 3),
            }
        except Exception:
            return zéro

    # ---------------------------------------------------------------- rapide

    def options_rapide(self, actif: bool) -> None:
        """Active/désactive le mode rapide expérimental (flex attention + compile).

        Tolerant : toute erreur est avalée avec un avertissement (la compilation
        peut échouer sur Windows).
        """
        if self._pipe is None:
            return
        try:
            if actif:
                from diffusers.models.transformers.transformer_qwenimage21 import (
                    QwenImage21FlexAttnProcessor,
                )
                self._pipe.transformer.set_attn_processor(
                    QwenImage21FlexAttnProcessor()
                )
                # flex_attention est activé ; torch.compile() est OPTIONNEL :
                # il exige un Triton fonctionnel (inexistant sur Windows sans
                # WSL). On ne tente que si TORCH_COMPILE=1 est défini.
                import os
                if os.environ.get("TORCH_COMPILE") == "1":
                    # OFFLOAD ACTIF : compile + hooks accelerate entrent en
                    # conflit (recompilations -> 143 s/etape au lieu de 5 s,
                    # mesuré). On déplace le transformer en VRAM d'abord ;
                    # l'offload du reste des modules suffit (poids > VRAM).
                    try:
                        self._pipe.transformer
                    except Exception:
                        pass
                    self._pipe.transformer.to(self._pipe.device)
                    self._pipe.transformer.compile()
                    print("[moteur] Mode rapide : compile activé (transformer "
                          "en VRAM, recompilation au 1er run).")
                else:
                    # SANS compile, flex_attention matérialise la pleine matrice
                    # d'attention en fp32 -> OOM quasi certain. On garde donc
                    # l'attention par défaut et on prévient.
                    from diffusers.models.transformers.transformer_qwenimage21 import (
                        QwenImage21AttnProcessor,
                    )
                    self._pipe.transformer.set_attn_processor(
                        QwenImage21AttnProcessor()
                    )
                    print("[moteur] Mode rapide : compile indisponible (définir "
                          "TORCH_COMPILE=1) ; attention par défaut conservée.")
            else:
                # La désactivation n'est pas garantie à chaud ; on le note.
                print("[moteur] Mode rapide désactivé (prendra effet au prochain rechargement).")
        except Exception as e:
            print(f"[moteur] Mode rapide indisponible ({e}); on continue en mode normal.")
