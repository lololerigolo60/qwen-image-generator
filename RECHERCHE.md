# RECHERCHE — Qwen-Image 2.1 (inférence locale Python, sans ComfyUI)

> Date de la recherche : 06/12/2026. Toutes les infos ci-dessous ont été lues sur les sources listées
> (API Hugging Face, fichier de config du dépôt, README du dépôt, code et docs diffusers, API PyPI).
> Le matériel a été détecté localement par `nvidia-smi` (pas une supposition).

## 0. Matériel réel détecté sur cette machine

| Élément | Valeur mesurée |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| VRAM | 32607 MiB (~32 Go) |
| Pilote | 621.24 (donc CUDA driver très récent) |
| RAM système | 64 Go (indiqué par l'utilisateur — **non vérifié** par mesure, voir §6) |
| Python présent | 3.11.9 (`C:\Users\Utilisateur\AppData\Local\Programs\Python\Python311`) |

**Conséquence importante** : la RTX 5090 est un compute capability **sm_120 (Blackwell)**. Elle exige une
roue PyTorch compilée pour `sm_120`, c'est-à-dire les builds **CUDA 12.8+ / cu128 ou cu129**. Une wheel
torch « cu126 » classique ne la supporte pas. C'est un point bloquant à traiter dans `lancer.bat`.

## 1. Dépôt officiel du modèle et méthode d'inférence

- **Dépôt officiel : [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)**
  - `modelId` : `Qwen/Qwen-Image-2.1`
  - Tag `diffusers:QwenImage21Pipeline`
  - Parameters BF16 : `7 115 124 736` (~7,1 Md → « 7B » comme annoncé par Qwen)
  - `pipeline_tag` : `text-to-image`, tags `rgba`, `image-editing`, `image-generation`
  - `lastModified` : 2026-09-30T02:14:09Z, ~293 364 téléchargements, 3 731 likes
  - License : `qwen-research` (Qwen Research License Agreement) — **attention, non commerciale stricte**
- **Méthode recommandée : `diffusers`**, classe `QwenImage21Pipeline`.
- Dépôt GitHub officiel : `https://github.com/QwenLM/Qwen-Image-2.1` (référencé depuis le README HF).
  Blog : `https://qwen.ai/blog?id=qwen-image-2.1`. Demo Space : `Qwen/Qwen-Image-2.1`.

### Arborescence du dépôt (liste de fichiers de l'API HF)

| Dossier | Contenu | Poids |
|---|---|---|
| `transformer/` | `QwenImage21Transformer2DModel` (2 shards) | 14 230 284 408 o ≈ **13,3 Go** |
| `text_encoder/` | `Qwen3VLForConditionalGeneration`, 4 shards | 17 516 282 488 o ≈ **16,3 Go** |
| `vae/` | `AutoencoderKLQwenImage21` (1 fichier) | 1 350 989 512 o ≈ **1,26 Go** |
| `processor/` | tokenizer Qwen3-VL + `chat_template.jinja` | ~19 Mo |
| `scheduler/` | `FlowMatchEulerDiscreteScheduler` | config |
| **Total** | | **≈ 31 Go** de poids |

Le texte encoder (Qwen3-VL 8B) est donc **plus gros que le transformer** : c'est le composant qui pèse le
plus en VRAM, ce qui motive l'offload (voir §3).

## 2. Dépendances exactes

### Ce que dit le README officiel du dépôt

```bash
pip install torch>=2.4.0
pip install transformers>=5.17
pip install git+https://github.com/huggingface/diffusers
pip install accelerate pillow
```

### Versions réellement vérifiées

| Paquet | Version vérifiée | Note |
|---|---|---|
| `diffusers` | **≥ 0.41.0** requis | **VÉRIFIÉ par le scout (06/12)** : tag GitHub `v0.40.0` → 404 sur `pipelines/qwenimage21/__init__.py`, tag `v0.41.0` → `QwenImage21Pipeline` présent ; présent aussi en v0.42.0, v0.42.1, v0.43.0. Épingler `diffusers>=0.41.0,<0.44` (dernière 0.43.0). Le `_diffusers_version: 0.37.0.dev0` des configs du modèle **ne suffit pas** — il faut la version PyPI qui contient le code. |
| `transformers` | **5.26.0** (dernière) | **VÉRIFIÉ par le scout (06/12)** : le dossier `src/transformers/models/qwen3_vl/` (avec `Qwen3VLForConditionalGeneration` et `Qwen3VLProcessor`) existe dès le tag `v5.5.4` et jusqu'à `v5.26.0` (vérifié sur les tags v5.5.4→v5.17.0, v5.26.0). La borne SÛRE est donc **`transformers>=5.17`** (borne README, validée), dernière publiée 5.26.0. `text_encoder/config.json` → `transformers_version: 4.57.1` = version au moment de l'empaquetage (format de config rétro-compatible) : incohérence **explicite**, sans risque. |
| `torch` | **2.9.1+cu128** (wheels index officiel) | **VÉRIFIÉ par le scout (06/12)** : l'index `https://download.pytorch.org/whl/cu128/torch/` publie `torch-2.9.1+cu128-cp312-cp312-win_amd64.whl` (HTTP 200 HEAD) ; cu129 existe aussi (`torch-2.9.0+cu129`, HTTP 200). La dernière version PyPI standard (2.15.0) n'est PAS servie par cet index Windows cp312 → utiliser la commande du §6bis n°3. `requires_python >=3.11` (2.15.0) / `>=3.10` (2.9.x, PyPI). |
| `accelerate` | **1.16.0** | Pour `enable_model_cpu_offload()`. |
| `safetensors` | 0.8.0 | |
| `customtkinter` | **6.0.0** | Interface. |
| `pillow` | 13.0.0 | Nécessaire ? `requires_python >=3.11` OK avec 3.11.9. |
| `numpy` | **2.4.0** pour Python 3.11, ou 2.5.5 pour 3.12 | **VÉRIFIÉ par le scout (06/12, PyPI `requires_python`)** : numpy 2.5.5 → `>=3.12`, numpy 2.4.0 → `>=3.11`, numpy 2.2.6 → `>=3.10`. Torch 2.9.x (cu128) a `requires_python >=3.10`. **Décision** : créer le venv avec **Python ≥ 3.12** (Python 3.12.x à installer) et laisser numpy libre (≥2.4) ; si on reste sur le Python 3.11.9 local, épingler `numpy>=2.2,<2.5`. → §6bis n°4. |

### Chemin d'import exact du pipeline

```python
from diffusers import QwenImage21Pipeline
```
Le module existe bien dans `src/diffusers/pipelines/qwenimage21/` depuis 0.41.0.

## 3. Besoins VRAM et options d'allègement

### Estimation de la VRAM (calcul depuis les poids BF16, pas une mesure)

- Poids transformer BF16 : ~13,3 Go
- Poids text encoder Qwen3-VL BF16 : ~16,3 Go
- VAE BF16 : ~1,3 Go
- **Somme des poids seuls ≈ 30,9 Go** → **ne tient pas dans les 32 Go de VRAM** en tout chargeant d'un coup,
  surtout avec les activations d'une génération 2048×2048.

**Conclusion : il faut une stratégie d'offload.** Trois options, par ordre de sécurité croissante :

| Option | API | Verdict pour 32 Go |
|---|---|---|
| **Tout en VRAM** | `pipe.to("cuda")` | ❌ Trop juste. Marche seulement en fp8 + petit `true_cfg_scale=1` + petite résolution. À éviter par défaut. |
| **Offload par défaut** | `pipe.enable_model_cpu_offload()` | ✅ **Recommandé.** C'est l'option documentée dans la section « Memory Optimization » du README officiel. Garde seulement le composant actif en VRAM, déplace le reste en RAM (64 Go disponibles → largement suffisant). Coût : latence de transfert à chaque changement de composant. |
| **Sequential offload** | `pipe.enable_sequential_cpu_offload()` | ✅ Filet de sécurité si OOM, plus lent. |

Compléments disponibles dans le code vérifié :
- **VAE tiling** : `AutoencoderKLQwenImage21` expose bien `enable_tiling()` (vérifié dans
  `autoencoder_kl_qwenimage21.py`). Le décodage du VAE est le pic mémoire le plus brutal en haute
  résolution → l'activer pour les grosses résolutions. (Pas de `enable_slicing()` trouvé sur cette classe —
  **non vérifié**, ne pas l'invoquer.)
- **Prefix KV cache** : activé par défaut (`use_kv_cache=True`, signature du `__call__` vérifiée).
  Le passer à `False` libère un peu de VRAM au prix de la vitesse.
- **Quantification fp8** : le dépôt officiel ne publie **pas** de shards fp8 (tous les poids listés sont
  BF16). `torch.float8_e4m3fn` est utilisable en dynamique via `BitsAndBytes`/`float8` mais **non documenté
  par Qwen pour ce modèle** → **non retenu**, noté comme non vérifié.
- **`torch.compile` + flex attention** : `QwenImage21FlexAttnProcessor` existe
  (`diffusers.models.transformers.transformer_qwenimage21`). Plus rapide **une fois compilé**, mais la
  compilation est lente et fragile sur Windows. **Optionnel, désactivé par défaut**, activable par un
  bouton « Mode rapide (expérimental) » — jamais au premier lancement.

## 4. Paramètres clés de génération

Signature complète de `QwenImage21Pipeline.__call__` (lue dans le code v0.41.0) :

| Paramètre | Défaut vérifié | Usage dans l'app |
|---|---|---|
| `prompt` | `None` | zone de prompt principale |
| `negative_prompt` | `None` | **supporté**, mais ignoré si `true_cfg_scale <= 1` |
| `true_cfg_scale` | **1.0** | CFG. `>1` + negative prompt ⇒ guide CFG, **double le coût par step** |
| `num_inference_steps` | **40** | défaut recommandé par Qwen |
| `sigmas` | `None` | grille sigma personnalisée ; **si fourni, remplace `num_inference_steps`** |
| `height`, `width` | `None` | voir résolutions §4.2 |
| `num_images_per_prompt` | 1 | « nombre d'images » |
| `generator` | `None` | `torch.Generator("cuda").manual_seed(seed)` |
| `output_type` | `"pil"` | garder `"pil"` |
| `image` | `None` | image conditionnelle (édition) — hors périmètre minimal, mais dispo |
| `callback_on_step_end` | `None` | **sert à la barre de progression par step** (args : step index, step max, tensor dict) |
| `use_kv_cache` | `True` | voir §3 |
| `output_resolution` | 1024 | présent dans la signature mais **rôle exact non documenté** → ne pas l'exposer |

### 4.1 Scheduler

`scheduler/scheduler_config.json` :
```json
{
  "_class_name": "FlowMatchEulerDiscreteScheduler",
  "num_train_timesteps": 1000,
  "base_shift": 0.5, "max_shift": 0.9,
  "shift": 1.0, "shift_terminal": 0.02,
  "use_dynamic_shifting": true,
  "time_shift_type": "exponential",
  "base_image_seq_len": 256, "max_image_seq_len": 8192
}
```
→ **Flow matching, pas de CFG classique à expose**. Le scheduler se charge tout seul depuis le dépôt ;
l'app n'a rien à configurer. `base_image_seq_len=256` / `max_image_seq_len=8192` indiquent que la
résolution a un plafond pratique (voir §4.2).

### 4.2 Résolutions officielles supportées

Listées telles quelles dans le README officiel (« Supported Aspect Ratios ») :

```python
{
  "1:1":  (2048, 2048),
  "4:3":  (2400, 1792),
  "3:4":  (1792, 2400),
  "3:2":  (2528, 1696),
  "2:3":  (1696, 2528),
  "16:9": (2752, 1536),
  "9:16": (1536, 2752),
}
```
L'exemple du README utilise `width=2048, height=2048`. Le VAE a `scale_factor_spatial: 16` → les
dimensions doivent être des multiples de 16 (toutes les valeurs ci-dessus le sont).
**Aucune documentation d'une résolution « minimale » officielle** → non vérifié.

### 4.3 Prompt négatif

Supporté **uniquement** avec `true_cfg_scale > 1`. Défaut Qwen = pas de guidance. L'UI doit donc
exposer un vrai curseur « CFG / guidance » et n'envoyer le negative prompt que si CFG > 1, sinon
l'utilisateur croit qu'il est pris en compte alors qu'il est ignoré.

### 4.4 Seed

`generator=torch.Generator("cuda").manual_seed(seed)`. Le `device` du generator **doit correspondre** à
celui sur lequel tournent les latents : avec `enable_model_cpu_offload()`, les latents sont créés sur le
device du transformer. À cause du décalage possible, le code doit créer le generator sur `pipe.device`
(résolu après chargement) et ne jamais coder `"cuda"` en dur.

### 4.5 RGBA

Le modèle génère nativement des images transparentes via un format de prompt recommandé (préambule
`"This is an RGBA image with transparency. ..."`) — cf. README officiel. Sauvegarder en PNG (et non JPEG)
pour conserver le canal alpha.

## 5. Ce qui a été vérifié *dans le code* (pas dans la doc)

Fichiers lus depuis `raw.githubusercontent.com/huggingface/diffusers/v0.41.0/` :

| Fichier | Constat |
|---|---|
| `pipelines/qwenimage21/__init__.py` | contient bien `QwenImage21Pipeline`, `QwenImage21Transformer2DModel` |
| `pipelines/qwenimage21/pipeline_qwenimage21.py` | signature `__call__` citée au §4 ; `callback_on_step_end` présent |
| `models/transformers/transformer_qwenimage21.py` | `QwenImage21FlexAttnProcessor` présent |
| `models/autoencoders/autoencoder_kl_qwenimage21.py` | `enable_tiling()` présent ; `enable_slicing()` **absent** |

## 6. Risques et points non résolus (à ne pas masquer)

1. **Python 3.11.9 local vs numpy 2.5.5 (>=3.12)** — le Python système ne pourra pas installer la chaîne
   récente. `lancer.bat` doit **créer un venv avec Python ≥ 3.12**, ou épingler numpy < 2.5. Non testé
   ici : aucune installation a été effectuée pendant cette phase de recherche.
2. **Build torch pour sm_120** — une wheel torch cu126 échouera sur RTX 5090. Le `lancer.bat` doit
   utiliser l'index `--index-url https://download.pytorch.org/whl/cu128` (ou cu129). La version exacte
   compatible 5090 **n'a pas été vérifiée par installation** pendant la recherche.
3. **`transformers>=5.17` vs `transformers_version: 4.57.1`** dans les configs du dépôt — incohérence
   non expliquée. Le README officiel fait foi ; à confirmer au premier vrai chargement.
4. **Aucune génération réelle n'a été exécutée pendant la recherche** (pas de téléchargement de 31 Go
   fait à ce stade). Les temps par step, la VRAM réelle au pic et le comportement de l'offload restent
   **des estimations**, à confirmer par un premier run.
5. **Licence `qwen-research`** : pas une licence commerciale. À signaler à l'utilisateur.
6. **`output_resolution=1024`** dans la signature : rôle non documenté, non exposé dans l'UI.
7. **RAM 64 Go** non mesurée ; elle est néanmoins le prérequis de l'offload CPU et semble suffisante
   (poids ~31 Go + OS).

## 6bis — Risques levés par le scout (06/12/2026)

Vérifications effectuées **via API uniquement** (GitHub tags/contents/raw, PyPI JSON,
download.pytorch.org). Aucune installation n'a été faite ; la validation finale reste au premier run.

1. **diffusers ≥ 0.41.0 — VÉRIFIÉ.** `src/diffusers/pipelines/qwenimage21/__init__.py` renvoie 404 sur le
   tag `v0.40.0` et contient bien `QwenImage21Pipeline` sur `v0.41.0` (ainsi que v0.42.0, v0.42.1,
   v0.43.0). Hypothèse « 0.41.0 » confirmée. Source :
   `https://raw.githubusercontent.com/huggingface/diffusers/v0.41.0/src/diffusers/pipelines/qwenimage21/__init__.py`
   (404 sur `.../v0.40.0/...`). → **risque n°1 du §2 levé**.
2. **transformers pour qwen3_vl — VÉRIFIÉ.** Le dossier `src/transformers/models/qwen3_vl/` (avec
   `modeling_qwen3_vl.py` définissant `Qwen3VLForConditionalGeneration` et `processing_qwen3_vl.py`
   définissant `Qwen3VLProcessor`) existe dès le tag **v5.5.4** et jusqu'à **v5.26.0** (vérifié sur
   v5.5.4, v5.6.0, v5.7.0, v5.8.0, v5.9.0, v5.10.0, v5.11.0, v5.12.0, v5.17.0, v5.26.0 via l'API
   `contents`). La borne du README (`>=5.17`) est donc amplement couverte. Source :
   `https://api.github.com/repos/huggingface/transformers/contents/src/transformers/models/qwen3_vl?ref=v5.17.0`
   → **risque n°3 du §6 levé** (la valeur `4.57.1` du config = version d'empaquetage du poids, sans impact).
   **Version minimale SÛRE pour requirements.txt : `transformers>=5.17`** (dernière 5.26.0).
3. **Torch sm_120 Windows — VÉRIFIÉ (existence de la wheel, pas l'installation).** L'index
   `https://download.pytorch.org/whl/` expose les sous-indexes `cu126`, `cu128`, `cu129`, `cu130` (et
   `cu132`, `cu134`, `cu117-pypi-cudnn`, `nightly`, …). Pour **cp312 / win_amd64** :
   - `cu128` → `torch-2.9.1+cu128-cp312-cp312-win_amd64.whl` (**HTTP 200 HEAD**) ← recommandé
   - `cu129` → `torch-2.9.0+cu129-cp312-cp312-win_amd64.whl` (HTTP 200 HEAD)
   - `cu126` et `cu130` publient aussi du cp312-win jusqu'à 2.9.1.
   **Commande exacte (à mettre dans `lancer.bat`) :**
   ```
   python -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
   ```
   ⚠️ Cette wheel est **cp312** : elle exige un venv **Python 3.12** (voir point 4). `torchvision`
   **n'est pas nécessaire** pour diffusers+transformers seuls → à ne pas installer (aucun import
   torchvision dans le pipeline QwenImage21).
   → **risque n°2 du §6 levé** (commande exacte fournie).
4. **Python / numpy — VÉRIFIÉ (bornes PyPI `requires_python`).** numpy 2.5.5 → `>=3.12`,
   numpy 2.4.0 → `>=3.11`, numpy 2.2.6 → `>=3.10` ; torch 2.9.x → `>=3.10`, torch 2.15.0 → `>=3.11`.
   **Décision recommandée** : installer **Python 3.12.x** et créer le venv dessus (la wheel torch
   cp312+cu128 et numpy 2.5.5 en bénéficient tous deux). Si on veut rester sur le Python 3.11.9 local,
   il faut **à la fois** épingler `numpy>=2.2,<2.5` **et** un torch cu128 ayant une wheel cp311 —
   l'index cu128 ne listant que du cp312 → on est donc **bloqué sur Python 3.12** par la wheel torch.
   → **risque n°1 du §6 levé** (Python ≥ 3.12 imposé au venv).
5. **Dépôt GitHub officiel QwenLM — VÉRIFIÉ.** `https://github.com/QwenLM/Qwen-Image-2.1` **existe**
   (API : `description="Qwen's most powerful open-source image generation model"`, `updated_at`
   2026-12-06). Son `README.md` documente une section **« Memory Optimization »** qui recommande
   `pipe.enable_model_cpu_offload()` « for GPUs with limited memory ». **Aucune valeur de VRAM
   minimale chiffrée** n'est donnée (pas de « X Go minimum ») → recommandation qualitative levée,
   chiffre exact **VÉRIFIÉ INTROUVABLE** dans ce README.

### Versions finales recommandées pour `requirements.txt` (avec venv Python 3.12.x)

```
torch==2.9.1+cu128          # instauré via --index-url https://download.pytorch.org/whl/cu128
transformers>=5.17,<5.27    # qwen3_vl vérifié dès 5.5.4
diffusers>=0.41.0,<0.44     # QwenImage21Pipeline vérifiée dès 0.41.0
accelerate>=1.0
safetensors
numpy>=2.4
pillow
customtkinter>=6.0.0
```

### Ce qui reste **VÉRIFIÉ INTROUVABLE**

- **VRAM minimale chiffrée** pour Qwen-Image-2.1 (le README QwenLM donne une recommandation
  qualitative d'offload, pas un chiffre).
- **Résolution minimale officielle** de génération (le README n'en cite aucune ; §4.2).
- **Rôle exact de `output_resolution=1024`** dans la signature du pipeline (non documenté, §6.6).
- **Temps par step / VRAM au pic réels** (aucun run effectué, §6.4).
- **RAM système réelle** (indication utilisateur non mesurée, §6.7).

## 6ter — Scouts T0.2 / T0.7 (07/12/2026, verifie sur diffusers 0.43.0 installe)

### Scout T0.2 — cause de `pipe.vae is None` et garde-fou (D4)

Verifie en lisant la source de diffusers 0.43.0 installee (pas la doc) :

1. `from_pretrained` charge bien le sous-dossier `vae/` selon `model_index.json`
   (`pipeline_utils.py:994-1049`). Le `model_index.json` du depot liste
   `"vae": ["diffusers", "AutoencoderKLQwenImage21"]` (composant **requis**, present).
2. Pour ce pipeline, `vae` est un parametre `__init__` **sans defaut** et
   `_optional_components` est vide : un vae manquant leversait une `ValueError`,
   jamais un `None` silencieux.
3. `pipe.vae = vae` apres construction est bien reenregistre : la decouverte des
   modules par l'offload se fait a l'activation (`pipeline_utils.py:1214`) et
   `DiffusionPipeline` n'est pas un `nn.Module`. L'ordre « poser le VAE puis
   activer l'offload » est donc correct.
4. `AutoencoderKLQwenImage21` existe (importable depuis `diffusers`).
5. Le dernier traceback de `erreurs.log` etait bien
   `AttributeError: 'NoneType' object has no attribute 'dtype'`
   (`pipeline_qwenimage21.py:841`).

**Conclusion (VERIFIE)** : le defaut n'etait pas le chargement du sous-dossier
mais l'absence de garde-fou post-chargement. Correctif applique en T0.3
(`moteur.py` : si `pipe.vae` est None apres `from_pretrained`, rechargement
explicite `subfolder="vae"` ; `ModeleAbsentError` explicite si `vae/` absent).

### Scout T0.7 — scipy, torchsde et dependencies optionnelles (D8)

Verifie sur diffusers 0.43.0 installe :

1. `scipy` est **optionnel mais garde** dans `FlowMatchEulerDiscreteScheduler`
   (import garde `:28-29` ; `ImportError` seulement si
   `use_beta_sigmas and not is_scipy_available()`, `:109-110`).
2. Le `scheduler_config.json` du projet a `use_beta_sigmas:false`, MAIS
   `moteur.py::_construire_scheduler` construit le scheduler « beta » avec
   `use_beta_sigmas=True` : **scipy est reellement requis** pour ce mode.
3. `torchsde` est garde et **absent** de l'environnement : sans effet ici
   (les schedulers SDE ne sont pas utilises par ce projet).

**Conclusion (VERIFIE)** : `scipy==1.18.1` (version installee) epingle dans
`requirements.txt` (fait en T0.7) ; le fichier parasite `requirements.txt)`
(litteralement « scipy ») est supprime. Aucune autre dependency optionnelle
ne bloque.

## 6quater — Scouts T3.1 / T3.2 (08/12/2026, API LLM locale et prompts reutilisables)

### Scout T3.1 — API HTTP locales pour le prompteur

1. **Ollama `/api/tags` — VERIFIÉ (live)** : sonde sur cette machine
   (`http://localhost:11434`) renvoie `{"models":[{"name":...}]}` ; 18 modeles
   installes (qwen3.5:9b, gemma4:12b, orcarouter/Qwen4-35B-A3B-abliterated:latest,
   surreal_photo_comfy:latest, prompt_surreal:latest, promptchar:latest, ...).
   Deux clients de l'ecosystemep utilisent deja cet endpoint : `scifi_prompt_ollama`
   (urllib, timeout 2 s) et `qwen_gui.py` (requests, timeout 5 s).
2. **Ollama `/api/chat` — VERIFIÉ (code + endpoint)** : corps
   `{"model","messages":[{"role":"system"/"user","content"}],"stream":false}`,
   reponse lue dans `data["message"]["content"]` (client fonctionnel
   `sketch_forge/ollama_client.py`). La sonde live a renvoye une erreur JSON
   structuree ("model not found"), prouvant l'endpoint vivant ; caveat : le
   DEFAULT_OLLAMA_MODEL de `qwen_gui.py` (`...Uncensored:latest`) n'est plus
   installe sous ce nom exact (`:q5_K_M`). Decision : la liste des modeles vient
   toujours de `/api/tags`, jamais d'un nom codé en dur.
3. **LM Studio `/v1/models` + `/v1/chat/completions` — NON VERIFIE localement** :
   port 1234 absent sur cette machine (connexion refusee). Format OpenAI-compatible
   documente mais non verifie ici ; l'implementation doit tolerer son absence
   (Ollama d'abord, repli LM Studio, erreur claire si aucun serveur).
4. **Prompts systeme reutilisables — VERIFIES (localises)** : l'onglet « Prompteur
   IA » de `qwen_gui.py` charge 12 prompts systeme via `STYLE_NODE_IDS = [488, 476,
   471, 477, 489, 478, 484, 485, 473, 481, 472, 480]`, textes complets mirrores
   dans `Qwen_image_2.1_00205_API.json` (7 818 a 8 458 caracteres, anglais,
   structure ROLE / INTERNAL PROCESS / OUTPUT FORMAT). Regle de sortie du noeud 492 :
   « give only the prompt, no categories, no titles ». Decision : styles adaptes
   (condenses) dans `llm_local.py`, pas copies integrales -- les modeles locaux
   petits ont une fenetre de contexte modeste et la reponse doit rester courte.

### Scout T3.2 — traduction FR->EN et prompt negatif

1. **Bilinguisme — NON VERIFIE** : RECHERCHE.md ne dit mot du bilinguisme de
   Qwen-Image 2.1 (aucune occurrence « bilingue », « anglais », « traduction »,
   « english »). Decision : la traduction FR->EN est une option explicite
   (case a cocher, desactivee par defaut), jamais le comportement par defaut.
2. **Prompt negatif — VERIFIE** : RECHERCHE.md §4.3 (le negatif n'est actif que
   si `true_cfg_scale > 1`) ; l'intitule de l'UI le rappelait deja (« actif
   uniquement si CFG > 1 »). Une suggestion negative par le LLM remplit
   `texte_negatif` sans toucher au moteur.

## 7. Scout T4.0 (10/12/2026) : RGBA, aperçu intermédiaire, img2img / inpainting

Périmètre : les points 1, 4 et 5 de T4.0 (`PLAN_AGENT.md:164-168`). Les points 2 et 3
(LoRA, édition) ne sont pas sondés : le travail LoRA déjà présent y répond.

Méthode : lecture du code **installé** (`.venv/Lib/site-packages`, diffusers 0.43.0) et des
configs du modèle local (`modeles/*/config.json`), plus une mesure en lecture seule sur les
PNG déjà produits. Aucune génération, aucun téléchargement (règle 4 de `PLAN_AGENT.md`).
Chemin abrégé : `pipeline_qwenimage21.py` =
`.venv/Lib/site-packages/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py`.

### 7.1 Point 1 : mode RGBA : existe dans le code installé : OUI

**La sortie PIL est déjà RGBA, sans aucune option à activer.**

1. **Le canal alpha est structurel, pas optionnel (VÉRIFIÉ)** : `modeles/vae/config.json`
   porte `in_channels: 4`, `out_channels: 4`, `z_dim: 64`, `scale_factor_spatial: 16`.
   Dans `autoencoder_kl_qwenimage21.py`, l'encodeur entre en `in_channels` (`:567`) et sort
   en `z_dim` (`:602`), le décodeur entre en `z_dim` (`:846`) : la chaîne est
   4 canaux (RVB + alpha) -> 64 -> 4 canaux. Le 4e canal fait partie du checkpoint.
2. **La chaîne de traitement ne convertit jamais en RVB (VÉRIFIÉ)** : le pipeline construit
   son `VaeImageProcessor` sans `do_convert_rgb` (`pipeline_qwenimage21.py:209-211`) et ce
   réglage vaut `False` par défaut (`diffusers/image_processor.py:108-119`) ; le prétraitement
   ne force le RVB que si `do_convert_rgb` (`:691-696`). Côté sortie, `numpy_to_pil`
   (`:129-150`) fait `Image.fromarray` sur un tableau (H, L, 4) uint8, ce qui donne le mode
   « RGBA ». Les images d'entrée sont de plus converties en RGBA avant encodage
   (`pipeline_qwenimage21.py:662-663`).
3. **Les RGBA d'entrée sont composés sur blanc pour l'encodeur visuel (VÉRIFIÉ)** :
   `pipeline_qwenimage21.py:272-277`, commentaire du checkpoint à l'appui : « The checkpoint
   was trained with the alpha composited over white for the vision encoder. Only this copy is
   flattened; the VAE still reads all four channels. » Autrement dit le préambule de prompt
   ne déclenche rien côté code : il n'y a pas d'interrupteur RGBA dans le pipeline 2.1.
4. **Mesure en lecture seule sur les PNG deja produits (VÉRIFIÉ, 10/12/2026)** : 194 PNG sous
   `sortie_images/` et `previews/`, dont **189 en mode RGBA** (1 RVB dans `sortie_images/`,
   4 dans `previews/`, ce sont des aperçus/vignettes repassés en RVB). Dans ces 189 :
   alpha minimal global **9**, 55 fichiers avec un alpha minimal < 200, **aucun pixel à
   alpha 0**. Donc le 4e canal porte deja de la structure, mais aucun fond parfaitement
   transparent n'a encore été produit.
5. **Le préambule de prompt n'est pas ce qui déclenche l'alpha (VÉRIFIÉ)** : sur les 52
   fichiers ayant un alpha minimal < 200 pour lesquels un sidecar JSON existe, **aucun** ne
   mentionne « rgba » dans son prompt. La variation d'alpha est donc structurelle (propre au
   checkpoint), pas commandée par le texte. Le préambule officiel reste porté par
   `llm_local.py:76-81` (style « rgba (transparence) »), mais son effet sur le canal alpha est
   **NON VÉRIFIÉ** : l'établir exige une vraie génération avec et sans préambule (étape
   « manuel » de §6). C'est le seul point de T4.1 qui reste ouvert.
6. **Fuite d'alpha repérée au passage (VÉRIFIÉ)** : `historique.py:265-280` enregistre la
   vignette d'historique en JPEG après `convert("RGB")`, l'alpha n'y survit pas (le PNG
   complet, lui, est intact ; `ui._sauver_images` écrit du PNG avec `PngInfo`).

**Exemple minimal** : aucun code à ajouter. `pipe(..., output_type="pil")` puis
`images[0].save("x.png")` produit déjà un RGBA. Contrôle : `assert im.mode == "RGBA"`.

### 7.2 Point 4 : décoder les latents dans `callback_on_step_end` : OUI, faisable

**L'API existe ; la contrainte est le coût PCIe par aperçu sous offload, pas la VRAM.**

1. **Le callback est appelé dans la boucle (VÉRIFIÉ)** : `_callback_tensor_inputs =
   ["latents", "prompt_embeds"]` (`:184`), la boucle reconstruit `callback_kwargs` depuis
   `locals()` puis rend la main au callback et relit `latents` / `prompt_embeds` dans le dict
   renvoyé (`:822-828`) ; `check_inputs` restreint la liste aux deux noms (`:395-413`). Le
   défaut de `callback_on_step_end_tensor_inputs` est déjà `["latents"]` (`:511-535`) : rien
   à changer côté kwargs d'appel. L'app passe déjà un callback (`moteur.py:1534` et `:1557`,
   construit par `_callback_pas`, `moteur.py:1576-1603`) qui reçoit `pipe` et rend `{}` :
   l'aperçu s'ajoute là, pas dans l'interface.
2. **Recette exacte à répliquer (VÉRIFIÉ)** : le décodage final est `:840-854`. Un aperçu
   intermédiaire doit faire la même chose sur les latents courants, en lecture seule (rendre
   `{}` ne modifie pas le débruitage).
3. **Forme des latents (VÉRIFIÉ)** : en boucle, `latents` est `(B, h'*w', 64)` ;
   `_pack_latents` est un aplatissement spatial sans patchify, « 2.1 consumes latents
   unpatched » (`:415-418`), avec `h' = 2*(hauteur//32)` et `w' = 2*(largeur//32)`
   (`:452-456`, `:420-426`). `_unpack_latents` refait lui-même cet arrondi : il suffit de
   passer en closure la hauteur et la largeur demandées, qui ne sont pas transmises au
   callback. Le décodage attend un tenseur 5D avec une dimension temporelle de 1 (VAE causal
   3D), d'où le `[:, :, 0]` final (`:852`).
4. **VRAM (VÉRIFIÉ pour le cadre, ESTIMÉ pour les chiffres)** : le pic d'un décodage
   intermédiaire est celui du décodage final, même forme de latents : si le décodage final
   tient, l'aperçu tient. Le réglage existant s'applique déjà tel quel au décodage
   intermédiaire, `_regler_tiling_vae` (`moteur.py:1422-1447`) étant appelé avant chaque appel
   pipeline : tuiles forcées 512/pas 256 au-dessus de `SEUIL_HAUTE_RES_PX` (2 000 000 px),
   sinon décodage entier. Rappel des mesures déjà consignées au `CHANGELOG.md` (10/12) :
   décodage entier en 2048x2048, `F.normalize` en fp32, « Tried to allocate 4.50 GiB » sur
   25,6 Go déjà alloués. Sous 2 Mpx le décodage entier tient sur 32 Go (c'est le cas par
   défaut aujourd'hui).
5. **Offload « cpu » : le vrai coût (VÉRIFIÉ pour le mécanisme, NON VÉRIFIÉ pour le temps)** :
   `model_cpu_offload_seq = "text_encoder->transformer->vae"` (`:183`) ;
   `enable_model_cpu_offload` pose un hook par composant le long de cette séquence
   (`diffusers/pipelines/pipeline_utils.py:1218-1235`). `CpuOffload.pre_forward`
   (`accelerate/hooks.py:745-760`) décharge le module **précédent** de la séquence, puis
   `clear_device_cache()` (`:752-753`), puis remonte le module courant s'il n'y est pas déjà.
   Appeler `vae.decode` en pleine boucle déclenche donc la descente du transformer
   (13,25 Go en bf16 : 9 968 332 504 + 4 261 951 904 octets sur disque) suivie de sa remontée
   au pas suivant : **environ 26,5 Go de trafic PCIe par aperçu**, plus la purge du cache CUDA.
   Le VAE, lui, ne redescend pas : `moteur.py:1277-1282` le pose déjà sur `cuda` après
   l'offload et aucun hook ne le décharge (le VAE est en fin de séquence, rien ne lui est
   postérieur). En offload « séquentiel » le même va-et-vient existe, au niveau des couches.
   **Non mesuré** : le volume est certain, le temps dépend du lien PCIe et de
   `clear_device_cache()` ; à mesurer à la première implémentation (`torch.cuda.synchronize`
   autour du décodage d'aperçu).
6. **Aucune option « garder un modèle sur le GPU » en 0.43.0 (VÉRIFIÉ)** :
   `enable_model_cpu_offload(gpu_id=None, device=None)` (`pipeline_utils.py:1152`) n'a pas
   d'argument supplémentaire. Le seul levier est `_exclude_from_cpu_offload` (`:220`, consulté
   `:1244`), mais il ne s'applique qu'aux composants **hors** `model_cpu_offload_seq` :
   l'éviter pour le VAE imposerait de retirer « vae » de la séquence, ce que l'app n'a pas
   besoin de faire (le VAE y est déjà).
7. **Sous-sol retenu pour T4.4** : un aperçu tous les N pas (N réglable, 4 à 8) plutôt qu'à
   chaque pas. C'est tout : pas de thread, pas de file d'images, pas de second pipeline. Le
   décodage d'aperçu reste synchrone dans le callback, donc il retarde le pas suivant du même
   montant que le point 5.

**Exemple minimal** (dans `_callback_pas`, `moteur.py:1576`) :

```python
def _cb(pipe, i, t, step_tensors_dict=None):
    if on_apercu is not None and i % N == 0:
        lat = pipe._unpack_latents(step_tensors_dict["latents"], hauteur, largeur,
                                   pipe.vae_scale_factor)          # :420-426
        lat = lat.to(pipe.vae.dtype)
        m = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(lat)
        s = torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(lat)
        img = pipe.vae.decode(lat * s + m, return_dict=False)[0][:, :, 0]   # :852
        on_apercu(pipe.image_processor.postprocess(img, output_type="pil")[0])
    return {}
```

### 7.3 Point 5 : img2img / inpainting : n'existe pas dans le pipeline 2.1

**Verdict : NON pour l'img2img à `strength` et l'inpainting par masque. OUI pour la
génération conditionnée par image (`image=`), qui est la voie de T4.3.**

1. **Aucun paramètre (VÉRIFIÉ)** : la signature complète de `__call__` (`:511-535`) ne porte
   ni `strength`, ni `mask`, ni `mask_image` ; une recherche de `strength|mask_image|inpaint`
   sur le fichier du pipeline 2.1 ne renvoie rien. Attention au faux positif :
   `prompt_embeds_mask` est le masque d'attention **texte**, sans rapport avec un masque
   d'image.
2. **Les pipelines « 2505 » ne se greffent pas (VÉRIFIÉ)** : `diffusers/pipelines/qwenimage/`
   contient bien `pipeline_qwenimage_img2img.py`, `..._edit_inpaint`, `..._inpaint`,
   `..._edit_plus`, `..._controlnet*`, `..._layered`, mais
   `QwenImageImg2ImgPipeline.__init__` attend `AutoencoderKLQwenImage`,
   `Qwen2_5_VLForConditionalGeneration`, `Qwen2Tokenizer`, `QwenImageTransformer2DModel`
   (`pipeline_qwenimage_img2img.py:155-162`), avec un patchify 2x2 dans `_pack_latents`
   (`:380-386`) et une compression VAE 8x (`:393`). Le checkpoint 2.1 est autre chose :
   `AutoencoderKLQwenImage21` (`z_dim: 64`, `scale_factor_spatial: 16`), `Qwen3VL*`,
   `patch_size: 1` (`modeles/transformer/config.json`). Les poids ne se croisent pas.
3. **Ce qui existe vraiment : `image=` (VÉRIFIÉ)** : les images de condition sont encodées par
   Qwen3-VL comme contexte visuel **et** par le VAE comme jettons latents préfixés au bruit
   (`:659-672`, `_encode_vae_image` `:429-450`, `prepare_latents` `:452-491`, forme et
   tailles `img_shapes` `:721-729`) ; hauteur et largeur sont déduites du format de la
   dernière image de condition (`:607-636`, arrondi au multiple de 32 en `:640-642`). C'est de
   la génération conditionnée (T4.3 « Édition »), pas de l'édition par masque : on ne peut pas
   dire « ne change que cette zone ».
4. **Voie de repli théorique, type SDEdit (NON VÉRIFIÉ, risque moyen)** : `latents=` et
   `sigmas=` sont des paramètres publics (`:511-535`) et `latents` fourni est utilisé tel quel
   (`:487-488`). `set_timesteps` accepte une liste `sigmas` imposée par l'appelant et lui
   applique le **même** décalage dynamique (`scheduling_flow_match_euler_discrete.py:349-357`,
   `timesteps = sigmas * num_train_timesteps` en `:376`), donc un calendrier tronqué est
   cohérent. `mu` est de son côté recalculé par le pipeline sur la longueur réelle de la
   séquence (`:736-742`, `calculate_shift` défini dans le module même, `:61`), donc pas à
   recalculer à la main. Ce qui reste à faire côté app : encoder l'image initiale par le VAE
   avec la même normalisation, lui ajouter du bruit jusqu'au sigma de départ voulu, et tronquer la
   grille de sigmas en reproduisant le décalage. À réserver si T4.3 s'avère insuffisant.

**Conséquence plan** : points « non », à retirer du périmètre et à noter dans `README.md`
(`PLAN_AGENT.md:169`). Aucun inpainting par masque à prévoir en T4.5.

### 7.4 Récapitulatif T4.0

| Point | Existe dans le code installé | Marque | Suite |
|---|---|---|---|
| 1 : mode RGBA | oui, déjà en sortie | vérifié | T4.1 : rien à coder côté format ; il reste à établir l'alpha réel par une génération (manuel) |
| 4 : aperçu intermédiaire | oui (`callback_on_step_end` + latents) | API vérifiée, coût temps non vérifié | T4.4 faisable, aperçu espacé tous les N pas |
| 5 : img2img / inpainting | non (pas de `strength`, pas de masque) | vérifié | retirer du plan ; T4.3 passe par `image=` |

## 8. Sources

- Modèle : https://huggingface.co/Qwen/Qwen-Image-2.1
- API fichiers : https://huggingface.co/api/models/Qwen/Qwen-Image-2.1/tree/main?recursive=true
- API métadonnées : https://huggingface.co/api/models/Qwen/Qwen-Image-2.1
- README du dépôt : https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/README.md
- Configs : `scheduler/scheduler_config.json`, `transformer/config.json`, `vae/config.json`,
  `text_encoder/config.json`, `model_index.json` (mêmes chemins `/raw/main/...`)
- Doc diffusers : https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/qwenimage21.md
- Code diffusers v0.41.0 :
  - https://raw.githubusercontent.com/huggingface/diffusers/v0.41.0/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py
  - https://raw.githubusercontent.com/huggingface/diffusers/v0.41.0/src/diffusers/models/transformers/transformer_qwenimage21.py
  - https://raw.githubusercontent.com/huggingface/diffusers/v0.41.0/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py
- GitHub officiel Qwen : https://github.com/QwenLM/Qwen-Image-2.1
- Blog : https://qwen.ai/blog?id=qwen-image-2.1
- Versions PyPI (API `https://pypi.org/pypi/<paquet>/json`) : diffusers 0.43.0, torch 2.15.0,
  transformers 5.26.0, accelerate 1.16.0, safetensors 0.8.0, customtkinter 6.0.0, pillow 13.0.0, numpy 2.5.5
## 9. Décodage séparé (11/12/2026, vérifié sur le code installe : diffusers 0.43.0)

Fichier lu : `.venv/Lib/site-packages/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py`
(861 lignes). Lignes citees ci-dessous = ce fichier installe.

### 9.1 `output_type="latent"` existe-t-il ? OUI

- Signature `__call__` : `output_type: str | None = "pil"` (ligne 528) ; docstring :
  `Output format, "pil", "np", "pt" or "latent"` (lignes 577-578).
- Branche (lignes 837-838) : `if output_type == "latent": image = latents` — les latents
  bruts (paquetés, forme (B, 1, L, C) par `_pack_latents`, lignes 416-418) sont retournés
  tels quels : ni dé-paquetage, ni dé-normalisation, ni `vae.decode`. Rendus dans
  `QwenImagePipelineOutput(images=image)` (ligne 861).
- L'app actuelle passe `output_type="pil"` (moteur.py ligne 1517).

### 9.2 Quelle dé-normalisation avant `vae.decode` ? (lignes 840-853)

Ordre exact du chemin `else` (tout sauf `"latent"`) :

1. `latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)` —
   reconstruit (B, C, 1, H, W) depuis la séquence de tokens plate (`_unpack_latents`
   lignes 421-426 ; le VAE compresse 16x spatialement, commentaire ligne 205).
2. `latents = latents.to(self.vae.dtype)` (ligne 841).
3. Dé-normalisation : `latents = latents * latents_std + latents_mean` (ligne 852), où
   `latents_mean` / `latents_std` viennent de `self.vae.config.latents_mean` /
   `latents_std`, remis en forme (1, z_dim, 1, 1, 1) (lignes 842-851). C'est l'inverse
   exact de la normalisation d'encodage `(x - mean) / std` (ligne 448, chemin des images
   de référence).
4. `image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]` (ligne 853) — le VAE
   sort un tenseur 5D ; la tranche `[:, :, 0]` ne garde que la première image.
5. `image = self.image_processor.postprocess(image, output_type=output_type)` (ligne 854).

Le pipeline n'appelle JAMAIS de tiling dans cette région : `self.vae.decode` est un appel
brut (ligne 853).

### 9.3 Implications pour l'étape 10 (OOM sans refaire les steps)

- Si l'app décoderait hors pipeline (latents via `output_type="latent"`), elle devrait
  reproduire EXACTEMENT les points 2 à 5 de la §9.2 : cast `vae.dtype`, `* std + mean`
  lus dans `vae.config`, tranche `[:, :, 0]`, postprocess. Une dé-normalisation absente
  ou au mauvais endroit donne des images bruitées/délavées ; la tranche absente donne
  une mauvaise forme.
- Le tiling du décodage (étape 10) sera donc à faire côté application ou via le VAE
  (API du VAE installé à vérifier à ce moment-là) ; le pipeline ne le fait pas.
- Rappel croisé : `callback_on_step_end` existe et peut recevoir `latents`
  (`callback_on_step_end_tensor_inputs`, ligne 532) — déjà noté §7.2, concernera
  l'étape 13, pas l'étape 10.

## 10. Contrôle d'offload au décodage (11/12/2026, vérifié sur le code installe : diffusers 0.43.0 + accelerate 1.16.0)

Etape 11 du plan : vérifier qu'en offload « cpu » le transformer quitte le GPU avant
le VAE (le log montrait 23,9 Gio alloués au décodage). Si ce n'est pas le cas : le
décharger explicitement après la dernière étape.

### 10.1 `enable_model_cpu_offload` (offload « cpu »)

- Chaine déclarée par le pipeline : `model_cpu_offload_seq =
  "text_encoder->transformer->vae"` (pipeline_qwenimage21.py:183). Aucun
  `_exclude_from_cpu_offload` surplombant ce pipeline → défaut `[]`
  (pipeline_utils.py:220) : le VAE fait bien partie de la chaine.
- Le hook accelerate `CpuOffload` (hooks.py:717) ne décharge PAS le modèle après son
  forward (docstring :719-720) : c'est le **pre_forward du modèle suivant** de la
  chaine qui décharge le précédent (:745-753, si le précédent n'est pas déjà sur CPU
  → `prev_module_hook.offload()` + vidage du cache), puis place le modèle courant sur
  GPU.
- Conséquence (1) : même DANS le pipeline, le transformer quitte le GPU dès que le
  forward du VAE commence, avant que les poids du VAE ne soient chargés.

### 10.2 Le décodage séparé (etape 10) donne une garantie encore plus forte

- `maybe_free_model_hooks()` est appelé sans condition en fin de `__call__`
  (pipeline_qwenimage21.py:856). Avec l'offload « cpu » actif, il relance
  `enable_model_cpu_offload` (pipeline_utils.py:1250-1271), qui exécute
  `self.to("cpu")` (:1211) : au moment où le pipeline rend les latents, TOUS les
  composants sont donc sur CPU.
- `_decoder_latents` (moteur.py) tourne alors avec le transformer déjà sur CPU ;
  `vae.decode` ne déclenche que le hook du VAE lui-même (pre_forward le place sur
  GPU, hooks.py:756-761) et le déchargement du « modèle précédent » est un no-op
  (:751, déjà sur CPU).
- Conséquence (2) : en offload « cpu », le décodage ne chevauche plus jamais le
  transformer sur GPU — depuis l'etape 10, c'est structurel.

### 10.3 Les autres modes (pour mémoire)

- « sequentiel » : `enable_sequential_cpu_offload` pose des `cpu_offload` accelerate
  PAR-SOUS-MODULE (pipeline_utils.py:1331-1341) ; le `AlignDevicesHook.post_forward`
  de chaque sous-module décharge ses poids IMMÉDIATEMENT après son forward
  (hooks.py:422-428). Après la dernière étape, le transformer est donc déjà hors GPU.
  `_all_hooks` n'est pas peuplé dans ce mode → `maybe_free_model_hooks` est un no-op
  (:1266), sans impact.
- « aucun » : `pipe.to("cuda")` (moteur.py:1311-1316) — tout sur GPU, choix explicite
  de l'utilisateur. Le chiffre de 23,9 Gio du log est cohérent avec ce mode (ou avec
  du cache réserve compté comme alloué) ; non confirmable sans generation reelle.

### 10.4 Verdict pour l'etape 11

Le transformer quitte bien le GPU avant le VAE en offload « cpu » (garanties (1) et
(2)) : pas de déchargement explicite nécessaire après la dernière étape → AUCUN
CHANGEMENT DE CODE (la condition « si ce n'est pas le cas » du plan n'est pas remplie).

Observation accessoire (non touchée) : le `vae.to(cuda)` explicite après chargement
(moteur.py:1286-1291, « laisser le VAE en VRAM ») ne survit qu'à la PREMIÈRE génération :
`maybe_free_model_hooks` le remet ensuite sur CPU (:1211), et les décodages suivants
sont servis par le hook du VAE. Le bénéfice annoncé (éviter les allers-retours) ne
s'applique donc qu'à la première génération.

## 11. Estimation de VRAM (11/12/2026, étape 12)

Étape 12 du plan : « Poids chargés + pic de décodage proportionnel aux pixels.
Avertir dans l'UI si l'estimation dépasse `vram_max`, avec proposition de
résolution inférieure. »

### 11.1 Matériaux vérifiés

- Poids par composant, liste de fichiers HF (§1, vérifiée au scout) :
  transformer 14 230 284 408 o (bf16) ≈ 13,25 Gio ; text_encoder
  17 516 282 488 o (bf16) ≈ 16,31 Gio ; vae 1 350 989 512 o ≈ 1,26 Gio.
  L'encodeur fp8-scaled gardé en fp8 natif (`encodeur_fp8_natif`, un octet par
  poids) ≈ 8,16 Gio.
- Budget : `vram_max` (configuration.py:80, défaut 0,92, validé 0,5–1,0 en
  :181-184) = part de la VRAM utilisable par l'appli ; déjà appliqué à
  l'allocateur torch dans `moteur._charger` (:1168,
  `set_per_process_memory_fraction`).
- VRAM totale du GPU : `torch.cuda.get_device_properties(0).total_memory`
  (API VÉRIFIÉE sur le torch installé : attribut présent sur
  `torch._C._CudaDeviceProperties`, `get_device_properties` en
  torch/cuda/__init__.py:602).
- Pic de décodage, seules observations consignées (CHANGELOG 10/12, §7.2 n°4) :
  décodage ENTIER en 2048×2048, `F.normalize` en fp32, « Tried to allocate
  4,50 GiB » sur 25,6 Go déjà alloués ; « sous 2 Mpx le décodage entier tient
  sur 32 Go ». Pas de mesure propre du pic par Mpx nulle part.

### 11.2 Formule retenue (ESTIMÉ, pas mesuré)

    estimation(Gio) = pic_poids(reglages) + K_PAR_MPX × Mpx

- `pic_poids` dépend du mode d'offload (§10) : « aucun » = SOMME de tous les
  poids (~30,83 Gio bf16, ~22,67 avec encodeur fp8 natif) ; « cpu » /
  « sequentiel » = plus gros composant SEUL en VRAM (16,31 Gio bf16 ;
  13,25 Gio si encodeur fp8 natif, le transformer devient le plus gros).
- `K_PAR_MPX` = 7,0 Gio/Mpx : couvre le pic de décodage (seul pic
  proportionnel aux pixels identifié par le plan) et, par la même
  proportionnalité, les activations de débruitage. Calibré par excès :
  7,0 × 4,19 Mpx (2048²) ≈ 29,4 Gio, cohérent avec l'OOM de décodage entier
  observé sur carte 32 Go. **ESTIMÉ** : l'estimation est monotone en pixels,
  donc sert d'alerte précoce, pas de garantie ; à réétalonner après les
  premières générations réelles (`torch.cuda.max_memory_allocated` autour du
  décodage, cf. §7.2 n°5 « à mesurer à la première implémentation »).
- Limite assumée : le lot (`nombre_images` > 1, rendu par batch) multiplie le
  pic de décodage d'autant ; le plan ne le mentionne pas → non modélisé. Le
  repli tiling de l'étape 10 couvre le cas.
- Résolution conseillée : l'estimation étant monotone en pixels, scanner
  `configuration.RESOLUTIONS` et proposer la PLUS GRANDE résolution (en
  pixels, strictement inférieure à la résolution courante) dont l'estimation
  tient dans le budget ; None si aucune ne tient.

### 11.3 Périmètre

L'alerte est posée dans `ui_generation._demarrer_generation` (bouton
principal), après les validations prompt/modèle et avant le lancement du
thread. La grille (`valider()`) n'est pas câblée : l'étape 12 est muette à
cet endroit ; le même appel `moteur.avertissement_vram` suffirait si besoin.
Sans CUDA (tests, machine sans GPU) : pas d'alerte, la génération suit son
cours (le moteur lève ErreurCUDA plus loin le cas échéant).

---

## §12 Étape 13 : aperçu intermédiaire (« tous les N pas »)

### 12.1 Faits vérifiés

- Le callback diffusers `callback_on_step_end(pipe, i, t, kwargs)` reçoit
  dans `kwargs` (nommé `step_tensors_dict` côté moteur) les tenseurs
  déclarés dans `_callback_tensor_inputs` du pipeline installé ; le pipeline
  QwenImage21 (diffusers 0.43.0, cf. §7.2) y place `"latents"` : les
  latents paquetés (B, L, C) de l'étape courante. Le double `FakePipeline`
  des tests passe `{}` : le bloc d'aperçu exige `"latents" in
  step_tensors_dict`, donc aucun changement de conftest n'a été nécessaire.
- Heun (ordre 2) visite chaque sigmas deux fois : 2N-1 itérations du
  scheduler pour N steps (fait déjà noté dans le commentaire de
  `_callback_pas`, réutilisé pour la progression à l'étape 8). Le callback
  est appelé UNE fois par itération, pas par step logique.
- `_decoder_latents` n'a besoin que de `height`/`width` dans `kw` et de
  latents avec L = h×w, C = z_dim (dénormalisation) : il fonctionne hors
  d'un appel pipeline complet (le test de l'étape 13 l'appelle directement
  avec des latents nuls et un postprocess patched).

### 12.2 Mapping « logique »

`logique = min(i * steps // total, steps - 1)`, `total` = itérations réelles
du scheduler (fallback `steps` si le scheduler n'est pas joignable) :

- Euler : total = steps → logique = i ; les frontières N, 2N, ... tombent
  pile sur les itérations correspondantes.
- Heun : total = 2N-1 → logique ≈ i/2 ; la frontière N est atteinte sur
  DEUX itérations consécutives (N=10 : i=10 et i=10+1 donnent toutes deux
  5 par `i * 10 // 19`). La dédup via `etats["dernier"]` (état de la
  fermeture, donc REINITIALISE par appel pipeline : par image, y compris en
  mode seed_par_image) ne laisse passer qu'UN aperçu par frontière.
- `logique > 0` : la logique 0 est le bruit pur, sans intérêt visuel.
- Plafond `steps - 1` : un aperçu final n'existe que si
  `(steps - 1) % N == 0` ; assumé (le pas final n'apporte rien que la
  dernière frontière multiple n'ait déjà montré).

### 12.3 Rulings

- **Décodage synchrone dans le callback** (pas de thread d'aperçu) : un
  décodage VAE concurrent se battrait avec les hooks accelerate (offload
  « cpu »/« sequentiel ») pendant le forward du transformer (§7.2 n°5/n°7
  avaient déjà choisi le décodage synchrone pour la même raison). Coût :
  la latence d'un décodage VAE tous les N pas, sur la première image
  uniquement.
- **Non bloquant côté UI** : drapeau `_apercu_occupe` — le thread de
  génération le pose avant `file.put` (jamais bloqué) et le thread Tk le
  lève APRÈS affichage. C'est exactement le « sauter si le précédent n'est
  pas fini » du plan. Pas d'init dans `__init__` (getattr paresseux) ;
  remise à False + label vidé au démarrage de chaque génération.
- **Première image du lot uniquement** (`latents[:1]`) et vignette 256 px
  (`img.thumbnail((256, 256))`, ne grossit jamais) : l'aperçu suit la
  formation de l'image, il ne sert pas à l'évaluation.
- **Toute exception avalée** : l'aperçu ne casse jamais la génération
  (même contrat que la progression, `try/except Exception: pass`).
- **Clé `apercu_tous_n_pas`** : défaut 5, validation entier 0-50 (0 = off,
  bool/autre type → défaut), slider UI borné 0-20 (plus strict que la
  validation, comme `liberer_inactif_min`). Règle permanente couverte par
  le test de cohésion paramétré sur DEFAUTS + test de bornage explicite.
- **Grille et file de travaux non câblées** : `_thread_grille`
  (ui_generation.py) et le worker de `file_travaux` (ui_file.py) appellent
  `moteur.generer` sans `on_apercu` → aperçu éteint sur ces chemins
  (paramètres par défaut `None`/`0`). Cohérent avec §11.3 (l'alerte VRAM
  est également réservée au bouton principal) ; le même câblage suffirait
  si un jour on le veut.

## §13 Étape 14 : édition par images de référence (11/12/2026, vérifié sur le code installé)

### Vérification de `image=` (relecture fraîche du pipeline installé 0.43.0)
- `QwenImage21Pipeline.__call__` accepte `image: PipelineImageInput | None`
  (pipeline_qwenimage21.py:514) ; les images sont normalisées en liste de PIL
  (:610-629 ; listes imbriquées/latents rejetés par ValueError).
- Taille : `calculate_dimensions(output_resolution², ratio de image[-1])`
  (:630-632) PUIS `height = height or calculated_height` / `width = width or
  calculated_width` (:633-636) → des height/width EXPLICITES priment sur la
  déduction du pipeline ; sinon repli sur output_resolution (:635-636).
- Arrondi : `multiple_of = vae_scale_factor * 2` (vae_scale_factor=16, :207)
  → multiple de 32, arrondi INFÉRIEUR (`w // m * m`, :640-642) ; check_inputs
  exige la divisibilité (:396-398).
- Les images conditionnelles sont redimensionnées INDIVIDUELLEMENT (~1 MPx,
  ratio propre, :657-672) → indépendantes de la taille de sortie ; img_shapes
  par image (cf. §7.3).

### Décisions
- **Ruling : taille calculée côté app** (`moteur.taille_sortie_reference`,
  arrondi inférieur au multiple de 32, plancher 32 px) et passée en
  height/width explicites + `image=` — exactement la règle du pipeline
  (donc identique à sa propre déduction), déterministe, et garde
  `_decoder_latents`/aperçu cohérents. Coût si le multiple du pipeline
  changeait : l'app suit la constante `_MULTIPLE_TAILLE_PX`.
- **Ruling : l'instruction devient le prompt** (`prompt_force` ré-appliqué
  APRÈS les DEUX collectes de `_demarrer_generation`, ui_generation.py : la
  seconde écraserait sinon) → gravé dans config.json et l'historique.
  Accepté : métadonnées/historique cohérents (précédent `_reglages_depuis_meta`).
  Coût si indésirable : le champ prompt de l'onglet Génération porte la
  dernière instruction d'édition.
- **Ruling : `images_ref` voyage hors du dict de réglages** (3e argument du
  thread de génération) : `configuration.sauver` persiste ce dict et des
  PIL.Image n'y sont pas sérialisables en JSON.
- ETA et alerte VRAM en mode édition : estimées depuis les dimensions du
  widget Génération, pas la taille déduite de la référence — approximation
  cosmétique assumée, pas recâblée.
- tkinterdnd2 0.7.0 (installé, ajouté à requirements.txt) : `require()` vit
  dans le sous-module `TkinterDnD`, PAS réexporté par `__init__.py` (qui ne
  contient que les constantes + Tk) ; appelé sur la racine CTk dans
  `_construire_zone_edition` — motif documenté pour les frameworks à racine
  propre (TkinterDnD.py:301-316). Import dur dans ui_edition.py (pattern
  RuntimeError identique à ui_parametres.py ; lancer.bat installe
  requirements.txt à chaque lancement).
- Plafond de 3 images et extensions {.png,.jpg,.jpeg,.webp,.bmp} : décision
  UI uniquement (`_NB_MAX`, `_EXTENSIONS`) ; le moteur n'impose aucune limite.

### Non vérifié
- Effet visuel réel d'une génération conditionnée (règle permanente : pas de
  génération réelle en dev) → NON VÉRIFIÉ dans CHANGELOG.
- Glisser-déposer réel (fenêtre Windows + OLE2) : le câblage s'exécute bien
  (le test d'interface instancie Application et enregistre les cibles de
  dépôt), mais un dépôt réel de fichiers ne peut pas être simulé en test.

## §14 Étape 15 : bouton « Variation » (11/12/2026)

- Câblage : bouton « Variation (réf. édition) » ajouté sous la galerie
  (ui_galerie.py, même ligne que « Réutiliser les réglages / la seed /
  Variante ») ; il vise la DERNIÈRE image cliquée (`_historique_selection`,
  motif existant des boutons d'action).
- **Ruling : libellé « Variation (réf. édition) » plutôt que « Variation »**
  — l'interface porte déjà « Variante (nouvelle seed) » (mêmes réglages,
  seed aléatoire) : le libellé nu de l'étape 15 serait ambigu. Le bouton
  appelle `_variation_selection` → `EditionMixin._ajouter_reference(chemin)`,
  qui recharge l'ORIGINAL (PNG complet, pas la miniature), joint la
  référence, rafraîchit la liste et BASCULE l'onglet Édition (`self.onglets`,
  garde du CTkTabview ajoutée dans ui.py ; CTkTabview.set/get vérifiés dans
  customtkinter 6.0.0, ctk_tabview.py:445/456).
- **Ruling : jointure, pas remplacement** — la référence s'ajoute aux images
  déjà déposées (l'étape 14 autorise 1-3) ; liste pleine = statut
  d'explication, aucune perte. La DERNIÈRE image reste celle qui définit la
  taille de sortie (règle étape 14, inchangée).
- L'instruction reste vide : `_lancer_edition` l'exige ; pas de préremplissage
  par le prompt source (non demandé par le plan ; l'utilisateur écrit ce
  qu'il veut faire de la référence).
- Test : instanciation réelle d'Application en test (motif existant
  test_ui.py:1112) — plafond `_NB_MAX`, bascule d'onglet, cas sans
  sélection, image absente.

### Non vérifié
- Rendu/ergonomie réels du bouton et de la bascule d'onglet ; effet visuel
  d'une génération de variation (règle permanente).

## §15 Étape 16 : métadonnées des références (11/12/2026)

### Vérifié (code lu)
- `_sauver_images` (ui_galerie.py) écrit les métadonnées DEUX fois : PNG via
  `PngInfo.add_text(cle, str(valeur))` et `.json` via `json.dump` ; la valeur
  doit donc être une chaîne pour partir telle quelle dans les deux SUPPORTS.
- Trois appelants : `ui_generation.py` `_thread_generation` (le seul avec des
  `images_ref`, argument 3e du thread depuis l'étape 14), `_thread_grille`
  (ui_generation.py:378) et `ui_file.py:325` (file_travaux) — ces deux derniers
  n'ont pas de références.
- `Image.open(chemin)` pose `.filename` sur l'objet PIL ; les deux chemins
  d'ajout (`_depot_images`, `_ajouter_reference`) ouvrent depuis un fichier :
  le chemin de la référence est donc disponible sans état additionnel.

### Ruling : empreinte = sha256 des DONNÉES PIXELS (`im.tobytes()`), pas du
fichier — sémantique uniforme (toute référence, avec ou sans chemin), aucune
relecture disque dans le thread, et l'empreinte porte exactement ce que le
moteur a reçu (un fichier modifié/mouvant après chargement ne fausse pas la
métadonnée). Le chemin sert au « rejouer » (recharger) ; l'empreinte à
constater l'identité de l'image utilisée. Coût si faux : une vérification
d'intégrité du fichier sur disque deviendrait impossible (non demandée).

### Ruling : clé « references » absente si aucune référence — la sortie des
générations normales reste strictement inchangée (tests existants et
historique conservent leur format). Valeur = `json.dumps([{"chemin",
"empreinte"}, ...])` (une chaîne, compatible tEXt ; `ensure_ascii=False`
comme le `.json` voisin).

### Ruling : pas d'UI de « rejouer » à cette étape — le plan demande de
graver « pour rejouer » : la capacité (chemins relisibles + empreintes) est
le livrable ; recharger automatiquement les références sera une étape future.
- Test : `test_sauver_images_grave_les_references` (test_moteur.py) — fichier
  PNG réel rouvert comme l'UI, valeur JSON attendue identique dans le `.json`
  ET le tEXt du PNG, et absence de la clé sans référence. Vu ROUGE (TypeError
  signature) puis VERT ; gate : 212 passed.

### Non vérifié
- Génération réelle avec références + lecture des tEXt par un viewer PNG
  (le test lit les tEXt via PIL, mécanisme déjà éprouvé par l'étape D5).

## 16. Étape 17 : comparateur A/B (11/12/2026)

### Vérifié (code lu, rien deviné)
- `CTkToplevel` existe : `customtkinter/windows/ctk_toplevel.py:16`,
  classe `CTkToplevel(tkinter.Toplevel, CTkAppearanceModeBaseClass, ...)`.
- `ImageTk.PhotoImage.__init__(self, image=None, size=None, **kw)` et
  `ImageTk.getimage(photo)` (retourne la PIL) — utilisés par les tests pour
  lire le composite affiché pixel à pixel.
- Quirk Windows mesuré (script de diagnostic jetable) : un second `Tk()`
  créé après destruction du premier ne mappe plus ses `CTkToplevel`
  (canvas resté à 200x140 par défaut), alors qu'un `Toplevel` tkinter brut
  sous ce second root mappe normalement, et qu'une racine partagée mappe
  tous les comparateurs créés séquentiellement. L'app réelle n'a qu'une
  racine : c'est une limite du banc de test, pas du produit. Les tests
  utilisent donc une racine Tk portée par le module (fixture `scope="module"`).

### Rulings
- Point d'entrée : l'image sélectionnée dans la galerie = A, le fichier
  choisi par dialogue = B. Le plan dit « deux images côte à côte » sans
  dire d'où viennent les images ; A issu de l'historique évite un second
  dialogue et permet « comparer cette sortie avec... ». Coût si faux :
  l'utilisateur préférerait deux dialogues — trivial à changer.
- Rendu : UN canvas + UNE image PIL recomposée par redraw (zones A/B
  transparentes combinées par `Image.composite` avec masque blanc à gauche
  du séparateur). Un seul chemin de rendu pour les deux modes ; le « zoom
  synchronisé » est structurel (un seul facteur). Coût si faux : latence
  sur de très grandes images — tuiles incrémentales seulement si ça
  saccade (commentaire `ponytail:` dans comparateur.py).
- Mode révélation : B est redimensionné/positionné comme A (même échelle,
  même centre) pour un alignement pixel à pixel — sinon la révélation
  comparerait des cadrages différents.
- Pas de pan : le zoom centre l'image. Le curseur est borné à 5 % des bords
  pour rester saisissable.
- `bind_all("<MouseWheel>")` est global à l'application ; la fermeture passe
  par `protocol("WM_DELETE_WINDOW", _fermer)` qui `unbind_all` avant
  `destroy`, sinon le zoom partirait les futures molettes de l'app.

### Test
ROUGE : `ModuleNotFoundError: comparateur` puis `AttributeError
_comparer_selection` (avant implémentation). VERT : 4/4 (bascule de mode +
bornes zoom ; révélation A gauche / B droite + bornes du curseur ; côte à
côte ; câblage galerie sans sélection / dialogue annulé / accepté).
Gate : 216 passed ; pyflakes inchangé (2 avertissements préexistants).

### Non vérifié
- Interaction réelle molette/glisse dans la fenêtre ouverte (ergonomie,
  fluidité) — les tests pilotent les méthodes directement.
- Comportement sur de très grandes images (mémoire du recompose complet).

## §17 — Étape 18 : planche contact (11/12/2026)

### Vérifié
- `tkinter.filedialog.asksaveasfilename(**options)` existe
  (`.../Python312/Lib/tkinter/filedialog.py:387`, `SaveAs(**options).show()`).
- `pip list` : seule bibliotheque image installee est pillow 13.0.0 — aucune
  lib PDF (reportlab/fpdf…) dans l'environnement.
- `grille.assembler_grille` reutilise tel quel pour la planche : 2 cellules
  => PNG (512, 276) exactement (2×256 px + bandeau 20 px par ligne), libellé
  tronque a 40 caracteres par l'assembleur ; geometrie assertee par le test.

### Rulings
- ZIP plutot que PDF : le plan laisse le choix (« Export PDF ou ZIP »),
  aucune lib PDF n'est installee et le ZIP preserve les originaux + les
  metadonnees exactes (planche.json) sans dependance nouvelle.
- Selection par menu clic droit (bascule) : la commande d'un CTkButton ne
  recoit ni evenement ni modificateur, le Ctrl+clic n'est pas capturable ;
  le menu existant (`menu_suppression`) porte donc l'entree « Inclure /
  retirer de la planche ».
- Collision de noms (fichiers homonymes de sous-dossiers journaliers) :
  renommee deterministe `f"{i:03d}_{nom}"` au 2e apparition ; le manifeste
  reference le nom renomme, coherent avec le ZIP.
- Ordre d'export = ordre de la galerie (deterministe), pas l'ordre de clic.
- Export synchrone dans le fil UI ; `ponytail:` marque le plafond — worker
  seulement si cela saccade sur des centaines d'images.

### Test
ROUGE : `ModuleNotFoundError: planche` (collection) puis `AttributeError`
sur `_planche_selection` (cablage). VERT : 4/4 (ZIP complet + manifeste +
geometrie de la planche ; liste vide => ValueError ; collision renommee ;
cablage : bascule, export sans selection => statut, export avec => ZIP).
Gate : 220 passed ; pyflakes inchange (2 avertissements preexistants).

### Non vérifié
- Dialogue fichier reel et ergonomie (ergonomie de selection au clic droit).
- Export de tres nombreuses images (temps et memoire de l'assemblage).

## §18 — Étape 19 : API vision (11/12/2026)

### Vérifié (live, Ollama `http://localhost:11434`)
1. `/api/tags` renvoie désormais des `capabilities` par modèle
   (`completion`, `vision`, `tools`, `thinking`, `audio`, `embedding`) :
   les modèles vision sont donc énumérables mécaniquement, jamais par noms
   codés en dur (extension du ruling §6quater « la liste vient toujours de
   l'endpoint »).
2. `/api/chat` avec `images` — VERIFIE en live : `images: ["<base64>"]` est
   un champ DU MESSAGE utilisateur, base64 brut (aucun préfixe
   `data:image/png;base64,` requis), avec `stream:false`. PNG rouge 64x64
   (244 caractères base64) vers `llava:7b-v1.6-vicuna-q2_K` : réponse
   « The image is red. ». Forme de réponse identique au chat texte :
   `message.content` (clés `content`/`role`) + `done`, `done_reason`,
   `eval_count`, `total_duration`… Premier appel : 54,5 s (chargement du
   modèle inclus) ; déchargé ensuite via `/api/generate` `keep_alive=0`
   (HTTP 200) — `llm_local.liberer_memoire` fait déjà cet appel.
3. Recensement local : 20 modèles installés, dont 10 vision —
   `qwen3.5:9b`, `gemma4:12b`, `gemma4:31b`, `qwen3-vl:8b`, `qwen3-vl:30b`,
   `minicpm-v:8b`, `mistral-small3.2:24b`, `llava:7b-v1.6-vicuna-q2_K`,
   `orcarouter/Qwen3.8-27B-Uncensored:q5_K_M`,
   `hf.co/InternScience/Sage-A1.5-Q4_K_M-GGUF:Q4_K_M`.

### LM Studio — NON VERIFIE localement
Port 1234 : connexion refusée (curl exit 7, code HTTP 000) — même état qu'au
scout §6quater. Le format `image_url` (OpenAI-compatible) reste documenté
mais invérifiable ici ; ruling inchangé : tolérer l'absence, Ollama d'abord,
erreur claire si aucun serveur.

### Rulings (préparent l'étape 20, `decrire_image`)
- `discuter()` recevra un paramètre `images` optionnel (liste de base64 brut)
  placé dans le message utilisateur : format Ollama vérifié en live. Sur le
  repli OpenAI (`/v1/chat/completions`), les images iraient en parties
  `image_url` — format NON verifie localement, à confirmer si un serveur
  LM Studio apparaît.
- Le choix du modèle vision passe par le filtre `capabilities` ⊇ `vision`
  de `/api/tags`, jamais par un nom codé en dur.
- Un premier appel vision charge le modèle (~55 s observés sur llava q2_K) :
  l'UI doit afficher un statut avant l'appel et décharger la VRAM après
  (`liberer_memoire` existe déjà).

### Non vérifié
- Comportement vision des 9 autres modèles (un seul modèle sondé).
- Une vraie photographie (la sonde utilisait un carré rouge uni 64x64).
- Le format `image_url` côté LM Studio (serveur absent).

## §19 — Étape 20 : « Décrire » (vision) (11/12/2026)

### Vérifié (live, sondes `curl` du 11/12/2026)
- `/api/tags` : clés d'une entrée modèle = `capabilities`, `details`,
  `digest`, `model`, `modified_at`, `name`, `size` — le champ `size`
  (octets) EXISTE et se lit.
- 20 modèles installés, dont 10 avec la capacité « vision ».
- Le PREMIER de la liste (qwen4-35b-abliterated-optimized:latest) fait
  33 102 036 961 octets (~33 Go) : ne jamais prendre le premier modèle,
  ni un nom codé en dur.
- Rappels §18 (déjà vérifiés en live) : `/api/chat` accepte
  `"images": ["<base64 brut>"]` dans le message user, `stream: false` ;
  premier appel vision ≈ 55 s (chargement du modèle) ; déchargement via
  `/api/generate` `keep_alive: 0`.

### Rulings (implémentés, tests RED→GREEN)
- `decrire_image(image, url=None, timeout=DELAI_CHAT, annulation=None)` :
  chemin local, stdlib uniquement (base64 + `open`, pas de PIL).
  `url=None` → `resoudre_serveur()` (signature du plan).
- Choix du modèle vision MÉCANIQUE (`_modeles_vision`) : `/api/tags`,
  filtre `"vision" in (capabilities or [])`, tri `(size, name)` croissant,
  premier retenu. Aucun modèle vision → LlmError ; `/api/tags` en 404
  (LM Studio) → LlmError (capacités illisibles).
- `discuter(..., images=None)` : images base64 brut dans `messages[1]`
  (format Ollama vérifié §18) ; repli OpenAI AVEC images → LlmError
  (format NON vérifié — jamais décrire une image jamais envoyée).
- UI : bouton « Décrire » dans la galerie (`ligne_actions`, après
  « Variation »), `_demarrer_description` / `_thread_description` dans
  PrompteurMixin ; sélection obligatoire (`_historique_selection`,
  précédent `_variation_selection`, étape 15).
- Le résultat repasse par l'événement `llm_resultat` EXISTANT (avant =
  prompt au clic, après = description) → aperçu avant/après + « Appliquer »,
  JAMAIS d'écrasement direct. Aucun changement dans ui.py.
- VRAM déchargée après l'appel vision dans le `finally` du thread
  (`liberer_memoire`, ruling §18) ; `_fin_llm` réactive `bouton_decrire`.
- `SYSTEME_DESCRIPTION` sur le patron `_REGLE_SORTIE` (comme les autres
  prompts système) ; message user minimal (« Describe this image. »).

### Test
- 6 tests doubles `_Serveur` (tests/test_llm_local.py) + 3 tests UI
  (tests/test_ui.py) = 229 passed (220 + 9). Gate : py_compile 0,
  pyflakes (2 avis préexistants moteur.py), pytest 229.

### Non vérifié
- La description réelle par un modèle vision : la forme d'API est prouvée
  en live (§18, llava) mais un vrai appel rechargerait un modèle de
  plusieurs Go (~1 min) ; non rejoué à l'étape 20.
- Les 9 autres modèles vision, LM Studio (serveur absent).

### Flakiness observé (non lié à l'étape 20)
- `test_comparer_selection_garde_puis_ouverture` (construit une vraie
  `ui.Application`) échoue parfois avec `_tkinter.TclError: invalid command
  name "tcl_findLibrary"` quand il tourne EN MÊME TEMPS chargé que
  tests/test_llm_local.py : reproduit 2 fois sur 3 en combiné, jamais seul,
  jamais dans la gate complète (229 passed clean). Même famille que le
  flake timeout de l'étape 19. La gate reste l'arbitre ; ne pas chercher
  de régression côté étape 20 (aucun Tk dans ces tests).

## §20 — Étape 21 : « Noter » (juge vision, JSON strict) (11/12/2026)

Aucune nouvelle API : le juge passe par `/api/chat` + `images` base64
(déjà vérifié en live §18) et par la sélection mécanique du modèle
vision (`_modeles_vision`, §19, champ `size` vérifié en live).

### Rulings (implémentés, tests RED→GREEN)
- `noter_image(image, prompt, url=None, timeout=DELAI_CHAT,
  annulation=None)` : signature du plan + arguments optionnels dans le
  sillage de `decrire_image`. Renvoie `{"score": nombre, "remarques": texte}`.
- `SYSTEME_NOTE` autonome : exige du JSON STRICT
  `{"score": <0-10>, "remarques": "<texte>"}`. PAS `_REGLE_SORTIE` :
  cette règle (interdiction du JSON) contredirait le contrat de l'étape 21.
- Parsing tolérant aux dérives (`_parser_note`) : premier `{` au dernier
  `}` (clôtures de code, texte autour), `json.loads` du sous-objet, score
  forcé en `float` (chaîne « 8/10 » → 8, « 8 » → 8.0), remarques absente →
  `""`. Aucun objet JSON récupérable ou score non numérique → LlmError
  (jamais un score inventé).
- Modèle juge = le plus petit modèle « vision » (même sélection que
  l'étape 20) ; l'image part en base64 brut dans le message user.
- La VRAM n'est pas déchargée par `noter_image` : l'appelant le fait
  (étape 22 promet `_liberer_vram_llm`) — même division que l'étape 20
  où c'est le thread UI qui décharge dans son `finally`.
- Pas d'UI à l'étape 21 (le plan ne la demande pas ; le bouton « Décrire »
  de l'étape 20 reste la seule entrée vision pour l'utilisateur). La
  consommation arrive à l'étape 22 (« meilleur de N »).

### Test
- 4 tests doubles `_Serveur` (tests/test_llm_local.py) = 233 passed
  (229 + 4). Gate : py_compile 0, pyflakes (2 avis préexistants
  moteur.py), pytest 233.

### Non vérifié
- La qualité réelle du juge (aucun appel vision réel rejoué : un vrai
  modèle rechargerait plusieurs Go ; la forme d'API est prouvée §18).
- Le comportement d'autres modèles de notation (seul le contrat JSON est
  garanti, pas la pertinence des scores).

## §21 — Étape 22 : « Meilleur de N » (11/12/2026)

### Vérifié

- Le marquage dans le `.json` latéral survit à `reconstruire()` : `lire_meta`
  (historique.py:26) charge le JSON latéral en priorité et les clés
  supplémentaires (« note ») traversent ; `_entree_depuis_png` (:247) place la
  méta complète dans « reglages ». Contrairement aux champs index-only
  (favori remis à False à la reconstruction), le marquage est donc durable.
- `_liberer_vram_llm` existe déjà aux deux workers (ui_generation.py:575,
  ui_file.py:302) : aucun mécanisme neuf pour séparer LLM et moteur ; le juge
  tourne en séquentiel après la génération, dans le thread worker, et la VRAM
  est déchargée en `finally` (motif du thread « Décrire », étape 20).
- `ligne_plage(titre, mini, maxi)` (ui_generation.py:70-79) réutilisé pour le
  curseur_k (0-8), câblage `_valeur_curseur` + `_sauver_config` identique à
  curseur_nb.

### Rulings

- Ruling : N réutilise `nombre_images` ; UNE clé neuve « garder_k » (int,
  0 = off, clamp (0,8)) suit la règle des nouvelles clés (DEFAUTS + valider +
  aller-retour) ; k <= 0, n <= 1 ou k >= n -> aucun appel LLM.
- Ruling : marquage = clé « note » dans le `.json` latéral
  ({"score", "remarques", "gardee"}), fusionnée via `lire_meta` puis réécrite ;
  source unique de vérité, aucun changement historique.py ; les entrées
  « reglages » de l'index restent périmées jusqu'à la reconstruction — accepté.
- Ruling : `_meilleur_de_n` tourne dans le thread worker APRÈS `_sauver_images`
  et avant les puts ("fin" / "file_travail_fini") : génération puis notation en
  séquentiel = LLM et moteur jamais en même temps ; la parenthèse du plan
  `(_liberer_vram_llm)` = l'utilitaire existant déjà appelé en tête des deux
  workers.
- Ruling : serveur résolu UNE fois via `resoudre_serveur(r.get("llm_serveur"))`,
  url passée à chaque `noter_image` (contrat étape 21 inchangé).
- Ruling : échecs — LlmError en cours de notation -> statut « juge
  indisponible », AUCUN marquage partiel, VRAM déchargée (finally) ; serveur
  absent -> statut explicatif puis retour ; annulation -> retour silencieux ;
  OSError d'écriture -> pass (images déjà sur disque). Sélection déterministe :
  tri stable de range(n) par -score, égalités -> ordre de génération.
- Ruling : câblés les DEUX chemins de génération normaux (_thread_generation
  ui_generation.py, _thread_file ui_file.py:325) ; la grille (_thread_grille)
  NON câblée — comparaison par cellule, le best-of-N par cellule ne colle pas à
  la sémantique grille (le test manuel de l'étape 34 tranchera).
- Ruling : `_estimer_travail` inchangé — temps de notation non estimé (minimal).

### Test

- RED : tests/test_meilleur_de_n.py (7) + 1 test configuration -> 9 failed /
  45 passed (méthode et clé manquantes).
- GREEN : 55 passed ciblés ; gate : py_compile 0, pyflakes (2 avis préexistants
  moteur.py), 242 passed.
- Doubles : monkeypatch llm_local (noter_image / resoudre_serveur /
  liberer_memoire), faux PNG + sidecars ; aucun appel réseau réel (règle du
  plan).

### Non vérifié

- Qualité du juge en génération réelle (forme d'API prouvée étapes 19-21,
  aucun appel vision rejoué ici).
- Comportement Tk du curseur_k au-delà de la construction (le test Application
  réel construit le widget ; glissement réel couvert par le test manuel,
  étape 34).

## §22 — Étape 23 : « Vérifier le texte des affiches » (12/12/2026)

### Vérifié

- Le style « affiche / texte » (llm_local.STYLES) demande déjà de rendre le
  texte « EXACTLY as written » et de conserver « any quoted text » : la
  convention « le texte demandé est entre guillemets » existe dans le projet,
  d'où le gage `extraire_texts_cites` (guillemets FR «...», doubles "...",
  courbes “...” ; l'apostrophe simple n'est PAS une citation, les
  apostrophes françaises).
- Réutilisation des pièces des étapes 19-21 : `_modeles_vision` (élection
  mécanique du plus petit modèle vision), `_lire_base64`, `discuter`
  (format Ollama VERIFIÉ en live, section 18), `liberer_memoire` en finally,
  et le motif de parsing tolerant (`_parser_note` -> `_parser_verification`,
  mêmes dérives : clotures de code, texte autour de l'objet).
- Les deux workers (`_thread_generation`, `_thread_file`) passent déjà par
  `_meilleur_de_n` : la vérification du texte se place MEME motif, avant
  `_sauver_images`, et le refactoring `kw_generer` (dict des paramètres de
  `moteur.generer`) permet la relance avec une nouvelle seed sans dupliquer
  les appels (`seed=secrets.randbelow(2 ** 31)`, même convention que
  `_nouvelle_seed` et moteur.py).

### Rulings

- Ruling : « texte demandé » = segments cités du prompt (pas de clé de
  configuration neuve : le plan ne demande pas de case a cocher ; le style
  « affiche / texte » pose deja la convention). Sans citation -> aucun appel
  LLM. Le systeme du juge ordonne conforme=true quand le texte cité n'est
  pas destiné a etre rendu (les citations decoratives ne declenchent pas de
  relance en boucle).
- Ruling : vérification AVANT sauvegarde, via des PNG temporaires
  (`tempfile.TemporaryDirectory`, `image.save(chemin, format="PNG")` sans
  conversion : PIL encode le RGB en PNG) : un lot rejeté ne pollue ni le
  disque ni l'historique ; seul le lot FINAL est sauve. Le juge reçoit le
  chemin (convention des frères `decrire_image`/`noter_image`, base64 en
  interne).
- Ruling : ACCEPTATION « au moins une image conforme » par lot (arrêt
  anticipé à la première conformité) ; toutes non conformes -> relance.
  Budget : 2 relances MAX (3 phases au total), puis le dernier lot est
  conservé avec un statut explicite.
- Ruling : `seed=-1` (aléatoire) reste légal pour la génération initiale ;
  les relances utilisent toujours une seed NEUVE explicite (le plan :
  « relance ... avec une nouvelle seed »). `kw_generer` est recopié
  (dict(kw_generer, seed=...)), jamais muté.
- Ruling : la VRAM du LLM est déchargée AVANT chaque relance
  (`liberer_memoire`, le moteur génère seul — motif `_liberer_vram_llm`) et
  en finally. Juge indisponible (LlmError) ou annulation (LlmAnnulee) ->
  lot courant conservé SANS relance, statut « juge indisponible » si non
  annulé (motif étape 22). Erreur de la génération de relance -> remonte au
  handler ("erreur" / travail échoué) existant.
- Ruling : câblés les DEUX chemins de génération normaux (comme l'étape 22) ;
  la grille n'est pas câblée (pas de `_thread_grille` touché).

### Test

- RED : 5 tests test_llm_local.py + 7 tests/test_texte_affiche.py -> 6 failed
  / 6 errors + 29 passed (attributs manquants : extraire_texts_cites,
  SYSTEME_VERIFICATION_TEXTE, verifier_texte_affiche,
  _verifier_texte_et_relancer).
- GREEN : 254 passed (242 + 12) ; gate : py_compile 0, pyflakes (2 avis
  préexistants moteur.py), pytest 254 passed.
- Doubles : monkeypatch llm_local (verifier_texte_affiche / resoudre_serveur
  / liberer_memoire) + `secrets.randbelow` patché pour des seeds déterministes
  (777, 888) ; faux moteur compteur ; journal d'ordre réel
  (generer/verif/libere) prouve que la VRAM part AVANT chaque relance.

### Non vérifié

- Qualité réelle du juge en lecture de texte rendu (forme d'API prouvée
  étapes 19-21, aucun appel vision rejoué ici ; test manuel étape 34).
- Déclenchement réel sur de vraies affiches (les faux déclencheurs type
  « citation décorative » sont couverts par le systeme du juge, pas par un
  modèle réel).

## §23 — Étape 24 : Wildcards `__nom__` (12/12/2026)

### Vérifié

- Les pièces `{a|b}` existent déjà dans file_travaux.py (T2.2) : regex
  `_VARIABLE` (un groupe sans `|` n'est pas une variable, un littéral
  `{json}` est préservé), `tirer_variables(prompt, rng)` (rng injectable),
  `produire_variables` (itertools.product, la variable la plus à gauche
  varie en dernier). Les wildcards reprennent exactement ces structures :
  `_WILDCARD`, `resoudre_wildcards`, `produire_wildcards`, même contrat.
- Le dialogue de lot (ui_file.py) a déjà le menu de mode des variables
  (« aucune », « tirage », « produit cartésien ») ; les wildcards suivent
  le MEME menu via `decliner_prompt`, d'où la combinabilité immédiate.
- Pas de clé de configuration neuve : `wildcards/nom.txt` est une
  convention de dossier à côté du module (file_travaux._DOSSIER), donc pas
  de round-trip config.json à tester. Lecture utf-8-sig (BOM toléré),
  même motif que « Depuis .txt… » du dialogue.

### Rulings

- Ruling : la résolution a lieu à la CREATION des travaux (dialogue de
  lot), jamais pendant la génération : la « confirmation au-delà de 200
  travaux » du plan n'a de sens qu'ici, et les travaux ont des réglages
  figés (rejeu déterministe). Le chemin de génération simple
  (ui_generation) ne résout pas `__nom__` ; si un jour besoin, les
  fonctions sont réutilisables telles quelles.
- Ruling : combinabilité `__nom__` + `{a|b}` = wildcards résolus D'ABORD
  (tirage ou extension), puis le mode {a|b} appliqué au résultat. Mode
  « aucune » : `__nom__` reste tel quel (même principe que `{json}`
  littéral). Un seul rng pour les deux en mode « tirage » (déterminisme
  commun).
- Ruling : regex de nom `__([A-Za-z0-9_-]+)__` ; l'étape 25
  (`__corpus:fichier__`) ajoutera « : » à la classe le moment venu (un
  nom de fichier Windows ne peut pas contenir « : », le préfixe demandera
  un traitement spécial de toute façon).
- Ruling : fichier absent / vide / illisible -> ValueError au message
  explicite (dialogue : showerror, aucun travail ajouté) ; lignes vides
  ignorées, espaces retirés.
- Ruling : « plafonné » = porte de confirmation, PAS troncature : au-delà
  de SEUIL_CONFIRMATION_LOT = 200 TRAVAUX (pas images), le dialogue
  demande confirmation ; annuler -> rien n'est ajouté. Le dialogue
  construit désormais TOUS les travaux avant l'ajout (l'ancien code
  ajoutait au fil de l'eau).
- Ruling : « aléatoire seedé » = rng injectable (random.Random(seed) :
  déterminisme testé) ; le dialogue n'expose pas de champ seed (comportement
  identique à l'actuel tirage {a|b} : random au module). La reproductibilité
  par travail passe par r["seed"], c'est un autre axe.

### Test

- RED : tests/test_wildcards.py (8 tests) -> 8 failed (AttributeError :
  charger_wildcards / decliner_prompt absents).
- GREEN : 262 passed (254 + 8) ; gate : py_compile 0, pyflakes (2 avis
  préexistants moteur.py), pytest 262 passed.
- Déterminisme à seed fixe exigé par le plan : couvert
  (test_tirage_deterministe_a_seed_fixe, test_tirage_combinable). Ordre du
  produit cartésien vérifié (même ordre que produire_variables).

### Non vérifié

- Dialogue de confirmation au-delà de 200 travaux (UI, pas de Tk en test ;
  même précédent que le dialogue de lot T2.2, jamais testé).
- Usage réel du dossier wildcards/ (fichiers réels, test manuel).

## §24 — Étape 25 : Corpus comme source de wildcards (12/12/2026)

### Rulings

- Ruling : « corpus:fichier » vit DANS wildcards/ comme les wildcards
  ordinaires (« wildcards/fichier.txt »), pas un chemin arbitraire : une
  seule convention de dossier, pas de traversée de chemin utilisateur.
- Ruling : le format numéroté est délégué à prompts_lib.depuis_corpus
  (déjà testé T3.3) : « [n] description » -> numéro retiré ; ligne sans
  numéro conservée telle quelle ; lignes vides ignorées. Aucune duplication
  de regex.
- La regex de nom gagne « : » (classe [A-Za-z0-9_:-]) ; le préfixe est
  traité dans charger_wildcards, donc resoudre/produire/decliner héritent
  du corpus sans changement. Erreurs explicites distinctes (« Corpus
  inconnu », « Corpus vide »).

### Test

- RED : 4 tests ajoutés à tests/test_wildcards.py -> 3 failed (le corpus
  n'était pas reconnu) + 1 déjà vert (fichier absent -> ValueError, hérité).
- GREEN : 266 passed (262 + 4) ; gate : py_compile 0, pyflakes (2 avis
  préexistants moteur.py), pytest 266 passed.

## §25 — Étape 26 : Série cohérente par LLM (12/12/2026)

### Rulings

- Ruling : la série réutilise le motif du juge (étapes 21-23) : prompt
  système exigeant du JSON strict + parseur tolérant (premier « { » au
  dernier « } », clotures de code), PUIS validation stricte : sujet
  constant non vide et EXACTEMENT k prompts non vides, sinon LlmError —
  jamais de série tronquée ajoutée à la file.
- Ruling : les travaux sont construits depuis _collecter_reglages() (même
  base que le dialogue de lot T2.2), un travail par prompt. Option « seed
  commune » du plan : cochée, tous les travaux partagent la seed du champ
  champ_seed (repli -1 si invalide) ; décochée, -1 par prompt (aléatoire).
  Pas de nouvelle clé de configuration (réglages déjà validés par
  configuration.valider via _collecter_reglages).
- Le thread est calqué sur _thread_negatif (modèle TEXTE, pas vision) :
  pas de lister_modeles préalable, pas de liberer_memoire en finally.
  L'état occupé partagé du prompteur inclut désormais « Série » (ajoutée
  au test d'invariant existant test_llm_deja_en_cours).
- Curseur k : 2-8 pas 1 (number_of_steps=6), défaut 4 ; case « seed
  commune » à côté. L'aperçu reprend le gabarit de _afficher_apercu_llm
  (CTkToplevel 760x480, zones disabled, bouton rouge « Fermer »).

### Test

- RED : 14 tests dans tests/test_serie.py -> 14 failed (generer_serie,
  _demarrer_serie, _thread_serie, _ajouter_serie_a_la_file, dispatch
  inexistants). Le double HTTP _Serveur est réutilisé depuis
  tests/test_llm_local.py (aucune duplication).
- GREEN : 280 passed (266 + 14) ; gate : py_compile 0, pyflakes (2 avis
  préexistants moteur.py). Note : test_comparer_selection_garde_puis_
  ouverture a flaké une fois (TclError « tcl_findLibrary ») lors d'une
  course combinée test_serie+test_ui, vert aux relances seules et
  combinées — isolement Tk sous charge, motif préexistant (cf. §22).

### Non vérifié

- Qualité réelle de la série rendue par un LLM local réel (test manuel
  étape 34).
- Rendu de la nouvelle ligne dans le prompteur réel et l'ajout à la file
  par clic (pas de Tk dans les tests).

## §26 — Etape 27 : CLI headless (12/12/2026)

### Arbitrages

- « import cli ne charge ni Tk ni torch » : imports de niveau module
  limites a la stdlib + configuration + file_travaux (les deux vérifiés
  stdlib-only) ; moteur importé DANS les fonctions (_un, _fichier,
  _code_pour). Le critère est testé en SOUS-PROCESSUS : conftest importe
  torch dans le processus pytest, donc une vérification in-process serait
  toujours fausse (tests/test_cli.py::test_import_cli_sans_torch_ni_tk).
- Réglages : configuration.charger() (config enregistree) + surcharges
  CLI, puis configuration.valider (largeur/hauteur recalculées par
  _finaliser). Constat : valider() retombe SILENCIEUSEMENT sur la
  résolution par défaut si la clé est inconnue (configuration.py:152-153) ;
  le CLI (borne de confiance) lève donc une erreur explicite via
  resoudre_resolution avant d'appliquer --res.
- Réutilisation du moteur, même contrat que l'UI : charger puis generer
  avec les mêmes kwargs que ui_generation (prompt, prompt_negatif,
  largeur, hauteur, steps, cfg, seed, nombre_images, scheduler_nom,
  shift, seed_par_image, fond_transparent) ; mode --file : rechargement
  si doit_recharger, comme _thread_grille. Moteur.annuler() existe
  (moteur.py:1792) mais n'est pas nécessaire au CLI : la génération est
  synchrone sur le thread principal, Ctrl+C = KeyboardInterrupt → code 3.
- Sauvegarde : PNG seuls via configuration.nom_fichier + compteur de
  collision (même convention que _sauver_images, ui_galerie.py:168),
  sans PngInfo ni .json latéral ni index historique ; coin documenté
  « ponytail: » dans cli.py._sauver, chemin de montée = répliquer
  _sauver_images si la sortie CLI doit être relue par la galerie.
  Chemin + seed RÉELLE imprimés par image (scriptabilité).
- Codes de sortie : 0 succès, 1 erreur (prompt vide, fichier absent,
  ModeleAbsentError…), 2 OOM (MemoireSaturee), 3 annulation
  (GenerationAnnulee ou KeyboardInterrupt). Le plan n'exige que « ≠ 0 si
  OOM ou annulation » ; la séparation est gardée pour les scripts.
- --file ne modifie pas les états des travaux : file_travaux.json est
  possédé par l'application (règle « ne pas éditer à la main ») ; le CLI
  le lit, premier échec = stop (contrat simple, documenté dans la
  docstring).

### Test

- RED : 11 failed (cli.py absent). GREEN : 291 passed (280 + 11).
  Double : _FauxMoteur posé par monkeypatch sur moteur.Moteur (les
  fonctions du CLI accèdent à l'attribut au moment de l'appel) ;
  ResultatGeneration réel avec de fausses images PIL. Critère
  sous-processus : vert (torch/customtkinter/tkinter/diffusers absents de
  sys.modules après import cli).
- flake : tests/test_cli.py clean ; avis préexistants inchangés
  (moteur.py:1060 « json », moteur.py:1389 « torch »).

### Non vérifié

- Génération réelle par le CLI sur GPU réel (chargement du modèle, OOM,
  Ctrl+C, --file avec de vrais travaux) : session de test manuel, étape 34.

## §27 — Etape 28 : API HTTP locale (12/12/2026)

### Arbitrages

- serveur.py : stdlib uniquement (http.server ThreadingHTTPServer,
  secrets, threading, json, re) ; le plan exige « 127.0.0.1 seulement »
  donc l'hote est FIGE (constante _HOTE), jamais paramétrable ; port par
  défaut 8765, 0 = port éphémère (tests).
- Jeton : clé api_jeton dans config.json (DEFAUTS + liste des clés
  str de valider ; couvert par le test paramétrique de cohésion
  aller-retour). Vide au premier lancement, jeton_depuis_config génère
  secrets.token_hex(16) et le persiste via configuration.sauver (écriture
  programme, pas à la main). Comparaison secrets.compare_digest ; jeton
  accepté en requête ?jeton= (pratique au navigateur / curl) OU en en-tête
  X-Jeton. Jeton serveur vide = tout refusé (jamais de serveur ouvert).
- id d'un travail = sa position (1-based) dans la file au moment de
  l'ajout. La table id -> chemins d'images vit EN MEMOIRE (ServeurAPI
  ._images) car file_travaux._nettoyer retire toute clé inconnue : un
  chemin persisté dans la file serait perdu au rechargement. Coin
  documenté « ponytail: » : après redémarrage du serveur, les images des
  travaux précédents ne sont plus servies (la file et ses états, eux,
  persistent).
- Une génération à la fois par construction : un seul worker consomme les
  travaux « attente » de la file (réveil par Event, sinon attente 0,5 s
  - coin ponytail documenté) ; le POST /generer empile et répond
  immédiatement. POST /annuler appelle Moteur.annuler() (moteur.py:1792)
  sur le moteur courant s'il y en a un, sinon ok sans effet.
- Le worker réutilise cli._generer_et_sauver (étendu pour RETOURNER les
  chemins) : mêmes kwargs que l'UI, même rechargement si doit_recharger,
  même nommage de fichiers. Les états en_cours sont rejoués au redémarrage
  par _nettoyer (mappés en attente), donc la file est safe au crash.
- Persistance : après chaque POST /generer et à chaque fin de travail,
  file_travaux.sauver. Constat en test : une écriture non atomique
  rattachée au worker faisait lire un JSON tronqué à un test qui relit le
  fichier -> sauvegarde ATOMIQUE dans file_travaux.sauver (tmp +
  os.replace, avec retries sur PermissionError transitoire Windows :
  un lecteur tenant le fichier ouvert pendant 10 x 0,05 s puis relance).
  Côté worker, les sauves passent par _persister qui avale OSError :
  l'état en mémoire fait foi et sera re-persisté au cycle suivant ; une
  sauve qui échoue ne doit jamais tuer le thread worker. La sauve du
  POST /generer reste directe (une panne doit remonter).

### Test

- RED : 1 failed + 12 errors (serveur.py absent). GREEN : 305 passed
  (291 + 13 dans tests/test_serveur.py + 1 instance paramétrique
  api_jeton). Serveur RÉEL sur port éphémère, requêtes urllib, Moteur
  doublé (_FauxMoteur réutilisé depuis test_cli via import croisé du
  paquet tests). Test de chevauchement : deux générations posées d'affilée
  -> compteur d'images simultanées == 1. Cinq exécutions consécutives de
  test_serveur.py : aucun warning de thread (l'exception intermittente du
  worker est disparue).
- flake : serveur.py, cli.py, file_travaux.py, tests clean ; avis
  préexistants inchangés (moteur.py:1060, moteur.py:1389).

### Non vérifié

- Génération réelle à travers l'API (vrai modèle, vrai OOM, vraie
  annulation via POST /annuler en cours de génération) : session de test
  manuel, étape 34.
- Usage simultané app + serveur sur la même file_travaux.json (deux
 processus qui écrivent) : le plan ne l'exige pas ; la sauve atomique borne la
  corruption, pas les écrasements croisés.

## §28 — Etape 29 : Client de démonstration (12/12/2026)

### Arbitrages

- Script plutôt que nœud ComfyUI : le plan dit « script ou nœud ComfyUI
  minimal » ; le script est le rang minimal (ComfyUI n'est pas une
  dépendance du projet, rien à installer). Stdlib seule (urllib, json,
  argparse) : aucune dépendance neuve.
- Jeton : --jeton, sinon api_jeton lu dans config.json via
  configuration.charger (la même clé que lit serveur.jeton_depuis_config).
  Jeton vide = erreur explicite + code 1 (le serveur en génère un au
  premier lancement ; le cas « config sans jeton » ne se présente donc
  qu'envers un serveur jamais lancé).
- Séquence : POST /generer {"prompt"} puis sondage GET /etat chaque
  seconde (borne _ATTENTE_MAX_S = 1800 s, au-delà « délai dépassé »)
  puis GET /images/<id> (binaire, timeout 120 s) et écriture du fichier.
  En-tête X-Jeton sur toutes les requêtes. L'image est écrite telle
  quelle (PNG produit par le serveur), pas de ré-encodage.
- Codes de sortie : 0 succès, 1 toute erreur (jeton absent, HTTPError
  avec le corps du serveur affiché, travail « echoue », serveur
  injoignable, délai dépassé). HTTPError est interceptée avant OSError
  (HTTPError en est une sous-classe) : l'ordre des except est
  significatif.

### Test

- TDD : 4 tests dans tests/test_client_demo.py, vus ROUGES d'abord
  (ModuleNotFoundError) puis VERTS. Le test d'import vérifie en
  sous-processus que client_demo ne charge ni torch ni customtkinter.
  Les fixtures de serveur réel (test_serveur) sont réutilisées : port
  éphémère, jeton de test, Moteur doublé, aucune génération réelle.
- Flake de suite complète, racine identifiée : faulthandler montre un
  thread de serveur socketserver bloqué dans tkinter/font.py __del__
  (appel Tcl « font delete ») pendant que le thread principal attend la
  fin du serveur de test. Cause : des objets Font fuités par
  test_comparateur (racine Tk détruite en fin de module) sont collectés
  par le GC dans le thread qui alloue, sans rapport avec eux.
  Correctifs de banc : Font.__del__ neutralisé dans tests/conftest.py
  (un test n'a rien à gagner à supprimer des polices) et attente du
  premier dessin de test_comparateur bornée en temps (5 s) plutôt qu'en
  essais (10), le flake « photo restée None » sous charge ayant reaparu
  une fois sur huit exécutions. Vérification : la configuration qui
  échouait (collection complète, -k restreint) rejouée 5 fois et la
  suite complète 3 fois = 309 passed, aucun flake.

### Non vérifié

- Génération réelle à travers client_demo (vrai serveur lancé, vrai GPU,
  vraie annulation pendant l'attente) : session de test manuel, étape 34.

## §29 — Etape 30 : Dossier surveillé (12/12/2026)

### Arbitrages

- Hôte : l'application (FileMixin._verifier_entree dans ui_file.py), pas
  le serveur API : les travaux deviennent visibles dans l'UI de la file,
  et il n'y a qu'UN hôte pour entree/ (pas de double ingestion entre deux
  processus qui écraseraient file_travaux.json, risque déjà documenté en
  §27). Le worker du serveur garde son polling 0,5 s (commentaire mis à
  jour, comportement inchangé).
- Déplacement vers entree/traites/ = réservation : os.rename est
  atomique, donc (1) un fichier encore verrouillé par un éditeur lève
  OSError au renommage sous Windows et est repris au cycle suivant,
  (2) un fichier déjà ingéré ne l'est jamais deux fois, sans fichier
  d'état ni liste de noms mémorisés. Homonyme dans traites/ : suffixe
  _1, _2...
- Pas de lancement automatique de la file : le plan dit « chaque .txt
  déposé dans entree/ DEVIENT UN TRAVAIL DE LA FILE » ; c'est tout. Le
  worker de la file tenant un instantané (cf. _lancer_file), un dépôt
  pendant une génération en cours sera pris au lancement suivant, et le
  statut affiché le signale.
- Réglages des travaux : sortie de _collecter_reglages() (figés par
  travail, même sémantique que le bouton « Ajouter à la file ») ; pas de
  configuration.valider() ici, la source est déjà validée côté app.
- .txt vide ou illisible : déplacé dans traites/ (visible pour
  l'utilisateur) mais aucun travail créé, pas d'entrée d'erreur dans la
  file (minimalisme ; un prompt vide échouerait de toute façon au
  démarrage de la génération).
- Nom de fonction ASCII sans accent (ingerer), comme les autres du
  projet (creer_travail, resoudre_wildcards...).

### Test

- TDD : 6 tests dans tests/test_surveille.py vus ROUGES d'abord
  (ModuleNotFoundError, puis AttributeError sur le stub), puis VERTS.
  Ingérer testé en pur (tmp_path) : ordre alphabétique, prompt dépouillé,
  base conservée, déplacements, doublons, dossier créé, non-récursion.
  Le crochet est testé sur stub (motif test_ui.py) : ajout, une seule
  sauve, statut, replifiage toutes les 2000 ms, seconde passe sans effet.
- Suite complète : 315 passed ; gate : py_compile 0, pyflakes clean hors
  les 2 avis préexistants (moteur.py:1060, moteur.py:1389).

### Non vérifié

- Génération réelle déclenchée par un dépôt dans entree/ (vrai GPU,
  vrais fichiers déposés pendant que la file tourne) : session de test
  manuel, étape 34.
- Le chemin « fichier verrouillé » repose sur le contrat PermissionError
  d'os.rename sous Windows : non testé (un test stable exigerait de
  tenir un fichier ouvert sur Windows, fragile en CI).

## §30 — Etape 31 : Clavier (12/12/2026)

### Arbitrages

- Navigation dans _MenuDeroulant : curseur + bordure (border_width /
  border_color, API vérifiée dans le customtkinter 6.0.0 installé :
  ctk_button.py accepte les deux) plutôt que fg_color, lisible en
  thème clair comme sombre. Défilement vers l'entrée du curseur
  approché par rangées uniformes (fractions i/n sur le canvas
  interne) : suffisant tant que les entrées ont la même hauteur,
  d'où le commentaire ponytail.
- Les touches sont liées en bind_all pendant l'ouverture (même motif
  que le clic-hors existant) : le menu est modal, les flèches /
  Entrée / Échap doivent agir quel que soit le widget focalisé.
  Vérifié dans la source installée : CTkButton ne lie AUCUNE touche
  (que des bindings souris), donc pas de conflit avec un bouton
  focalisé. Handlers en « break » pour que les liaisons enregistrées
  avant (raccourcis globaux de l'app, au démarrage) ne se déclenchent
  pas ; à l'inverse les handlers globaux rendent la main SANS break
  quand un menu est ouvert, pour laisser sa liaison Échap fermer le
  menu (les liaisons « all » s'exécutent dans l'ordre d'enregistrement).
- Compteur global menus_ouverts (incrément dans _ouvrir, décrément
  dans _fermer, les deux gardés par l'état ouvert/fermé) : seul signal
  dont dispose l'app pour savoir qu'un menu custom est ouvert. Les
  menus NATIFS CTkOptionMenu (résolution, scheduler...) ne sont pas
  couverts (arbitrage : le plan ne vise que _MenuDeroulant).
- Ctrl+Entrée = _demarrer_generation() et Échap = _annuler() : mêmes
  points d'entrée que les boutons, aucune logique dupliquée. Garde
  _occupe (vrai pendant génération, file ET téléchargement) contre le
  double lancement et l'annulation hors service. Échap n'efface PAS
  la file (contrairement au bouton « Annuler tout ») : le worker
  s'arrête au prochain contrôle mais les travaux restent en attente
  (non destructif). Variante <Control-KP_Enter> liée aussi (Entrée du
  pavé numérique, keysym distinct sous Windows).
- La limite « navigation clavier » du readme.txt §14 est supprimée dès
  cette étape (sinon la doc serait fausse) ; la mise à jour complète
  de la doc reste l'étape 33.

### Test

- TDD : 8 tests dans tests/test_clavier.py vus ROUGES d'abord
  (attributs et fonctions absents), puis VERTS. Logique de menu au
  stub (__new__ sans Tk, faux bouton / fenêtre / canvas, motif
  test_ui.py) : clamping du curseur aux deux extrémités, bordure de
  survol, défilement seulement quand l'entrée sort de la vue
  (pytest.approx), Entrée choisit et ferme, Échap ferme sans choisir
  et délie les quatre touches, décrémentation du compteur. Handlers
  globaux sur stub SimpleNamespace : lancement, garde _occupe,
  effacement menu ouvert (Échap rend None sans « break », Générer
  rend « break »). Un test fenêtre réelle (ctk.CTk retirée) ouvre le
  vrai menu : compteur, bordure du curseur via cget, navigation,
  choix, fermeture, remise du compteur à zéro.
- Piege de test : le stub de _MenuDeroulant ferme via _fermer, qui
  décrémente le compteur global sans _ouvrir correspondant ; le
  compteur passait a -1 et rendait menus_ouverts() vrai (test
  global faussement « menu ouvert »). Isolation par monkeypatch dans
  le test concerné ; en production le compteur ne peut pas descendre
  sous zéro (_fermer est gardé par « fenêtre ouverte », et seule
  _ouvrir ouvre).
- Suite complète : 323 passed ; gate : py_compile 0, pyflakes clean
  hors les 2 avis préexistants (moteur.py:1060, moteur.py:1389).

### Non vérifié

- Touches réellement pressées dans l'application en marche (vrais
  événements Tk, fenêtre non retirée, menu ouvert à la souris) :
  session de test manuel, étape 34.
- Interaction Échap / Ctrl+Entrée avec les menus natifs
  CTkOptionMenu et avec la zone de texte (les flèches déplacent aussi
  le curseur de saisie : le menu est modal, cas marginal) : non testé.

## §31 — Etape 32 : Tags et collections (12/12/2026)

### Arbitrages

- Constat : la clé `tags` était déjà posée (valeur [] par ajouter() et
  _entree_depuis_png) mais jamais lue ni saisie par l'UI. L'étape
  ajoute la migration douce, le filtre et la saisie, rien de plus.
- Migration DOUCE = normalisation à la lecture dans `_entries()` (tous
  les accols de l'index passent par là) : lister() seul ne réécrit pas
  le fichier ; les formes propres sont gravées à la prochaine écriture
  habituelle (ajouter, favori, tags). Alternative rejetée : réécriture
  immédiate de l'index au démarrage (coût et fichier touché sans raison).
- `_tags_valides()` : liste de chaînes non vides, doublons retirés
  (comparaison casefold), éléments non chaînes convertis (5 donne
  « 5 » plutôt que perdus) ; toute valeur non liste (absente, chaîne,
  nombre) vaut []. Une chaîne « chat, chien » n'est PAS découpée :
  un seul format propre possible, sans devinette sur un format ancien
  qui n'a jamais existé (les lignes datant du code actuel ont toujours
  porté une liste).
- Filtre tag : correspondance EXACTE insensible à la casse (pas de
  sous-chaîne), sémantique simple à expliquer ; filtre multiple
  (plusieurs tags à la fois) non demandé par le plan : YAGNI, le champ
  accepte une valeur à la fois.
- Saisie des tags : clic droit (menu existant planche / suppression)
  > « Tags : définir… » avec simpledialog.askstring pré-rempli (tags
  courants), virgules comme séparateurs, la liste est REMPLACÉE (pas
  fusionnée). `definir_tags()` reprend le pattern de
  `basculer_favori()` : chemin inconnu de l'index -> None, aucune
  écriture.
- Constaté, non corrigé (hors périmètre) : reconstruire() (index absent
  ou corrompu) remet favori ET tags à leurs valeurs par défaut depuis
  les PNG ; comportement antérieur à l'étape 32, identique pour les
  deux clés (la reconstruction n'est pas une migration).

### Test

- TDD : 4 tests vus ROUGES d'abord (definir_tags absent, tag= inconnu,
  tags non normalisés), puis VERTS. tests/test_historique.py : lignes
  brutes sans tags / en chaîne / à éléments sales -> normalisées en
  lecture, fichier brut inchangé (la « douceur »), formes propres
  gravées après basculer_favori ; filtre lister(tag=) insensible à la
  casse et vide = pas de filtre ; definir_tags normalise, persiste
  (nouvelle instance), remet à zéro, None sur chemin inconnu.
  tests/test_ui.py : Application réelle -> champ_tag passé à lister()
  par _rafraichir_galerie ; dialogue monkeypatché (annulation -> rien
  ne change ; saisie -> liste remplacée ; préfill vérifié via
  initialvalue capturé).
- Piege de test : les chemins d'une ligne d'index brute doivent être
  ABSOLUS (_normaliser compare des abspath : « a.png » relatif ne
  correspond pas à tmp_path/a.png, d'où un KeyError) ; et askstring
  est appelé avec deux arguments positionnels (titre, message) -> le
  double de test doit accepter *args.
- Suite complète : 327 passed ; gate : py_compile 0, pyflakes clean
  hors les 2 avis préexistants (moteur.py:1060, moteur.py:1389).

### Non vérifié

- Menu clic droit et dialogue de saisie réellement ouverts à la souris
  dans l'application en marche (simpledialog est une fenêtre Tk native,
  exercée ici uniquement via monkeypatch) : session de test manuel,
  étape 34.

## §32 — Etape 33 : Documentation (12/12/2026)

### Arbitrages

- Source unique des faits : chaque fonction documentée est reprise des
  entrées CHANGELOG E10 à E32 (jamais du libellé du plan seul), et les
  chiffres cités vérifiés dans le code avant d'etre écrits :
  SEUIL_HAUTE_RES_PX = 2_000_000 (moteur.py:179),
  SEUIL_CONFIRMATION_LOT = 200 (file_travaux.py:173), "apercu_tous_n_pas"
  défaut 5 plage 0-50 (configuration.py:46), _K_PAR_MPX = 7.0
  (moteur.py:82), diffusers 0.43.0 installé (importlib.metadata, déjà
  constaté en E9).
- readme.txt réécrit en entier plutot que retouché section par section :
  l'insertion de 5 nouvelles sections imposait une renumérotation de
  toute facon ; style (mix accentué/ASCII) conservé et texte existant
  repris tel quel là où il reste vrai.
- README.md gardé court (page de front) : une section « Fonctions
  avancées » résume en un paragraphe et renvoie à readme.txt. Deux claims
  devenues faux corrigés : « code diffusers v0.41.0+ » -> v0.43.0 (la
  version installée, vérifiée) ; « téléchargement non effectué /
  génération réelle jamais exécutée » -> une génération réelle a validé
  la chaîne le 12/11 (E4), le reste non vérifié en réel (E12 :
  K_PAR_MPX est un calibrage par exces). Le paragraphe quantisation est
  conservé tel quel : toujours vrai (cle "quantisation" dans
  configuration.py et moteur.py, sonde 2 steps historique).
- La rotation d'erreurs.log (1 Mo, §17 du readme.txt) est sourcée de la
  vérification E7/D9 existante, pas re-testée.

### Test

- Étape sans code : la gate commune est quand même repassée (règle du
  plan) : py_compile 0, pyflakes uniquement les 2 avis préexistants
  (moteur.py:1060, moteur.py:1389), pytest 327 passed (inchangé, comme
  attendu pour une étape docs).

### Non vérifié

- Rien de nouveau : la doc décrit l'existant ; la validation manuelle des
  fonctions réelles (génération 1024/2048, offload, LoRA turbo,
  annulation, redémarrage en file, Édition, aperçu, meilleur de N,
  dépôt entree/, touches réelles, dialogue tags) reste l'étape 34.
