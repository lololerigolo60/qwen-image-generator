# Générateur d'images local — Qwen-Image-2.1

Application Windows (CustomTkinter) qui génère des images à partir d'un prompt texte avec le
modèle `Qwen/Qwen-Image-2.1` (Qwen, 7B) : inférence locale directe en Python via `diffusers`,
sans ComfyUI ni logiciel tiers.

## Prérequis

- Windows, GPU NVIDIA compatible sm_120 (cible : RTX 5090, 32 Go VRAM).
- **Python 3.12 ou 3.13** (le 3.11 de la machine ne marche pas : la wheel `torch==2.9.1+cu128`
  n'existe qu'en cp312, et `numpy 2.5.5` exige ≥ 3.12).
- ~35 Go libres sur le disque (~31 Go pour le modèle dans `modeles\`, ~6 Go pour les wheels).

## Lancement

Double-cliquer `lancer.bat` : il cherche un Python ≥ 3.12, crée le venv `.venv`, installe
`torch==2.9.1+cu128` depuis l'index officiel PyTorch cu128 puis `requirements.txt`, et lance
`app.py`. Le mode `DIAGNOSTIC=1 lancer.bat` n'affiche que les décisions, sans rien lancer.

Le 1er lancement télécharge ~31 Go du modèle dans `modeles\` (barre de progression) ; les
lancements suivants sont hors ligne (cache local).

## Réglages disponibles (tels qu'implémentés)

- Prompt et prompt négatif (**actif uniquement si CFG > 1**, sinon ignoré par le modèle).
- Résolution : les 7 ratios officiels — 1:1 (2048x2048), 4:3 (2400x1792), 3:4 (1792x2400),
  3:2 (2528x1696), 2:3 (1696x2528), 16:9 (2752x1536), 9:16 (1536x2752).
- Steps (défaut 40, 1..100), CFG (défaut 1.0, 0..20), seed aléatoire (défaut) ou fixe,
  nombre d'images (1..8).
- Offload GPU→CPU : « cpu » (recommandé sur 32 Go), « sequentiel » (repli OOM), « aucun » ;
  tiling VAE activé par défaut ; « mode rapide » expérimental, non persisté, masqué si Triton
  n'est pas installable (paquet `triton-windows`). Limite connue : sans `TORCH_COMPILE=1` dans
  l'environnement, le mode rapide conserve l'attention par défaut (flex_attention sans
  compilation matérialiserait la pleine matrice d'attention, OOM quasi certaine).
- Boutons : Générer, Annuler, « Libérer la mémoire », « Dossier de sortie », « Recharger les
  réglages » ; barres de progression séparées (téléchargement / steps) ; `config.json` persisté.

## Sortie

PNG dans `sortie_images\` (canal alpha RGBA préservé, métadonnées aussi gravées dans le PNG)
+ fichier `.json` de métadonnées à côté (prompt, négatif, seed, steps, cfg, date, durée, modèle).
Aperçu réduit dans la fenêtre (l'original est conservé) et historique de la session cliquable.
Le bouton « Libérer la mémoire » relâche la VRAM (le modèle se recharge à la prochaine génération).

## Dépannage

- **OOM (CUDA out of memory)** : baisser la résolution ou le nombre d'images, ou passer l'offload
  en « sequentiel ».
- **CUDA indisponible / pas de GPU** : mettre à jour le pilote NVIDIA (CUDA 12.8 requis par torch cu128).
- **`lancer.bat` échoue sur la recherche de Python** : installer Python 3.12 ou 3.13 (PATH coché).
- **Modèle corrompu / téléchargement interrompu répété** : supprimer le dossier `modeles\` et relancer.

## Licence du modèle

Poids `Qwen/Qwen-Image-2.1` sous licence **qwen-research : usage recherche uniquement, pas d'usage
commercial**. (Le code de l'application lui-même n'a pas de licence définie.)

## Fonctions avancées (étapes 12 à 42)

Détail complet dans `readme.txt`. Ajouts : estimation de VRAM avant génération et repli anti-OOM
(tiling forcé, decodage séparé) ; aperçu intermédiaire pendant la génération ; onglet « Édition »
(1 à 3 images de référence + instruction, métadonnées « references » gravées pour rejouer) et
bouton « Variation » ; comparateur A/B et planche contact (ZIP) ; vision locale (Ollama) :
« Décrire », « meilleur de N » (juge qui note puis marque les k mieux notées) et vérification du
texte des affiches avec relance ; wildcards `__nom__` / `__corpus:fichier__` et dossier surveillé
`entree\` ; série cohérente de prompts par LLM ; raccourcis clavier (Ctrl+Entrée, Échap,
navigation dans les menus) ; tags d'images ; CLI headless (`cli.py`) ; API HTTP locale
(`serveur.py`, 127.0.0.1, jeton) avec client de démonstration (`client_demo.py`) ; modes créatifs
d'après le workflow ComfyUI Qwen 2.1 (« Mode créatif » : 11 gabarits texte + 2 analyses d'image,
étapes 36-37), « Réécrire le prompt » (réécriture i2i, étapes 38) et preset livré « ComfyUI 2.1 »
(étape 40), descripteur d'image sous le prompt (étapes 41-42).

## Non testé / limites

- Les temps/résolutions cités viennent de la doc officielle Qwen et du code `diffusers` v0.43.0
  (version installée ; vérifié par relecture code/API, pas par exécution).
- Une seule génération réelle a validé la chaîne complète (2026-12-11, 1024, sans erreur) ; les
  fonctions listées ci-dessus sont couvertes par les tests (doubles, 327 au total) mais **pas
  par génération réelle** : session de test manuel à faire (étape 34). L'estimation de VRAM est
  un calibrage par exces (7,0 Go/Mpx), à retalonner après des générations réelles.
- La quantisation native fp4/fp8 du transformer est implantée (menu « Quantisation » dans
  l'onglet Paramètres, fichiers ComfyUI uniques ; fp4 exige un GPU Blackwell RTX 50xx, repli
  bf16 automatique sinon). Emprise VRAM visée : ~6.6 GiB en fp8 et ~3.3 GiB en fp4 contre
  13.25 GiB en bf16 (poids résidents du transformer ; sous offload « cpu », le pic CUDA mesuré
  est dominé par l'encodeur texte streamé). La génération complète (steps par défaut) n'a jamais
  été mesurée de bout en bout sur fichier quantifié : seule la sonde 2 steps de la tâche 5
  existe (83.1 s en natif fp4 contre 2173.5 s en bf16 déquantifié).
