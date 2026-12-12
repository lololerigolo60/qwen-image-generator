# Générateur d'images local — Qwen-Image-2.1

Application Windows (CustomTkinter) qui génère des images à partir d'un prompt texte avec le
modèle `Qwen/Qwen-Image-2.1` (Qwen, 7B) : inférence locale directe en Python via `diffusers`,
sans ComfyUI ni logiciel tiers.

**Tout se passe sur votre PC** : les images sont créées par votre carte graphique et l'assistant
de texte intégré tourne aussi en local (Ollama ou LM Studio). Pas de compte, pas d'abonnement,
aucune donnée envoyée sur Internet (seule exception : le téléchargement du modèle au premier
lancement, ~31 Go).

## Ce que l'application sait faire

- Décrire avec des mots ce que vous voulez ("un renard roux dans la neige, photo") et obtenir
  une ou plusieurs images (1 à 8 d'un coup).
- Vous aider à écrire de meilleurs prompts grâce à un assistant IA intégré.
- Modifier des images existantes à partir de 1 à 3 images de référence plus une instruction.
- Chercher, trier, taguer, comparer et exporter toutes les images créées d'une session à l'autre.
- Enchaîner automatiquement des dizaines de générations : file d'attente, listes de prompts,
  variables aléatoires, dossier surveillé.
- Et pour les utilisateurs à l'aise : un mode ligne de commande (CLI) et une API HTTP locale.

## Ce qu'il faut avant de commencer

- **Windows** et une **carte graphique NVIDIA** compatible sm_120 (cible : RTX 5090, 32 Go de
  VRAM). La VRAM est la mémoire vidéo de la carte ; plus elle est grande, plus vous pouvez
  générer d'images en même temps ou en haute résolution.
- **Python 3.12 ou 3.13** (le 3.11 ne marche pas : la wheel `torch==2.9.1+cu128` n'existe qu'en
  cp312, et `numpy 2.5.5` exige ≥ 3.12).
- **~35 Go libres sur le disque** (~31 Go pour le modèle dans `modeles\`, ~6 Go pour les wheels).

## Installation et premier lancement

Double-cliquer `lancer.bat` : il cherche un Python ≥ 3.12, crée le venv `.venv`, installe
`torch==2.9.1+cu128` depuis l'index officiel PyTorch cu128 puis `requirements.txt`, et lance
`app.py`. Le mode `DIAGNOSTIC=1 lancer.bat` n'affiche que les décisions, sans rien lancer.

Le 1er lancement télécharge ~31 Go du modèle dans `modeles\` (barre de progression dédiée) ;
soyez patient la première fois. Les lancements suivants sont **hors ligne** (cache local).

## Tour de l'interface

- **Colonne de gauche** : les réglages, avec 3 onglets : « Génération » (le cœur de l'app),
  « Paramètres » (LLM, LoRA, dossier de sortie, diagnostic) et « Édition » (modifier une image
  avec des références).
- **Colonne de droite** : en haut, l'aperçu de l'image en cours de création ; en bas, la
  galerie.
- **Les deux panneaux se redimensionnent à la souris** : faites glisser les barres de séparation
  entre la colonne des réglages et la colonne de droite, puis entre l'aperçu et la galerie.
  Les positions sont mémorisées d'une session à l'autre (`config.json`).
- La molette de la souris fait défiler la galerie ET l'aperçu.

## Générer sa première image

1. Écrivez ce que vous voulez dans le champ **Prompt** (en anglais de préférence, plus précis).
2. Choisissez une **résolution** parmi les ratios proposés.
3. Cliquez sur **« Générer »** (ou `Ctrl+Entrée`).
4. Une petite vignette de l'image en cours de formation s'affiche sous la barre de progression
   (réglage « Aperçu pendant la génération, tous les N pas », défaut 5, 0 = coupé), avec le
   temps restant estimé.
5. À la fin, l'image PNG est enregistrée dans `sortie_images\` et apparaît dans la galerie.

## Les réglages expliqués simplement

- **Prompt** : la description de l'image voulue.
- **Prompt négatif** : ce qu'il ne faut PAS voir dans l'image (ex. « flou, texte »). Attention :
  il n'est actif que si **CFG > 1**, sinon le modèle l'ignore.
- **Résolution** : les 7 ratios officiels (~2 MP : 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16) plus 7
  variantes plus basses (~1 MP, marquées « (1024) ») qui générèrent plus vite et demandent
  moins de VRAM.
- **Steps** (défaut 40, 1..100) : le nombre de passes d'amélioration de l'image. Plus haut =
  plus long, parfois plus détaillé.
- **CFG** (défaut 1.0, 0..20) : à quel point l'IA suit strictement votre prompt.
- **Seed / graine** : l'« empreinte aléatoire » de l'image. Même graine + même prompt = même
  image. Boutons pour tirer une nouvelle graine, verrouiller la graine, et copier la graine
  réellement utilisée (celle-ci est toujours renvoyée par le moteur, jamais -1).
- **Nombre d'images** : 1 à 8 par lot.
- **Offload GPU → CPU** : décharger une partie du modèle vers la mémoire vive du PC. « cpu »
  (recommandé sur 32 Go), « sequentiel » (repli si la mémoire vidéo sature), « aucun ».
  Tiling VAE activé par défaut (découpe l'image en tuiles pour économiser la VRAM) ; « mode
  rapide » expérimental, masqué si Triton n'est pas installable.
- **Estimation de VRAM et repli anti-OOM** : avant de générer, l'app estime la mémoire nécessaire
  et prévient si ça dépasse ; si une erreur « OOM » (out of memory) quand même se produit, la
  génération est rejouée au maximum une fois avec des réglages mémoriellement plus légers.
- Les autres réglages (scheduler, shift, LoRA, quantisation fp4/fp8...) sont dans l'onglet
  « Paramètres » ; ils n'ont besoin d'être touchés que si vous savez ce qu'ils font.

## Mémoire et réutilisation

- `config.json` : tous les réglages sont mémorisés automatiquement et restaurés au lancement.
- **Presets nommés** : enregistrer, appliquer, supprimer une configuration complète des réglages
  (menu dédié « Presets »). Preset livré « ComfyUI 2.1 » (calqué sur le KSampler du workflow
  ComfyUI Qwen 2.1). Les presets ne transportent PAS les LoRA.
- **« Charger les réglages d'une image »** : recharge tous les paramètres depuis les métadonnées
  d'un PNG généré précédemment (les prompts et graines sont gravés dans chaque fichier).
- **« Réutiliser les réglages »** (galerie) : même chose depuis l'image sélectionnée.

## Sortie des images

PNG dans `sortie_images\` (canal alpha RGBA préservé, métadonnées gravées à la fois dans un
fichier `.json` latéral et dans le PNG : prompt, négatif, seed réelle, steps, cfg, résolution,
date, durée, modèle). Les images de l'onglet Édition portent en plus les références utilisées,
pour rejouer la même édition.

## File d'attente de travaux (lancer des générations en chaîne)

- Chaque réglage peut être ajouté à une **file** comme travail « en attente » ; la file est
  exécutée en chaîne (lancer, pause, annulation de tout, remonter/descendre, retirer).
- La file survit à la fermeture de l'app (`file_travaux.json`) ; un travail interrompu par un
  crash repasse en attente au redémarrage. Le temps total est estimé.
- **Import de lot** : dialogue « Lot depuis une liste de prompts » : chaque ligne devient un
  travail, avec options : nombre d'images par prompt, seed fixe ou aléatoire par lot,
  préfixe/suffixe communs (utile pour appliquer un style), variables `{a|b}` (tirage aléatoire
  ou produit cartésien), import depuis un fichier .txt, ou corpus numéroté « [n] description ».
- **Wildcards** : `__nom__` est remplacé par une ligne tirée au sort de `wildcards\nom.txt` ;
  `__corpus:fichier__` par une entrée d'un corpus numéroté. Combinaison possible avec `{a|b}`.
- **Dossier surveillé `entree\`** : déposez directement un fichier .txt (une ligne = un prompt)
  dans ce dossier et l'app ouverte le transforme en travail de la file toutes les 2 secondes,
  puis le déplace vers `entree\traites\`. La génération reste déclenchée par « Lancer la file ».

## L'assistant IA intégré (LLM local)

Nécessite **Ollama** ou **LM Studio** installé sur le même PC avec au moins un modèle
(« Meilleur de N », « Décrire » et « vérifier le texte » exigent en plus un modèle *vision*).
Le modèle utilisé se choisit dans l'onglet « Paramètres » (liste des modèles installés,
rafraîchie au lancement et à la demande). Aucun appel réseau hors localhost : vos prompts ne
quittent jamais la machine.

Principe commun : **un aperçu avant/après avec bouton « Appliquer » s'affiche toujours**, le
prompt n'est jamais écrasé sans votre validation. Une seule opération à la fois, annulable.

- **Améliorer le prompt** : transforme votre idée en prompt riche selon un style au choix :
  « réaliste » (photographique), « illustration » (mouvement artistique), « affiche / texte »
  (typographie intégrée), « rgba (transparence) » (sujet isolé). Traduction FR → EN en option
  (case à cocher, désactivée par défaut).
- **Suggérer un négatif** : propose un prompt négatif court à partir du prompt en cours.
- **Modifier le prompt** : depuis une image déjà générée, décrivez le changement voulu (« ciel
  plus rouge », « enlever la voiture »...) ; le LLM ne modifie QUE cela, le reste est conservé.
- **Série cohérente** : depuis UNE idée, génère k prompts (curseur 2-8, défaut 4) partageant un
  « sujet constant » identique, plus une variation par plan ; résultat proposé puis ajouté à la
  file (option « seed commune »).
- **Mode créatif** : 13 gabarits inspirés du workflow ComfyUI Qwen 2.1 (11 modes texte + 2 modes
  image : « Seulement le sujet », « Style de cette image »).
- **Descripteur d'image** : sous le prompt (onglet Génération), choisissez une image et faites-la
  décrire très précisément par le LLM, ou avec un des 13 modes créatifs comme angle de
  description ; résultat dans une fenêtre dédiée, « Copier dans le prompt » remplace le prompt ou
  non.
- **Noter / meilleur de N** : réglage « Garder les k mieux notées » (curseur 0-8, 0 = coupé) ;
  après la génération, un juge vision note chaque image et les k mieux notées sont marquées
  « gardée » (score + remarques dans le .json latéral). Les autres sont marquées, JAMAIS
  supprimées.
- **Vérifier le texte des affiches** : si votre prompt contient du texte entre guillemets, le
  juge relit le texte rendu ; en cas d'erreur, la génération est relancée avec une nouvelle
  seed, au maximum 2 fois (une image conforme suffit ; les lots échoués ne touchent jamais le
  disque ni l'historique).

## Onglet Édition : modifier une image avec des références

Glissez-déposez 1 à 3 images existantes (depuis l'explorateur Windows ou la galerie) dans
l'onglet « Édition », écrivez une instruction (« rendre le ciel plus rouge »...) et lancez
« Générer (édition) ». L'instruction devient le prompt ; la taille de sortie reprend le format
de la DERNIÈRE image de référence. Bouton « Réécrire le prompt » : reformule l'instruction avec
le gabarit i2i du workflow ComfyUI (validé par l'aperçu avant/après). Chaque bouton permet de
retirer une référence ou d'effacer toutes les références.

## Galerie, historique et organisation

- **Galerie de session** : les images générées depuis le lancement, défilement par lots, molette
  active, bouton « Vider la galerie ».
- **Historique persistant** : tout ce qui a été généré reste indexé (`index.jsonl` + miniatures
  créées à la demande) d'une session à l'autre, avec recherche dans les prompts, filtre
  « favoris », filtre par tag (correspondance exacte, insensible à la casse) et tri.
- **Favoris** : bascule par clic sur une image.
- **Tags** : clic droit > « Tags : définir... » (liste séparée par des virgules, la liste est
  REMPLACÉE) ; les tags s'affichent au survol d'une image.
- **Clic droit** sur une image : inclure/retirer de la planche contact, définir les tags,
  supprimer (envoyé à la corbeille système si send2trash est installable, sinon vers un dossier
  `_corbeille/`).
- **Comparateur A/B** : deux images dans une fenêtre, zoom synchronisé par molette (25 à 400 %),
  curseur de révélation ; modes « côte à côte » et « reveal » (B aligné au pixel sur A).
  Image sélectionnée = A, dialogue fichier = B.
- **Planche contact (ZIP)** : sélectionnez des images par clic droit, puis exportez un ZIP avec
  les PNG originaux, une planche annotée (grille « seed N | prompt ») et un manifeste
  `planche.json`.

## Bibliothèque de prompts et de styles

- `prompts.json` : favoris + styles réutilisables, persistés entre les sessions.
- Menu déroulant **FAVORIS** (défile à la molette) : bouton « Insérer » pour rajouter un favori
  au prompt. Bouton « ★ Favori » : ajoute le prompt courant à la bibliothèque.
- Menu déroulant **STYLES** (153 styles importés, même défilement) : « + suffixe » (ajoute le
  style à la fin du prompt) et « Préfixe » (au début). Bouton « Nouveau style... » : créer un
  style personnalisé.

## Grille XY (comparer des réglages d'un coup)

Faites varier 1 ou 2 paramètres (steps, cfg, scheduler, shift, seed) sur une plage de valeurs ;
chaque combinaison est générée et assemblée en une planche ANNObillée (chaque cellule porte son
libellé de réglages sous l'image).

## Modes sans interface (headless)

- **CLI** : `.venv\Scripts\python.exe cli.py --prompt "..." [--steps N --res CLE --n N --out
  DOSSIER --file travaux.json]`. Réglages = config enregistrée + surcharges CLI. PNG seuls au
  nommage de l'app (pas de métadonnées, pas d'historique : choix documenté du mode headless).
  Codes de sortie : 0 succès, 1 erreur, 2 OOM, 3 annulation (ou Ctrl+C).
- **API HTTP locale** : `.venv\Scripts\python.exe serveur.py [--port 8765]`. Écoute
  uniquement 127.0.0.1 (jamais exposée au réseau). Protection par jeton : clé `api_jeton` dans
  `config.json` (générée au premier lancement), acceptée en `?jeton=` ou en en-tête `X-Jeton` ;
  sans jeton : 401 sur toutes les routes. Routes : `POST /generer` (prompt + surcharges),
  `GET /etat`, `POST /annuler`, `GET /images/<id>` (première image du travail, PNG). UNE
  génération à la fois : le serveur réutilise la même file que l'application.
- **Client de démonstration** : `.venv\Scripts\python.exe client_demo.py --prompt "..."
  [--url http://127.0.0.1:8765 --jeton ... --out ...]` : envoie la demande, sondе l'état chaque
  seconde puis télécharge le PNG.
- **Dossier surveillé `entree\`** : ingestion automatique par l'application ouverte (cf. plus
  haut).

## Raccourcis clavier

- `Ctrl+Entrée` (variante du pavé numérique comprise) : lancer la génération (inactif si un
  menu est ouvert ou si une génération est déjà en cours).
- `Échap` : annuler la génération en cours (la file GARDE ses travaux restants, contrairement à
  « Annuler tout »).
- Menus déroulants personnalisés (presets, favoris, styles, modèles) : flèches haut/bas
  déplacent un curseur (bordure orange), Entrée choisit, Échap ferme sans choisir ; la molette
  reste active.

## Dépannage

- **OOM (CUDA out of memory)** : baisser la résolution ou le nombre d'images, ou passer l'offload
  en « sequentiel ».
- **CUDA indisponible / pas de GPU** : mettre à jour le pilote NVIDIA (CUDA 12.8 requis par
  torch cu128).
- **`lancer.bat` échoue sur la recherche de Python** : installer Python 3.12 ou 3.13 (cocher
  « PATH » à l'installation).
- **Modèle corrompu / téléchargement interrompu répété** : supprimer le dossier `modeles\` et
  relancer.
- Les erreurs inattendues sont journalisées dans `erreurs.log` (rotation à 1 Mo). Bouton
  **« Copier le diagnostic »** (onglet Paramètres) : versions python/torch/diffusers/
  transformers, GPU et VRAM, réglages SANS le prompt, 30 dernières lignes d'erreurs.log, dans
  le presse-papiers : collez-le tel quel pour demander de l'aide.

## Licence du modèle

Poids `Qwen/Qwen-Image-2.1` sous licence **qwen-research : usage recherche uniquement, pas d'usage
commercial**. (Le code de l'application lui-même n'a pas de licence définie.)

## Non testé / limites

- Les temps/résolutions cités viennent de la doc officielle Qwen et du code `diffusers` v0.43.0
  (version installée ; vérifié par relecture code/API, pas par exécution).
- Une seule génération réelle a validé la chaîne complète (2026-12-11, 1024, sans erreur) ; les
  fonctions listées ci-dessus sont couvertes par les tests (doubles, 378 au total) mais **pas
  par génération réelle** : session de test manuel à faire. L'estimation de VRAM est un
  calibrage par excès (7,0 Go/Mpx), à retalonner après des générations réelles.
- LM Studio n'a pas été vérifié en live (pas d'installation) ; le chemin OpenAI est testé par
  doubles. La quantisation native fp4/fp8 du transformer est implantée (menu « Quantisation »
  dans l'onglet Paramètres ; fp4 exige un GPU Blackwell RTX 50xx, repli bf16 automatique sinon)
  mais n'a jamais été mesurée de bout en bout (seule une sonde 2 steps existe : 83.1 s en natif
  fp4 contre 2173.5 s en bf16 déquantifié).

## Pour aller plus loin

`readme.txt` : description technique complète, section par section (19 sections).
`CHANGELOG.md` : historique détaillé de chaque étape de développement.