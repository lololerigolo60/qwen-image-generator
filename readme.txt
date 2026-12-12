================================================================================
GÉNÉRATEUR D'IMAGES LOCAL - QWEN-IMAGE-2.1
Description complete des fonctionnalites (version du 12 decembre 2026)
================================================================================

APPLICATION WINDOWS (CustomTkinter) qui genere des images a partir d'un prompt
texte avec le modele Qwen/Qwen-Image-2.1 (Qwen, 7B) : inference locale directe
en Python via diffusers, sans ComfyUI ni logiciel tiers.


1. GENERATION D'IMAGES
--------------------------------------------------------------------------------
- Prompt texte et prompt negatif (le negatif n'est actif que si CFG > 1,
  sinon il est ignore par le modele).
- Resolution : les 7 ratios officiels (~2 MP : 1:1, 4:3, 3:4, 3:2, 2:3, 16:9,
  9:16) plus 7 variantes plus basses (~1 MP, meme ratios, marquees "(1024)")
  pour une generation plus rapide et moins de VRAM. Toutes en multiples de 16
  (contrainte du VAE).
- Steps (defaut 40, plage 1..100), CFG (defaut 1.0, plage 0..20), seed
  aleatoire (defaut) ou fixe, nombre d'images par lot (1..8).
- Offload GPU -> CPU au choix : "cpu" (recommande sur 32 Go), "sequentiel"
  (repli OOM), "aucun". Tiling VAE active par desactive.
- Estimation de VRAM avant generation : pic estime selon le mode d'offload
  et la resolution ; si le budget est depasse, un avertissement propose la
  plus grande resolution qui tient (la generation n'est jamais bloquee, le
  repli tiling couvre le depassement). Estimation calibree par exces, pas
  mesuree (a retalonner apres des generations reelles).
- Repli anti-OOM : le denbruitage est rejoue AU MAX UNE fois avec le tiling
  du VAE force ; le decodage est separé, donc un OOM au decodage ne refait
  jamais les steps. En haute resolution (>= 2 MP), le tiling anti-coutures
  est force des la premiere passe.
- Apercu intermediere pendant la generation : reglage "apercu_tous_n_pas"
  (defaut 5, 0 = coupe) affiche une vignette reduite de la premiere image
  sous la barre de progression, toutes les N etapes logiques ; la logique
  0 (bruit pur) est sautee et un apercu rat ne casse jamais la generation.
- Mode rapide experimental (masque si Triton n'est pas installable, non
  persiste).
- Gestion de la graine (seed) : bouton nouvelle seed, verrouillage de la
  graine, copie de la graine reellement utilisee (jamais -1 : la graine
  reelle est renvoyee par le moteur et affichee).
- Generation en thread dedie : l'interface reste reactive pendant le calcul.
- Boutons : Generer, Annuler, "Libérer la mémoire" (relache la VRAM, le
  modele se recharge a la prochaine generation), "Dossier de sortie",
  "Recharger les réglages", "Charger les réglages d'une image" (recharge
  tous les parametres depuis les metadonnees d'un PNG genere precedemment).
- Estimation de la duree restante affichee pendant la generation (a partir
  des durees moyennes mesurees dans l'historique).


2. MEMORISATION ET PRESTS
--------------------------------------------------------------------------------
- config.json : tous les reglages sont persistes automatiquement et
  restaurés au lancement.
- Presets nommes : enregistrer, appliquer, supprimer une configuration
  complete des reglages (menu dedie "Presets").
- Preset livre "ComfyUI 2.1" : reglages calques sur le KSampler du
  workflow ComfyUI Qwen 2.1 (1:1, 25 steps, euler, cfg 1.0, shift 0).
  Les presets ne transportent PAS les LoRA ; le workflow source n'en
  utilise aucun, donc pour reproduire son rendu desactiver la LoRA
  turbo dans Parametres.


3. SORTIE DES IMAGES
--------------------------------------------------------------------------------
- PNG ecrits dans sortie_images\ : canal alpha RGBA preserve, metadonnees
  gravees a la fois dans un fichier .json lateral et dans les chunks tEXt
  du PNG (prompt, negatif, seed, steps, cfg, resolution, date, duree,
  modele).
- La graine REELLE est enregistree (permet de reproduire l'image).
- Les images issues de l'onglet Édition portent en plus la cle "references"
  (PNG tEXt + .json lateral) : [{"chemin", "empreinte"}] avec l'empreinte
  sha256 des pixels passes au moteur, pour rejouer la meme edition.


4. APERCU ET GALERIE DE SESSION
--------------------------------------------------------------------------------
- Aperçu reduit dans la fenetre (l'original est conserve sur le disque).
- Galerie de la session avec defilement par lots, bouton "Vider la galerie".


5. HISTORIQUE PERSISTANT
--------------------------------------------------------------------------------
- Index JSON Lines (index.jsonl) a cote des images + miniatures (.thumb.jpg)
  creees a la demande.
- Recherche dans les prompts, filtre "favoris", filtre par tag (correspondance
  EXACTE, insensible a la casse), tri.
- Tags d'images : clic droit > "Tags : définir..." ouvre un dialogue pre-
  rempli avec les tags courants (liste separée par des virgules, la liste
  est REMPLACEE) ; les tags s'affichent au survol d'une image. Les lignes
  d'index sans tags valides sont migrées en douceur a la premiere ecriture.
- Menu clic droit sur une image de l'historique : reutiliser les réglages,
  seed, variante (nouvelle seed), variation (reference pour l'onglet Édition),
  inclusion/retrait de la planche contact, tags, suppression.
- Favoris d'images : bascule par clic.
- Suppression d'images : envoyee a la corbeille systeme si send2trash est
  installable, sinon vers un dossier _corbeille/.
- Les metadonnees sont relues depuis le .json lateral ou, a defaut, depuis
  les chunks tEXt du PNG.


6. FILE D'ATTENTE DE TRAVAUX (file d'attente)
--------------------------------------------------------------------------------
- Chaque reglage peut etre ajoute a une file comme travail "en attente".
- La file est executee en chaines (un travail apres l'autre) avec :
  lancer, pause, annulation de tout, remonter/descendre un travail,
  retirer un travail.
- Persistance JSON (file_travaux.json, ecriture atomique) : la file survit a
  la fermeture de l'application ; un travail "en_cours" au moment d'un crash
  repasse en attente au redemarrage.
- Estimation du temps total de la file.
- Wildcards : __nom__ est tire depuis wildcards\nom.txt (une entree par
  ligne) ; __corpus:fichier__ depuis wildcards\fichier.txt au format numerote
  "[n] description" (le numero est retire). Resolution a la CREATION des
  travaux, combinable avec les variables {a|b} ; au-delà de 200 travaux, une
  confirmation est demandee (annulation = rien n'est ajoute).
- Dossier surveille entree\ : chaque .txt non vide DEPOSE DIRECTEMENT dans
  entree\ devient un travail de la file avec les réglages courants, puis est
  deplace vers entree\traites\ (le deplacement EST la reservation : jamais
  de double ingestion, un fichier verrouille par un éditeur est repris au
  cycle suivant). Verifie toutes les 2 s quand l'application est ouverte ;
  la generation est declenchee par "Lancer la file".


7. IMPORT DE LOT DE PROMPTS
--------------------------------------------------------------------------------
Dialogue "Lot depuis une liste de prompts" : chaque ligne (ou bloc) devient
un travail de la file, avec options :
- Nombre d'images par prompt.
- Seed fixe ou aleatoire par lot.
- Prefixe/suffixe communs a tout le lot (utile pour appliquer un style).
- Variables {a|b} dans les prompts : tirage aleatoire ou produit cartésien.
- Import depuis un fichier .txt ou depuis la zone de texte.
- Troisieme mode : corpus numéroté "[n] description" : le numero est retire,
  le resultat alimente la meme file.


8. GRILLE XY (variation de parametres)
--------------------------------------------------------------------------------
- Faire varier 1 ou 2 parametres (steps, cfg, scheduler, shift, seed) sur
  une plage de valeurs, generer chaque combinaison, et assembler les
  resultats en une planche (grille) ANNOTE : chaque cellule porte son
  libelle de reglages sous l'image.


9. PROMPTEUR IA (LLM local, Ollama / LM Studio)
--------------------------------------------------------------------------------
Aucun appel reseau hors localhost par défaut (opener sans proxy) : les
prompts ne quittent jamais la machine. Les prompts systemes sont en anglais,
reponse = uniquement le prompt final (pas de categories, pas de titre).
Le resultat passe toujours par un APERCU AVANT/APRES avec bouton "Appliquer" :
le prompt n'est jamais ecrase sans validation. Une seule operation LLM a la
fois, generation coupée pendant l'operation, annulation possible.

- AMELIORER LE PROMPT : transforme l'idee en prompt riche selon un style au
  choix : "realiste" (photographique), "illustration" (mouvement artistique
  historique), "affiche / texte" (typographie integree), "rgba
  (transparence)" (sujet isole, preamble RGBA).
- Traduction FR -> EN opt-in (case a cocher, desactivee par defaut) avant
  l'application du style.
- SUGGERER UN NEGATIF : propose un prompt negatif court (termes separes par
  des virgules) a partir du prompt en cours.
- MODIFIER LE PROMPT : a partir d'une image deja generee, on decrit des
  changements ("ciel plus rouge", "enlever la voiture"...), le LLM applique
  UNIQUEMENT les changements demandes au prompt complet, le reste etant
  conserve verbatim ; resultat propose via l'apercu avant/apres.
- SERIE COHERENTE : depuis UNE idee, un LLM local genere k prompts (curseur
  2-8, defaut 4) partageant un bloc "sujet constant" verbatim en tete de
  chacun, plus une variation par plan ; resultat propose en apercu puis
  ajoute a la file (un travail par prompt), avec option "seed commune" pour
  tous.
- MODE CREATIF (ComfyUI Qwen 2.1) : ligne de selection parmi 13 modes
  extraits du workflow ComfyUI Qwen_image_2.1 (modes_prompts.json) : 11
  modes texte (le prompt passe par le gabarit correspondant, memes gardes
  que "Ameliorer le prompt") + 2 modes image (analyse de l'image
  selectionnee dans la galerie : "Seulement le sujet", "Style de cette
  image") ; resultat propose via l'apercu avant/apres.
- Selection du modele local (liste des modeles installés sur Ollama ou
  LM Studio, rafraichie au lancement et a la demande).
- DESCRIPTEUR D'IMAGE (étapes 41-42) : sous le prompt (onglet Génération),
  choisir une image (bouton), la décrire avec le prompt de description dédié
  (très précis, très détaillé) ou un des 13 modes créatifs comme angle de
  description (adaptation au style imposé, pas fidélité) ; résultat dans une
  fenêtre dédiée, « Copier dans le prompt » remplace le prompt ou non.


10. BIBLIOTHEQUE DE PROMPTS ET DE STYLES
--------------------------------------------------------------------------------
- prompts.json : favoris + styles reutilisables, persists entre les sessions.
- Menu deroulant FAVORIS avec defilement a la molette (les menus Tk normaux
  ne defilent pas) : bouton " Inserer " pour rajouter un favori au prompt.
- Bouton "★ Favori" : ajoute le prompt courant a la bibliotheque.
- Menu deroulant STYLES (153 styles importés) avec le meme defilement :
  bouton "+ suffixe" (ajoute le style a la fin du prompt) et bouton
  "Prefixe" (ajoute le style au DEBUT du prompt).
- Bouton "Nouveau style…" : creer un style personnalise (nom + texte),
  remplace si le nom existe deja.


11. EDITION PAR IMAGE ET VARIATION
--------------------------------------------------------------------------------
- Onglet "Édition" : 1 a 3 images en glisser-deposer (tkinterdnd2) plus une
  instruction ; l'instruction devient le prompt (config et historique
  coherents) ; la taille de sortie = format de la DERNIERE image de
  reference, arrondi au multiple de 32 inferieur.
- Bouton "Variation (ref. edition)" dans la galerie : l'image selectionnee
  est rechargee depuis le PNG ORIGINAL (pas la miniature) et ajoutee comme
  reference dans l'onglet Édition (plafond de 3, en jointure), qui attend
  l'instruction.
- Bouton "Generer (edition)" sur l'onglet Édition.
- Bouton "Reecrire le prompt" (a cote de "Generer (edition)") :
  l'instruction passe par le gabarit i2i du workflow ComfyUI (mode
  "reecriture_i2i") ; le texte réecrit remplace l'instruction apres
  validation dans l'apercu avant/apres.


12. OUTILS DE LA GALERIE
--------------------------------------------------------------------------------
- Comparateur A/B : deux images dans une fenetre, zoom synchronise par
  molette (25 a 400 %), curseur de revelation par clic/glisse ; mode "cote a
  cote" et mode "reveal" (B aligne au pixel sur A). Image selectionnee = A,
  dialogue fichier = B.
- Planche contact : inclusion/retrait d'images par clic droit, puis bouton
  "Planche contact (ZIP)" : export ZIP des PNG originaux + planche.png
  annotee (grille libellée "seed N | prompt") + manifeste planche.json
  (fichier, prompt, seed, date).


13. VISION LOCALE (juge LLM)
--------------------------------------------------------------------------------
- "Decrire" (galerie, image selectionnee) : un modele vision local decrit
  l'image ; le modele est elu MECANIQUEMENT depuis /api/tags (capacite
  "vision", le plus petit d'abord, aucun nom code en dur) ; le resultat
  passe par l'apercu avant/apres existant avec "Appliquer".
- "Meilleur de N" : reglage "Garder les k mieux notees" (curseur 0-8,
  0 = coupe) : apres la generation, chaque image est notee par le juge
  vision et les k mieux notees sont marquees "gardee" dans le .json lateral
  (score + remarques) ; les autres sont marquees, JAMAIS supprimees.
  Cable sur les deux chemins de generation (simple et file).
- "Verifier le texte des affiches" : si le prompt contient des segments
  cites entre guillemets, le juge relit le texte rendu de chaque image ;
  en cas de texte incorrect, la generation est relancee avec une nouvelle
  seed, AU MAX 2 fois (une image conforme suffit ; les lots echoues ne
  touchent jamais le disque ni l'historique).
- Exige Ollama avec un modele vision installe ; la VRAM du LLM est dechargee
  apres chaque appel.


14. MODES SANS INTERFACE (headless)
--------------------------------------------------------------------------------
- CLI : .venv\Scripts\python.exe cli.py --prompt "..." [--steps N
  --res CLE --n N --out DOSSIER --file travaux.json]. Reglages = config
  enregistree + surcharges CLI. PNG seuls au nommage de l'app (pas de tEXt,
  pas de .json lateral, pas d'historique : choix documente du mode headless).
  Codes de sortie : 0 succes, 1 erreur, 2 OOM, 3 annulation (ou Ctrl+C).
  "import cli" ne charge ni Tk ni torch.
- API HTTP locale : .venv\Scripts\python.exe serveur.py [--port 8765].
  127.0.0.1 FIGE (jamais paramétrable). Jeton : cle api_jeton dans
  config.json (generee au premier lancement), acceptee en ?jeton= ou en
  en-tete X-Jeton ; sans jeton : 401 sur toutes les routes. Routes :
  POST /generer (prompt + surcharges de réglages), GET /etat, POST
  /annuler, GET /images/<id> (premiere image du travail, PNG). UNE
  generation a la fois : le serveur reutilise la meme file que l'application.
- Client de demonstration : .venv\Scripts\python.exe client_demo.py
  --prompt "..." [--url http://127.0.0.1:8765 --jeton ... --out ...] :
  POST /generer puis sondage /etat chaque seconde puis telechargement du
  PNG ; codes de sortie 0 succes / 1 erreur.
- Dossier surveille entree\ (cf. section 6) : ingestion automatique par
  l'application ouverte.


15. RACCOURCIS CLAVIER
--------------------------------------------------------------------------------
- Ctrl+Entree (variante du pavé numerique comprise) : lancer la generation
  (le point d'entree du bouton "Generer" ; inactif si un menu est ouvert
  ou si une generation est deja en cours).
- Echap : annuler la generation en cours (le worker s'arrete mais la file
  GARDE ses travaux restants, contrairement a "Annuler tout").
- Menus deroulants personnalises (presets, favoris, styles, modeles) :
  fleches haut/bas deplacent un curseur (bordure orange), Entree choisit,
  Echap ferme sans choisir ; la molette reste active.


16. TELECHARGEMENT DU MODELE
--------------------------------------------------------------------------------
- Au premier lancement, ~31 Go du modele Qwen/Qwen-Image-2.1 sont
  telecharges dans modeles\ avec barre de progression dediee.
- Verification de presence sur disque seule (aucun reseau) : les
  lanceurs suivants sont hors ligne.
- Messages d'erreur clairs en francais (modele absent, CUDA indisponible,
  VRAM saturee OOM, generation annulee).


17. LANCEMENT ET DEPANNAGE
--------------------------------------------------------------------------------
- Double-cliquer lancer.bat : il cherche un Python >= 3.12, cree le venv
  .venv, installe torch==2.9.1+cu128 puis requirements.txt, et lance app.py.
  Mode DIAGNOSTIC=1 lancer.bat : affiche les decisions sans rien lancer.
- Prerequis : Windows, GPU NVIDIA compatible sm_120 (cible RTX 5090,
  32 Go VRAM), Python 3.12 ou 3.13, ~35 Go libres.
- OOM : baisser la resolution ou le nombre d'images, ou passer l'offload en
  "sequentiel".
- CUDA indisponible : mettre a jour le pilote NVIDIA (CUDA 12.8 requis).
- Modele corrompu : supprimer le dossier modeles\ et relancer.
- Les erreurs inattendues sont journalisees dans erreurs.log (rotation a
  1 Mo). Bouton "Copier le diagnostic" (onglet Paramètres) : versions
  python/torch/diffusers/transformers, GPU et VRAM, reglages SANS le
  prompt, 30 dernieres lignes d'erreurs.log, dans le presse-papiers.


18. LICENCE
--------------------------------------------------------------------------------
- Poids du modele Qwen/Qwen-Image-2.1 sous licence qwen-research : usage
  recherche uniquement, PAS d'usage commercial. Le code de l'application
  lui-meme n'a pas de licence definie.


19. LIMITES CONNUES
--------------------------------------------------------------------------------
- Une seule vraie generation a valide la chaine complete (12/11/2026,
  1024, sans erreur). Les fonctions ajoutees depuis (estimation VRAM,
  apercu intermediere, repli anti-OOM, Édition, comparateur, planche,
  vision locale, wildcards, série LLM, CLI, API, dossier surveille,
  clavier, tags, modes créatifs ComfyUI, réécriture i2i, descripteur
  d'image) sont verifiees par tests (doubles, 356 au total) mais PAS par
  generation reelle :
  session de test manuel a faire.
- L'estimation de VRAM est un calibrage par exces (7,0 Go/Mpx), pas une
  mesure : a retalonner apres des generations reelles.
- LM Studio n'a pas ete verifie en live (pas d'installation) ; le chemin
  OpenAI (/v1/models, /v1/chat/completions) est teste par doubles. Le
  format image_url (vision via LM Studio) n'est pas verifie non plus.
- La quantisation native fp4/fp8 n'a jamais ete mesurée de bout en bout
  (seule une sonde 2 steps existe ; cf. README.md).
================================================================================