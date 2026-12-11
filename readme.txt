================================================================================
GÉNÉRATEUR D'IMAGES LOCAL - QWEN-IMAGE-2.1
Description complete des fonctionnalites (version du 8 decembre 2026)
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


3. SORTIE DES IMAGES
--------------------------------------------------------------------------------
- PNG ecrits dans sortie_images\ : canal alpha RGBA preserve, metadonnees
  gravees a la fois dans un fichier .json lateral et dans les chunks tEXt
  du PNG (prompt, negatif, seed, steps, cfg, resolution, date, duree,
  modele).
- La graine REELLE est enregistree (permet de reproduire l'image).


4. APERCU ET GALERIE DE SESSION
--------------------------------------------------------------------------------
- Aperçu reduit dans la fenetre (l'original est conserve sur le disque).
- Galerie de la session avec defilement par lots, bouton "Vider la galerie".


5. HISTORIQUE PERSISTANT
--------------------------------------------------------------------------------
- Index JSON Lines (index.jsonl) a cote des images + miniatures (.thumb.jpg)
  creees a la demande.
- Recherche dans les prompts, filtre "favoris", tri.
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
- Persistance JSON (file_travaux.json) : la file survit a la fermeture de
  l'application ; un travail "en_cours" au moment d'un crash repasse en
  attente au redemarrage.
- Estimation du temps total de la file.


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
- Selection du modele local (liste des modeles installés sur Ollama ou
  LM Studio, rafraichie au lancement et a la demande).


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


11. TELECHARGEMENT DU MODELE
--------------------------------------------------------------------------------
- Au premier lancement, ~31 Go du modele Qwen/Qwen-Image-2.1 sont
  telecharges dans modeles\ avec barre de progression dediee.
- Verification de presence sur disque seule (aucun reseau) : les
  lanceurs suivants sont hors ligne.
- Messages d'erreur clairs en francais (modele absent, CUDA indisponible,
  VRAM saturee OOM, generation annulee).


12. LANCEMENT ET DEPANNAGE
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
- Les erreurs inattendues sont journalisees dans erreurs.log.


13. LICENCE
--------------------------------------------------------------------------------
- Poids du modele Qwen/Qwen-Image-2.1 sous licence qwen-research : usage
  recherche uniquement, PAS d'usage commercial. Le code de l'application
  lui-meme n'a pas de licence definie.


14. LIMITES CONNUES
--------------------------------------------------------------------------------
- Temps par image, VRAM au pic et comportement de l'offload restent a
  confirmer au premier run reel (developpement sans execution de la
  generation complete).
- LM Studio n'a pas ete verifie en live (pas d'installation) ; le chemin
  OpenAI (/v1/models, /v1/chat/completions) est teste par doubles.
- Les menus deroulants personnalises ne gerent pas la navigation clavier
  (souris seulement).
================================================================================