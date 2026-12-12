# Journal des modifications

Registre d'execution du plan PLAN_AGENT.md (perimetre : Phases 0+1, sans git).
Une ligne par tache terminee, plus les arbitrages (« Ruling »). Exige par
PLAN_AGENT.md §7. Commande de test : `.venv/Scripts/python.exe -m pytest -q`
depuis la racine du projet.

## Etape 0 : amorçage de l'outillage de test (2026-12-07)

- pytest 9.2.0 installe dans .venv ; `requirements-dev.txt` cree (pytest==9.2.0 epingle).
- `tests/` cree : `conftest.py` fournit le doubl `FakePipeline` (simulation de
  steps sans GPU) ; smoke test vert.
- `.gitignore` cree (.venv/, modeles/, sortie_images/, erreurs.log, config.json,
  __pycache__/). Conformite T0.7 verifiee a cette etape.
- Ruling : pas de git (choix utilisateur) : le registre de progression est ce
  fichier ; pas de commits par tache, la gate reste `py_compile` + `pytest -q`.

## Phase 0 : correctifs bloquants

- T0.1 (2026-12-07) : `configuration.charger()` delegue desormais a `valider()`
  (chemin de validation unique charger+UI) ; `_bornes` et sa table de regles
  supprimes (orphelins) ; `valider()` ne remplace plus les chains par "" quand
  une cle est absente/nulle (garde des defaults). Tests : `tests/test_configuration.py`
  (4 tests, RED observe sur cfg 7.5→7.0 puis GREEN). Suite : `pytest -q` → 5/5.
- T0.3 (2026-12-07) : `moteur.py` garde-fou D4 : apres `from_pretrained`, si `pipe.vae`
  est None, rechargement explicite `AutoencoderKLQwenImage21.from_pretrained(dossier,
  subfolder="vae", torch_dtype=bfloat16)` et pose AVANT l'offload ; `ModeleAbsentError`
  avec message explicite si le sous-dossier `vae/` est absent (jamais de pipeline muet).
  Tests : `tests/test_moteur.py` (3 tests, RED observe « DID NOT RAISE » puis GREEN).
  Suite : `pytest -q` → 8/8.
- T0.4 (2026-12-07) : D3 resolu — `charger(reglages, on_progression=None)` recoit les
  reglages a chaque appel (figeage supprime) ; nouveau `doit_recharger(reglages)`
  compare les cles structurantes (offload, vae_modele, vram_tiling, dossier_modele,
  chemin_modele ; jamais steps/cfg/seed) ; `ui.py::_thread_generation` libere + recharge
  avec le statut « Rechargement du modele (reglage modifie)… » quand un reglage
  structurant a change. Tests : 2 nouveaux dans `tests/test_moteur.py`, les 3 existants
  migres vers la nouvelle signature. RED observe (TypeError/AttributeError), suite
  `pytest -q` → 10/10.
- T0.5 (2026-12-07) : D5 resolu — dataclass `ResultatGeneration` (images, seeds
  reelles une par image, `duree_s` mesuree dans `generer`, `seed_demandee` conservee
  a cote) ; seed = -1 : tirage `secrets.randbelow(2**31)` AVANT l'appel et passe au
  `torch.Generator` (le generateur n'est plus jamais None) ; `ui.py` :
  `_sauver_images(resultat, reglages)` grave la seed reelle dans le PNG (PngInfo) et
  le JSON (champ `seed` jamais -1, `seed_demandee` a part), l'historique affiche la
  seed reelle, `import time` supprime (orphelin de ce changement). Doubl :
  `FauxScheduler` dans conftest (le vrai pipeline a toujours un scheduler ; RED
  diagnostique : `'NoneType' object has no attribute 'config'`). Tests : 3 nouveaux
  (dont ecriture PNG+JSON reelle), RED observe puis GREEN. Suite : `pytest -q` → 13/13.
- T0.6 (2026-12-07) : D6/D7/D9 resoles — D6 : entrees d'historique structurees
  (`{"texte", "chemin"}`), index Tk 1-based converti en 0-based, `rsplit` supprime
  (le clic sur la 1re ligne ouvrait la 2e image) ; D7 : canal distinct
  « chargement » (barre + libelle fixe « Chargement du modele »), `on_etape`
  n'ecrase plus le statut (« etape k/n » des via le canal « etape » dans
  `libelle_generation`) ; D9 : import torch mis en cache (`_importer_torch`,
  plus d'import dans la boucle VRAM 2 s), doublon `import torch` retire dans
  `moteur.py::_appliquer_offload`, `erreurs.log` rotated a ~1 Mo (`_ecrire_log`
  -> `erreurs.log.1`, ajoute au `.gitignore`). Tests : 4 nouveaux dans
  `tests/test_ui.py` (sans fenetre Tk), RED observe (TypeError/AttributeError)
  puis GREEN. Suite : `pytest -q` → 17/17.
  Ruling : D7 reutilise la barre de téléchargement (les deux operations ne
  chevauchent jamais) avec libelle fixe ; les messages detailles de progression
  ne sont plus visibles pendant le chargement (le statut reste explicite) —
  cout si faux : perte UX mineure, correctible par un widget dedie.
- T0.2 (2026-12-07) : verdicts du scout consignes dans `RECHERCHE.md` §6ter
  (« Scout T0.2 », VERIFIE sur diffusers 0.43.0 installe) : `from_pretrained`
  charge `vae/` selon `model_index.json` ; vae requis pour ce pipeline ;
  assign-then-offload fonctionne ; `AutoencoderKLQwenImage21` existe ; le
  defaut etait l'absence de garde-fou post-chargement (corrige en T0.3).
  Aucune modification de code.
- T0.7 (2026-12-07) : D8 resolu — `scipy==1.18.1` epingle dans
  `requirements.txt` (reellement requis par le scheduler « beta »
  `use_beta_sigmas=True` ; verdict du scout T0.7 consigne dans `RECHERCHE.md`
  §6ter) ; fichier parasite `requirements.txt)` supprime ; `.gitignore`
  conforme (verifie ; + `erreurs.log.1` ajoute en T0.6). Verif :
  `pip check` → « No broken requirements found », `import scipy` → 1.18.1.
- T0.8 (2026-12-07) : D10 resolu — `ui.py` : case « Mode rapide » masquee
  (libelle statique gris « Mode rapide indisponible (Triton absent) ») quand
  `_triton_disponible()` (`importlib.util.find_spec("triton")`) est faux ;
  `command=self._changement_rapide` retire → la methode hot-wiree (appelee
  dans le thread Tk sous `except: pass`) est supprimee (orpheline) ;
  `options_rapide` n'est plus appele a chaud : il reste applique au lancement
  d'une generation dans le worker (`if rapide: options_rapide(True)`, deja en
  place) et reinitialise via `_appliquer_fichier` (garde `is not None`, le
  faux-branchement ne fait qu'un print cote moteur) ; lecteurs de
  `case_rapide` gardes (`_demarrer_generation`, `_appliquer_fichier`).
  `README.md` : nuance `TORCH_COMPILE=1` consigne en limite connue. Triton
  present ici → case reste visible (attendu du plan). Gate (spec T0.8 :
  py_compile + relecture UI, pas de test) : `py_compile` 9 fichiers OK,
  `pytest -q` → 17/17, relecture : aucun widget touche dans `_thread_*`.
  Ruling : pas de widget infobulle dedie, un libelle statique explicatif
  tient lieu d'infobulle (la raison est toujours visible, sans survol) —
  cout si faux : pas de-tooltip au survol, cosmétique.
- V0 (2026-12-07) : verification de phase PLAN_AGENT §5 execute — livrable
  `VERIFICATION_PHASE0.md` (tableau V1-V8 + etat D1-D10 + audit `except: pass`
  + corrections priorisees). Preuves : `py_compile` 11/11 fichiers OK ;
  `pytest -q` → 17/17 ; import leger (`torch`/`customtkinter` absents de
  sys.modules apres import configuration+telechargement) ; grep architecture
  OK ; relecture threads OK (seuls `self.file` touches) ; `pip check` OK.
  Verdict : Phase 0 conforme, 0 bloquant, 7 reserves cosmétiques listees.

## Phase 1 : reproductibilite et historique persistant

- T1.1 (2026-12-07) : `historique.py` cree (stdlib + Pillow, sans
  customtkinter/torch verifie) : classe `Historique(dossier)` — index JSON
  Lines `index.jsonl` (entree = chemin, miniature, reglages complets, seed
  reelle, duree_s, date, favori, tags), API ajouter/lister/basculer_favori/
  supprimer(corbeille=True)/reconstruire. `supprimer` : send2trash si
  importable, sinon deplacement PNG + .json + .thumb.jpg vers `_corbeille/`
  (chemin execute ici, send2trash absent). `reconstruire` relit les PNG
  (chunks tEXt reconvertis en types natifs) avec priorite au .json lateral ;
  index absent OU corrompu → reconstruction complete ; PNG sans date →
  horodatage fichier. Miniatures `.thumb.jpg` ~256 px creees A LA DEMANDE
  (`creer_miniature`, JPEG = conversion RGB, alpha perdu). Tests :
  `tests/test_historique.py` (7 tests, tmp_path). RED observe
  (ModuleNotFoundError), puis 5 echecs diagnostiques (doublons d'entree :
  le PNG ecrit sur disque est reconstruit puis re-ajoute ; une assertion
  de test mal placee sur `seed_aleatoire`) → correctif `ajouter` (dedup par
  chemin, l'entree officielle remplace l'echefaude) + correction du test.
  Gate : `py_compile` 12 fichiers OK, `pytest -q` → 24/24, import leger OK
  (torch/customtkinter absents de sys.modules apres `import historique`).
  Ruling : API en classe liee a un dossier au lieu des fonctions nues du
  plan (le plan lui-meme ecrit `reconstruire(dossier)`, donc le dossier est
  partout implicite) — cout si faux : un appelant devrait recourir a
  `Historique(dossier)` a la main, mecaneque mais explicite.
  Ruling : `lister(texte, favoris, ordre)` au lieu de `lister(filtre, tri)`
  — les noms suivent les filtres reels attendus en T1.3 (recherche dans les
  prompts, favoris) — cout si faux : renommage mecanique si T1.3 change
  les besoins.
  Ruling : index corrompu (n'importe quelle ligne illisible) → reconstruction
  COMPLETE depuis les PNG, pas de salvage ligne par ligne — le plan dit
  « absent/corrompu » sans prescrire la granularite ; la reconstruction
  totale est la seule garantie de coherence — cout si faux : les favoris/
  tags d'entrees perdues sont reiniscales (les PNG et .json survivent, les
  meta regenerent).
  Ruling : miniatures paresseuses — `reconstruire` enregistre le chemin
  attendu sans creer les fichiers, `creer_miniature` cree a la demande
  (appelee par `ajouter` et, en T1.3, par la galerie) — exigence du critere
  T1.3 « 1000 entrees, < 1 s au demarrage » — cout si faux : premier
  affichage de la galerie plus lent (miniatures creees au fil du defilement).
- T1.2 (2026-12-07) : `historique.lire_meta` extraite de l'ancienne
  methode privee `_lire_meta` (fonction publique, corps identique ; l'UI la
  reutilise pour lire un PNG choisi ou une entree d'historique, hors index).
  `ui.py` : bouton « Charger les réglages d'une image » (boite de dialogue
  PNG, pas de glisser-deposer — tkinterdnd2 absent, le plan le juge trop
  risqué) ; boutons par entree d'historique « Réutiliser les réglages »,
  « Réutiliser la seed », « Variante (nouvelle seed) », appliques a la
  derniere ligne cliquee (`_historique_selection`, suivi dans
  `_clic_historique`) ; conversion meta -> reglages dans la fonction pure
  `_reglages_depuis_meta` (seed aleatoire -> seed -1, valeurs tEXt
  reconverties, largeur/hauteur -> cle RESOLUTIONS) ; `_sauver_images`
  alimente cote a cote l'index `historique.Historique(dossier).ajouter`
  (seed reelle, duree, reglages), sans `self` (appelee en static dans les
  tests T0.5). Tests : 3 nouveaux dans `tests/test_ui.py`
  (`_reglages_depuis_meta` x2, alimentation de l'index), RED observe
  (AttributeError x2 + AssertionError index.jsonl absent) puis GREEN.
  Gate : `py_compile` OK, `pytest -q` -> 27/27, import leger OK.
  Ruling : les boutons par entree agissent sur la derniere ligne cliquee
  de la zone texte (pas encore de galerie) — la galerie T1.3 remplacera ce
  suivi par une selection d'entree — cout si faux : a retoucher en T1.3
  (reprise prevue de toute maniere).
  Ruling : extraction de `_lire_meta` (privee, staticmethod) en
  `lire_meta` publique — le plan T1.2 exige de tester la lecture de
  metadonnees « si extractible » ; comportement identique, les 7 tests
  T1.1 restent la garde — cout si faux : renommage mecanique.
  Ruling : `_reglages_depuis_meta` ne rend que les cles presentes dans la
  meta ; l'appelant fusionne avec les reglages courants (les reglages non
  graves — offload, scheduler, VAE, tiling — gardent la valeur de l'UI) —
  cout si faux : les reglages charges peuvent différer de la session
  d'origine sur les champs non graves.
  Ruling : « Réutiliser la seed » reprise la seed REELLE de l'image
  (`meta["seed"]`, repli `seed_demandee`) pour reproduire exactement
  l'image — la seed demandee (-1 si aleatoire) ne reproduirait rien —
  cout si faux : une seed modifiee par le scheduler ne serait pas celle
  affichee.
  Ruling : une panne de `historique.ajouter` n'echoue jamais la
  generation (garde `except Exception: pass` commentee dans
  `_sauver_images`) — les images sont deja ecrites sur disque, l'index est
  un confort — cout si faux : une entree d'index silencieusement perdue
  (reconstruisible depuis le PNG).
- T1.3 (2026-12-07) : `ui.py` — le `CTkTextbox` d'historique est remplace
  par une galerie persistante : `CTkScrollableFrame` a 3 colonnes, barre
  recherche (prompts) + case « favoris » (rechargent la galerie via
  `historique.lister(texte, favoris)`), cellule = miniature `.thumb.jpg`
  creee a la demande + etoile favori (`basculer_favori`), clic = apercu de
  l'ORIGINAL + selection (cible des boutons T1.2, migrés sur
  `_entrees_galerie`), clic droit = menu « Supprimer (corbeille) »
  (`historique.supprimer`, send2trash sinon `_corbeille/`), survol = resume
  prompt/seed/date dans la barre de statut. Chargement paresseux : lot de
  60 (`_LOT_GALERIE` + fonction pure `_lot_suivant`), bouton « Afficher
  plus » pour les lots suivants ; `reconstruire` ne cree aucune miniature
  (T1.1), donc le demarrage n'ouvre jamais les 1000 PNG. Favoris/miniature/
  suppresion persistent dans `index.jsonl`. Double-clic (visionneuse) :
  aucun binding, differe a T5.1 (conforme au plan). `_terminer_generation`
  perd son parametre `seeds` (+ le tuple « fin » du worker) et rafraichit la
  galerie au lieu d'ecrire des lignes texte ; `texte_historique`,
  `_ajouter_historique`, `_clic_historique` et leurs 3 tests supprimes
  (orphelins du remplacement). Rafraichissement branche en fin de
  `_appliquer_fichier` (demarrage + tout changement de dossier de sortie).
  Tests : RED `test_lot_suivant_decoupe_en_lots_paresseux` observe
  (AttributeError `_lot_suivant`) puis GREEN. Gate : `py_compile` OK,
  `pytest -q` -> 25/25, relecture du chargement paresseux conforme a la
  verif T1.3 du plan (miniatures lues au lot affiche, jamais au demarrage).
  Ruling : survol = resume des reglages dans la barre de statut au lieu
  d'une infobulle flottante — customtkinter 6.0.0 n'expose pas CTkToolTip
  (verifie : absence dans les exports du paquet) — cout si faux : pas
  d'infobulle au survol, l'info reste lisible dans le statut.
  Ruling : chargement par lots de 60 + bouton « Afficher plus » au lieu
  d'une virtualisation complete — le critere « 1000 entrees, < 1 s
  d'affichage initial » est satisfait par la fenetrage seul (60 miniatures
  creees au premier affichage ; les suivantes a la demande) — cout si faux
  : clics necessaires pour voir les lots au-dela de 60 ; la creation des 60
  premieres miniatures de 2048 px peut approcher la seconde au tout premier
  lancement.
  Ruling : seule la fenetraison `_lot_suivant` est couverte par un test
  (RED->GREEN) ; le reste de la galerie (widgets, bindings) est verifie par
  relecture — la verif T1.3 du plan l'autorise explicitement (« test de
  non-blocage si mesurable, sinon relecture ») — cout si faux : une
  regression widget-only passerait les tests ; la construction reelle reste
  une etape manuelle utilisateur (PLAN_AGENT §6).
  Ruling : les 3 tests T0.6 sur `texte_historique` et leurs dublures
  (`_FauxTexte`, `_FauxEvenement`, `_application`) sont supprimes — ils
  testent un widget disparu remplace par la galerie ; leur couverture
  (indexation 1-based, entrees structurees) est portee par l'index JSONL
  teste en T1.1 — cout si faux : rien ; comportement teste = comportement
  retire.
  Ruling : le rafraichissement de la galerie est branche en fin de
  `_appliquer_fichier` plutot qu'au seul demarrage dans `__init__` — une
  seule ligne couvre le demarrage ET tout changement de dossier de sortie
  (bouton « Dossier de sortie », chargement d'image) — cout si faux : un
  rafraichissement de plus quand l'UI se remplit sans changement reel.
- T1.4 (2026-12-07) : nommage et dossiers de sortie. `configuration.py` :
  DEFAUTS etendues (`nom_modele` = « {date}_{seed}_{prompt10} »,
  `sous_dossier_par_jour` = False), `valider` les nettoie (modele non vide
  -> strip, boolereal), nouvelle fonction pure `nom_fichier(modele,
  horodatage, seed, prompt)` : placeholders remplaces, caracteres interdits
  Windows (`\/:*?"<>|`) -> « _ », troncature a 120 caracteres, espaces et
  points finaux retires (interdits par NTFS). `ui.py::_sauver_images` :
  nom issu du modele (seed REELLE), sous-dossier `AAAA-MM-JJ` cree si
  `sous_dossier_par_jour`, suffixe anti-ecrasement `_2`, `_3`... si le nom
  existe deja. `historique.py::reconstruire` devient RECURSIF
  (os.walk) pour que la galerie de la racine couvre les sous-dossiers
  journaliers, en sautant `_corbeille/` (les PNG y sont deja retires de
  l'index par `supprimer()` ; les rescanner les ferait reapparaitre).
  Tests : 4 nouveaux (`nom_fichier` x2 assertions Windows, aller-retour
  config des cles neuves, `_sauver_images` sous-dossier + nom + index a la
  racine, reconstruction recursive ignore _corbeille), RED observe (4
  echecs : AttributeError / cles absentes / sous-dossier absent / non
  recursif) puis GREEN ; un bug reel attrape au GREEN : le repli
  « sans-prompt » etait tronque a 10 caracteres (slice applique au fallback
  au lieu du prompt seul) — corrige. Gate : `py_compile` OK,
  `pytest -q` -> 29/29, import leger OK.
  Ruling : `nom_fichier` vit dans `configuration.py` — fonction pure
  stdlib, donc testable sans UI ni torch, et a cote des regles de
  validation deja centralisees ; le plan ne prescrivait pas de fichier —
  cout si faux : deplacement mecanique vers `historique.py` ou `ui.py`.
  Ruling : `sous_dossier_par_jour` et `nom_modele` se reglent via
  `config.json` uniquement, sans widget dedie — le plan T1.4 ne cite aucun
  widget (il exige cles DEFAUTS + valider + application a la sauvegarde) ;
  ajouter deux champs UI serait hors perimetre — cout si faux : reglages
  moins decouvrables pour l'utilisateur final (a cabler en UI si demande).
  Ruling : suffixe anti-ecrasement (`_2`, `_3`...) quand un nom existe deja
  — regenerer la meme seed avec le meme prompt le meme jour ecraserait
  silencieusement l'image precedente (perte de donnees) ; le plan est
  muet — cout si faux : accumulation de fichiers quasi-identiques plutot
  qu'ecrasement (choisi : ne jamais perdre une image existante).
  Ruling : les espaces sont conserves dans les noms (seuls les caracteres
  interdits Windows sont remplaces) — un test T1.4 attendait d'abord
  « un_chat » ; l'espace est legal sur Windows et le plan ne demande que
  les interdits — le test a ete corrige, pas le comportement —
  cout si faux : noms moins uniformes si l'utilisateur prefere « _ » aux
  espaces.
- Revue finale (2026-12-07) : revue whole-branch par un reviseur a contexte
  frais (Agent, opus, lecture seule) sur les fichiers touches par les phases
  0+1 ; pas de git, pas de diff : revision des fichiers eux-memes. Verdict
  « WITH FIXES » : 0 critique, 2 importants (corriges ci-dessous par TDD),
  11 mineurs ( differs, lignes ci-dessous), 10 points « declined to judge »
  (chacun devient un Ruling ci-dessous). Le reviseur a relance pytest de lui-
  meme : 29/29 avant correctifs ; il a ecarte la suspicion de fuite de
  handles miniatures (CTkImage libere le fichier au rendu) et confirme la
  retrocompatibilite des 24 anciens PNG (seed absente -> -1, ui.py:119).
- Final: fixed ui.py::_gerer_erreur — le finally remettait l'UI au repos
  pendant que le telechargement propose apres ModeleAbsentError tournait
  deja (Important 1 : « Generer » redevient cliquable = second
  telechargement concurrent possible, « Annuler » desactive) — correctif :
  drapeau operation_relancee dans le finally. Tests :
  test_gerer_erreur_modele_absent_relance_le_telechargement_sans_repos
  RED->GREEN (+ garde test_gerer_erreur_autre_remet_l_ui_au_repos),
  suite 32/32.
- Final: fixed moteur.py::_construire_scheduler — « euler » et
  « euler_stochastique » reconstruisaient le scheduler avec les DEFAUTS de
  classe (max_shift 1.15, max_image_seq_len 4096, shift_terminal perdu) au
  lieu de la config officielle du modele (0.9 / 8192 / 0.02) : mu different a
  1024 px et shift manuel silencieusement ignore en mode dynamique
  (Important 2 ; DEFAUT = « euler », donc installation neuve touchee) —
  correctif : les deux branches recopient base.config (motif deja employee
  par « beta », cles privees filtrees), shift > 0 desactive le decalage
  dynamique ; le docstring « comportement officiel » et le commentaire
  « no-op » redeviennent vrais. Test :
  test_construire_scheduler_euler_conserve_la_config_officielle RED->GREEN,
  suite 32/32. Gate : py_compile OK + import leger OK.
- Final: minor (deferred) : historique.py — acces croises a index.jsonl sans
  verrou (worker « ajouter » vs « lister/basculer/supprimer » du thread Tk) :
  mise a jour perdue possible, auto-reparee par reconstruction.
- Final: minor (deferred) : historique.py::_ecrire_index — ecriture non
  atomique : coupure en plein milieu -> reconstruction complete qui perd
  favoris/tags ; correctif ~2 lignes (fichier temporaire + os.replace).
- Final: minor (deferred) : historique.py::_vers_corbeille — aplatit vers
  les base names : collision si meme nom dans deux sous-dossiers journaliers ;
  un echec en milieu de boucle laisse des fichiers sans entree d'index.
- Final: minor (deferred) : ui.py — _thread_telechargement passe
  self._reglages par reference (le worker de generation recoit, lui, une
  capture) : un changement de reglages en cours de telechargement le toucherait.
- Final: minor (deferred) : ui.py::_cler_resolution — docstring faux (parle
  de decodage par index ; le code fait un prefix-match sur le menu trie) :
  comportement correct, docstring a corriger.
- Final: minor (deferred) : ui.py — la barre et le libelle de chargement ne
  sont jamais reinitialises apres le canal « chargement » : cosmetique.
- Final: minor (deferred) : ui.py — bouton_liberer reste actif pendant une
  operation : « Liberer » en pleine generation -> ModeleAbsentError qui
  propose un re-telechargement multi-Go alors que le modele est sur disque.
- Final: minor (deferred) : ui.py::_gerer_erreur — l'heuristique « disk »
  (sous-chaine) laisse une erreur disque formulee autrement tomber vers la
  branche generique (toujours journalisee, message moins precis).
- Final: minor (deferred) : ui.py::_reglages_depuis_meta — ne relit que
  seed_demandee pour une seed fixe : un PNG externe avec seed fixe mais sans
  seed_demandee se chargerait en aleatoire (latent : nos PNG gravent les deux).
- Final: minor (deferred) : configuration.py::nom_fichier — troncature 120
  caracteres avant le suffixe anti-écrasement (cosmetique) ; un modele de nom
  personnalise peut produire un nom vide ou un nom de peripherique Windows
  reserve (CON, COM1...) ; le modele par defaut est sure.
- Final: minor (deferred) : moteur.py — identifiant accentue « zero »
  (seul identifiant non-ASCII du projet) : lisibilite, pas un defaut.
- Final: Ruling : comportement GPU reel (generation 31 Go) mis de cote par
  le reviseur — l'utilisateur obtient tout ce qui est teste headless (doubles
  FakePipeline) ; le chemin GPU n'est verifie que par relecture — cout si
  faux : le premier generation reel revele un runtime non couvert.
- Final: Ruling : flux de telechargement reel (reseau) mis de cote — valide
  avec des doubles uniquement — cout si faux : le premier telechargement
  multi-Go peut exposer un mode d'echec non teste.
- Final: Ruling : construction et disposition des widgets galerie mises de
  cote — verifiees par relecture (le Ruling T1.3 l'autorise), aucune fenetre
  Tk n'ouvre les tests — cout si faux : une regression widget-only passerait
  les tests ; la construction reelle reste l'etape manuelle du plan (§6).
- Final: Ruling : branche send2trash misee de cote — send2trash non installe
  ici, seul le repli _corbeille/ est execute — cout si faux : si
  l'utilisateur installe send2trash plus tard, la branche non testee
  s'activera d'elle-meme.
- Final: Ruling : seeds par image en lot mises de cote — le plan differe a
  T2.3 ; un lot partageant une seed est conforme a l'etat actuel — cout si
  faux : les images d'un lot partagent la meme seed jusqu'en T2.3.
- Final: Ruling : masquage « mode rapide » sur machine sans Triton mis de
  cote — code verifie par relecture ; cette machine a Triton, la case reste
  visible (attendu T0.8) — cout si faux : le chemin masque non execute
  n'apparaitrait que sur une machine sans Triton.
- Final: Ruling : promesse « 1000 entrees, < 1 s » non benchmarkee — seules
  24 entrees existent ; la fenetraison paresseuse est testee unitairement
  (_lot_suivant) — cout si faux : le premier lancement a 1000 entrees peut
  depasser la seconde.
- Final: Ruling : visionneuse double-clic (T5.1) et glisser-deposer mis de
  cote — differes/rejetes par le plan (tkinterdnd2 « juge trop risque ») —
  cout si faux : fonctions absentes jusqu'a T5.1.
- Final: Ruling : antecedent de la deviation scheduler inconnu — pas de git,
  pas d'historique ; sans effet des le correctif Final: fixed ci-dessus —
  cout si faux : rien.
- Final: Ruling : reproductibilite pixel a pixel sur GPU misee de cote —
  materiel reel requis ; le cablage seed est verifie jusqu'au torch.Generator
  et teste — cout si faux : une derive inter-GPU n'apparaitrait que sur
  materiel reel.
- Cloture : pas de git -> pas de workspace a supprimer ni de branche a
  terminer ; ce CHANGELOG.md est le registre. Perimetre utilisateur « Phases
  0+1, puis pause » : PAUSE avant la Phase 2.

## Phase 2 (ordre §4 : T2.4 || T2.3 ; T2.1 -> T2.2 -> T2.5 ; T2.6)

- Debut : l'utilisateur leve la pause (« continue la phase 2 »). Meme regime :
  TDD par tache, registre ici, gates py_compile + pytest + imports leger.
- Pre-flight : T2.1 et T2.2 partagent file_travaux.py — T2.2 produit des
  travaux via l'API de file de T2.1 ; resolu par l'ordre (T2.1 avant T2.2).
- Pre-flight : T2.3 etend moteur.generer (seed_par_image) ; T2.5 (grille) le
  consomme — l'extension doit rester retro-compatible (defaut = comportement
  actuel, lot a une seed).
- Pre-flight : T2.5 (confirmation si estimation > 10 min) consomme la table de
  durees produite par T2.6 — Ruling : T2.6 est implementee AVANT T2.5 (§4 ne
  contraint T2.6 qu'apres T1.1, deja fait) — cout si faux : rien, meme phase.

- T2.4 complet : presets nommes (configuration.py : PRESETS_DEFAUT,
  charger/sauver/supprimer/appliquer_preset ; presets.json = ensemble complet
  des la 1ere modification, corruption -> presets livres ; ui.py : ligne
  Presets + boutons Appliquer / Enregistrer... / Supprimer). Tests : 4 RED
  vus echouer (AttributeError/KeyError) -> GREEN ; suite complete 37/37,
  py_compile OK, imports leger OK.
- Ruling (T2.4) : preset « Transparence RGBA » differe a T4.1 — le canal
  alpha n'existe qu'a T4.1, un preset sans canal n'apporte rien — cout si
  faux : rien, le preset s'ajoutera au moment de T4.1.
- T2.3 complet : seeds avancees. moteur.generer(..., seed_par_image=False) :
  True -> un appel pipeline par image, graines base..base+n-1 (base tiree si
  seed -1), progression globale k*steps+pas ; chemin lot par lot inchange.
  ui.py : case « une seed par image », boutons « nouvelle seed » /
  « copier la seed » / « verrouiller la seed », payload « fin » etendu des
  seeds réelles (_derniere_seed suivie), reglage seed_par_image persiste.
  Tests : 2 RED vus echouer (TypeError: seed_par_image inattendu) -> GREEN.
  Realisme FakePipeline corrige : num_images_per_prompt images PAR APPEL
  (comme le vrai pipeline, 1 image par step etait irreel) — decouvert par
  test rouge ; assertion test_smoke mise a jour en consequence.
  Suite complete 39/39, py_compile OK, imports leger OK.
- Ruling (T2.3) : « copier la seed » sans seed fixe -> repli sur la derniere
  seed utilisee au lieu de refuser — l'intention est de recuperer la seed
  d'une image deja generee — cout si faux : on copie une seed inattendue,
  sans risque.
- T2.1 complet : file d'attente de travaux. Nouveau module file_travaux.py
  (stdlib seule : reglages figes, etats attente/en_cours/fait/echoue,
  persistance file_travaux.json, verrou d'ecriture, « en_cours » relu comme
  « attente » = reprise apres crash, fichier absent/vide/corrompu -> []).
  ui.py : ligne « Ajouter a la file / Lancer la file / Pause / Annuler tout »,
  zone liste reordonnable (fleches haut/bas, suppression), worker _thread_file
  executant les travaux sur le meme pipeline sans rechargement entre deux
  travaux compatibles (doit_recharger), preview + galerie rafraichis par canaux
  file_*. Tests : 4 RED vus echouer (ModuleNotFoundError) -> GREEN.
  Suite complete 43/43, py_compile OK, imports leger OK.
- Ruling (T2.1) : « Annuler tout » vide TOUTE la file et stoppe le worker en
  cours (le nom annonce une annulation totale ; le travail en_cours est
  abandonne sans etre rejoue) -- cout si faux : un travail en cours est perdu,
  ses reglages restent rejouables manuellement.
- Ruling (T2.1) : la reprise au demarrage ne conserve que les travaux
  « attente » ; « fait »/« echoue » sont retires du fichier -- ils sont deja
  visibles dans la galerie, les empiler dans la file au redemarrage serait du
  bruit -- cout si faux : on oublie le detail d'un ancien echec.
- Ruling (T2.1) : le worker iterate un instantane list(file_travaux) pris au
  lancement ; les modifications de l'UI portent sur la liste vivante -- evite
  toute concurrence sur la structure pendant la boucle -- cout si faux : un
  travail ajoute pendant l'execution demarre au prochain « Lancer la file ».
- T2.2 complet : lots de prompts. file_travaux.py : analyser_prompts(texte,
  blocs=False), tirer_variables(prompt, rng injectable) et produire_variables
  (produit cartésien via itertools) ; un groupe sans barre | n'est pas une
  variable (un litteral {json} dans un prompt est preserve).
  ui.py : bouton « Importer un lot... » -> dialogue (coller ou fichier .txt,
  BOM tolerance, format, N images/prompt, seed fixe/aleatoire, prefixe/suffixe
  communs, variables aucune/tirage/produit) ; chaque variante devient un
  travail fige dans la file (T2.1). Tests : 8 RED vus echouer (AttributeError
  fonctions absentes, puis TypeError sur « blocs ») -> GREEN.
  Suite complete 51/51, py_compile OK, imports leger OK.
- Ruling (T2.2) : les deux formats de la spec (« un prompt par ligne » ou
  « blocs separes par une ligne vide ») produisent des fichiers structurellement
  identiques : aucun parseur ne peut deviner lequel est lequel -> mode
  explicite dans le dialogue, defaut « un prompt par ligne » -- cout si faux :
  l'utilisateur choisit le mauvais mode, le resultat est visible dans la file
  et supprimable travail par travail.
- Ruling (T2.2) : le curseur « images/prompt » du dialogue va a 99 alors que
  l'UI principale est plafonnee a 8 (curseur_nb 1-8) -- la limite 8 est un
  confort d'UI, pas une contrainte moteur, et la file execute sans revalider
  -- cout si faux : une saisie lourde plus longue que d'habitude (l'ETA T2.6
  aidera a s'en rendre compte).
- T2.6 TERMINE : ETA avant et pendant la generation.
  historique.duree_moyenne(entrees, largeur, hauteur, steps, offload) : moyenne
  des durees des entrees du meme couple (resolution, steps, offload), 0.0 si
  aucune donnee exploitable ; duree_s de l'index ou repli sur
  reglages.generation_secondes, durees <= 0 ignorees. Tests : 2 RED vus echouer
  (AttributeError) -> GREEN (test_historique 10/10).
  ui.py : _sauver_images grave desormais « offload » dans les metadonnees ;
  helpers _duree_humaine / _estimer_travail / _estimer_file ; ETA avant
  lancement (generation simple : statut ; file : statut total) ; ETA pendant
  (generation simple : « etape k/n -- reste ~X » dans libelle_generation ;
  file : « Reste estime : ~X » a chaque travail fini, recalcule sur les
  travaux encore en attente) ; remise a zero dans _fin_operation.
  Suite complete 53/53, py_compile OK, imports leger OK.
- Ruling (T2.6) : « offload » ajoute aux metadonnees PNG/JSON -- les entrees
  deja generees n'ont pas cette cle : elles ne correspondront a une requete
  offload specifique qu'avec « offload='' » (cas courant) ou pas du tout ;
  la table d'ETA se remplit avec les generations futures -- cout si faux :
  ETA « inconnue » un peu plus longtemps qu'ideal.
- Ruling (T2.6) : ETA inconnue (historique sans donnee comparable) -> aucun
  delai affiche, statut generique preserve -- afficher « ~inconnue » n'aide
  pas l'utilisateur a decider -- cout si faux : rien, l'utilisateur lance
  quand meme et suit l'avancement en etapes.
- Ruling (T2.6) : pendant une file, l'ETA restante est recalculee cote UI
  (thread Tk) a chaque travail fini, en lisant l'index -- petit jsonl, la
  galerie fait deja ce travail la ; un ETA par-etape dans libelle_generation
  serait trompeur en mode file (k/n = progression du travail courant, pas de
  la file) -- cout si faux : micro-sommeil a chaque fin de travail.
- T2.5 complet : grille XY. grille.py (pur, stdlib+Pillow) :
  construire_cellules (1 ou 2 parametres parmi steps/cfg/scheduler/shift/seed,
  produit cartesien, cast des valeurs, base non mutee, ValueError sur tout
  cas invalide) + assembler_grille (planche PNG annotee, <= 4 colonnes,
  libelle <= 40 caracteres dessine sous chaque cellule, transparence
  preservee). ui.py : bouton « Grille XY... », dialogue de valeurs (option
  menus + champs separes par des virgules), worker dedie _thread_grille
  (rechargement seulement si doit_recharger), estimation du temps total
  avant lancement via la table T2.6, confirmation si > 10 min, canal
  « grille_finie », planche grille_<date>.png enregistree dans le dossier
  de sortie. Tests : 5 RED vus echouer (ModuleNotFoundError grille) ->
  GREEN ; suite complete 58/58, py_compile OK, imports leger OK (gate
  etendue a grille).
- Ruling (T2.5) : la grille tourne dans un worker dedie (_thread_grille) et
  non via la file de travaux -- reutiliser la file imposerait un etat
  « assemblage en attente de fin de file » ; le worker self-contenu reutilise
  moteur + _sauver_images + assembler_grille -- cout si faux : si l'utilsi-
  teur veut une grille interrompable par la file, il faudra migrer la grille
  comme travail dans la file plus tard.
- Ruling (T2.5) : l'estimation du temps total (et la confirmation > 10 min)
  a lieu AVANT lancement dans _grille_xy ; pendant l'execution le statut suit
  cellule par cellule, et _estimation_totale_s n'est pas alimente -- le
  « reste estime » base sur total*(1-etape/total) serait trompeur quand le
  moteur reporte « etape k/n » de la cellule courante ; le spec T2.5 ne
  demande l'estimation que « avant lancement » -- cout si faux : l'utilisateur
  n'a pas de barre restante pendant une longue grille (il a le statut
  cellule k/n).
- Ruling (T2.5) : seule la premiere image d'une cellule entre sur la planche
  -- moteur.generer produit nombre_images images par cellule ; la planche
  reste lisible (une case = un reglage) -- cout si faux : l'utilisateur doit
  relancer la grille ou augmenter nombre_images pour voir les variantes.
- Ruling (T2.5) : la planche assemblée n'est PAS indexee dans l'historique --
  c'est une planche de contact, pas une image generee ; les images unitaires
  sont deja indexees par _sauver_images -- cout si faux : la planche ne
  reaparait pas dans la galerie au prochain demarrage (le fichier reste sur
  disque).
- Ruling (T2.5) : gate d'imports leger etendu a grille (module pur : stdlib
  + Pillow uniquement) -- coherente avec la contrainte technique du plan
  pour tout module pur ; le test d'assemblage verifie le bandeau via
  getextrema() (getdata est deprecie, removal Pillow 14) -- sortie de test
  pristine exigee par le skill TDD.
Final review : revue fraiche contexte par sous-agent (opus, agentId a5393796e9da4c775) sur les phases 0-2 ; 1 critique + 3 importants + 8 mineurs retournes, regrades et traites ci-dessous.
Final: fixed F1 critique moteur offload "aucun" no-op (pipe.to(pipe.device) restait sur CPU, retour ignore) -- test_offload_aucun_deplace_vers_cuda RED->GREEN, suite 62/62
Final: fixed F2 important ETA gonflees xN (duree_moyenne non ramenee par image alors que l'UI la re-multiplie) -- test_duree_moyenne_ramenee_par_image RED->GREEN, suite 62/62
Final: fixed F3 important bloc disable_tiling mort en offload "cpu" (annule par le re-enable de charger, desactive par defaut dans toutes les configs) -- test_tiling_desactive_en_offload_cpu RED->GREEN, suite 62/62
Final: fixed F4 important annulation telechargement : worker daemon orphelin, relance = second snapshot_download concurrent sur le meme dossier -- test_relance_refusee_pendant_worker_orphelin RED->GREEN, suite 62/62
Ruling (revue finale) : en offload "cpu", vram_tiling est ignore (les tuiles VAE laissent une ligne de jonction visible, defaut documente Qwen-Image 2.1 ; la 5090 decode 2048x2048 sans tuiles) ; le reglage reste applique en "sequentiel"/"aucun" -- cout si faux : un utilisateur basse VRAM en offload "cpu" perd la protection anti-OOM du tiling ; il bascule sur "sequentiel".
Final: minor (deferred): F5 la confirmation grille ">10 min" peut etre skippée sur une estimation partielle (ui.py ~950-961)
Final: minor (deferred): F6 le meme parametre sur les deux axes de grille produit des cellules dupliquees
Final: minor (deferred): F7 _thread_grille accumule les premieres images pleine resolution en RAM (~16 Mo/cellule, 64 cellules ~1 Go) ; une exception tardive perd la planche partielle
Final: minor (deferred): F8 toute exception du VAE alternatif (y compris OOM) est rebrandyee en ModeleAbsentError -> _gerer_erreur propose de re-telecharger le modele principal
Final: minor (deferred): F9 commentaire file_travaux.py "jamais de dict bizarre" contredit par "_nettoyer(t) or t"
Final: minor (deferred): F10 code mort/redundant dans ui.py (zones 1195, 1226-1229, 1185/1216)
Final: minor (deferred): F11 double application du suffixe preset (configuration.py 256-258 + ui.py 638-644) sans dedup
Final: minor (deferred): F12 la planche est ecrite sans metadonnees PNG (grille.py:81)
Ruling (revue finale, correctif) : F12 amende le ruling T2.5 "planche non indexee" -- la planche PEUT reaparaitre dans la galerie si l'index est reconstruit (reconstruire() indexe tous les .png recursivement) ; elle s'affichera sans prompt faute de metadonnees -- cout si faux : cosmetique, une entree parasite dans la galerie.
Ruling (revue finale) : une ligne orpheline "assert stochastic.config.shift_terminal" residuelle d'une insertion precedante fut supprimee du test test_tiling_desactive_en_offload_cpu (NameError masque en RED par la premiere assertion deja fausse) -- test-only, aucune logique de production touchee -- cout si faux : nul.

## Phase 3 -- Prompteur IA (T3.1, T3.2, T3.3) -- 08/12/2026
- Regime : toujours pas de git (choix utilisateur, ruling precedent enote plus haut) ; CHANGELOG.md est le registre (pas de workspace .superpowers, pas de commits) ; gate = py_compile + pytest -q ; revue finale = sous-agent contexte frais (motif phase 2).
- Pre-flight : T3.1 produit llm_local.py, consomme par T3.2 et T3.3 -- ordre §4 (T3.1 -> T3.2, T3.3) conforme, aucun conflit.
- Pre-flight : T3.2 et T3.3 touchent tous deux ui.py -- executions sequentielles, pas de merge concurrent ; chaque tache repart de l'etat livre par la precedente.
- Pre-flight : le corpus numerique de T3.3 ("[n] description") doit rester consommable par file_travaux.analyser_prompts (T2.2, regex NUM_DESC_RE `^\s*\[(\d+)\]\s*`) -- format adopte tel quel, aucun changement cote file_travaux.
- T3.1 complete : llm_local.py (stdlib urllib ; Ollama /api/tags + /api/chat VERIFIES en live, repli OpenAI /v1/* pour LM Studio NON VERIFIE tolere par 404) + integration ui.py (zone « Prompteur IA » : style/modele/bouton, apercu avant/apres, « Appliquer »). Tests : tests/test_llm_local.py (11) + 4 tests ui ; suite complete `pytest -q` -> 79 passed. py_compile OK ; gate imports legers OK (llm_local n'importe que json/urllib ; customtkinter absent de sys.modules apres import).
- T3.1 Ruling : annulation dediee `_annulation_llm` (event separé de `_evenement_annule`, posé par `_annuler`) verifiee AVANT l'appel et sur le resultat -- urllib n'est pas interruptible en cours d'appel -- cout si faux : une requete LLM deja partie finit quand meme (delai borne par DELAI_CHAT=300s), l'apercu n'est pas affiche (revérification post-appel).
- T3.1 Ruling : le prompteur refuse de demarrer si `_occupe` (generation/telechargement en cours) -- partager la VRAM avec un LLM local volumineux risquerait l'OOM -- cout si faux : l'utilisateur attend la fin de l'operation en cours (message clair), pas de blocage reel.
- T3.1 Ruling : modele selectionne introuvable -> erreur listant les 3 premiers disponibles, SAUF s'il n'en reste qu'un (alors celui-la est utilise) ; la liste /api/tags est TOUJOURS republiée pendant chaque clic (rattrapage si l'app a demarre sans serveur) -- cout si faux : un utilisateur avec plusieurs modeles doit recliquer apres correction du menu.
- T3.1 Ruling : thread de demarrage `_thread_modeles_llm` passe sur LlmError silencieusement (commente) -- critere T3.1 exige un message clair au CLIC, pas au demarrage -- cout si faux : menu « (aucun serveur) » jusqu'au premier clic, ou l'erreur claire s'affiche.
- T3.1 Ruling : le test `test_thread_llm_serveur_absent_message_clair` normalise les accents (NFD) comme son homologue de test_llm_local -- RED initial cause par « Démarrez » accentue, pas par le code -- test-only, aucune logique touchee -- cout si faux : nul.
- T3.2 complete : traduction FR->EN opt-in (case « Traduire », decochee par defaut, bilinguisme NON VERIFIE au scout) + suggestion de prompt negatif ; reutilisent discuter() avec SYSTEME_TRADUCTION / SYSTEME_NEGATIF (aucun nouveau mecanisme reseau). Tests : 1 test llm_local + 3 tests ui ; suite complete `pytest -q` -> 83 passed. py_compile OK.
- T3.2 Ruling : le champ « Prompt négatif » existant est REMPLACE par la suggestion sans confirmation -- statut « champ précédent remplacé » affiché ; alternative = askyesno (bruit pour un champ de travail) -- cout si faux : une suggestion manuelle non vide est perdue (reconstituable, une ligne).
- T3.2 Ruling : _thread_negatif ne republie PAS la liste des modeles (contrairement a _thread_llm) -- le clic « Suggérer un négatif » suit toujours un « Améliorer le prompt » ou un démarrage qui l'ont déjà fait -- cout si faux : menu modèle périmé possible sur tout premier clic direct ; l'erreur « introuvable » n'existe pas sur ce chemin (le modele est envoyé tel quel).
- T3.3 complete : bibliothèque prompts.json (favoris + styles réutilisables / suffixes) + insertion par clic + import de corpus numéroté « [n] description » alimentant le lot T2.2. Module prompts_lib.py (stdlib json/os/re, contrat absent/vide/corrompu -> vide comme file_travaux) + zone « Bibliothèque » ui.py (menus favoris/styles, boutons Insérer / ★ Favori / + suffixe / Nouveau style…) + 3e mode de _importer_lot. Tests : tests/test_prompts_lib.py (6) ; suite complete `pytest -q` -> 89 passed. py_compile OK ; gate imports legers OK (prompts_lib n'importe que json/os/re).
- T3.3 Ruling : le corpus numéroté est ajouté comme 3e valeur du menu format de _importer_lot (« corpus numéroté ([n] …) », branche prompts_lib.depuis_corpus) au lieu d'un bouton d'import séparé -- réutilise toute la file de création de travaux T2.2 (aperçu, réglages, file_travaux) sans duplication -- cout si faux : l'utilisateur trouve moins directement l'import de corpus (il choisit le mode dans la dialogue existante).
- T3.3 Ruling : aucune suppression de favori/style dans l'UI (pas de bouton « supprimer ») -- le plan ne la nomme pas (YAGNI) ; prompts.json reste éditable à la main -- cout si faux : un favori obsolète se supprime en éditant le JSON.
- T3.3 Ruling : « Nouveau style » = deux askstring séquentielles (nom, puis suffixe) -- aucune dialogue personnalisée demandée par le plan -- cout si faux : ergoêtre réduite pour un suffixe long ; reste à éditer prompts.json pour un style structuré.
- T3.3 Ruling : une ligne de corpus SANS numéro « [n] » est conservée telle quelle par depuis_corpus (et non jetée) -- le corpus peut mélanger numéroté et libre sans perte -- cout si faux : un « [12] » mal formaté en milieu de ligne survit dans le prompt du lot.
- T3.3 Ruling : « Insérer » remplace le prompt courant (delete+insert), « + suffixe » l'ajoute à la fin avec un espace séparateur -- sémantique distincte assumée : le favori est un prompt complet, le style un suffixe -- cout si faux : l'utilisateur qui voulait ajouter un favori à la prompt actuel doit le faire à la main.
- Correction (pré-flight T3.3) : la ligne « Pre-flight » ci-dessus affirmait que la regex NUM_DESC_RE `^\s*\[(\d+)\]\s*` existe dans file_travaux.analyser_prompts -- FAUX : elle n'existait nulle part dans le projet et est CRÉÉE par prompts_lib.py (T3.3). file_travaux.analyser_prompts est inchangé et compatible (depuis_corpus rend des lignes nues, consommables par le mode « un prompt par ligne »).
- Revue finale : revue whole-phase par contexte neuf (opus), fichiers lus directement (pas de git diff) ; 0 Critical, 2 Important, 2 Minor, 4 points « declined to judge » (chaque point rejugé ci-dessous par effet).
- Final: fixed Important 1 (pas d'état occupé propre au prompteur : deux opérations LLM concurrentes possibles, bouton_generer pas coupé pendant le LLM, annulation inatteignable jusqu'à 600 s) -- test_llm_deja_en_cours_refuse_un_deuxieme_operation + test_demarrer_llm_marque_occupe_et_coupe_la_generation + test_fin_llm_remet_letat_occupe RED→GREEN ; `_llm_occupe` partagé + `_etat_boutons(True)` pendant le LLM -- suite `pytest -q` -> 93 passed.
- Final: fixed Important 2 (« aucun appel réseau hors localhost » non tenu : urllib suit http_proxy ET le proxy système Windows, les prompts pouvaient transiter par un tiers) -- test_lister_modeles_ignores_le_proxy RED (WinError 10061 vers le proxy mort 127.0.0.1:1, serveur local injoignable) → GREEN via `_OPENER = build_opener(ProxyHandler({}))` dans llm_local -- suite -> 93 passed.
- Final: minor (deferred): 404 sur /api/chat ambigu entre « endpoint absent » et « modèle inconnu » ; si le second appel /v1/* renvoie aussi 404, le message final dit « Serveur LLM injoignable » alors que le serveur tourne (scénario : premier clic « Suggérer un négatif » sur le placeholder « (aucun serveur) ») -- `_thread_llm` est protégé par la validation modèle/amorce de liste, `_thread_negatif` non (ruling T3.2 assumé).
- Final: minor (deferred): le menu modèle LLM et les menus bibliothèque sont remis à la première entrée à chaque rafraîchissement (`llm_modeles` republié à chaque clic, `_rafraichir_bibliotheque` après chaque mutation) -- la sélection utilisateur peut sauter silencieusement ;garder la sélection si encore présente serait le correctif.
- Final: Ruling : prompts.json (et config.json, travaux) sauvegardés NON atomiquement (pas de temp+rename) -- contrat établi du projet (file_travaux.py documente « absent/corrompu -> vide »), prompts_lib aligné -- coût si faux : une coupure pendant l'écriture corrompt le fichier qui se réinitialise silencieusement (favoris/style perdus).
- Final: Ruling : les erreurs LLM gardent les wrappers français autour du détail brut urllib (anglais, ex. « HTTP Error 404 ») -- cohérent avec le reste de l'app, la règle français couvre les chaînes propres -- coût si faux : détail technique anglophone dans une messagebox française.
- Final: Ruling : `option_modele_llm` n'est pas rafraîchi quand le serveur meurt en cours de session -- le clic suivant produit un « injoignable » exact (le serveur est réellement parti) -- coût si faux : menu figé jusqu'au prochain succès, message encore fiable.
- Final: Ruling : l'aperçu avant/après (`_afficher_apercu_llm`) n'est pas modal (pas transient/grab_set) -- sémantique du bouton « Appliquer » documentée, une Toplevel Windows s'affiche au-dessus du parent -- coût si faux : une édition manuelle du prompt pendant l'aperçu peut être écrasée par « Appliquer ».
- Correction (VERIFICATION_PHASE3.md) : deux imprécisions du rapport de phase relevées par la revue et corrigées dans le fichier -- (a) 6 hits customtkinter et non 7 (prose uniquement, verdict inchangé) ; (b) `_thread_modeles_llm` ne touche pas `_annulation_llm` (seulement file.put).
- BugFix (signale par l'utilisateur apres livraison) : `messagebox.askstring` n'existe PAS dans tkinter (elle vit dans simpledialog) -> AttributeError au clic sur « Nouveau style » (T3.3) et, meme bug herite de la Phase 2 jamais clique, sur « Enregistrer un preset ». Correctif : helper module `_demander_texte(titre, invite)` base sur `ctk.CTkInputDialog(title=..., text=...).get_input()` (API VERIFIEE dans le venv : rend None si annule, la saisie sinon), aux 4 sites ; le parametre `initialvalue=""` de l'ancien appel preset n'a pas d'equivalent et disparait (comportement identique : champ vide). Tests : 3 tests ui RED->GREEN (dialogue CTk, _nouveau_style, _enregistrer_presets_ui) ; suite `pytest -q` -> 96 passed. py_compile OK.
- BugFix Ruling : CTkInputDialog (dependance deja installee, natif au theme) plutot que tkinter.simpledialog.askstring -- cohérent avec l'app CustomTkinter -- cout si faux : fenetre au style different du reste de l'interface.
- BugFix (signale par l'utilisateur apres livraison) : un favori long elargit le CTkOptionMenu des favoris (customtkinter 6.0.0 : `dynamic_resizing=True` par DEFUT, verifie dans le venv) -> la ligne_biblio debordait de la colonne figee de 760 px et les boutons de droite (styles, « + suffixe », « Nouveau style... ») devenaient inaccessibles ; le popup déroulant se dimensionnait aussi sur le texte complet. Correctif : (1) les favoris n'entrent plus dans le menu que tronqués et numérotés « N. debut... » (helpers purs `_vue_favori` / `_favori_choisi`, `_APERCU_FAVORI = 30`) et « Insérer » retrouve le texte COMPLET par le numéro via prompts_lib.charger() ; (2) `dynamic_resizing=False` sur option_favoris ET option_styles (les deux tiennent des données utilisateur ; la largeur 260/140 est tenue, le texte rogné a l'affichage). Tests : 4 tests ui RED->GREEN (vue tronquee/numerotee, re-mapping, rafraichissement, insertion du texte complet) ; suite `pytest -q` -> 100 passed. py_compile OK.
- BugFix Ruling : troncature + numero (pas de full-text dans le menu) plutot que dynamic_resizing=False seul -- le parametrage natif tient la LARGEUR du menu mais pas celle du popup tk Menu (dimensionnee sur le plus long label : un favori de 2600 caracteres rendrait la liste deroulante inutilisable) ; coût si faux : l'apercu de 30 caracteres peut masquer la difference entre deux favoris proches, le numero distingue et l'insertion reste exacte.
- BugFix Ruling : `test_nouveau_style_enregistre_via_un_dialogue_texte` desormais hermetique (charger double) -- il lisait le vrai prompts.json du projet (desormais non vide : favoris utilisateur) et aurait casse des que la bibliotheque contenait des donnees ; coût si faux : aucun (le double reproduit l'etat ou le test etait ecrit).
- Data : import de styles_en.txt dans prompts.json -- 150 styles (format « [N] nom » + ligne de suffixe) parsés via prompts_lib.NUM_DESC_RE, fusionnés via ajouter_style (0 remplacement, favoris conservés, total 153 styles). Pas de changement de code ; vérifié par asserts (150 distincts, nom+texte non vides) et relecture par prompts_lib.charger().
- Feature : filtre du menu des styles -- champ CTkEntry « filtrer les styles… » a droite de l'entete Bibliotheque ; a chaque KeyRelease, _filtrer_styles resaisit option_styles avec les noms contenant la saisie (_styles_filtres : sous-chaîne insensible a la casse, filtre vide -> liste intacte, sans correspondance -> « (aucun) »). Motif : 153 styles, le menu tk n'a pas de defilement. 2 tests RED->GREEN (ui._styles_filtres + Application._filtrer_styles), suite 102 passed.
- Feature : menus bibliotheques defilants a la molette, le filtre est retire -- nouvelle classe ui._MenuDeroulant (bouton + CTkToplevel sans bordure + CTkScrollableFrame, molette liee au canevas, fermeture au choix d'une entree ou au clic hors pop-up et hors bouton) remplace les deux CTkOptionMenu (favoris et styles) : les menus Tk n'ont pas de defilement, 153 styles debordaient l'ecran. API conservee (configure(values=)/set/get) donc _rafraichir_bibliotheque, _inserer_favori et _ajouter_suffixe inchanges ; vues tronqutees numérotees des favoris conservées. Retire : _styles_filtres, _filtrer_styles, champ filtre et ses 2 tests. 2 nouveaux tests RED->GREEN sur la logique sans Tk, suite 102 passed ; verifie en Tk reel par probe (ouverture, defilement molette, choix+commande+fermeture, rouverture) puis probe supprime.
- Feature : bouton « Préfixe » + « Nouveau style… » sur sa propre ligne -- _ajouter_prefixe insère le texte du style sélectionné en début de prompt (insertion en 1.0, espace de séparation si contenu existant) ; le garde-fou « aucun style » et la recherche du texte sont extraits dans _texte_du_style, partagé par Préfixe et + suffixe (comportement du suffixe inchangé). « Nouveau style… » déménagé dans une ligne en dessous : la ligne bibliothèque passe de 782 a ~741 px logiques, donc dans la colonne fixe de 760 (débordement préexistant résolu au passage). 1 test RED->GREEN, suite 103 passed.
- Feature : modification du prompt par instructions au LLM local (« Modifier ») : SYSTEME_MODIFICATION (llm_local), _demarrer_modification/_thread_modification (ui.py) postant llm_resultat pour reutiliser l'apercu avant/apres et son bouton « Appliquer » (jamais d'ecrasement direct) ; _fin_llm reactive bouton_modifier_llm ; nouvelle ligne UI (champ instructions + bouton « Modifier ») ; 2 tests neufs + test occupe etendu (103->105).
- Feature (2026-12-09) : modeles personnalises choisis dans les reglages -- nouveau « modele custom » (transformer) et « encodeur de texte », meme principe que vae_modele : valeur vide = composants officiels du depot, sinon id d'un depot HF OU dossier local (from_pretrained accepte les deux). configuration.py : cles `transformer_modele` / `encodeur_modele` (DEFAUTS + valider, chaines vides conservées). moteur.py : `_charger_transformer_alternatif` (QwenImage21Transformer2DModel) et `_charger_encodeur_alternatif` (Qwen3VLForConditionalGeneration), charges AVANT from_pretrained et passes en kwargs (passed_class_obj verifie dans diffusers 0.43 : le sous-dossier officiel n'est pas lu au disque, pas de double occupation RAM) ; erreur française ModeleAbsentError si dépôt/dossier invalide ; les deux clés ajoutées à `doit_recharger` (structurant). UI : deux champs CTkEntry sous le menu VAE (FocusOut -> sauvegarde, et re-collecte au clic sur « Générer ») ; `_collecter_reglages` / `_appliquer_fichier` alignes. Le processor officiel est conserve pour l'encodeur (vocabulaire identique sur un Qwen3-VL affine). Tests : test_configuration (cles conservees aller-retour), test_moteur (doit_recharger etendu + test charges/kwarg des deux composants et absence des kwargs quand vides) ; suite `pytest -q` -> 106 passed ; py_compile OK.
- Feature (2026-12-09) : navigation dans l'arborescence des disques pour les modeles custom / encodeur -- bouton « … » a cote de chaque champ (ui._parcourir_dossier) : ouvre la boîte native tkinter `filedialog.askdirectory` (module deja importe et utilise pour askopenfilename) avec initialdir = dossier courant du champ si existant ; le dossier choisi est inscrit dans le champ puis config sauvée, annuler ne change rien. La saisie libre (id de dépôt HF) reste possible. Chaque champ passe dans une ligne CTkFrame transparente (motif existant des lignes). 1 test RED->GREEN (askdirectory doublé : annulation sans effet, choix inscrit + sauvegarde), suite `pytest -q` -> 107 passed ; py_compile OK.
- Feature (2026-12-09) : le bouton « … » des modeles custom / encodeur choisit un FICHIER (demande utilisateur) -- `_parcourir_dossier` devient `_parcourir_fichier` : `filedialog.askopenfilename` (on peut parcourir l'arborescence ET ouvrir les dossiers pour prendre un fichier de poids .safetensors/.bin ; from_pretrained accepte un fichier unique verifie dans diffusers utils/hub_utils.py `_get_model_file` : `os.path.isfile -> chemin rendu tel quel`). initialdir = dossier du chemin deja saisi s'il existe ; la saisie libre (repo HF ou dossier local) reste possible, libelle de l'en-tete mis a jour (« fichier, dossier ou repo HF »). Test renomme/adapte (annulation, fichier choisi remplace l'ancienne valeur + sauvegarde, initialdir), suite `pytest -q` -> 107 passed ; py_compile OK.
- BugFix (2026-12-09) : fichiers .safetensors UNQUES (format ComfyUI) dans transformer_modele / encodeur_modele -- l'entree precedente croyait from_pretrained accepter un fichier nu : FAUX pour la resolution de config (diffusers `get_config_dict` lit le chemin comme un config.json -> OSError « not a valid JSON file » ; c'etait l'echec reel derriere les 2 avis du terminal de l'utilisateur, lesquels viennent du depot HF du VAE et sont inoffensifs). moteur.py : `_deplier_gate_up` (poids fusionnes ComfyUI « …img_mlp.gate_up.weight » [2N,H] -> « gate_layer » [N,H] + « proj » [N,H] ; conversion verifiee exactement egale aux tenseurs officiels, maxdiff 0.0) et `_cles_encodeur_officiel` (« model.X » plat -> « model.language_model.X », visuels et lm_head conserves). Chargeur transformer, fichier unique : config lue dans <base>/transformer/config.json, modele construit via from_config sous `no_init_weights()` + dtype par defaut bf16 (allocation sans initialisation, pas de fp32 aleatoire ; les tenseurs calcules a l'init -- rope freqs -- restent REELS et float32, un device meta les laisserait sur META, sonde le confirme), puis load_state_dict STRICT. Chargeur encodeur, fichier unique : `from_pretrained(None, config=<base>/text_encoder, state_dict=…, dtype=bf16)` (strategie documentee config+state_dict ; le chemin positionnel None est EXIGE par transformers v5) + garde-fou dimensionnel bon marche (embed_tokens vs hidden_size officiel : un fichier 4B etait rejete apres ~7 min de chargement complet, desormais en 0 s) ; toute incompatibilite -> ModeleAbsentError franc, laissee passer telle quelle par charger() (sauf-go `except ModeleAbsentError: raise`). Tests : 5 nouveaux (split gate_up, reindexation, chargement fichier unique x2, erreur 4B via le garde-fou), 2 existants adaptes (config.json ecrite dans tmp_path). Verification REELLE sur les poids de l'utilisateur (sonde -I) : transfo 14,2 Go charge en ~8-25 s (7 115 124 736 parametres bf16), encodeur 8B ok, encodeur 4B fp8 rejete en 0 s avec message clair. Docstring `_parcourir_fichier` corrigee (.safetensors uniques convertis, plus « acceptes directement »). Gate : `pytest -q` -> 112 passed ; py_compile OK.
- BugFix Ruling : les .bin (pickle) ne sont pas convertis, seuls les .safetensors uniques le sont -- format ComfyUI courant et chargement sans pickle (surete) ; la saisie libre d'un dossier local multi-fichiers reste couverte par from_pretrained -- cout si faux : un fichier .bin choisi au navigateur echouera au chargement avec l'erreur generique (le navigateur ne filtre pas l'extension).
- BugFix (2026-12-09) : image de bruit avec un encodeur unique « fp8_scaled » ComfyUI (signale par l'utilisateur) -- cause : les 252 poids F8_E4M3 du fichier etaient verses bruts en bf16 par from_pretrained(state_dict=…) SANS multiplier par leur echelle F32 (les cles « …weight_scale » et « …comfy_quant » passes en UNEXPECTED, donc ignorees en silence) ; valeurs d'encodeur fausses -> embeddings de texte garbage -> bruit. Correctif : `_dequantiser_fp8` (moteur.py) applique la convention ComfyUI « vraie valeur = fp8.float() * echelle scalaire », verse en bf16 et RETIRE les cles de quantification (fin du LOAD REPORT bruyant) ; branche fichier unique de `_charger_encodeur_alternatif` : `_cles_encodeur_officiel(_dequantiser_fp8(load_file(src)))`. Message d'incompatibilite aligne (« bf16 ou fp8_scaled convient ; un fichier 4B a d'autres dimensions »). Sémantique verifiee numeriquement sur les poids reels (sonde safe_open, 3 tensurs : erreur relative 2,6 % dequantise = bruit de quantification normal, contre 500-800x en brut) ; sonde bout-en-bout sur la config reelle de l'utilisateur : transfo bf16 ok, encodeur 8B fp8_scaled ok (chargement NET, aucun rapport), encodeur 4B fp8 rejete en 15 s avec message clair (le garde-fou dimensionnel ne se déclenche que sur la dimension, pas le format). Le transformer n'a PAS besoin de cette conversion : son load_state_dict(strict=True) echouerait BRUYAMMENT sur un fichier fp8 (cles inattendues) au lieu du silence de transformers. Test : test_dequantiser_fp8_remultiplie_par_l_echelle_et_nettoie ; suite `pytest -q` -> 113 passed ; py_compile OK.
- Feature (2026-12-09) : transformer « nvfp4 » ComfyUI chargeable via transformer_modele (demande utilisateur : qwen_image_2.1_nvfp4.safetensors, 4,2 Go) -- moteur.py `_dequantiser_nvfp4` : décodage NVFP4 au format ComfyUI (poids FP4 E2M1 emballés 2 par octet uint8, l'élément PAIR dans le nibble HAUT ; échelles de bloc de 16 éléments le long de K en fp8_e4m3 dans l'agencement « blocked » cuBLAS, inverse du to_blocked de comfy/float.py ; échelle globale F32 `…weight_scale_2` ; formule w = fp4 * échelle_bloc * globale), déquantifié en bf16 AVANT `_deplier_gate_up` + versement strict (no-op si aucune clé weight_scale_2, donc fichiers bf16 inchangés). Format décodé en inversant le fichier, vérifié contre la source bf16 (to_q / gate_up fusionné / img_mlp.out : relative_rmse 0,0942 / 0,0947 / 0,0946 vs manifeste 0,0944 / 0,0947 / 0,0946 ; corr 0,9955) ; le manifeste .json n'est qu'une référence de précision, l'en-tête safetensors suffit à la détection. config.json : transformer_modele désormais sur le fichier nvfp4. Tests : 2 nouveaux (synthétique nibbles/blocs/globale + no-op ; sonde fichier réel 0,09 < rel < 0,10, skip si modèles absents) ; chargement réel bout-en-bout : 31 s, 7,12 Md paramètres bf16, strict OK ; suite `pytest -q` -> 115 passed ; py_compile OK.
- Feature Ruling : nvfp4 déquantifié en bf16 AU CHARGEMENT (pas de poids gardés packés ni de GEMM fp4 natif) -- le transfo rejoue ses 192 matrices quantifiées à CHAQUE step (la déquantification par forward à la Fp8Linear coûterait 30-60x par image alors que l'encodeur ne tourne qu'une fois) ; les 32 Go de VRAM portent déjà le transfo bf16 (14 Go) -- coût si faux : le fichier nvfp4 ne fait gagner que le disque (4,2 vs 14 Go) et le transfert au chargement, la mémoire d'exécution est identique au bf16 ; voie de upgrade : torch._scaled_mm en float4_e2m1fn_x2 (dispo dans torch 2.9.1 du venv) si VRAM ou vitesse devient limitante. (2026-12-09 : corrigé -- cette voie est désormais planifiée et implémentée par plan_parametre.txt, cf. section « Plan parametre » en fin de fichier.)

## Plan parametre : quantisation native fp4/fp8 + onglet Paramètres (2026-12-09)

- Sonde GPU (2026-12-09, RTX 5090, capacité (12,0), torch 2.9.1+cu128) : faits F1-F6 figés, base du plan de quantisation native fp4/fp8 ; corrige l'arbitrage « nvfp4 déquantifié en bf16 AU CHARGEMENT » ci-dessus (la voie de upgrade y était notée comme future, elle est desormais planifiee).
- F1 : signature officielle de l'op (schéma aten, introspectable) : `aten::_scaled_mm(Tensor self, Tensor mat2, Tensor scale_a, Tensor scale_b, Tensor? bias=None, Tensor? scale_result=None, ScalarType? out_dtype=None, bool use_fast_accum=False) -> Tensor`.
- F2 : fp8 tensor-wise FONCTIONNE sur sm_120 (a et b en float8_e4m3fn, b en colonnes, scale_a/scale_b = scalaires fp32 ; erreur relative 0.036 contre la référence bf16 sur données aléatoires, échelles 1.0).
- F3 : fp8 row-wise NON supporté par l'appareil (« Rowwise scaling is not currently supported on your device ») ; le bloc 128x128 (échelles fp32 (1,1)) fonctionne mais n'est pas utile ici.
- F4 : fp4 « Blockwise 1x16 » (nvfp4) ACCEPTÉ PAR L'OP (le message d'erreur complet l'énumère) : « a and b should be float4 (packed 2x), scales should be float8_e4m3fn, scale_a should have 512 elements and scale_b should have 512 elements, and both should be contiguous » (pour M=16, K=64, N=32) ; les 512 = 128 lignes x 4 colonnes, c'est-à-dire l'agencement « blocked » PADDÉ de cuBLAS, exactement celui que `_dequantiser_nvfp4` (moteur.py:154-188) sait défaire : nb=ceil(n/128), nc=ceil((k/16)/4), aplati en fp8_e4m3 contigu. La sonde n'a PAS vérifié le GEMM fp4 jusqu'au bout (les échelles passées avaient de mauvaises formes) : la tâche 4 du plan fixera l'appel exact par un test synthétique.
- F5 : dans les fichiers ComfyUI nvfp4 : 2 poids fp4 par octet uint8, l'élément PAIR dans le nibble HAUT (ordre de déballage canonique : moteur.py:184, _LUT_FP4) ; échelles de bloc (16 éléments le long de K) en fp8_e4m3 dans l'agencement blocked déjà présent dans le fichier ; échelle globale F32 « …weight_scale_2 ».
- F6 : CTkTabview existe bien dans customtkinter 6.0.0 (vérifié par import) -- base de l'onglet Paramètres prévu par le plan.
- UI (2026-12-09, tache 7) : onglets dans la colonne reglages -- `ctk.CTkTabview(gauche, corner_radius=0)` remplace la frame defilante unique (ui._construire_interface) ; deux frames defilantes dedans, `s = onglets.add("Génération")` (self.schede, inchangé) et `s_param = onglets.add("Paramètres")` (self.schede_param, neuf) ; les blocs « Offload GPU <-> CPU », « Décharger le modèle si inactif », case « Encodeur fp8 natif », VAE et « Modèle custom / encodeur » changent de parent vers s_param, tout le reste (prompt, prompteur IA, bibliotheque, resolution, curseurs, seed, scheduler, tiling, presets, file, barres, boutons, statut) reste dans s. Aucun nom d'attribut ni logique change : `_collecter_reglages` et `_appliquer_fichier` continuent de fonctionner tels quels. Aucun test Tk possible (patron du projet) : suite `pytest -q` -> 128 passed (identique a l'avant) + smoke test Tk reel (Application construite, onglets « Génération » / « Paramètres » presents, les 6 reglages deplaces bien enfants de l'onglet Paramètres, app.py survit 8 s sans traceback). Verification visuelle (defilement de chaque onglet, persistance config.json, fenetre 1480x820) reste a faire par l'utilisateur.
- Clôture (2026-12-09, tâche 9) : menu « Quantisation du transformer (fichiers ComfyUI) » dans l'onglet Paramètres après « Encodeur fp8 natif » (auto/aucune/fp8/fp4, persisté via valider()) -- clôt le plan (tâches 1-9 implantées : config, GPU, format + chemin, GEMM natif fp8/fp4, chargement natif + repli bf16, resoudre_serveur, onglets, persistance LLM). Sonde tâche 5 (nvfp4) : débruitage 2 steps 24.3 s natif (16.9 + 7.4) contre 367.48 s/itération bf16 ; totaux generer() 83.1 s contre 2173.5 s ; chargement 9.2 s contre 46.5 s ; fichiers 3.91 contre 13.25 Gi (ratio 3.39). Amendement R-4a : tolérance fp4 0.05 -> 0.12 dans les 2 tests fp4 (erreur L2 relative ; fp8 inchangée 0.05). Suite : 131 passed.
- Correctif UI (2026-12-09, post-plan) : regression signalee par l'utilisateur -- apres execution du plan, les pages d'onglets « Génération » et « Paramètres » n'affichaient aucune option ni bouton. Cause : les deux CTkScrollableFrame de `_construire_interface` n'etaient jamais packes ; dans customtkinter 6.0.0, CTkScrollableFrame enveloppe son contenu dans une frame interne (`_parent_frame`) que seuls ses pack()/grid() surcharges gerent -- sans appel, ce conteneur reste sans gestionnaire de geometrie (1x1 px) et tout le contenu des deux pages est invisible. Le smoke test de la tache 7 verifiait l'appartenance des reglages a l'onglet Paramètres, pas leur visibilite (winfo_manager). Correctif : `s.pack(fill="both", expand=True)` et `s_param.pack(fill="both", expand=True)` juste apres la creation des frames (ui.py). Regression couverte : `tests/test_ui.py::test_pages_onglets_emboitees_dans_leur_onglet` (RED observe « winfo_manager() == '' » puis GREEN). Sonde Tk apres correctif : chaines complètes mappees 1140x1146 pour la page courante, bouton segmente « Génération »/« Paramètres » visible (233x39, courant « Génération »), page Paramètres emboitee (s'affichera au clic). Suite : 133 passed.

## BugFix 2048x2048 « Mémoire GPU insuffisante » (2026-12-10)

- BugFix (2026-12-10) : a 2048x2048, message « Mémoire GPU insuffisante » alors que le moniteur affiche la VRAM pas pleine (signale par l'utilisateur). Cause racine confirmee par sonde (-I, reglages reels du config.json, 2048x2048, 4 steps, etat GPU reel) : l'OOM survient au DECODAGE VAE non tile (`autoencoder_kl_qwenimage21.py`, `F.normalize` en fp32 : « Tried to allocate 4.50 GiB ») par-dessus ~24 Go deja alloues par le processus (pic de denbruit 16k tokens, `max_memory_allocated` 25,6 Go) ; le moniteur n'affiche que l'allocation stable de l'offload sequentiel (~6,6 Go) echantillonnee toutes les 2 s : les pics transitoires (~+19 Go) et les autres processus GPU (LLM Ollama ~22 Go, desktop) lui sont invisibles, d'ou la contradiction apparente. Instruction utilisateur : « il faut que tu sortes de la memoire sinon ça n'ira pas ». Correctif : (1) `llm_local.liberer_memoire(url)` : decharge de la VRAM les modeles qu'Ollama garde charges (GET /api/ps puis POST /api/generate `keep_alive=0` par modele), best effort (serveur absent ou API inconnue type LM Studio -> 0, ne leve JAMAIS) ; (2) `ui._liberer_vram_llm(reglages)` appele en debut de chaque travail dans `_thread_generation` ET `_thread_file` (aucun appelant sans protection), statut « LLM local déchargé de la VRAM (n) » si descharge ; (3) `_gerer_erreur`/MemoireSaturee : traceback complet (avec le message brut de torch et les chiffres réels) journalise dans erreurs.log au lieu d'etre avale, detail affiche dans l'avertissement, conseil perime « passe l'offload en sequentiel » retire (l'utilisateur l'avait deja) au profit de « fermez les apps GPU / baissez la resolution / activez le tuilage VAE ». Tests : 3 nouveaux RED->GREEN (decharge par modele + corps keep_alive=0 verifie, serveur sans /api/ps -> 0, port mort -> 0), suite `pytest -q` -> 149 passed ; py_compile OK.
- BugFix Ruling : decharger TOUS les modeles charges d'Ollama (pas seulement celui du prompteur de l'app) -- c'est la seule facon de liberer les ~22 Go ; un autre outil (ou la session assistant) utilisant Ollama en parallele verra son modele recharger automatiquement au prochain appel -- cout si faux : une attente de rechargement (quelques secondes) pour tout utilisateur concurrent d'Ollama.
- BugFix Ruling : le tuilage VAE reste au reglage utilisateur (false) et pas de `empty_cache`/`expandable_segments` -- la sonde montre que le denbruit passe avec ~23 Go libres ; si un OOM au décodage recurait par fragmentation, le levier suivant est `vram_tiling=true` (deja une option de l'interface) ou PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -- cout si faux : une allocation unique de 4,5 Go peut encore echouer alors que la VRAM parait libre.
- BugFix (2026-12-10, itération 2) : l'OOM au décodage 2048x2048 recurait malgré le déchargement d'Ollama de l'itération 1 (trace utilisateur : `F.normalize` fp32 « Tried to allocate 4.50 GiB », 29,27 Go autorisés -- plafond `set_per_process_memory_fraction(vram_max=0.92)` --, 23,89 Go alloués par le processus, 1,50 Go réservé ; l'allocation contiguë unique échoue malgré les 4,73 Go « libres » au moment de l'erreur, `vram_tiling=false` gardant le décodage entier d'un bloc). C'est exactement le scénario prédit par le Ruling ci-dessus. Correctif : `moteur._appeler_avec_repli(kw)` aux DEUX points d'appel du pipeline (boucle seed_par_image et appel mono) : au `torch.cuda.OutOfMemoryError`, on sort du bloc except (l'exception et sa traceback, qui retiennent les tenseurs du décodage échoué, sont détruites), `torch.cuda.empty_cache()`, le `torch.Generator` est recréé sur `initial_seed()` (contrat D5 : la seed gravée reproduit toujours l'image), `vae.enable_tiling()`, puis UNE nouvelle tentative ; un second OOM remonte `MemoireSaturee` comme avant. Tests : 3 nouveaux RED->GREEN (repli mono : 2 appels, `tiling` activé, seeds [1234,1234] ; seed_par_image : seeds [7,8] préservées, générateurs initial_seed [7,7,8] ; OOM persistant : `MemoireSaturee` après exactement 2 appels), suite `pytest -q` -> 152 passed ; py_compile OK.
- Vérification réelle (2026-12-10) : sonde jetable (-I, vrais réglages config.json, 2048x2048, 4 steps, seed 4242 ; la sonde décharge elle-même Ollama par l'API `keep_alive=0` -- « sortir de la mémoire » -- après 150 s d'attente pour ne pas couper le tour en cours) : 32,50 Go libres après déchargement, chargement 64,3 s (bf16 : la quantisation native est indisponible avec le LoRA turbo actif, repli « déquantification bf16 » annoncé par le moteur), premier appel : 4 steps (~22 s) puis OOM au décodage -> « [moteur] OOM pendant la génération : repli (tiling VAE + libération des réserves CUDA), nouvelle tentative » -> second appel (~18 s de steps + décodage tuilé) -> « generation OK en 62,3 s : 1 image(s), seeds [4242] », `vae.use_tiling=True`, mémoire finale 6,48 Go alloués (offload séquentiel). Seule erreur de la sonde : sa propre sauvegarde JPEG d'une image RGBA (KeyError 'RGBA') -- l'app enregistre en PNG (ui._sauver_images : « RGBA préservé »), chemin réel non affecté.
- BugFix Ruling : le repli retente l'appel ENTIER du pipeline au lieu de reprendre au décodage -- le débruitage est rejoué à l'identique (graine réinitialisée sur `initial_seed()`) donc l'image est celle que le premier appel aurait produite, et c'est le seul point de reprise possible sans découper le `__call__` de diffusers ; le tuilage activé par le repli reste actif sur le pipeline vivant jusqu'au rechargement (coutures supprimées par le VAE texture-fix déjà réglé de l'utilisateur, cf. commentaire vae_modele dans configuration.py) -- cout si faux : ~2x le temps de débruitage sur la première génération 2048x2048 après rechargement (mesuré : 22 s + 18 s pour 4 steps) ; si ce double débruitage dérange : `vram_tiling=true` dès le départ ou PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

## Feature : scheduler « heun » (haute fidélité) + réglages FlowMatch du cahier des charges (2026-12-10)

- Feature (2026-12-10) : demande utilisateur (« ajoute les schedulers manquants et implante ces réglages ») sur les schedulers FlowMatch de Qwen-Image-2.1. Constat initial (vérifié sur diffusers 0.43.0 installe) : la quasi-totalite du cahier des charges existait deja -- « euler » (scheduler officiel, décalage dynamique exponentiel adapte a la resolution via mu/base_shift 0.5/max_shift 0.9, « indispensable en 2K »), « euler_stochastique » (stochastic_sampling=True, rendu organique anti peau plastique), curseur shift 0-12 (0 = automatique ; shift eleve ~3.0 = structure globale, bas ~1.0 = micro-details). SEUL manquant : FlowMatchHeunDiscreteScheduler (ordre 2, deux passes modele par etape, meilleurs textures fines/mains, temps ~2x). Blocage verifie : la classe native n'accepte que `set_timesteps(steps, device)` alors que `QwenImage21Pipeline` passe `sigmas=` et `mu=` (retrieve_timesteps leve ValueError) -> sous-classe paresseuse `moteur._classe_heun()` : refait le calendrier natif (grille sigma, `repeat_interleave(2)` des sigmas -> 2N-1 callbacks) avec le meme decalage exponentiel que l'Euler officiel (`exp(mu)/(exp(mu)+(1/sig-1))`) quand use_dynamic_shifting=True, sinon decalage constant config.shift (mu ignore) ; `register_to_config` porte base_image_seq_len/max_image_seq_len/base_shift/max_shift du modele (sinon le calcul de mu du pipeline utiliserait ses defs diffusers 4096/1.15 : courbe fausse en 2K, mu ~1,31 vs ~3,23 a seq 16384). Nouvelle branche « heun » dans `_construire_scheduler`, whitelist valider() et `SCHEDULEURS` UI alignees, preset « Haute Fidelite (heun) » (1:1, 30 steps, cfg 1.0, shift 0) ajoute. Progressation : `_callback_pas` borne a `min(i+1, steps)` -- Heun declanche plus de callbacks que d'etapes (barre > 100 %, « etape 55/40 »). Tests : 2 nouveaux RED->GREEN (heun : ordre 2, config officielle portee, set_timesteps(sigmas,mu) compatible, timesteps 2N-1 decroissants, mu>0 repousse la courbe, step() unique OK, shift manuel 3.0 constant ; clamp de progression), suite `pytest -q` -> 154 passed ; py_compile OK.
- Feature Ruling : la sous-classe reproduit le calendrier Heun natif sans shift_terminal -- diffusers ne l'implemente pas pour Heun (Euler officiel : 0.02 dans la config du modele) ; cout si faux : sigma terminal legerement different d'Euler a steps egaux ; voie de upgrade : etendre `_HeunQwen.set_timesteps` si une recette Heun officielle documentee apparait.
- Feature Ruling : pas de support du modele Turbo (8 steps, shift 3.0 recommande par le cahier des charges) -- absent de l'app (modeles/ = Qwen-Image-2.1 plein) ; le curseur shift manuel (0-12) couvre deja shift 3.0 en decalage constant pour tout modele -- cout si faux : rien tant que le Turbo n'est pas charge ; le preset « Haute Fidelite (heun) » reste a ajuster si le Turbo arrive.

## BugFix : double génération en 2048 + coutures verticales en tiling (2026-12-10)

- BugFix (2026-12-10) : demandes utilisateur -- (1) « en 2048 la génération se fait toujours deux fois, la deuxième passe en décodage VAE tiling » ; (2) « en tiling il y a des traces verticales ». Cause racine : le tiling n'était réglé qu'AU CHARGEMENT (bloc vram_tiling dans charger(), inerte pour l'utilisateur : case décochée ou offload « cpu ») -- le décodage 2K partait donc SANS tuiles, OOMait (déjà documenté plus haut : F.normalize fp32, 4,5 Go), et le repli de _appeler_avec_repli rejouait TOUT le pipeline en tiling aux parametres DEFAUT de diffusers (256 px, pas 192 px => 64 px de recouvrement seulement, coutures visibles). Correctif : nouvelle methode `moteur._regler_tiling_vae(kw)`, source unique appelee par `_appeler_avec_repli` AVANT chaque appel pipeline -- haute résolution (>= `SEUIL_HAUTE_RES_PX` = 2 000 000 px, sépare les formats 2K ~4,2 MP des variantes « (1024) » ~1,05 MP, tous formats couverts : 2048x2048, 2400x1792, 1792x2400, 2528x1696, 1696x2528, 2752x1536, 1536x2752) => tiling FORCÉ en une seule passe avec `TUILE_ANTI_COUTURE_PX` 512 / `PAS_ANTI_COUTURE_PX` 256 (recouvrement 256 px au lieu de 64, mélange linéaire sur la moitié de la tuile ; multiples de 16 = compression spatiale du VAE Qwen-Image 2.1 ; recommandé par la communauté pour >= 16 Go de VRAM, la 5090 en a 32) ; sinon le comportement existant (vram_tiling honoré hors offload « cpu », sinon `vae.use_tiling = False` -- pas de disable_tiling() dans diffusers). Le bloc tiling de charger() est supprimé (plus que du pointing vers la nouvelle methode) ; le VAE étant deja chargé en bf16 (cf. _charger_vae_alternatif / kw_pipe), le conseil « bf16 pas fp16 » etat deja satisfait. Le repli OOM reste en filet de sécurité (parametres conservés : enable_tiling() sans argument preserve les reglages par le motif `or` de diffusers). Tests : FauxVAE étendu (parametres enregistres, use_tiling), `test_tiling_desactive_en_offload_cpu` réecrit au niveau génération (3 cas : offload cpu, sequentiel + case cochée, sequentiel + case décochée), nouveau `test_tuiles_forcees_anti_coutures_en_haute_res` (3 formats 2K, 1 seul appel pipeline, parametres (512,512,256,256)) ; les 3 tests du repli OOM existants passent inchangés. Suite `pytest -q` -> 155 passed ; py_compile OK.
- BugFix Ruling : la case « Tiling VRAM » de l'interface ne s'applique plus qu'aux resolutions basse -- en 2K le tiling est force quoi qu'il arrive -- ; cout si faux : un utilisateur qui DESIRE le décodage entier en 2K (tres rare, c'est lui qui OOM) n'a plus ce choix ; voie de upgrade : rendre SEUIL_HAUTE_RES_PX réglable si un jour la VRAM le permet.
- BugFix Ruling : pas de logique de tuiles plus petites dans le repli OOM (YAGNI) -- une tuile 512 px = 1/16 des pixels du décodage entier qui a OOMé, les 256 px par défaut sont déjà prouvés sur ce materiel ; si un OOM recurait avec 512 px, MemoireSaturee invite deja a baisser la resolution -- cout si faux : un second repli impossible en 2K si la VRAM est saturee par autre chose.

## BugFix : progression fausse en UI ET console en 2048 (2026-12-10)

- BugFix (2026-12-10) : signale par l'utilisateur -- « l'affichage des etapes n'est pas bon ni dans l'ui ni dans la console lorsque j'ai genere une image en 2048 ». Cause racine etablie par sonde jetable (rejeu reel des schedulers via `_construire_scheduler` + `set_timesteps`, supprimee apres coup) : avec le scheduler « heun » (ordre 2), le pipeline visite 2N-1 timesteps pour N steps ; (1) UI : `_callback_pas` bornait la progression a `min(i+1, steps)` (clamp ajoute pour eviter « etape 55/40 ») -> la barre atteignait 100 % a MI-PARCOURS (etape N/N a l'evaluation N de 2N-1) puis figeait pendant la 2e passe ; (2) console : le tqdm de diffusers (cree par le pipeline, jamais desactive par l'app) coexistait avec la barre de l'app et divergeait -- total 2N-1 + regle de mise a jour d'ordre 2 => plafonne a ~53 %. Les schedulers euler (euler, euler_stochastique, euler_animate, beta, ordre 1) etaient corrects (timesteps == N) : le constat porte sur heun, le seul ou les deux affichage divergent (les 2 crashes `_HeunQwen.set_timesteps` de erreurs.log a 14:41/14:47 etaient deja corrigés a 15:31). Correctifs : (1) `moteur._callback_pas` utilise le TOTAL REEL d'iterations `len(pipe.scheduler.timesteps)` (le pipeline appelle `set_timesteps` avant la boucle, donc la valeur est celle que le scheduler parcours vraiment), repli sur `steps` si le scheduler n'est pas joignable ; (2) `moteur.charger()` desactive le tqdm console via `pipe.set_progress_bar_config(disable=True)` (l'app a sa propre barre `ui.barre_generation`). Le doubl `FakePipeline` (conftest) rappelle desormais `set_timesteps(steps, mu=1.3)` avant sa boucle de callbacks, comme le vrai pipeline : sans cela le scheduler reel reconstruit par `_construire_scheduler` gardait ses timesteps perimes du constructeur (1000 entrees) comme total -- detecte par `test_generer_seed_par_image_produit_des_seeds_consecutives` (progression globale 6 -> 3000) ; `FauxScheduler` n'ayant pas `set_timesteps`, les autres tests sont inchanges. Tests : 2 nouveaux RED->GREEN (`test_callback_pas_total_reel_ordre_2` : 2N-1 timesteps -> dernier point (2N-1, 2N-1), mi-parcours (N, 2N-1) ; `test_charger_desactive_le_tqdm_console`) ; suite `pytest -q` -> 157 passed ; py_compile OK.
- BugFix Ruling : le tqdm console est DESACTIVE plutot que corrige -- la regle de mise a jour d'ordre 2 de diffusers plafonne structurellement sa barre sous 100 % pour heun (N mises a jour pour total 2N-1) ; l'app affiche deja sa propre progression (UI + ETA) -- cout si faux : plus de barre de progression dans le terminal pendant la generation (l'UI reste la source de verite).

## Phase 4 : scout T4.0 (2026-12-10)

- T4.0 (2026-12-10) : scout de faisabilite sur les points 1, 4, 5 (perimetre demande par
  l'utilisateur ; points 2 et 3 deja couverts par le travail LoRA). Verdicts consignes dans
  `RECHERCHE.md` §7, lu sur diffusers 0.43.0 INSTALLE (`pipeline_qwenimage21.py`,
  `image_processor.py`, `autoencoder_kl_qwenimage21.py`, `pipeline_utils.py`) et sur
  `accelerate/hooks.py` + `big_modeling.py`, plus configs locales `modeles/*/config.json`
  et mesure en lecture seule sur les 194 PNG existants. (1) RGBA : OUI, la sortie PIL est deja
  RGBA sans aucune option -- VAE 4 canaux en entree/sortie (`in_channels`/`out_channels` 4,
  `z_dim` 64), `do_convert_rgb=False`, `numpy_to_pil` -> mode RGBA, et 189 des 194 PNG sont en
  RGBA (les 5 RVB sont des apercus/vignettes repasses en RVB) ; dans ces 189, alpha minimal
  global 9, aucun pixel a alpha 0, et sur les 52 fichiers a alpha faible aucun ne mentionne
  « rgba » dans son prompt : la variation d'alpha est structurelle, pas commandee par le texte
  -- un fond perfectement transparent reste a etablir par une generation (NON VERIFIE, seul
  point ouvert de T4.1). (2) Apercu intermediaire : OUI, `callback_on_step_end` est
  appele dans la boucle avec `latents` (deja dans le dict rendu par defaut) et l'app passe
  deja un callback (`_callback_pas`) ; la recette est la copie du decodage final (`:840-854`) ;
  pic VRAM identique au decodage final, tuilage deja gere par `_regler_tiling_vae` ; seule
  contrainte reelle sous offload « cpu » : `CpuOffload.pre_forward` decharge le transformer
  (13,25 Go bf16) puis le remonte au pas suivant, soit ~26,5 Go de trafic PCIe PAR apercu,
  temps NON MESURE -- d'ou un apercu tous les N pas. (3) img2img / inpainting : NON, aucun
  `strength` ni masque dans `__call__` et les pipelines « 2505 » du paquet `qwenimage/`
  sont incompatibles (autre VAE, autre encodeur texte, patchify 2x2 vs `patch_size` 1) ; ce
  qui existe est la generation conditionnee par `image=` (voie de T4.3) et, en repli
  theorique, SDEdit via `latents=` + `sigmas=` (NON VERIFIE). Aucun fichier de code modifie
  (role scout : `RECHERCHE.md` uniquement) ; aucune gate de test lancee.
- T4.0 Ruling : la section est numérotee §7 et l'ancienne section « Sources » passe en §8
  -- `PLAN_AGENT.md:162` demande « RECHERCHE.md §7 (nouveau) », et la numerotation des
  sections intermediaires existantes (6bis, 6ter, 6quater) ne couvrait plus ce cas --
  cout si faux : aucune reference croisee vers « §7 Sources » n'existait dans le depot.
- T4.0 Ruling : pas de mesure du cout d'un aperçu sur GPU pendant le scout -- regle 4 de
  `PLAN_AGENT.md` (pas de generation pendant le developpement) et le modele n'est pas charge
  a des fins de sonde -- cout si faux : le temps reel par apercu (descente + remontee du
  transformer) reste inconnu ; a mesurer par `torch.cuda.synchronize` a la premiere
  implementation de T4.4, et l'espacement N pas est le levier si ca coute trop.

## Phase 4 : T4.1 mode transparence RGBA (2026-12-10)

- T4.1 (2026-12-10) : role I (implementation), `configuration.py` + `moteur.py` + `ui.py`.
  Deux cles booléennes `fond_transparent` / `exporter_masque_alpha` (defaut False, validation
  `isinstance(v, bool)` comme `seed_par_image`, donc survivent a un aller-retour config.json) ;
  deux cases dans l'onglet Paramètres (« Image à fond transparent (préambule RGBA) »,
  « Exporter le masque alpha (PNG noir et blanc) »), lues par `_collecter_reglages` et remises
  par `_appliquer_reglages` ; le préambule officiel `"This is an RGBA image with transparency. "`
  est préfixe dans `moteur.PREAMBLE_RGBA` -> `moteur._generer` (le seul point de passage des
  trois threads de generation), donc JAMAIS ecrit dans le prompt grave en config.json ni dans
  le JSON d'acompagnement du PNG, et sans doublon quand le style LLM « rgba (transparence) »
  (`llm_local.py`) l'a deja ajoute ; export PNG RGBA GARANTI dans
  `ui.Application._sauver_images` (conversion `if image.mode != "RGBA"` : le pipeline 2.1 rend
  deja du RGBA -- VAE 4 canaux, `RECHERCHE.md` §7.1 -- mais une image repassée en RVB ailleurs
  ne doit jamais produire un PNG sans canal alpha) ; a cote, si l'option est active, le canal
  alpha seul via `image.getchannel("A").save(..._alpha.png)` (mode « L », verifie) -- le masque
  n'est ni renvoye ni indexe dans l'historique ; apercu : bouton « Fond : damier / sombre /
  clair » (`_changer_fond_apercu`) qui recomposite l'apercu courant depuis la copie
  redimensionnee memorisee (`_derniere_apercu`, remise a None quand l'apercu est efface), fond
  par defaut `sombre` = comportement d'origine, `ui._fond_apercu` dessinant le damier par deux
  etires NEAREST d'un motif 2x2 (un seul etirage laisse le motif a l'echelle du pixel ; verifie
  en sonde PIL) ; un choix inconnu retombe sur `sombre`. Aucune modification de
  `doit_recharger` (le préambule est un reglage de prompt, pas de modele). Tests : 3 nouveaux
  (`test_cles_t41_transparence`, `test_fond_transparent_prefixe_le_preamble_rgba`,
  `test_sauver_images_ecrit_toujours_du_rgba_et_le_masque_alpha`,
  `test_fond_apercu_damier_sombre_clair`) ; gate : `py_compile` OK, `pytest -q` -> 165 passed.
- T4.1 Ruling : le préambule est implemente mais son effet sur l'alpha reste **NON VERIFIE** --
  le scout T4.0 (`RECHERCHE.md` §7.1 point 1) a mesure que la variation d'alpha est structurelle
  et qu'aucun des 52 fichiers a alpha faible ne mentionnait « rgba » dans son prompt ; une vraie
  generation avec/sans serait nécessaire pour trancher, exclue par la regle 4 de `PLAN_AGENT.md`
  (pas de generation pendant le developpement) -- statut consigne dans le commentaire de
  `moteur.PREAMBLE_RGBA` -- cout si faux : la case peut ne rien changer au detourage reel, et
  l'utilisateur n'aura aucun indice tant qu'une generation n'a pas eu lieu.
- T4.1 Ruling : pas de preset « Transparence RGBA » -- le commentaire de `PRESETS_DEFAUT`
  (`configuration.py:240-241`) l'annoncait, mais un preset ne porte que les 9 cles de
  `_CLES_PRESET` (resolution, steps, cfg, scheduler, shift, vae, offload, suffixe, negatif) et
  `fond_transparent` n'en fait pas partie : l'ajouter imposerait d'elargir le contrat des presets
  pour un seul usage -- cout si faux : le commentaire annonce une fonctionnalite absente, a
  supprimer ou a honorer des qu'un preset aura besoin de cles hors `_CLES_PRESET`.

## Plan chronologique : BLOC A, etapes 1-4 (2026-12-11)

- E1 (2026-12-11) : etape 1 (depot git) realisee par reconciliation, pas un `git init`
  frais : le dossier etait deja pousse sur GitHub
  (`https://github.com/lololerigolo60/qwen-image-generator`, commit initial `efd54aa` =
  snapshot incomplet mais meilleur `.gitignore`), alors que le dossier local est la verite
  complete (il manquait cote depot 5 docs : CHANGELOG.md, RECHERCHE.md,
  PLAN_CHRONOLOGIQUE.md, readme.txt, styles_en.txt). Reconciliation choisie par
  l'utilisateur (« mettre a jour ») : `git init -b main`, `git remote add origin`,
  `git fetch`, `git update-ref refs/heads/main origin/main`, `git reset` (mixte : conserve
  l'arbre de travail, index reconstruit depuis HEAD) -> mise en scene propre et revoyable ;
  puis commit de l'etat local complet par-dessus `efd54aa` (historique preserve, commit fils
  `3887dd1`), pousse en fast-forward `efd54aa..3887dd1`. `.gitignore` final = base distante
  + 3 ajouts (`erreurs.log.1`, `*.bak`, section `.claude/` qui ignore `generat_image.zip`
  et `settings.local.json`). Aucun `ui.py.bak` present (rien a supprimer). Aucun .py touche
  par cette etape (la gate commune est en E3).
- E1 Ruling : `user.name`/`user.email` etaient vides ; identite locale alignee sur l'auteur
  du commit initial lu depuis `origin/main`
  (`lololerigolo60 <lololerigolo60@users.noreply.github.com>`, pas devinee) -- cout si faux :
  aucun, c'est l'auteur reel du depot.
- E1 Ruling : `.claude/` ajoute au `.gitignore` (etat local Claude Code : sauvegarde zip +
  `settings.local.json`, specifique a la machine) -- cout si faux : ces fichiers restent hors
  depot (souhaite) ; s'il faut un jour versionner un `.claude/`, retirer la regle.
- E2 (2026-12-11) : etape 2 (retrouver les tests) : le dossier `tests/` (14 fichiers) etait
  deja dans le depot des le commit initial `efd54aa` (le zip etait incomplet, pas le depot),
  donc rien a remettre. `pytest -q` sous le venv -> 165 passed en 61 s, ce qui correspond au
  chiffre annonce par le CHANGELOG : baseline de depart confirmee a 165.
- E3 (2026-12-11) : etape 3 (correctif `ui.py`, bloc duplique deja supprime dans le `ui.py`
  fourni) verifiee par la gate. Gate : `py_compile` OK (exit 0, venv 3.12.10) ; `pyflakes` ->
  aucune « redefinition of unused » (donc plus de bloc duplique de premier niveau dans `ui.py`,
  correctif confirme) ; `pytest -q` -> 165 passed.
- E3 Ruling : `pyflakes` n'est pas installe dans le venv (3.12.10 ; `requirements-dev.txt`
  ne declare que `pytest==9.2.0`). La gate du plan ecrit `python -m pyflakes` et `python` nu
  = python systeme 3.11.9, qui possede pyflakes 4.1.0 : la sous-etape pyflakes est donc
  lancee avec le python systeme (analyse statique, agnostique de la version ; `py_compile` et
  `pytest` restent sous venv 3.12). Ne pas ajouter pyflakes au venv ni a `requirements-dev.txt`
  pour l'instant -- cout si faux : aucun pour la gate (pyflakes est statique) ; a revisiter si
  un test exige pyflakes sous 3.12.
- E3 note : `pyflakes` remonte 2 « imported but unused » preexistants dans `moteur.py`
  (`json` a la ligne 974, `torch` a la ligne 1303) : ce ne sont pas des « redefinition », donc
  la gate (qui n'interdit que les redefinitions) est verte. Imports locaux dans des fonctions,
  hors perimetre des etapes 1-3, laisses tels quels (regle chirurgicale de CLAUDE.md :
  signaler, ne pas supprimer) ; a nettoyer dans une etape dediee le cas echeant.
- E4 (2026-12-11) : etape 4 (relancer l'appli, vider `erreurs.log`, generer une image
  1024) realisee par l'utilisateur -- frontiere manuelle (appli GUI + vraie generation
  GPU), pas faisable en tete. Resultat VERIFIE cote fichiers : `erreurs.log` = 0 octet
  (baseline d'erreurs propre), et une image generee le 2026-12-11 a 18:14
  (`sortie_images/2026-12-11_308830503_Ultra-real.png` + .json + vignette + `index.jsonl`
  a jour) ; aucune erreur. Donc rien a garder comme nouvelle reference. C'est la SEULE
  vraie generation du plan (exception « avant toute modification » de BLOC A ; la regle
  permanente n.1 interdit la generation pendant le dev). Aucun .py touche : la gate code
  reste celle de E3 (165 passed). Pas de point NON VERIFIE (c'est la generation reelle
  qui a verifie l'appli, pas l'inverse).

## Plan chronologique : BLOC B, etapes 5-8 (2026-12-11)

- E5 (2026-12-11) : etape 5 (test anti-doublons) -- nouveau fichier `tests/test_structure.py`
  (stdlib seule, sans GPU ni UI). Parse chaque .py racine en AST (enfants directs du corps
  du module) et echoue si une fonction/classe de premier niveau y est definie deux fois.
  Deux tests : (1) `test_fichiers_racine_sans_bloc_duplique` balaie les 10 .py racine (passe
  maintenant) ; (2) `test_la_detection_attrape_un_bloc_recolle` prouve que la detection n'est
  pas un faux vert : une fonction + une classe recopies au premier niveau sont signalees,
  les definitions imbriquees ne le sont pas. Critere du plan satisfait : passe maintenant,
  echouerait si on recollait un bloc.
  Choix non evidents : le detecteur ne regarde que le premier niveau (pas `ast.walk`) car
  les fichiers racine contiennent des helpers imbriques qui peuvent porter le meme nom (sinon
  faux positifs) -- le test synthetique garde ce cas ; la racine est resolue via `__file__`
  (parent de tests/) et non le cwd/sys.path, donc le test est robuste ou que pytest soit
  lance. `AsyncFunctionDef` inclus (un `async def` duplique est un doublon).
  Gate : py_compile OK ; pyflakes aucune « redefinition of unused » (les 2 « imported but
  unused » preexistants moteur.py:974 json / :1303 torch sont inchanges, cf. E3) ; pytest
  167 passed (165 + 2 nouveaux). Pas de point NON VERIFIE (test statique pur).
- E6 (2026-12-11) : etape 6 (test de coherence des reglages) -- `tests/test_configuration.py`
  enrichi d'un test parametre (`import pytest` + `@pytest.mark.parametrize`) sur TOUTES
  les cles de DEFAUTS (31 cles). Trois assertions uniformes par cle : (1) le defaut est
  applique quand la cle est absente (valider({})), (2) un validateur traite la cle -- None,
  mauvais type pour tous les types utilises (str, int, float, bool, list), retombe sur le
  defaut, (3) la valeur validee survit a un aller-retour sauver -> charger (tmp_path, jamais
  le vrai config.json). Choix non evidents : ajout dans test_configuration.py (pas de nouveau
  fichier) ; les tests existants ne couvraient que des cles historiques -- 8 cles
  (seed_par_image, lora_modeles, lora_force, liberer_inactif_min, encodeur_fp8_natif,
  vram_max, fond_transparent, exporter_masque_alpha) n'avaient aucun test d'aller-retour,
  desormais couvertes. Largeur/hauteur (cles derivees par _finaliser, pas des reglages
  utilisateur) volontairement hors test. Gate : py_compile OK ; pyflakes aucune
  « redefinition of unused » (les 2 « imported but unused » preexistants moteur.py:974 json /
  :1303 torch sont inchanges, cf. E3/E5) ; pytest 198 passed (167 + 31 cas parametres).
  Pas de point NON VERIFIE (test statique pur).
- E7 (2026-12-11) : etape 7 (diagnostic copiable) -- bouton « Copier le diagnostic » en fin
  d'onglet Parametres (`ui.py`) : versions python/torch/diffusers/transformers, GPU et VRAM,
  reglages SANS le prompt, 30 dernieres lignes d'`erreurs.log`. Trois fonctions module
  (`_versions_installees`, `_info_gpu`, `_texte_diagnostic`) + handler `_copier_diagnostic`
  qui reutilise `_collecter_reglages` et `moteur.memoire()` ; `_texte_diagnostic` est pur
  (aucun import lourd, testable sans fenetre Tk). Choix non evidents : `prompt` et
  `prompt_negatif` exclus du bloc reglages (le prompt utilisateur n'a pas sa place dans un
  rapport de bug) ; la rotation d'`erreurs.log` (`_TAILLE_LOG_MAX`) est deja verifiee par
  le test existant `test_ecrire_log_rotue_a_un_megao` (D9) -- pas de double implementation ;
  `_versions_installees`/`_info_gpu` non testes (imports lourds torch/diffusers/transformers,
  le formateur `_texte_diagnostic` est le point de controle). Les API torch utilisees
  (`mem_get_info`, `get_device_name`) sont celles deja rencontrees dans `moteur.memoire()`.
  Gate : py_compile OK ; pyflakes aucune « redefinition of unused » (les 2 « imported but
  unused » preexistants moteur.py:974 json / :1303 torch sont inchanges, cf. E3/E5) ;
  pytest 200 passed (198 + 2 tests du formateur). Pas de point NON VERIFIE (aucune
  generation reelle requise ; le clic presse-papiers est du Tk standard).
- E8a (2026-12-11) : etape 8a (decoupe ui.py, 1er module) -- nouveau module
  `ui_widgets.py` : code DEPLACE VERBATIM depuis ui.py, compare ligne a ligne avec
  `git show HEAD:ui.py` (2 blocs identiques sur les lignes non vides ; seuls ecarts
  avec HEAD : lignes vides normalisees 4 -> 2 a une jonction, hors comparaison) :
  `_demander_texte`, favoris (`_APERCU_FAVORI`, `_vue_favori`, `_favori_choisi`),
  `_MenuDeroulant`, bloc boutons image (`_CHEMIN_BOUTON`, `_POLICES_BOUTON`,
  `_police_bouton`, `_teinter`, `_peindre_libelle`, `_images_bouton`, `BoutonImage`),
  fonds d'apercu T4.1 (`FONDS_APERCU`, `_fond_apercu`). Decisions : (1) ui.py
  reexporte les 8 noms (import + `__all__`) -- les tests font `ui.<nom>` ; `__all__`
  car pyflakes 4.1.0 compte les noms listes comme utilises (verifie empiriquement :
  pas de « imported but unused ») ; (2) `_DOSSIER` redifini dans ui_widgets.py (memes
  dossier -> meme valeur) pour eviter un import circulaire ; (3) garde ImportError
  ctk copiee verbatim dans ui_widgets.py ; (4) imports orphelins retires de ui.py
  (`re`, `ImageDraw`, `ImageEnhance`, `ImageFont` -- seuls consommateurs : les blocs
  deplaces) ; `_CHEMIN_BOUTON` pointe toujours vers assets/ a cote du script.
  Suppressions dans ui.py ancrees par contenu (sed), pas par numeros de ligne.
  ui.py : 2854 -> 2617 lignes (critere final de l'etape 8 : < 800, atteinte en 8f).
  Contrainte pour 8b/8e : les tests font `monkeypatch.setattr(ui, "_demander_texte",
  ...)` (test_ui.py:675/706/724) ; les appelants (presets/styles, ui.py:1069/1072/
  1399/1402) sont encore dans ui.py donc le patch fonctionne -- s'ils bougent dans
  8b/8e, il faudra patcher le nouveau module ou passer par un acces d'attribut.
  Gate : py_compile OK ; pyflakes aucune « redefinition of unused » (les 2
  « imported but unused » preexistants moteur.py:974 json / :1303 torch inchanges,
  cf. E3/E5/E7) ; pytest 200 passed. Pas de point NON VERIFIE (deplacement verbatim,
  aucun comportement modifie).

- E8b (2026-12-11) : etape 8b -- zone Prompteur IA extraite dans ui_prompteur.py
  (PrompteurMixin), comportement inchange. Deplace verbatim : la zone de construction
  Prompteur IA + bibliotheque (T3.1/T3.2/T3.3, 65 lignes) devient
  `_construire_zone_prompteur(self, s)`, appelee par `_construire_interface` ; les 17
  methodes LLM/bibliotheque (banniere T3.1 jusqu'a la banniere T2.1, 322 lignes) vont
  dans `class PrompteurMixin`, mele dans `Application(PrompteurMixin, ctk.CTk)` (MRO).
  Les bannieres suivent la zone deplacee. Seule deviation prevue : `_nouveau_style`
  passe par `ui._demander_texte` (acces d'attribut, `import ui` paresseux dans la
  methode) pour que les tests qui font `monkeypatch.setattr(ui, "_demander_texte", ...)`
  (test_ui.py:675) restent valides ; l'import paresseux evite le piege circulaire
  ui -> ui_prompteur au chargement (contrainte note en E8a). Extraction programmatique
  (script decoupant ui.py par ancres de contenu + assertions), pas de retypage manuel
  -- lecon des 3 erreurs de transcription en 8a. Verification verbatim vs
  `git show HEAD:ui.py` (lignes non vides) : chunk identique (64 lignes) ; methodes
  identiques sauf les 5 lignes de diff de la reecriture `_nouveau_style`. Imports
  `llm_local`/`prompts_lib` laisses dans ui.py (encore utilises : menu serveur LLM,
  corpus de prompts, `_liberer_vram_llm`) : aucun orphelin. ui.py : 2617 -> 2234
  lignes (critere final de l'etape 8 : < 800, atteinte en 8f). Gate : py_compile OK ;
  pyflakes aucune « redefinition of unused » (les 2 « imported but unused »
  preexistants moteur.py:974 json / :1303 torch inchanges, cf. E3/E5/E7) ; pytest 200
  passed. Pas de point NON VERIFIE (deplacement verbatim, aucun comportement modifie).

- E8c (2026-12-11) : file d'attente et dialogue de lot extraits dans
  ui_file.py (FileMixin).
  Deplacement verbatim, aucun comportement modifie : la zone construite
  « T2.1 File d'attente » (24 lignes de _construire_interface) devient la
  methode _construire_zone_file(self, s), appelee par
  _construire_interface ; le bandeau T2.1 + les 7 methodes de gestion +
  le bandeau T2.2 + _importer_lot (216 lignes) et le worker _thread_file
  (72 lignes, « Worker T2.1 » selon son docstring) forment FileMixin,
  melange dans Application(FileMixin, PrompteurMixin, ctk.CTk) (MRO).
  Les bandeaux suivent la zone (memoire de 8b). Decision documentee :
  _thread_file va en 8c et non dans les « threads » de 8f, le module
  file possede ainsi le cycle de vie complet de la file ; les references
  croisees (bouton « Grille XY... » de la ligne de file,
  _collecter_reglages, _statut, _estimer_file, _sauver_images,
  _liberer_vram_llm) restent resolues a l'execution par l'instance.
  Orphelin : « import prompts_lib » retire de ui.py (sa seule
  utilisation etait prompts_lib.depuis_corpus dans _importer_lot,
  verifie par grep) ; file_travaux, filedialog, messagebox et threading
  restent utilises par le code restant (init, parcours fichiers, boites
  de dialogue, threads). Extraction programme (anchors de contenu +
  assertions), verification verbatim contre git show HEAD:ui.py : 295
  lignes non vides (24 chunk + 199 zone + 72 thread) presentes comme
  occurrence contigue unique et inchangee dans ui_file.py ; zero
  reecriture prevue cette fois (aucun appel a _demander_texte dans le
  code deplace). Aucun test modifie : test_ui.py:229 appelle
  ui.Application._traiter_element (reste dans ui.py, orchestration) et
  ses faux SimpleNamespace ne fournissent que des methodes appelees sur
  self. Gate : py_compile OK ; pyflakes sans « redefinition of unused »
  nouvelle (les 2 « imported but unused » preexistants moteur.py :974
  json / :1303 torch, cf. E3/E5/E7) ; pytest 200 passed. ui.py :
  2234 -> 1924 lignes (critere final de l'etape 8 : < 800, atteinte en
  8f). Pas de point NON VERIFIE (deplacement verbatim, aucun
  comportement modifie).

- E8d (2026-12-11) : etape 8d -- galerie, historique et apercu extraits
  dans ui_galerie.py (GalerieMixin), comportement inchange. Deplacement
  verbatim, zero reecriture : le chunk « colonne droite : apercu +
  galerie + historique » (50 lignes de _construire_interface) devient
  _construire_zone_galerie(self), appelee par _construire_interface (pas
  d'argument parent : le chunk construisait deja contre self) ; la region
  complete du bandeau « sauvegarde + apercu + historique » (310 lignes :
  _sauver_images, _terminer_generation, _changer_fond_apercu,
  _afficher_apercu, banniere T1.3 galerie avec ses 8 methodes, banniere
  T1.2 avec _charger_reglages_image / _appliquer_meta /
  _action_historique) part d'un bloc dans la classe. Decision
  documentee : _sauver_images et _terminer_generation suivent la region
  meme s'ils concernent la generation -- la region est contigue et les
  tests les appellent sans liaison (ui.Application._sauver_images(None,
  ...) dans test_ui.py et test_moteur.py), corps sans attribut ; les
  appelants restants (_thread_grille, handlers d'apercu,
  _recharger_fichier, boutons du chunk) se resolvent via la MRO a
  l'execution. Les helpers module _LOT_GALERIE + _lot_suivant et _entier
  + _reglages_depuis_meta suivent leurs uniques appelants (dans le code
  deplace) ; _lot_suivant, _LOT_GALERIE et _reglages_depuis_meta sont
  reexportes par ui.py (import + __all__ complet, cf. 8a) pour les
  tests ui.* ; _entier non reexporte (zero reference externe, verifie
  par grep). Orphelins retires de ui.py : « import json », PngInfo et
  Menu tkinter (seuls usages dans le code deplace, verifie par grep) ;
  datetime, Image, historique, configuration, os, filedialog et
  messagebox restent utilises par le code restant. Code mort mentionne
  sans etre supprime (regle « mentionner, ne pas supprimer ») :
  _TAILLE_APERCU (ui.py) n'a zero reference dans le depot (l'apercu
  passe par winfo, miniatures 112x112 fixes) ; preexistant a 8d.
  Extraction programmee (ancres de contenu + assertions), verification
  verbatim contre git show HEAD:ui.py en DEUX fenetres (adaptee a un
  deplace en zones distinctes) : W1 = blocs lot + entier +
  reglages_depuis_meta (43 lignes non vides), W2 = chunk + region (335
  lignes non vides), chacune presente comme occurrence contigue unique
  et inchangee dans ui_galerie.py. Auto-controle pyflakes :
  « _favori_choisi » avait ete omis par erreur de la __all__ reecrite,
  restaure avant le gate final. Aucun test modifie : les appels sans
  liaison restent valides via la MRO, le test de construction reelle
  (test_pages_onglets...) passe toujours car le chunk est toujours
  appele par _construire_interface. Gate : py_compile OK ; pyflakes
  sans « redefinition of unused » nouvelle (les 2 « imported but
  unused » preexistants moteur.py :974 json / :1303 torch, cf.
  E3/E5/E7) ; pytest 200 passed. ui.py : 1924 -> 1519 lignes
  (critere final de l'etape 8 : < 800, atteinte en 8f). Pas de point
  NON VERIFIE (deplacement verbatim, aucun comportement modifie).

- E8e (2026-12-11) : extraction de l'onglet Parametres, reglages, LoRA
  et presets dans ui_parametres.py (ParametresMixin, etape 8e). Code
  deplace verbatim sauf trois lignes documentees (imports paresseux,
  pattern 8b). Deplace : la region methodes (collecte et sauvetage des
  reglages, seed, modeles custom, LoRA, presets, diagnostic) dans la
  classe ParametresMixin ; les chunks constructeur P1 (offload/inactif/
  fp8/quantization) et P2 (VAE, modeles custom, LoRA, serveur LLM,
  bouton diagnostic) dans _construire_zone_parametres(s_param), appele
  depuis _construire_interface a l'emplacement de P1. Le bloc Scheduler
  (parent s) reste dans ui.py a la place de P2. Changement d'ordre de
  creation : les widgets P1+P2 sont maintenant crees avant le bloc
  Scheduler (auparavant entrelaces) : inoffensif, parents distincts,
  aucune reference croisee a la construction. Les constantes
  VAES_DISPONIBLES et _DELAIS_INACTIF sont deplacees entierement dans
  ui_parametres.py (zero usage restant dans ui.py, zero reference dans
  les tests) ; SCHEDULEURS reste (utilise par le Scheduler). Imports
  paresseux documentes : _copier_diagnostic ajoute « from ui import
  _CHEMIN_LOG, _info_gpu, _texte_diagnostic, _versions_installees »
  (ui.py importe ce module en tete, import circulaire) ;
  _enregistrer_presets_ui appelle ui._demander_texte (le test patche ce
  nom), pattern identique a ui_prompteur.py. ui.py : « filedialog »
  retire de l'import tkinter (orphelin cree par ce deplacement) et
  « import llm_local » retire (son seul usage etait P2 ; l'import
  local reste) ; ligne de classe devenue class Application(ParametresMixin,
  GalerieMixin, FileMixin, PrompteurMixin, ctk.CTk). Tests : une ligne
  modifiee dans test_parcourir_fichier_inscrit_le_fichier_choisi, cible
  du patch ui.filedialog -> ui_parametres.filedialog (meme objet
  partage tkinter.filedialog, l'attribut ui.filedialog n'existe plus).
  Auto-controle verbatim contre git show HEAD:ui.py : W1 = P1 (31
  lignes), W2 = P2 (96 lignes), W3 = region (315 lignes non vides,
  317 avec les 3 reecritures) presentes chacune comme occurrence
  contigue unique et inchangee dans ui_parametres.py, dans l'ordre
  P1 < P2 < region. Gate : py_compile OK ; pyflakes sans « redefinition
  of unused » nouvelle (les 2 « imported but unused » preexistants
  moteur.py :974 json / :1303 torch, cf. E3/E5/E7) ; pytest 200
  passed. ui.py : 1519 -> 1069 lignes (critere final de l'etape 8 :
  < 800, atteinte en 8f). Pas de point NON VERIFIE (deplacement
  verbatim, aucun comportement modifie).

- E8f (2026-12-11) : Etape 8f du plan chronologique, decoupage de ui.py
  suite : l'onglet Generation et les threads de travail sont extraits dans
  ui_generation.py (GenerationMixin). Deplacements verbatim, comportement
  inchange. ui.py : 1068 -> 477 lignes (critere final de l'etape 8 atteint :
  < 800). Deplace verbatim : la construction de l'onglet Generation
  (prompt/negatif, resolution, curseurs, seed, scheduler, tiling, presets,
  barres, boutons, statuts), la region grille T2.5 (_grille_xy,
  _thread_grille) et la region threads/memoire (15 methodes, de
  _demarrer_telechargement a _ouvrir_dossier_sortie, ETA T2.6 comprise).
  Reste dans ui.py, comme le veut le plan (« Application garde
  l'orchestration et la file de messages ») : _statut, _traiter_file,
  _traiter_element, _fin_operation, _etat_boutons, _gerer_erreur,
  _fenetre_traceback, _fermer, et les helpers reutilises (SCHEDULEURS,
  _triton_disponible, _importer_torch, _ecrire_log, diagnostics).

  Le nouveau _construire_zone_generation(s) appelle les sous-zones
  Prompteur et File a leur place d'origine (commentaires + appels
  verbatim de _construire_zone_prompteur(s) puis _construire_zone_file(s)
  au milieu des chunks de construction), ce qui preserve l'ordre exact de
  creation des widgets dans le frame s. L'appel de la zone Parametres
  (_construire_zone_parametres(s_param)) est deplace APRES l'appel
  Generation dans _construire_interface : inoffensif, frame parent distinct
  (s_param), aucune reference croisee a la construction (memme
  justification que E8e pour P1/P2).

  Imports paresseux documentes (ui.py importe ce module en tete, un import
  en tete serait circulaire) : la builder ajoute « from ui import
  SCHEDULEURS, _triton_disponible » et _rafraichir_memoire ajoute
  « from ui import _importer_torch ». Imports orphelins retires de ui.py
  (creates par ce deplacement) : « import grille », « import historique »
  et « from PIL import Image » (leurs seuls usages etaient dans les
  regions deplacees). Ligne de classe desormais class Application(
  GenerationMixin, ParametresMixin, GalerieMixin, FileMixin,
  PrompteurMixin, ctk.CTk). Docstring du module mise a jour (la phrase
  « Toute la logique d'interface vit dans cette classe Application »
  n'est plus vraie). __all__ inchange (11 noms ; les tests font ui.<nom>).
  Code mort _TAILLE_APERCU touche a rien (preexistant, non supprime).

  Tests : la regression test_attributs_widgets_ne_sont_pas_le_retour_de_pack
  balaie c desormais tous les modules ui*.py (ui.py seul auparavant) ;
  aucune violation nouvelle trouvee.

  Auto-controle verbatim contre git show HEAD:ui.py : W1 = partie 1 du
  builder (lignes 260-331, appel prompteur inclus), W2 = partie 2 du
  builder (lignes 336-456, appel file inclus), W3 = region grille
  (lignes 463-617), W4a/W4b = region threads (lignes 742-986, coupees a
  l'endroit de l'insertion paresseuse dans _rafraichir_memoire) ; chaque
  fenetre apparait une seule fois comme occurrence contigue inchangee
  dans ui_generation.py, dans l'ordre W1 < W2 < W3 < W4a < W4b. Gate :
  py_compile OK ; pyflakes sans « redefinition of unused » nouvelle (les
  2 « imported but unused » preexistants moteur.py :974 json / :1303
  torch, cf. E3/E5/E7) ; pytest 200 passed. Pas de point NON VERIFIE
  (deplacement verbatim, aucun comportement modifie).

- E9 (2026-12-11) : Etape 9 du plan chronologique, verification du decodage
  separe (etape de recherche, aucun code modifie). Lecture du fichier installe
  .venv/Lib/site-packages/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py
  (861 lignes, diffusers 0.43.0 installe, version verifiee via importlib.metadata).
  Constats notes dans RECHERCHE.md §9 : (1) output_type="latent" EXISTE
  (signature :528, docstring :577-578 « pil »/« np »/« pt »/« latent », branche
  :837-838) : les latents bruts paquetes (B, 1, L, C) sont retournes tels quels,
  sans de-paquetage ni denormalisation ni vae.decode ; (2) de-normalisation
  avant vae.decode (:840-853) : _unpack_latents, cast vae.dtype, puis
  latents * latents_std + latents_mean lus dans vae.config (forme 1, z_dim, 1, 1,
  1), inverse exact de (x - mean) / std de l'encodage (:448), puis
  vae.decode(...)[0][:, :, 0] (tranche Premiere image, tenseur 5D) et
  postprocess. Le pipeline n'appelle jamais de tiling dans cette region.
  Consequences pour l'etape 10 notees §9.3. Gate : py_compile OK ; pyflakes
  sans « redefinition of unused » nouvelle (les 2 « imported but unused »
  preexistants moteur.py :974 json / :1303 torch, cf. E3/E5/E7) ; pytest 200
  passed. Pas de point NON VERIFIE (tout lu dans le code installe).

- E10 (2026-12-11) : OOM sans refaire les steps (etape 10).

  Le moteur appelle desormais le pipeline en LATENTS (output_type="latent",
  etait "pil") et decode a part dans la nouvelle methode _decoder_latents,
  qui reproduit exactement le decodage du pipeline installe (diffusers
  0.43.0, RECHERCHE §9.2) : unpack (_unpack_latents installe :421-426),
  dtype, denormalisation (latents_mean/std vus (1, z_dim, 1, 1, 1),
  installe :842-852), vae.decode(...)[0][:, :, 0], postprocess. Les
  latents sont paquetes 3D (B, L, C) ; le doubl FakePipeline rend des
  vrais tenseurs torch.zeros(nb, h*w, 16) avec la formule d'unpack.

  Repli anti-OOM desormais en deux :
  - OOM pendant le denbruitage (appel pipeline) : comportement existant
    conserve dans _appeler_avec_repli (liberation des reserves CUDA, reset
    de la graine sur sa seed initiale contrat D5, enable_tiling, UNE
    nouvelle tentative) ;
  - OOM PENDANT le decodage VAE : nouveau repli dans _decoder_latents
    (liberation des reserves, enable_tiling, re-decodage SEUL une fois).
    Les steps ne sont jamais refaits : le pipeline n'est rappele qu'une
    seule fois. Un second OOM remonte en MemoireSaturee via _generer
    (chemin inchange).

  _appeler_avec_repli rend desormais un SimpleNamespace(images=...) : les
  deux sites d'appel de _generer (lecture de resultat.images) restent
  identiques. L'import local torch de _appeler_avec_repli est retire
  (torch est deja importe au niveau module, moteur.py:16).

  Tests : conftest FakePipeline rend des latents + nouvelle classe
  FauxVAEComplet (decode identite, compteur decode_attempts, config
  mean 0/std 1) ; marqueur _Defaut pour preserver le scenario « pipeline
  sans VAE » des tests du garde-fou D4 (vae=None explicite ne declenche
  plus le VAE par defaut). test_moteur : FauxVAE repose desormais sur
  FauxVAEComplet (ne garde que le trace params_tuiles) ; nouveau test
  test_generer_oom_au_decodage_ne_refait_pas_les_steps, vu ROUGE avant
  l'implementation (OOM au premier decodage -> pipeline appele UNE seule
  fois, decode_attempts == 2, tiling active, output_type="latent").
  Gate : py_compile 0, pyflakes (2 avis preexistants), pytest 201 passed.

  NON VERIFIE tant qu'une vraie image n'a pas ete comparee a l'ancien
  chemin : generation reelle, OOM de decodage et rendu cote a cote
  restent a observer sur GPU.

- E11 (2026-12-11) : verification d'offload au decodage, aucun changement de code (etape 11).
  Verifie sur le code installe (accelerate 1.16.0 + diffusers 0.43.0) que le
  transformer quitte bien le GPU avant le VAE en offload « cpu » : double garantie -
  (a) le hook en chaine "text_encoder->transformer->vae" (pipeline_qwenimage21.py:183)
  decharge le modele precedent au pre_forward du VAE (accelerate hooks.py:745-753),
  (b) depuis l'etape 10 le decodage a lieu APRES que le pipeline ait rendu les
  latents, or maybe_free_model_hooks (pipeline :856 -> pipeline_utils.py:1271) remet
  tous les composants sur CPU (:1211). La condition « si ce n'est pas le cas » du plan
  n'est pas remplie : pas de dechargement explicite a ajouter. Details et modes
  « sequentiel » / « aucun » dans RECHERCHE.md §10. Observation (non supprimee) : le
  vae.to(cuda) explicite apres chargement (moteur.py:1286-1291) ne survit qu'a la
  premiere generation - maybe_free_model_hooks le remet ensuite sur CPU. NON VERIFIE :
  la mesure des 23,9 Gio alloues au decodage (log d'origine) suppose une vraie
  generation sur GPU pour etre reconfirmee ; la verification faite porte sur le code.

- E12 (2026-12-11) : estimation de VRAM et alerte avant generation (etape 12).
  moteur : nouvelles fonctions estimation_vram_gib (pic de poids selon le mode
  d'offload - « aucun » = somme des poids, sinon plus gros composant seul -
  plus pic proportionnel aux pixels, K_PAR_MPX = 7,0 Gio/Mpx ESTIME d'apres
  l'OOM de decodage 2048² consigne), resolution_suggeree (plus grande
  RESOLUTIONS tenant dans le budget, l'estimation etant monotone en pixels) et
  avertissement_vram (compare a vram_max × VRAM totale du GPU via
  torch.cuda.get_device_properties(...).total_memory, API verifiee sur le
  torch installe ; None sans CUDA ou si l'estimation tient dans le budget).
  ui_generation._demarrer_generation alerte apres les validations
  prompt/modele : askyesno proposant de passer a la resolution conseillee,
  sinon avertissement simple ; la generation n'est jamais bloquee (le repli
  tiling de l'etape 10 couvre le depassement). La grille n'est pas cablee
  (decision notee RECHERCHE.md §11.3). Fondements et limites (lot multi-
  images non modelise) dans RECHERCHE.md §11. Quatre tests nouveaux (pics de
  poids par mode, monotonie + depassement 2048², resolution suggeree,
  avertissement avec faux CUDA) vus ROUGE puis VERT ; gate : 205 passed.
  NON VERIFIE : K_PAR_MPX est un calibrage par exces, pas une mesure - a
  reetalonner apres des generations reelles (torch.cuda.max_memory_allocated).

- E13 (2026-12-11) : apercu intermediere pendant la generation (etape 13).
  Nouveau reglage "apercu_tous_n_pas" (defaut 5, 0 = off, slider UI 0-20,
  validation 0-50 ; aller-retour couvert par le test de cohesion parametre
  sur DEFAUTS). Dans _callback_pas (moteur.py), a chaque frontiere logique
  (logique = i * steps // total : mapping correct sous Heun, ou le
  scheduler fait 2N-1 iterations pour N steps ; dedup via un etat de
  fermeture pour ne jamais double-envoyer la meme frontiere), les latents
  de la premiere image du lot sont decodes via _decoder_latents, reductions
  en vignette 256 px (thumbnail) et envoyes a la file UI sous
  ("apercu_etape", image) ; la logique 0 (bruit pur) est sautee et toute
  exception est avallee (l'apercu ne casse jamais la generation). Cote UI :
  canal "apercu_etape" -> nouveau label sous la barre de progression ;
  drapeau _apercu_occupe non bloquant (le thread de generation le pose
  avant file.put, le thread Tk le leve apres affichage : un apercu en
  attente fait sauter les suivants) ; label vide et drapeau remis a zero a
  chaque lancement. Grille et file de travaux non cablees (coherent avec
  RECHERCHE §11.3). Tests vus ROUGE puis VERT (bornage config ; apercu
  Euler / Heun / off sur le moteur) ; gate : 208 passed. Documentation :
  RECHERCHE.md §12. NON VERIFIE : l'effet visuel reel (latence du
  decodage VAE pendant le denbruitage, lisibilite de la vignette)
  necessite une generation reelle sur GPU.

- E14 (2026-12-11) : edition par image de reference (etape 14). Moteur :
  generer accepte images_ref (envoyees au pipeline en `image=`, pipeline
  installe :514) et la taille de sortie = format de la DERNIERE image
  arrondi inferieur au multiple de 32, plancher 32 px (regle identique au
  pipeline, RECHERCHE 7.3/13) ; nouvelle fonction taille_sortie_reference.
  UI : nouvel onglet "Edition" (ui_edition.py) : 1 a 3 images en
  glisser-deposer (tkinterdnd2 0.7.0, ajoute a requirements.txt ;
  tkinterdnd2.TkinterDnD.require greffe tkdnd sur la racine CTk) +
  instruction ; l'instruction devient le prompt (config.json et historique
  coherents, prompt_force re-applique apres les deux collectes) ; les
  references voyagent en 3e argument du thread (hors du dict persiste des
  reglages) ; bouton "Generer (edition)" coupe pendant la generation
  (_etat_boutons). Tests vus ROUGE puis VERT (arrondi au multiple de 32 ;
  passage de image= y compris en seed_par_image ; aucune cle image sans
  reference) ; gate : 210 passed. Documentation : RECHERCHE.md §13.
  NON VERIFIE : l'effet visuel reel d'une generation conditionnee (genere
  reelle sur GPU) et le depot reel de fichiers (OLE2 non simule en test).

- E15 (2026-12-11) : bouton "Variation" (etape 15) : l'image selectionnee
  de la galerie (dernier clic) est ajoutee comme reference dans l'onglet
  Edition (etape 14), qui bascule et attend l'instruction. Libelle
  "Variation (ref. edition)" pour ne pas le confondre avec le bouton
  "Variante (nouvelle seed)" existant ; plafond de 3 references respecte
  (jointure, pas remplacement) ; l'ORIGINAL est recharge depuis le PNG
  (pas la miniature) ; le CTkTabview est garde dans self.onglets (ui.py)
  pour la bascule. Test vu ROUGE puis VERT (plafond, bascule, sans
  selection, image absente) ; gate : 211 passed. Documentation :
  RECHERCHE.md §14. NON VERIFIE : rendu reel du bouton et effet de la
  generation de variation.

- E16 (2026-12-11) : metadonnees des references gravees pour rejouer.
  `_sauver_images` accepte `images_ref=None` et, si des references sont
  presentes, grave la cle " references " (chaine JSON : [{"chemin",
  "empreinte"}]) a la fois dans les chunks tEXt du PNG et dans le .json
  voisin. Chemin = `.filename` de l'objet PIL (pose par Image.open aux deux
  chemins d'ajout) ; empreinte = sha256 des donnees pixels passees au
  moteur (semantique uniforme, sans relecture disque). Le thread de
  generation passe ses images_ref ; la grille et la file de travaux
  (sans references) gardent le defaut None, sortie inchangee. Pas d'UI de
  " rejouer " a cette etape : le plan demande la gravure " pour rejouer ".
  Test vu ROUGE (TypeError) puis VERT ; gate : 212 passed. Documentation :
  RECHERCHE.md §15. NON VERIFIE : generation reelle avec references et
  lecture des tEXt par un viewer PNG.

- E17 (2026-12-11) : comparateur A/B. Nouveau module comparateur.py : deux images dans une fenetre (CTkToplevel + canvas), zoom synchronise par molette (25 a 400 %), curseur de revelation par clic/glisse (borne 5 % des bords), deux modes "cote a cote" et "reveal" (B aligne au pixel sur A). Bouton "Comparateur A/B" dans la galerie : image selectionnee = A, dialogue fichier = B. Tests : 4 (3 comparateur + 1 cablage galerie) ; les tests partagent UNE racine Tk par module car un second Tk() cree apres destruction du premier ne mappe plus ses CTkToplevel sous Windows. NON VERIFIE : ergonomie en interaction reelle (molette/glisse) et tres grandes images.

- E18 (2026-12-11) : planche contact. Nouveau module planche.py : export ZIP (zipfile standard) d'une selection d'historique : PNG originaux, planche.png annotee (reutilise grille.assembler_grille, libelle "seed N | prompt") et manifeste planche.json (fichier, prompt, seed, date). Selection par clic droit galerie ("Inclure / retirer de la planche"), export par le bouton "Planche contact (ZIP)". Fichiers homonymes (sous-dossiers journaliers) renommes deterministement pour rester coherents avec le manifeste. Tests : 4 (3 planche + 1 cablage ui) ; gate : 220 passed. NON VERIFIE : dialogue fichier reel, ergonomie et export de tres nombreuses images.

- E19 (2026-12-11) : etape 19, verification de l'API vision (documentation seule, aucun changement de code). Ollama en service : /api/tags expose des "capabilities" par modele (10 modeles vision sur 20 installes, liste complete dans RECHERCHE.md section 18) ; /api/chat VERIFIE en live avec "images" base64 brut dans le message utilisateur (PNG rouge 64x64 -> llava repond "The image is red.", 54 s au premier appel avec chargement, puis modele decharge via keep_alive=0). LM Studio : port 1234 ferme, format image_url NON VERIFIE (repli OpenAI a tolerer, ruling inchange). Rulings pour l'etape 20 : parametre images optionnel dans discuter(), modele choisi par filtre capabilities. Gate inchangee : 220 passed. NON VERIFIE : autres modeles vision, vraie image, LM Studio. Robustesse test : test_lister_modeles_ignores_le_proxy passe desormais timeout=30 (TimeoutError intermittent en lecture de la reponse sous charge de la suite complete, fichier vert 19/19 isole).

- E20 (2026-12-11) : etape 20, bouton "Decrire" (LLM vision local). llm_local.SYSTEME_DESCRIPTION + decrire_image(image, url=None, ...) : le fichier part en base64 brut (format Ollama VERIFIE en live, RECHERCHE section 18) ; le modele vision est elu mecaniquement depuis /api/tags (capacite "vision", le plus PETIT d'abord - champ size VERIFIE en live : le 1er de la liste peut faire ~33 Go ; jamais de nom code en dur). discuter() gagne images=... ; le repli OpenAI avec images leve une erreur claire (format NON VERIFIE). UI : bouton "Decrire" dans la galerie (image selectionnee obligatoire, precedent etape 15), thread dedie ; le resultat repasse par llm_resultat : apercu avant/apres existant avec "Appliquer" (jamais d'ecrasement direct), VRAM dechargee apres l'appel (finally liberer_memoire, ruling section 18). Tests : 6 doubles _Serveur + 3 UI = 229 passed ; gate : py_compile 0, pyflakes (2 avis preexistants moteur.py). NON VERIFIE : description reelle par un modele vision (forme d'API deja prouvee etape 19) ; flake Tk note au passage (test_comparer_selection, TclError sous charge combinee, non cause par cette etape, gate verte).

- E21 (2026-12-11) : etape 21, noter une image (juge vision local, JSON strict). llm_local.SYSTEME_NOTE + noter_image(image, prompt, url=None, ...) -> {"score": nombre, "remarques": texte} : le juge est un modele vision elu mecaniquement (_modeles_vision, etape 20), image en base64 brut via /api/chat (format VERIFIE en live, section 18) ; la reponse est exigee en JSON STRICT (SYSTEME_NOTE autonome, sans _REGLE_SORTIE qui interdit le JSON) et le parsing _parser_note tolerate les derives de format : clotures de code, texte autour de l'objet, score en chaine ("8/10"), remarques absentes ; JSON irrecuperable ou score non numerique -> LlmError. Pas d'UI (le plan ne la demande pas) ; la consommation arrive etape 22. Tests : 4 doubles _Serveur = 233 passed ; gate : py_compile 0, pyflakes (2 avis preexistants moteur.py). NON VERIFIE : qualite reelle du juge (forme d'API deja prouvee, aucun appel vision rejoue).

- E22 (2026-12-11) : etape 22, "meilleur de N". Nouvelle cle de configuration "garder_k" (0 = off, clamp 0-8, DEFAUTS + valider + aller-retour) : apres la generation, chaque image est note par le juge vision (llm_local.noter_image, etape 21) et les k mieux notees sont marquees "gardee" dans le .json lateral ({"score", "remarques", "gardee", fusionne via historique.lire_meta}) - les autres sont marquees, JAMAIS supprimees. Le juge tourne dans le thread worker APRES _sauver_images (generation puis notation en sequentiel : LLM et moteur jamais en meme temps), VRAM dechargee en finally ; serveur resolu une seule fois (resoudre_serveur). Erreur du juge -> statut "juge indisponible", aucun marquage partiel ; annulation -> arret sans rien marquer ; k<=0 / n<=1 / k>=n -> aucun appel LLM. UI : curseur "Garder les k mieux notees (0 = off)" (0-8), cablage _valeur_curseur existant ; cable aux DEUX chemins de generation (ui_generation _thread_generation, ui_file _thread_file) ; la grille n'est pas cablee (comparaison par cellule, etape 34 en decidera). Tests : 7 doubles + 1 configuration = 242 passed ; gate : py_compile 0, pyflakes (2 avis preexistants moteur.py). NON VERIFIE : qualite reelle du juge en generation reelle ; glissement reel du curseur k (test manuel etape 34).

- E23 (2026-12-12) : etape 23, "verifier le texte des affiches". Le juge
  vision relit le texte rendu dans chaque image et le compare au texte demande
  (segments cites du prompt, guillemets FR/doubles/courbes — convention du
  style « affiche / texte » ; apostrophe simple exclue) : llm_local
  .extraire_texts_cites + SYSTEME_VERIFICATION_TEXTE + verifier_texte_affiche
  (JSON strict {"conforme", "texte_lu", "remarques"}, parsing tolerant comme
  _parser_note, conforme accepte bool/chaine "oui"/"true"/1/0, non binaire ->
  LlmError). Dans les DEUX workers (_thread_generation, _thread_file) :
  _verifier_texte_et_relancer tourne AVANT _sauver_images (refactoring
  kw_generer) ; si le texte est incorrect, relance de la generation avec une
  nouvelle seed (secrets.randbelow, seed >= 0), AU MAX 2 fois, puis dernier
  lot conserve avec statut explicite. Une image conforme suffit (lot accepte,
  arret anticipe) ; verification via PNG temporaires : les lots echoues ne
  touchent jamais le disque ni l'historique ; VRAM du LLM dechargee AVANT
  chaque relance et en finally ; juge indisponible ou annulation -> lot
  courant conserve sans relance (motif etape 22) ; sans citation -> aucun
  appel LLM. Pas de cle de configuration neuve (le plan n'en demande pas).
  Tests : 5 doubles _Serveur (test_llm_local) + 7 relance/journal
  (test_texte_affiche) = 254 passed ; gate : py_compile 0, pyflakes (2 avis
  preexistants moteur.py). Documentation : RECHERCHE.md §22. NON VERIFIE :
  qualite reelle du juge en lecture de texte (generation reelle, test manuel
  etape 34) ; declenchement sur de vraies affiches (faux positifs des
  citations decoratives couverts par le systeme du juge, pas par un modele).

- E24 (2026-12-12) : etape 24, wildcards. Syntaxe __nom__ resolue depuis
  wildcards/nom.txt (une entree par ligne non vide, BOM tolerance) et
  combinable avec {a|b} : file_travaux.charger_wildcards (fichier absent ou
  vide -> ValueError explicite), resoudre_wildcards (tirage seede, rng
  injectable, meme contrat que tirer_variables), produire_wildcards
  (produit cartesien, meme ordre que produire_variables) et decliner_prompt
  (entree unifiee : wildcards resolus d'abord, puis le mode {a|b} existant
  « aucune » / « tirage » / « produit cartesien » du dialogue de lot).
  Dialogue de lot (ui_file) : resolution a la CREATION des travaux, tous
  les travaux construits avant l'ajout, confirmation (askyesno) au-delà de
  SEUIL_CONFIRMATION_LOT = 200 travaux (annulation -> rien ajoute),
  wildcard inconnu -> showerror sans ajout. Pas de cle de configuration
  neuve (wildcards/ = convention de dossier a cote du module) ; le chemin
  de generation simple ne resout pas __nom__ (la resolution a la creation
  n'a de sens que pour les travaux ; fonctions reutilisables) ; le
  dialogue n'expose pas de seed de declinaison (rng injectable =
  determinisme, teste a seed fixe). Tests : 8 tests test_wildcards.py
  dont determinisme a seed fixe (exige par le plan) = 262 passed ; gate :
  py_compile 0, pyflakes (2 avis preexistants moteur.py). Documentation :
  RECHERCHE.md §23. NON VERIFIE : dialogue de confirmation >200 travaux
  (UI, pas de Tk en test) ; usage reel du dossier wildcards/ (test manuel).

- E25 (2026-12-12) : etape 25, corpus comme source de wildcards.
  __corpus:fichier__ resout wildcards/fichier.txt au format numerote
  « [n] description » via prompts_lib.depuis_corpus (numero retire,
  lignes sans numero conservees, lignes vides ignorees — aucune duplication
  de regex) ; meme dossier wildcards/ que les wildcards ordinaires (convention
  unique, pas de chemin arbitraire). La regex de nom accepte desormais « : »
  ([A-Za-z0-9_:-]) ; le prefixe « corpus: » est traite dans charger_wildcards,
  donc tirage, produit cartesien et decliner_prompt l'heritent sans
  changement ; erreurs explicites « Corpus inconnu » / « Corpus vide ».
  Tests : 4 nouveaux tests dans test_wildcards.py (format numerote,
  tirage deterministe, combinaison avec {a|b}, fichier absent) = 266
  passed ; gate : py_compile 0, pyflakes (2 avis preexistants moteur.py).
  Documentation : RECHERCHE.md §24. NON VERIFIE : usage reel de fichiers
  corpus (test manuel).
- E26 (2026-12-12) : etape 26, série cohérente par LLM. llm_local gagne
  SYSTEME_SERIE + generer_serie : depuis UNE idée, k prompts (bloc « sujet
  constant » verbatim en tête de chaque prompt + une variation par plan),
  JSON strict validé par _parser_serie (tolérance aux dérives de format
  comme _parser_note : clotures de code, texte autour ; sujet non vide ;
  EXACTEMENT k prompts non vides sinon LlmError — jamais de série
  tronquée). UI : ligne « Série » dans le prompteur (champ idée + curseur k
  2-8 défaut 4 + case « seed commune » + bouton) ; mêmes gardes que le
  reste du prompteur (état occupé partagé, idée obligatoire) ; thread
  calqué sur _thread_negatif (modèle TEXTE : pas de liberer_memoire) ;
  message llm_serie -> aperçu (sujet constant + variations numérotées) puis
  « Ajouter à la file » : un travail par prompt sur la base
  _collecter_reglages, seed commune cochée = la seed du champ pour TOUS
  (repli -1 si invalide), sinon -1 (aléatoire par prompt) ; _fin_llm
  réactive bouton_serie ; branche de dispatch dans ui.py. Tests : 14
  nouveaux dans tests/test_serie.py (double _Serveur réutilisé depuis
  test_llm_local) + garde « série » ajoutée au test d'invariant existant
  = 280 passed ; gate : py_compile 0, pyflakes (2 avis preexistants
  moteur.py). Documentation : RECHERCHE.md §25. NON VERIFIE : qualité
  réelle de la série avec un LLM réel, rendu de la nouvelle ligne dans le
  prompteur réel, ajout réel à la file par clic (test manuel étape 34).
- E27 (2026-12-12) : etape 27, CLI headless. cli.py : --prompt, --steps,
  --res, --n, --out et --file travaux.json. Réutilise configuration
  (valider, nom_fichier) et file_travaux (charger) ; moteur importe
  PARESSEUSEMENT dans les fonctions : « import cli » ne charge ni Tk ni
  torch (critère du plan, testé en sous-processus). Réglages = config
  enregistree + surcharges CLI puis valider ; résolution inconnue = erreur
  explicite (valider() retomberait silencieusement sur le défaut).
  Sauvegarde = PNG seuls au nommage de l'app (pas de PngInfo, pas de
  .json latéral, pas d'historique : CLI headless, corner documenté dans
  cli.py). --file : chaque travail sur le même moteur (rechargement si
  doit_recharger), premier échec = stop, les états du fichier de travaux
  ne sont pas touchés (la file reste possédée par l'app). Codes de
  sortie : 0 succès, 1 erreur (prompt vide, fichier absent, modèle
  absent…), 2 OOM (MemoireSaturee), 3 annulation (GenerationAnnulee ou
  Ctrl+C). Tests : 11 nouveaux dans tests/test_cli.py (Moteur doublé,
  aucune génération réelle) = 291 passed ; gate : py_compile 0, pyflakes
  (2 avis préexistants moteur.py). Documentation : RECHERCHE.md §26.
  NON VERIFIE : génération réelle par le CLI sur GPU réel (test manuel,
  étape 34).
- E28 (2026-12-12) : etape 28, API HTTP locale. serveur.py (stdlib
  seule, http.server) : 127.0.0.1 fige (jamais paramétrable), port 8765
  par défaut. Jeton : clé api_jeton dans config.json (généré au premier
  lancement puis persisté par le programme), accepté en ?jeton= ou en
  en-tête X-Jeton, comparé par secrets.compare_digest ; SANS jeton : 401
  sur toutes les routes. POST /generer (prompt + surcharges de réglages
  validés par configuration.valider) ajoute un travail à la file et répond
  {"id", "etat"} ; GET /etat (occupation + travaux) ; POST /annuler
  (Moteur.annuler sur le moteur courant) ; GET /images/<id> (la première
  image du travail, en PNG). UNE génération à la fois : un seul worker
  consomme la file, réutilise cli._generer_et_sauver (étendu pour
  retourner les chemins), avec le même rechargement que l'UI ; les états
  en_cours sont rejoués au redémarrage (file_travaux._nettoyer).
  Constat et correctif partagés : file_travaux.sauver devient ATOMIQUE
  (tmp + os.replace, retries PermissionError Windows) ; les sauves du
  worker passent par _persister (OSError avalé, l'état en mémoire fait
  foi) pour qu'une sauve jamais ne tue le worker. Tests : 13 nouveaux
  dans tests/test_serveur.py (serveur réel sur port éphémère, requêtes
  urllib, Moteur doublé ; chevauchement de générations vérifié == 1) +
  1 instance paramétrique api_jeton = 305 passed ; gate : py_compile 0,
  pyflakes (2 avis préexistants moteur.py). Documentation : RECHERCHE.md
  §27. NON VERIFIE : génération réelle à travers l'API, usage
  simultané app + serveur sur la même file (test manuel, étape 34).
- E29 (2026-12-12) : étape 29, client de démonstration. client_demo.py
  (stdlib seule, urllib) : script plutôt que nœud ComfyUI (rang minimal
  du plan ; ComfyUI n'est pas une dépendance du projet). Usage :
  --prompt (requis), --url (défaut http://127.0.0.1:8765), --jeton
  (défaut : api_jeton de config.json, la même clé que lit le serveur),
  --out (défaut demo_<id>.png). Séquence : POST /generer puis sondage
  GET /etat chaque seconde (borne _ATTENTE_MAX_S = 1800 s) puis
  GET /images/<id> en binaire et écriture du PNG. En-tête X-Jeton sur
  toutes les requêtes. Codes de sortie : 0 succès, 1 toute erreur (jeton
  absent, 4xx avec le corps affiché, travail « echoue », serveur
  injoignable, délai dépassé) ; HTTPError intercepté avant OSError (en
  est une sous-classe), l'ordre des except est donc significatif. Deux
  correctifs de banc découverts par la gate : (1) tests/conftest.py
  neutralise tkinter.font.Font.__del__, preuve faulthandler du
  12/12/2026 : une Font fuitée après destruction d'une racine Tk de test
  (test_comparateur) est collectée par le GC dans le thread d'un serveur
  HTTP de test sans rapport, où l'appel Tcl « font delete » bloque
  plusieurs secondes et fait timeout une requête loopback triviale
  (test_llm_local, échec 3/3 en suite complète) ; (2) test_comparateur :
  l'attente du premier dessin passe d'un compte de 10 essais à une borne
  de 5 s (photo restée None sous charge). Tests : 4 nouveaux dans
  tests/test_client_demo.py (serveur réel sur port éphémère, fixtures
  test_serveur réutilisées ; import sans torch ni Tk vérifié en
  sous-processus) = 309 passed ; gate : py_compile 0, pyflakes (2 avis
  préexistants moteur.py). Documentation : RECHERCHE.md §28.
  NON VERIFIE : génération réelle via le client de démonstration contre
  un serveur réel et un GPU réel (test manuel, étape 34).
- E30 (2026-12-12) : étape 30, dossier surveillé. surveille.py (stdlib
  seule) : ingerer(dossier, file, reglages) transforme chaque .txt non
  vide DÉPOSÉ DIRECTEMENT dans entree/ en travail de la file (réglages de
  base figés, prompt = contenu du fichier) puis le déplace vers
  entree/traites/ (suffixe _1, _2... si homonyme) : le déplacement EST la
  réservation, donc un fichier verrouillé par un éditeur (OSError au
  renommage sous Windows) est repris au cycle suivant et un fichier déjà
  ingéré ne l'est jamais deux fois, sans fichier d'état. .txt vide ou
  illisible : déplacé mais sans travail. entree/ et entree/traites/ sont
  créés s'ils manquent. Crochet côté application : FileMixin.
  _verifier_entree (ui_file.py) tourne toutes les 2 s sur le thread Tk
  (after, planifié dans Application.__init__) : ajoute les travaux avec
  les réglages courants (_collecter_reglages), sauve, redessine la file
  et affiche le statut ; le worker tenant un instantané, un dépôt pendant
  une génération en cours sera pris au lancement suivant (le statut le
  signale). Pas de lancement automatique : le plan dit « devient un
  travail de la file ». serveur.py : commentaire seul (l'observateur vit
  côté application, le polling du worker est inchangé). Tests : 6 nouveaux
  dans tests/test_surveille.py (ingerer pur + crochet sur stub, aucun
  fichier d'état, aucun GPU) = 315 passed ; gate : py_compile 0, pyflakes
  (2 avis préexistants moteur.py). Documentation : RECHERCHE.md §29.
  NON VERIFIE : génération réelle déclenchée par un dépôt dans entree/
  (test manuel, étape 34) ; le chemin « fichier verrouillé » repose sur
  le contrat PermissionError d'os.rename sous Windows, non testé.
- E31 (2026-12-12) : étape 31, clavier. Navigation clavier dans
  _MenuDeroulant (limite connue du readme.txt §14, retirée) : fleches
  haut/bas déplacent un curseur (bordure orange sur l'entrée, défilement
  approché si elle sort de la vue), Entrée choisit l'entrée du curseur,
  Échap ferme sans choisir. Les touches sont liées en bind_all pendant
  l'ouverture (le menu est modal : les touches doivent agir quel que
  soit le widget focalisé, même motif que le clic-hors existant) et
  déliées à la fermeture ; un compteur ui_widgets.menus_ouverts()
  (incrémenté par _ouvrir, décrémenté par _fermer) signale aux
  raccourcis globaux qu'un menu est ouvert. Raccourcis globaux (ui.py,
  bind_all) : Ctrl+Entrée (variante pavé numérique comprise) = générer
  via _demarrer_generation, le point d'entrée du bouton « Générer »,
  inactif si _occupe ou menu ouvert ; Échap = annuler via _annuler, le
  point d'entrée du bouton « Annuler », inactif si rien ne tourne ;
  la file stoppée par Échap garde ses travaux restants (non
  destructif, contrairement à « Annuler tout »). readme.txt §14 : la
  ligne « limitation clavier » est supprimée (reste de la doc à
  l'étape 33). Tests : 8 nouveaux dans tests/test_clavier.py (logique
  de menu au stub, handlers globaux sur stub, + 1 test fenêtre réelle
  pour _ouvrir / navigation / _fermer) = 323 passed ; gate : py_compile
  0, pyflakes (2 avis préexistants moteur.py). Documentation :
  RECHERCHE.md §30. NON VERIFIE : touches réellement pressées dans
  l'application en marche (session manuelle, étape 34) ; interaction
  Échap / Ctrl+Entrée avec les menus natifs CTkOptionMenu non testée.
- E32 (2026-12-12) : étape 32, tags et collections. La clé `tags`
  existait déjà dans les entrées de `index.jsonl` (posée à [] par
  ajouter()/reconstruire()) mais n'était ni migrée ni exploitée.
  Migration DOUCE des anciennes lignes : `_tags_valides()` normalise la
  valeur à la LECTURE dans `_entries()` (liste de chaînes non vides,
  doublons retirés, éléments non chaînes convertis ; toute autre forme
  vaut []) ; le fichier brut n'est pas réécrit par la simple lecture,
  la prochaine écriture habituelle grave les formes propres. Filtre
  dans l'historique : `lister(tag=...)` (correspondance exacte,
  insensible à la casse) + champ « tag… » dans la barre de recherche de
  la galerie (Entrée = rafraîchir, même motif que la recherche texte) ;
  les tags d'une image s'affichent au survol. Saisie : clic droit sur
  une image > « Tags : définir… », dialogue pré-rempli avec les tags
  courants (séparateurs : virgules), la liste est remplacée ;
  `historique.definir_tags()` reprend le pattern de `basculer_favori()`.
  Tests : 4 nouveaux (migration douce, filtre tag et definir_tags dans
  tests/test_historique.py ; filtre galerie + dialogue monkeypatché
  dans tests/test_ui.py) = 327 passed ; gate : py_compile 0, pyflakes
  (2 avis préexistants moteur.py). Documentation : RECHERCHE.md §31.
  NON VERIFIE : menu clic droit et dialogue réellement ouverts à la
  souris dans l'application en marche (session manuelle, étape 34).
- E33 (2026-12-12) : étape 33, documentation. readme.txt réécrit en
  entier (date 8 -> 12 decembre 2026) : sections 1 a 10 enrichies
  (estimation VRAM + repli anti-OOM + aperçu intermédiaire en §1, tags et
  menu clic droit en §5, wildcards/corpus et dossier surveillé entree/ en
  §6, série cohérente en §9) et 5 nouvelles sections créées avec
  renumérotation (11 Édition/Variation, 12 outils galerie, 13 vision
  locale, 14 modes headless CLI/API/client_demo, 15 raccourcis clavier ;
  16-19 = téléchargement/lancement/licence/limites) ; limites §19
  actualisées (1 seule vraie génération validée le 12/11, le reste couvert
  par 327 tests en doubles). Chaque fonction documentée est sourcée des
  entrées E10 à E32 et les chiffres cités vérifiés dans le code
  (SEUIL_HAUTE_RES_PX = 2 MP, SEUIL_CONFIRMATION_LOT = 200,
  apercu_tous_n_pas défaut 5 plage 0-50, _K_PAR_MPX = 7.0, diffusers
  0.43.0 installé). README.md : section « Fonctions avancées (étapes 12 à
  32) » résumant et renvoyant à readme.txt ; « Non testé / limites »
  corrigé (version diffusers annoncée « v0.41.0+ » -> v0.43.0 version
  installée ; la génération réelle a eu lieu le 12/11, donc le claim
  « jamais exécutée » est remplacé par l'état réel) ; paragraphe
  quantisation conservé tel quel (toujours vrai). Aucun .py touché : gate
  repassée quand même (py_compile 0, pyflakes 2 avis préexistants,
  pytest 327 passed, inchangé). Documentation : cette entrée +
  RECHERCHE.md §32. Pas de point NON VERIFIE (la doc décrit l'existant ;
  la validation manuelle reste l'étape 34).
- E35 (2026-12-12) : étape 35, plan PLAN_COMFY_QWEN21 (portage natif des
  procédures de prompts du workflow ComfyUI Qwen_image_2.1_031126.json,
  analyse validée par l'utilisateur : 14 gabarits, sans l'inpainting).
  Extraction verbatim des 14 gabarits (13 JjkText + « Text (System Prompt) »)
  vers `modes_prompts.json` : chaque mode = {id, titre, type, systeme} avec
  les types « texte » (11, prompteur), « image » (2, analyses d'images de la
  galerie) et « i2i » (1, réécriture dans l'onglet Édition) ; le champ systeme
  est rendu BRUT (recopié verbatim de la source ComfyUI). Nouveau
  `prompts_lib.charger_modes(chemin=None)` (stdlib seule, même contrat que
  charger() : fichier absent/vide/corrompu -> [] ; entrées invalides filtrées ;
  id dupliqué ignoré, le premier gagne). Aucun branchage UI pour l'instant :
  les modes arrive dans les étapes 36 à 38, le preset « ComfyUI 2.1 » à
  l'étape 40. Tests : 5 nouveaux dans tests/test_prompts_lib.py (absence,
  corruption, aller-retour, filtre des entrées invalides, complétude du
  fichier livré) = 334 passed. Correctif d'isolation au passage :
  test_serveur::test_image_servie_apres_generation était rouge à BASE sur
  cette machine (panne environnementale, prouvée par git stash) : POST
  /generer fusionne la config enregistree de la machine
  (configuration.charger()) et le config.json local demande désormais
  nombre_images=2, d'où 2 PNG écrits au lieu d'un seul ; le test force
  « nombre_images: 1 » dans son corps (mécanisme de surcharge existant,
  isolation restaurée). Rulings : exécution du plan sur main (un commit par
  tâche) ; tâche 5 (étape 39, optionnelle) sautée sur instruction
  utilisateur ; gate exécuté avec .venv/Scripts/python.exe (le python
  système n'a pas torch). Gate : pytest 334 passed (329 + 5).
- E36 (2026-12-12) : étape 36, plan PLAN_COMFY_QWEN21 — ligne « Mode
  créatif » dans le prompteur. Nouvelle ligne `_construire_zone_prompteur`
  (après ligne_llm) : `option_mode_creatif` (CTkOptionMenu, titres des
  modes type « texte » de modes_prompts.json, « (aucun) » si liste vide)
  + bouton `bouton_mode_creatif` « Appliquer le mode » -> `_demarrer_mode`
  (mêmes gardes que _demarrer_llm : prompt non vide, _occupe, _llm_occupe ;
  mode introuvable -> statut citant modes_prompts.json, aucun thread).
  `_thread_llm` gagne la surcharge `systeme=""` qui prime sur
  `systeme_de_style(style)` ; le gabarit du mode passe par l'aperçu
  avant/après existant (llm_resultat). `_fin_llm` réactive le nouveau
  bouton. Helper `_faux_app_llm_occupe` étendu (file=Queue,
  option_mode_creatif, bouton_mode_creatif — les tests du plan
  accédaient à app.file, absent du helper : arbitrage mineur consigné
  au ledger) ; la boucle « refus pendant une opération en cours » couvre
  `_demarrer_mode`. Tests : 4 nouveaux = 338 passed ; pyflakes : mêmes
  2 avis préexistants de tests/test_ui.py (lignes décalées), aucun
  nouvel avis. Gate : pytest 338 passed (334 + 4).
- E37 (2026-12-12) : étape 37, modes d'analyse d'image ComfyUI
  (modes_prompts.json « sujet_seul », « style_image ») branchés sur le
  prompteur. `llm_local.decrire_image` accepte `systeme=""` (fourni :
  prime sur SYSTEME_DESCRIPTION, défaut inchangé, testé) ;
  `_thread_description` le transmet ; le menu « Mode créatif » inclut
  désormais les modes de type « image » et `_demarrer_mode` les route
  vers `_thread_description` sur l'image sélectionnée de la galerie
  (garde de sélection analogue à « Décrire » : statut si aucune).
  Tests : 4 nouveaux = 342 passed ; pyflakes : mêmes 2 avis
  préexistants de tests/test_ui.py (lignes décalées), aucun nouvel
  avis. Gate : pytest 342 passed (338 + 4).
- E38 (2026-12-12) : étape 38, bouton « Réécrire le prompt » dans l'onglet
  Édition (gabarit i2i ComfyUI « Text (System Prompt) », mode
  `reecriture_i2i` de modes_prompts.json). Nouveau message de file
  `llm_reecriture` (instruction d'origine + texte réécrit) ;
  `_afficher_apercu_llm` accepte `appliquer=None` (cible personnalisée ;
  défaut : texte_prompt, inchangé) — l'aperçu de réécriture écrit dans
  champ_instruction via `_appliquer_reecriture` ; `_fin_llm` réactive
  `bouton_recrire`. Helpers/imports : `ui_edition.py` gagne threading,
  llm_local, prompts_lib. Tests : 3 nouveaux = 345 passed ; pyflakes :
  mêmes 2 avis préexistants de tests/test_ui.py (lignes décalées), aucun
  nouvel avis. Gate : pytest 345 passed (342 + 3).
- E40 (2026-12-12) : étape 40, preset livré « ComfyUI 2.1 » dans
  PRESETS_DEFAUT (resolution 1:1, steps 25, cfg 1.0, scheduler euler,
  shift 0.0, vae_modele aucun, offload cpu, suffixe et negatif vides —
  calqué sur le KSampler du workflow source Qwen_image_2.1_031126.json) ;
  note LoRA turbo : le contrat _CLES_PRESET ne transporte pas les LoRA et
  le workflow source n'en utilise aucun — pour reproduire son rendu,
  désactiver la LoRA turbo dans Paramètres (documenté readme.txt, pas
  dans le code) ; documentation readme.txt (sections presets, Mode
  créatif, Réécrire le prompt, limites portée à 346 tests) et README.md
  (fonctions avancées, titre « étapes 12 à 40 ») ; 1 test nouveau
  (test_preset_comfy_21_libre) ; étape 39 (tâche 5 du plan, combinaison
  des analyses) REPORTÉE — non réalisée à la demande de l'utilisateur.
- E41 (2026-12-12) : étape 41, descripteur d'image — LOGIQUE (plan
  PLAN_DESCRIPTOR.md, design DESIGN_DESCRIPTOR.md) : nouvelle constante
  `llm_local.SYSTEME_DESCRIPTION_FIN` (prompt système anglais dédié,
  insistance sur la précision et le détail, terminée par _REGLE_SORTIE ;
  SYSTEME_DESCRIPTION inchangée) ; `ui_prompteur.SENTINELLE_DESCRIPTOR`
  (« (aucun) », entrée par défaut du menu) ; `_demarrer_descriptor`
  (mêmes gardes que « Décrire » : image choisie, _occupe, _llm_occupe ;
  sentinelle => prompt dédié, sinon mode résolu par clic via
  prompts_lib.charger_modes, titre périmé => statut clair sans thread) ;
  `_thread_descriptor` (calqué sur _thread_description, poste le nouveau
  genre « llm_descriptor », VRAM libérée en finally) ;
  `_copier_descriptor` (remplace texte_prompt + _sauver_config comme
  « Appliquer » et le prompt négatif ; résultat vide => statut, rien
  n'est écrasé) ; `_fin_llm` réactive bouton_descriptor ; consommateur
  « llm_descriptor » dans `_traiter_element` (écriture directe dans la
  fenêtre de résultat, pas d'aperçu avant/après) ; double
  `_faux_app_llm_occupe` étendu (Ruling : + _thread_descriptor no-op).
  9 tests nouveaux (1 llm_local + 8 ui) ; suite : `pytest -q` → 355/355 ;
  widgets et docs à l'étape 42.
- E42 (2026-12-12) : étape 42, descripteur d'image — INTERFACE + docs (plan
  PLAN_DESCRIPTOR.md, design DESIGN_DESCRIPTOR.md) : bloc sous le prompt
  dans l'onglet Génération (`ui_generation._construire_zone_generation`) :
  « Choisir une image… » (filedialog ; chemin instantané dans
  `_chemin_descriptor`), menu `option_mode_descriptor` (sentinelle
  « (aucun) » + les 13 titres via `_titres_modes_descripteur()`, gabarit
  i2i exclu), « Décrire » (`_demarrer_descriptor`, étape 41), fenêtre de
  résultat lecture seule (`zone_descriptor_resultat`) et « Copier dans le
  prompt » (`_copier_descriptor`) ; `SENTINELLE_DESCRIPTOR` importé en tête
  de `ui_generation` (pas de cycle : ui_prompteur n'importe pas
  ui_generation) ; documentation readme.txt (puce « Descripteur d'image »
  en section 9 ; section 19 : décompte 346 -> 356 et « descripteur
  d'image » ajouté à la liste testée mais pas réellement exécutée) et
  README.md (titre « étapes 12 à 42 », fonction citée en fin de liste ;
  la ligne « 327 au total » n'est PAS touchée : minor différé M4, décision
  utilisateur) ; 1 test nouveau (test_titres_modes_descripteur_filtre_i2i) ;
  suite : `pytest -q` → 356/356.
- E43 (2026-12-12) : deux correctifs du descripteur d'image signalés le
  12/12 en production ; (1) le modèle choisi dans les paramètres était
  ignoré : `decrire_image(..., modele="")` (llm_local.py) — modèle
  prioritaire sur la sélection mécanique, doit être éligible vision
  (LlmError le nommant sinon, jamais d'autre modèle chargé en silence) ;
  `_demarrer_descriptor` lit `option_modele_llm.get()` au clic
  (« (aucun serveur) » => "" comme `_collecter_reglages`), args du thread
  `(chemin, serveur, modele, systeme)` — `systeme` reste EN DERNIER
  (convention partagée avec `_thread_llm`/`_thread_description`) ;
  (2) rien ne s'affichait dans la fenêtre de résultat : `insert()` sur un
  CTkTextbox `state="disabled"` est silencieusement perdu sur cette pile
  (Tk 8.6 / customtkinter 6.0.0, vérifié en direct) ; le consommateur
  « llm_descriptor » dans ui.py réactive la zone autour de l'écriture
  (normal -> delete/insert -> disabled, lecture seule conservée) ;
  hypothèse fausse de DESIGN_DESCRIPTOR.md corrigée ; tests : 4 nouveaux
  (test_decrire_image_modele_des_parametres_utilise,
  test_decrire_image_modele_sans_vision_erreur,
  test_demarrer_descriptor_passe_le_modele_des_parametres,
  test_consommateur_ecrit_dans_une_vraie_fenetre_desactivee) + 2 existants
  étendus (thread et consommateur) ; « Décrire »/« Noter »/« vérifier le
  texte » de la galerie gardent la sélection mécanique (hors périmètre) ;
  documentation readme.txt (décompte 356 -> 360) ; la ligne « 327 au
  total » du README.md n'est PAS touchée : minor différé M4, décision
  utilisateur ; pyflakes : 2 avis préexistants (tests/test_ui.py:826/848,
  import SimpleNamespace inutilisé) laissés tels quels ;
  suite : `pytest -q` → 360/360.
- E44 (2026-12-12) : meme correctif que E43 applique aux trois flux judges
  restants, sur demande : « Décrire » (galerie), « Noter » (« meilleur de
  N ») et « vérifier le texte » utilisent desormais le modèle choisi dans
  les paramètres au lieu de la sélection mécanique. Pour les fils de
  génération (« meilleur de N », vérification du texte) : r["llm_modele"]
  transmis à noter_image / verifier_texte_affiche (nouveau parametre
  `modele=""` en dernier, docstring a l'appui). Pour le prompteur
  (« Décrire », et au passage le mode créatif « image » qui partage
  _thread_description — hors demande litterale, meme classe de bug) :
  widget lu au clic, « (aucun serveur) » => « », modele insere avant
  systeme (systeme reste en dernier). Garde d'eligibilite vision
  commune extraite dans llm_local._modele_vision_eligu (message
  byte-identique a celui de E43 ; decrire_image refactore pour s'en
  servir) : modèle choisi DOIT etre eligble vision, LlmError le nommant
  sinon, jamais un autre modèle charge a sa place ; vide => sélection
  mécanique inchangée (etapes 20-21-23). Le bug 2 de E43 (insertion
  perdue dans une zone disabled) ne vise pas ces flux (l'apercu est
  insere avant desactivation ; noter/vérifier ne postent que des
  statuts) ; la note E43 « hors perimetre » est donc soldee. 7 tests
  nouveaux (4 llm_local, 1 meilleur de N, 1 texte affiche, 1 ui) + 2
  existants etendus (thread description, mode image) ; doubles
  d'annulation locaux mis a jour (modele="") ; documentation
  readme.txt (decompte 360 -> 367) ; la ligne « 327 au total » du
  README.md n'est PAS touchee : minor differe M4, décision utilisateur ;
  pyflakes : 2 avis preexistants (tests/test_ui.py, import
  SimpleNamespace inutilise) laisses tels quels ;
  suite : `pytest -q` -> 367/367.
- E45 (2026-12-12) : correctif suite a une erreur de production signalee
  par l'utilisateur (traceback) : OSError Errno 22 a l'ouverture du PNG
  pendant la sauvegarde, nom de fichier « 2026-12-12_197239889_{\n  _SUBJE.png ».
  Cause racine : configuration.nom_fichier ne remplaçait que les
  caractères interdits Windows « \/:*?"<>| » ; les CARACTERES DE CONTROLE
  (saut de ligne etc.) passaient tels quels dans {prompt10} (le prompt
  venait d'une sortie LLM collée telle quelle, entamée par du JSON — ou,
  plus simplement, d'un prompt multiligne) et open() Windows refuse un
  « \n » dans un nom. Correctif racine dans la fonction pure partagée
  (ui_galerie ET cli en bénéficient) : table str.translate des 33
  caractères de contrôle (0-31, 127) vers « _ », appliquée avant
  troncature ; docstring mise a jour. 1 test nouveau
  (test_nom_fichier_caracteres_de_controle_remplaces, RED observe avec
  « 42_a\nb_c » avant correctif) ; documentation readme.txt (décompte
  367 -> 368) ; la ligne « 327 au total » du README.md n'est PAS touchée
  : minor différé M4, décision utilisateur ; pyflakes : rien sur les
  fichiers touchés ; suite : `pytest -q` -> 368/368.
- E46 (2026-12-12) : divers reajustements de l'interface signales par
  l'utilisateur (fichier « divers reajustement.txt », 7 points) ;
  (1) la valeur de « Aperçu pendant la génération (Tous les N pas) »
  s'affichait sur le label de la galerie (le label d'apercu de la colonne
  droite ecrasait `libelle_apercu` du slider) : le label galerie est
  renomme `_libelle_apercu`, le slider retrouve son propre libelle ;
  (2) le curseur « k » de la série affichait une valeur vide : libelle
  `libelle_k_serie` ajoute a cote (initialise a 4, `set()` ne declenchant
  pas la commande) branche sur `_valeur_k_serie` ; (3) l'apercu 2048
  etait reduit pour tenir dans la fenetre (« adapte a la hauteur ») :
  desormais TAILLE NATIVE sur fond sombre fixe dans une
  `CTkScrollableFrame` deplacable, `Image.resize` n'est plus appele par
  l'application (les PhotoImage ctk restent a l'echelle 1.0) ; (4) la
  rangee galerie reserve desormais la place d'au moins 3 lignes de
  miniatures (`grid_rowconfigure(3, weight=1, minsize=400)`) ; (5) la
  molette de la souris defile galerie ET aperçu par pas de 120 px
  (liaison `<MouseWheel>` sur les widgets internes remontant au
  `CTkScrollableFrame` maitre + « break », au lieu des ~20 px du
  gestionnaire global ctk) ; (6) boutons galerie « Reutiliser la seed »,
  « Variante (nouvelle seed) », « Variation (ref. edition) » et « Decrire»
  retires (redites ; « Reutiliser les reglages », « Comparateur A/B » et
  « Planche contact (ZIP) » conserves) : methods `_variation_selection`,
  `_demarrer_description`, `EditionMixin._ajouter_reference` supprimees
  (le depot glisser-deposer reste), `_appliquer_meta` et
  `_action_historique` simplifies, `_fin_llm` ne reactive plus
  `bouton_decrire` ; (7) bouton « Fond : clair/damier/sombre » retire
  (`_changer_fond_apercu`, `_derniere_apercu`, `FONDS_APERCU` supprimes ;
  `_fond_apercu` conservé, fixe en « sombre ») ; le descripteur d'image
  de l'onglet Generation (bouton « Decrire » distinct) est intact.
  Tests : 6 nouveaux sur UNE app reelle partagee (fixture module, build
  ~4 s) couvrant les 7 points, RED observe avant correctif (defilement
  20 px/molette, minsize 0, attributs absents) ; 3 tests obsolete
  supprimes (2 sur `_demarrer_description`, 1 sur « Variation ») ;
  documentation readme.txt (decompte 368 -> 371) ;
  suite : `pytest -q` -> 371/371.
- E47 (2026-12-12) : redimensionnement des panneaux de l'interface a la
  souris (demande utilisateur) : la colonne reglages et la colonne
  apercu+galerie se separent desormais par un sash horizontal deplacable,
  et dans la colonne droite un sash vertical separe l'apercu de la
  galerie (customtkinter 6.0 n'offre aucun widget « paned » :
  `tk.PanedWindow` stdlib, fond du theme sombre, sashwidth 6). Positions
  memorisees dans config.json a chaque `<ButtonRelease-1>` (cles
  `largeur_colonne_reglages` 480-1200 px, defaut 760, et
  `hauteur_apercu` 0-1500 px, defaut 0 = moitie/moitie au 1er
  lancement), retablies apres cartographie (`<Map>` + `after_idle` :
  `sash_place` avant la 1ere cartographie ne tient pas, timing sonde sous
  Tk) ; les minsize des panneaux conservent les garanties E46 (480 px par
  colonne, 60 px d'apercu minimum, 520 px au bloc galerie : chrome
  interne mesure 153 px, donc 3 lignes de miniatures intactes). Tests :
  5 nouveaux (bornes config, presence et liaison des sashs, 2 glisses
  souris simulees via `event_generate` avec sauvegarde verifiee,
  retablissement des positions) + `test_etape46_galerie_assez_haute`
  reecrite (le glisse du sash vertical remplace la seule mesure grid),
  RED observe avant correctif ; le test parametre
  `test_cohesion_defaut_validateur_aller_retour` se deploie de lui-meme
  en 2 cas de plus (371 -> 378) ; documentation readme.txt (371 -> 378).
  Flakies d'environnement diagnostiquees en route, PREEXISTANTES (non
  E47, reproducees sur HEAD avec les changements mis de cote) : la
  capture fd par defaut de pytest (`pytest -q` sans `-s`) fait echouer la
  creation d'un 2e interpretateur Tk (TclError « Can't find a usable
  init.tcl », test_consommateur_ecrit...) ; `-s` ou `--capture=sys` est
  vert. WinError 10053 transient dans test_serveur sous charge complete
  (vert seul, 3/3). Suite verifiee avec `-s` :
  `pytest -q -s` -> 378/378.
