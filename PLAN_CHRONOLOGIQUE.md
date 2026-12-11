# Plan chronologique — Générateur Qwen-Image 2.1

Liste unique, dans l'ordre exact d'exécution. Chaque étape se fait seule, se termine par la **gate**, puis par une entrée dans `CHANGELOG.md`. Ne passer à l'étape suivante que si la précédente est verte. Compatible avec n'importe quelle IA locale (ou à la main).

**Gate (à lancer à la fin de chaque étape)**
1. `python -m py_compile *.py`
2. `python -m pyflakes *.py` : aucune « redefinition of unused »
3. `pytest -q` : aucun test ne casse

**Règles permanentes**
- Aucune génération réelle pendant le développement : le moteur se teste par doubles (mocks).
- Ne jamais éditer `config.json`, `prompts.json`, `file_travaux.json` à la main.
- Toute nouvelle clé de réglage : valeur par défaut + validation de type dans `configuration.py` + test d'aller-retour `config.json`.
- Réglage qui change le modèle chargé → à ajouter dans `moteur.doit_recharger` ; réglage de prompt → non.
- Une API diffusers non vérifiée : lire d'abord le code installé et noter le résultat dans `RECHERCHE.md`, puis coder.
- Tout effet qui exige une vraie génération est marqué « NON VÉRIFIÉ » dans le CHANGELOG.

---

## BLOC A — Mise en place (avant toute modification)

**1. Sauvegarde et dépôt git.** `git init`, `.gitignore` (`.venv/`, `modeles/`, `sortie_images/`, `__pycache__/`, `*.bak`, `erreurs.log`), premier commit « état de départ ». Supprimer `ui.py.bak` s'il traîne.

**2. Retrouver les tests.** Le zip n'a pas de dossier `tests/` alors que le CHANGELOG annonce 165 tests passés. Les retrouver et les remettre dans le dépôt ; sinon noter le manque. Lancer `pytest -q` et noter le chiffre de départ.

**3. Appliquer le correctif `ui.py`** (suppression du bloc dupliqué, déjà fait dans le `ui.py` fourni). Vérifier la gate.

**4. Relancer l'appli et vider `erreurs.log`.** Toutes les entrées actuelles datent d'anciennes versions. Générer une image à 1024 : si une erreur apparaît, la garder comme nouvelle référence.

## BLOC B — Socle de robustesse

**5. Test anti-doublons.** `tests/test_structure.py` : parse chaque `.py` racine en AST, échoue si une fonction ou classe de premier niveau est définie deux fois. Critère : passe maintenant, échoue si on recolle un bloc.

**6. Test de cohérence des réglages.** Chaque clé de `configuration.py` a un défaut, un validateur, et survit à un aller-retour `config.json`. Critère : test paramétré sur toutes les clés.

**7. Diagnostic copiable.** Bouton « Copier le diagnostic » (versions python/torch/diffusers/transformers, GPU et VRAM, réglages sans le prompt, 30 dernières lignes d'`erreurs.log`). Vérifier la rotation d'`erreurs.log` (`_TAILLE_LOG_MAX`).

**8. Découper `ui.py`** (≈2840 lignes), un module par étape, un commit chacune, comportement inchangé :
 a. `ui_widgets.py` : `BoutonImage`, `_MenuDeroulant`, helpers de menu, `_fond_apercu`.
 b. `ui_prompteur.py` : onglet Prompteur IA.
 c. `ui_file.py` : file d'attente et dialogue de lot.
 d. `ui_galerie.py` : galerie, historique, aperçu.
 e. `ui_parametres.py` : onglet Paramètres, presets.
 f. `ui_generation.py` : onglet Génération et threads.
 `Application` garde l'orchestration et la file de messages. `ui.py` réexporte les noms utilisés par les tests. Critère final : `ui.py` < 800 lignes.

## BLOC C — Moteur : mémoire et vitesse

**9. Vérifier le décodage séparé.** Lire `pipeline_qwenimage21.py` : `output_type="latent"` existe-t-il ? Quelle dé-normalisation avant `vae.decode` ? Noter dans `RECHERCHE.md` §9.

**10. OOM sans refaire les steps.** Dans `_appeler_avec_repli` : appeler le pipeline en latents, décoder à part, avec tiling VAE si le décodage manque de mémoire. Test par doubles : décodage qui échoue une fois puis réussit → pipeline appelé une seule fois. NON VÉRIFIÉ tant qu'une vraie image n'a pas été comparée à l'ancien chemin.

**11. Contrôle d'offload au décodage.** Vérifier qu'en offload `cpu` le transformer quitte le GPU avant le VAE (le log montrait 23,9 Gio alloués au décodage). Si ce n'est pas le cas : le décharger explicitement après la dernière étape.

**12. Estimation de VRAM.** Poids chargés + pic de décodage proportionnel aux pixels. Avertir dans l'UI si l'estimation dépasse `vram_max`, avec proposition de résolution inférieure.

**13. Aperçu intermédiaire.** Réglage « tous les N pas » (défaut 5, 0 = off). Dans `_callback_pas`, décoder les latents en petite taille et envoyer `("apercu_etape", image)` à la file UI. Non bloquant (sauter si le précédent n'est pas fini). Tenir compte des 2N-1 itérations de Heun.

## BLOC D — Nouvelles fonctions image

**14. Édition par image de référence.** Vérifier `image=` (RECHERCHE §7.3). Puis : onglet « Édition », 1 à 3 images (glisser-déposer) + instruction ; taille de sortie = format de la dernière image arrondi à 32.

**15. Bouton « Variation ».** Sur toute image de la galerie ou de l'historique : l'envoie comme référence à l'étape 14.

**16. Métadonnées des références.** Chemins et empreintes des images de référence gravés dans le PNG et le `.json`, pour rejouer.

**17. Comparateur A/B.** Deux images côte à côte, zoom synchronisé, curseur de révélation.

**18. Planche contact.** Export PDF ou ZIP d'une sélection d'historique avec prompt et seed.

## BLOC E — Intelligence locale (LLM / vision)

**19. Vérifier l'API vision.** Ollama (`/api/chat` avec `images` en base64) et LM Studio (`/v1/chat/completions` avec `image_url`). Lister les modèles vision utilisables. Noter dans `RECHERCHE.md`.

**20. Décrire l'image.** `llm_local.decrire_image(image)` + bouton « Décrire » : le prompt proposé passe par l'aperçu avant/après existant (jamais d'écrasement direct).

**21. Noter une image.** `noter_image(image, prompt) -> {score, remarques}` en JSON strict, tolérant aux dérives de format.

**22. Meilleur de N.** Générer N images, garder les k mieux notées ; les autres sont marquées, jamais supprimées. Le LLM et le moteur ne tournent jamais en même temps (`_liberer_vram_llm`).

**23. Vérifier le texte des affiches.** Le juge relit le texte rendu, le compare au texte demandé, relance au plus 2 fois avec une nouvelle seed.

**24. Wildcards.** Syntaxe `__nom__` résolue depuis `wildcards/nom.txt`, combinable avec `{a|b}` ; aléatoire seedé ou produit cartésien plafonné (confirmation au-delà de 200 travaux). Test de déterminisme à seed fixe.

**25. Corpus comme source de wildcards.** `__corpus:fichier__` réutilise le format numéroté `[n]`.

**26. Série cohérente par LLM.** À partir d'une idée : K prompts avec un bloc « sujet constant » + une variation par plan, en JSON validé, avec aperçu avant/après puis ajout à la file. Option de seed commune.

## BLOC F — Intégration

**27. CLI headless.** `cli.py` : `--prompt`, `--steps`, `--res`, `--n`, `--out`, et `--file travaux.json`. Réutilise `Moteur` et `configuration` sans importer `customtkinter`. Code de sortie ≠ 0 si OOM ou annulation. Critère : `import cli` ne charge ni Tk ni torch.

**28. API HTTP locale.** `serveur.py` (stdlib), 127.0.0.1 seulement, jeton dans `config.json` : `POST /generer`, `GET /etat`, `POST /annuler`, `GET /images/<id>`. Même file de travaux, une génération à la fois, refus sans jeton.

**29. Client de démonstration.** Script ou nœud ComfyUI minimal qui appelle l'API.

**30. Dossier surveillé.** Chaque `.txt` déposé dans `entree/` devient un travail de la file.

## BLOC G — Confort et finitions

**31. Clavier.** Navigation dans `_MenuDeroulant` (limite connue du README §14), Ctrl+Entrée = générer, Échap = annuler.

**32. Tags et collections.** Clé `tags` dans `index.jsonl`, migration douce des anciennes lignes, filtre dans l'historique.

**33. Documentation.** Mettre à jour `README.md` et `readme.txt` (nouvelles fonctions, limites connues).

**34. Passe de relecture finale.** Gate complète, relecture des entrées « NON VÉRIFIÉ », puis une session de test manuel :
 - 1024 et 2048, offload `cpu` et `sequentiel`, avec et sans LoRA turbo ;
 - annulation en cours de génération ;
 - file de 3 travaux avec redémarrage de l'appli au milieu ;
 - édition par image, aperçu intermédiaire, meilleur de N.

## BLOC H — À étudier seulement après l'étape 34

- **Hires-fix / img2img par SDEdit** : `latents=` et `sigmas=` sont publics, mais l'encodage VAE, le bruitage et la troncature des sigmas sont à écrire et non vérifiés.
- **Upscale** (Real-ESRGAN, SwinIR) : dépendance lourde sous Windows/sm_120, à tester dans un venv séparé.
- **ControlNet** : les checkpoints « 2505 » ne se croisent pas avec le 2.1 ; seulement si un contrôle 2.1 existe.

---

## Gabarit de consigne pour une étape

```
Étape <n> — <titre>.
Lis les « Règles permanentes » de PLAN_CHRONOLOGIQUE.md et la fin de CHANGELOG.md.
Fichiers à lire/modifier : <liste>.
Objectif et critère : <copie de l'étape>.
Interdits : générer des images, toucher config.json, changer un comportement hors étape.
Termine par la sortie de la gate (py_compile, pyflakes, pytest -q)
puis l'entrée CHANGELOG (fichiers, tests, choix non évidents, points NON VÉRIFIÉS).
```
