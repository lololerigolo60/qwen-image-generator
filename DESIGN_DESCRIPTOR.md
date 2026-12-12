# Design : Descripteur d'image (etapes 41-42)

Date : 2026-12-12. Statut : approuvé par l'utilisateur (demande initiale +
précisions du même jour : prompt de description dédié fin/précis ; les 13
modes sont des prompts système qui définissent l'angle de description,
adaptation au style imposé, pas fidélité).

## Intention

Bloc « Descripteur d'image » dans l'onglet Génération, sous le prompt :
bouton pour choisir une image, bouton pour la décrire avec ou sans mode
créatif, résultat dans une fenêtre dédiée sous le bloc, avec possibilité de
le copier dans la fenêtre prompt ou non.

## Décisions verrouillées par l'utilisateur

- Prompt de description spécifique : insister sur la finesse, très précise,
  avec beaucoup de détails. C'est l'entrée par défaut du menu (sans mode).
- Les 13 modes (11 « texte » + 2 « image » de modes_prompts.json) sont des
  prompts système : ils définissent sous quel angle le LLM décrit l'image.
  Pas une description fidèle mais une adaptation de l'image au style imposé
  par le mode.
- Le résultat est mis dans une fenêtre placée en dessous du prompt, copiable
  dans la fenêtre prompt ou non.

## Approches envisagées

- A (retenue) : bloc dédié sous le prompt avec fenêtre de résultat
  permanente + bouton « Copier dans le prompt ». Correspond exactement à la
  demande ; n'empiète pas sur les flux existants.
- B (rejetée) : réutiliser l'aperçu avant/après du prompteur (llm_resultat).
  Rejetée : l'aperçu est une fenêtre modale éphémère, l'utilisateur veut une
  fenêtre sous le prompt, et « copier ou non » laisse le prompt intact.
- C (rejetée) : intégrer au bouton « Décrire » de la galerie. Rejetée : la
  demande porte sur une image choisie par fichier, pas sur la sélection
  galerie.

## Choix techniques (mes calls, l'utilisateur peut corriger)

- Nouveau genre de file « llm_descriptor » (précédent : « llm_reecriture ») ;
  écriture directe dans la fenêtre de résultat, pas d'aperçu.
- SYSTEME_DESCRIPTION inchangé (flux existants + test T3 qui le pinnent) ;
  nouvelle constante SYSTEME_DESCRIPTION_FIN dans llm_local.py (anglais,
  terminée par _REGLE_SORTIE comme tous les prompts système).
- Menu du descripteur : sentinelle « (aucun) » (=> SYSTEME_DESCRIPTION_FIN)
  + les 13 titres (filtre « texte »/« image » ; i2i exclu, réservé à
  « Réécrire le prompt ») ; instantané au démarrage, résolution par clic via
  prompts_lib.charger_modes() (même principe que « Mode créatif » ; titre
  périmé => statut clair, pas de thread).
- « Copier dans le prompt » remplace le prompt (delete + insert +
  _sauver_config), comme « Appliquer » et le prompt négatif ; résultat vide
  => statut, rien n'est écrasé.
- Fenêtre de résultat en lecture seule (CTkTextbox state="disabled").
  Correctif 12/12/2026 (E43) : l'hypothèse initiale « l'écriture
  programmatique du consommateur fonctionne quand même » est FAUSSE sur ce
  stack (Tk 8.6 / customtkinter 6.0.0, vérifié en live) : insert() dans une
  CTkTextbox désactivée est silencieusement perdu. Le consommateur
  réactive la fenêtre autour de l'écriture (normal -> delete/insert ->
  disabled) ; regression couverte par un vrai widget
  (test_consommateur_ecrit_dans_une_vraie_fenetre_desactivee).
- Gardes, thread et libération VRAM calqués sur _demarrer_decrire /
  _thread_description : image choisie, _occupe, _llm_occupe, annulation
  Escape existante, liberer_memoire en finally.
- _fin_llm réactive le bouton « Décrire » du descripteur ; double de test
  _faux_app_llm_occupe étendu en conséquence.

## Non-objectifs

- Pas de modification des 13 gabarits ni du contrat modes_prompts.json.
- Pas de glisser-déposer (même ruling que ui_galerie T1.2).
- Pas d'inpainting, pas de nouvel onglet, pas de nouvelle dépendance.

## Découpage

- Etape 41 : logique (constante, _demarrer_descriptor, _thread_descriptor,
  _copier_descriptor, _fin_llm, consommateur « llm_descriptor »), 100 %
  sous TDD avec doubles SimpleNamespace (contrat existant du dépôt).
- Etape 42 : widgets (bloc dans _construire_zone_generation, aide pure
  _titres_modes_descripteur testée) + docs (readme.txt, README.md,
  CHANGELOG.md).