# Descripteur d'image : plan d'implémentation

> **Pour les agents :** SUB-SKILL REQUIS : utiliser superpowers:subagent-driven-development (recommandé) ou superpowers:executing-plans pour implémenter ce plan tâche par tâche. Les étapes utilisent la syntaxe de cases à cocher (`- [ ]`) pour le suivi.

**Goal :** Un bloc « Descripteur d'image » sous le prompt (onglet Génération) : choisir une image par fichier, la décrire avec le prompt de description fin dédié ou un des 13 modes créatifs comme angle de description, afficher le résultat dans une fenêtre dédiée et le copier dans le prompt ou non.

**Architecture :** Réutilisation maximale des mécanismes existants du prompteur LLM : nouveau genre de file « llm_descriptor » (précédent « llm_reecriture »), thread calqué sur _thread_description (resoudre_serveur, decrire_image(systeme=...), annulation, liberer_memoire en finally), gardes identiques à _demarrer_decrire. Nouvelle constante SYSTEME_DESCRIPTION_FIN dans llm_local.py ; SYSTEME_DESCRIPTION et modes_prompts.json inchangés.

**Tech Stack :** Python 3 stdlib, customtkinter, PIL ; pytest ; aucune dépendance nouvelle.

**Spec :** DESIGN_DESCRIPTOR.md (à la racine du dépôt, committed avec ce plan).

## Global Constraints

- Suite de tests : `.venv/Scripts/python.exe -m pytest -q` (~77 s ; 346 passed au commit caa755a, base de ce plan).
- pyflakes avec le python système (`python -m pyflakes <fichiers touchés>`) : aucun NOUVEAU warning ; préexistants tolérés : moteur.py:1060 'json', moteur.py:1389 'torch', lignes SimpleNamespace de tests/test_ui.py, tests/test_client_demo.py, tests/test_historique.py.
- Test environnemental instable : tests/test_serveur.py::test_toutes_les_routes_exigent_le_jeton (ConnectionError) ; si échec, relancer une fois et ledger le ruling.
- Prompts système en anglais, terminés par _REGLE_SORTIE (convention llm_local.py).
- Chaînes d'interface en français ; les tests n'assertent que des sous-chaînes sans accent sur les statuts (ou normalisent comme les tests existants).
- Commits « Etape NN : ... » terminés par `Co-Authored-By: Claude Code <noreply@anthropic.com>` ; entrée CHANGELOG.md par étape (heredoc citant bash pour préserver les accents UTF-8).
- Ne pas modifier : SYSTEME_DESCRIPTION, les 13 gabarits, prompts_lib.charger_modes, le contrat modes_prompts.json, les flux existants (llm_resultat, llm_reecriture, llm_negatif...).

## Review Focus

1. Menu périmé : modes_prompts.json modifié entre le démarrage et un clic (titre du menu absent du fichier) ; comportement attendu : statut clair, pas de thread, pas de crash. Pinné par test_demarrer_descriptor_mode_introuvable_statut (Tâche 1).
2. « Copier dans le prompt » sur résultat vide ; attendu : statut, le prompt existant n'est PAS écrasé. Pinné par la phase vide de test_copier_descriptor_remplace_le_prompt (Tâche 1).
3. Le bouton « Décrire » du descripteur doit revenir après chaque opération (_fin_llm), sinon mort après la première description ; état occupé partagé avec le reste du prompteur (pas de second thread pendant une analyse vision). Pinné par test_fin_llm_reactive_le_bouton_descriptor et l'extension de test_llm_deja_en_cours_refuse_un_deuxieme_operation (Tâche 1).
4. Le gabarit i2i (« Réécrire le prompt », onglet Édition) ne doit PAS figurer au menu du descripteur ; attendu : menu = les 13 (texte + image). Pinné par test_titres_modes_descripteur_filtre_i2i (Tâche 2).
5. Double-clic pendant une description vision ; attendu : refus par statut, pas de second thread ni de double chargement VRAM, et la VRAM est rendue après coup. Pinné par l'extension du test de garde et par test_thread_descriptor_poste_llm_descriptor (Tâche 1).

---

### Task 1 : Logique du descripteur (LLM + file + consommateur) — Etape 41

**Files:**
- Modify: `llm_local.py` (après SYSTEME_DESCRIPTION, ~L118)
- Modify: `ui_prompteur.py` (constante module en tête ; méthodes après _thread_description ~L556 ; ligne dans _fin_llm ~L571)
- Modify: `ui.py` (consommateur `_traiter_element`, branche après « llm_reecriture » ~L422)
- Test: `tests/test_llm_local.py` (près des tests SYSTEME_DESCRIPTION ~L334)
- Test: `tests/test_ui.py` (double `_faux_app_llm_occupe` L554-593 ; test de garde L596-611 ; nouveaux tests après test_consommateur_llm_reecriture_cible_instruction ~L768)

**Interfaces:**
- Consumes : prompts_lib.charger_modes() (existant) ; llm_local.resoudre_serveur / decrire_image / liberer_memoire / LlmError / LlmAnnulee / _REGLE_SORTIE (existants) ; pattern file `("llm_...", ...)` et doubles SimpleNamespace (existants).
- Produces : `llm_local.SYSTEME_DESCRIPTION_FIN` (str) ; `ui_prompteur.SENTINELLE_DESCRIPTOR` (str, valeur « (aucun) ») ; `Application._demarrer_descriptor()` ; `Application._thread_descriptor(chemin, serveur="", systeme="")` poste `("llm_descriptor", texte)` ; `Application._copier_descriptor()` ; branche consommateur « llm_descriptor » ; widgets attendus par les méthodes (noms pinnés pour la Tâche 2) : `self._chemin_descriptor` (str), `self.option_mode_descriptor.get()`, `self.bouton_descriptor`, `self.zone_descriptor_resultat.get/delete/insert`.

- [ ] **Step 1 (RED) : écrire le test de la constante dans tests/test_llm_local.py**

```python
def test_systeme_description_fin_exige_precision():
    """Etape 41 : prompt système dédié du descripteur d'image ; il doit
    insister sur la finesse (très précise, beaucoup de détails) et se
    terminer par _REGLE_SORTIE comme tous les prompts système."""
    assert len(llm_local.SYSTEME_DESCRIPTION_FIN) > 50
    assert "precision" in llm_local.SYSTEME_DESCRIPTION_FIN.lower()
    assert llm_local.SYSTEME_DESCRIPTION_FIN.endswith(llm_local._REGLE_SORTIE)
```

Run: `.venv/Scripts/python.exe -m pytest tests/test_llm_local.py -q -k systeme_description_fin`
Expected: FAIL, AttributeError sur SYSTEME_DESCRIPTION_FIN.

- [ ] **Step 2 (GREEN) : ajouter SYSTEME_DESCRIPTION_FIN dans llm_local.py, juste après SYSTEME_DESCRIPTION (~L118)**

```python
SYSTEME_DESCRIPTION_FIN = (
    "The user sends you ONE image. Describe it with extreme precision and "
    "rich detail, as a text-to-image prompt: every visible subject, pose, "
    "expression, clothing and accessories, composition, camera angle, "
    "lighting and its direction, materials, textures, exact colour shades "
    "and background details, down to the small marks a close observer "
    "would notice. Only concrete visual elements visible in the image.\n"
    + _REGLE_SORTIE)
```

Run: la commande du Step 1. Expected: PASS.

- [ ] **Step 3 (RED) : tests du descripteur dans tests/test_ui.py**

3a. Étendre le double `_faux_app_llm_occupe` (ajouter ces attributs, à la suite de bouton_recrire, commentaire « etape 41 (descripteur) ») :

```python
        bouton_descriptor=boutons,
        option_mode_descriptor=SimpleNamespace(get=lambda: "(aucun)"),
        _chemin_descriptor="a.png",
        zone_descriptor_resultat=SimpleNamespace(
            get=lambda *a: "", delete=lambda *a: None,
            insert=lambda *a: None),
```

3b. Étendre la boucle de test_llm_deja_en_cours_refuse_un_deuxieme_operation :

```python
    for methode in (ui.Application._demarrer_llm,
                    ui.Application._demarrer_negatif,
                    ui.Application._demarrer_modification,
                    ui.Application._demarrer_serie,
                    ui.Application._demarrer_mode,   # etape 36
                    ui.Application._demarrer_descriptor):   # etape 41
```

(Le double a _chemin_descriptor="a.png" et _llm_occupe=True : la garde
_llm_occupe doit refuser AVANT tout thread.)

3c. Ajouter les nouveaux tests (après test_consommateur_llm_reecriture_cible_instruction) :

```python
def test_demarrer_descriptor_sans_image_statut(monkeypatch):
    """Descripteur sans image choisie : statut clair, pas de thread."""
    import ui
    app = _faux_app_llm_occupe(monkeypatch, False)
    app._chemin_descriptor = ""
    statuts = []
    app._statut = statuts.append
    ui.Application._demarrer_descriptor(app)
    assert _FauxThreadLLM.lances == []
    assert statuts and "image" in statuts[-1].lower()


def test_demarrer_descriptor_defaut_utilise_systeme_fin(monkeypatch):
    """Menu sur la sentinelle « (aucun) » : SYSTEME_DESCRIPTION_FIN part au
    thread (pas de lecture de modes_prompts.json)."""
    import llm_local
    import ui
    app = _faux_app_llm_occupe(monkeypatch, False)
    ui.Application._demarrer_descriptor(app)
    assert len(_FauxThreadLLM.lances) == 1
    assert app._llm_occupe is True
    assert _FauxThreadLLM.lances[0][0] == "a.png"      # chemin en instantané
    assert _FauxThreadLLM.lances[0][-1] == llm_local.SYSTEME_DESCRIPTION_FIN


def test_demarrer_descriptor_utilise_le_systeme_du_mode(monkeypatch):
    """Un mode sélectionné : son gabarit est résolu par clic (reload du
    fichier) et passe au thread en dernier argument."""
    import prompts_lib
    import ui
    modes = [{"id": "photo", "titre": "Photo réaliste", "type": "texte",
              "systeme": "GABARIT PHOTO"}]
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: modes)
    app = _faux_app_llm_occupe(monkeypatch, False)
    app.option_mode_descriptor = SimpleNamespace(get=lambda: "Photo réaliste")
    ui.Application._demarrer_descriptor(app)
    assert len(_FauxThreadLLM.lances) == 1
    assert _FauxThreadLLM.lances[0][-1] == "GABARIT PHOTO"


def test_demarrer_descriptor_mode_introuvable_statut(monkeypatch):
    """Review Focus 1 : titre de menu absent de modes_prompts.json (menu
    périmé) : statut clair nommant le fichier, pas de thread."""
    import prompts_lib
    import ui
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: [])
    app = _faux_app_llm_occupe(monkeypatch, False)
    app.option_mode_descriptor = SimpleNamespace(get=lambda: "Photo réaliste")
    statuts = []
    app._statut = statuts.append
    ui.Application._demarrer_descriptor(app)
    assert _FauxThreadLLM.lances == []
    assert statuts and "modes_prompts.json" in statuts[-1]


def test_thread_descriptor_poste_llm_descriptor(monkeypatch):
    """Review Focus 5 : le thread poste (« llm_descriptor », texte) avec le
    système passé, et la VRAM est rendue (même contrat que
    _thread_description)."""
    import llm_local
    import ui
    app = _faux_app_llm()
    appels = {}
    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url: appels.setdefault("libere", url))
    monkeypatch.setattr(llm_local, "decrire_image",
                        lambda chemin, **k: appels.setdefault("kw", k)
                        and "description")   # setdefault renvoie k (vrai)
    ui.Application._thread_descriptor(app, "a.png", systeme="GAB")
    assert appels["kw"]["systeme"] == "GAB"
    assert appels.get("libere") == "http://x"
    assert app.file.get_nowait() == ("llm_descriptor", "description")
    assert app.file.empty()


def test_consommateur_llm_descriptor_ecrit_dans_la_fenetre():
    """La branche « llm_descriptor » appelle _fin_llm puis écrit le texte
    dans la fenêtre de résultat (pas d'aperçu avant/après)."""
    from types import SimpleNamespace
    import ui
    actions = []
    app = SimpleNamespace(
        _fin_llm=lambda: actions.append("fin"),
        _afficher_apercu_llm=lambda *a: actions.append("apercu"),
        zone_descriptor_resultat=SimpleNamespace(
            delete=lambda *a: actions.append("delete"),
            insert=lambda i, t: actions.append(("insert", t))),
        _statut=lambda m: None,
    )
    ui.Application._traiter_element(
        app, ("llm_descriptor", "une description"), SimpleNamespace())
    assert actions[0] == "fin"
    assert "delete" in actions
    assert ("insert", "une description") in actions
    assert "apercu" not in actions


def test_copier_descriptor_remplace_le_prompt():
    """Review Focus 2 : « Copier dans le prompt » remplace texte_prompt
    (comme « Appliquer » et le prompt négatif) et sauvegarde ; résultat
    vide : statut seulement, rien n'est écrasé."""
    from types import SimpleNamespace
    import ui
    actions = []
    app = SimpleNamespace(
        zone_descriptor_resultat=SimpleNamespace(get=lambda *a: "  un texte  "),
        texte_prompt=SimpleNamespace(
            delete=lambda *a: actions.append("delete"),
            insert=lambda i, t: actions.append(("insert", t))),
        _sauver_config=lambda: actions.append("sauver"),
        _statut=lambda m: None,
    )
    ui.Application._copier_descriptor(app)
    assert actions[0] == "delete"
    assert ("insert", "un texte") in actions      # stripped
    assert "sauver" in actions

    app.zone_descriptor_resultat = SimpleNamespace(get=lambda *a: "   ")
    del actions[:]
    ui.Application._copier_descriptor(app)
    assert actions == []                           # vide : pas d'écriture


def test_fin_llm_reactive_le_bouton_descriptor(monkeypatch):
    """Review Focus 3 : _fin_llm réactive bouton_descriptor (sinon mort
    après la première description)."""
    from types import SimpleNamespace
    import ui
    app = _faux_app_llm_occupe(monkeypatch, True)
    etats_btn = []
    app.bouton_descriptor = SimpleNamespace(
        configure=lambda **k: etats_btn.append(k))
    ui.Application._fin_llm(app)
    assert {"state": "normal"} in etats_btn
```

Run: `.venv/Scripts/python.exe -m pytest tests/test_ui.py -q -k "descriptor or refuse_un_deuxieme"`
Expected: FAIL, AttributeError (_demarrer_descriptor / _copier_descriptor / _thread_descriptor absents ; le test de garde étendu échoue aussi).

- [ ] **Step 4 (GREEN) : implémenter dans ui_prompteur.py et ui.py**

4a. ui_prompteur.py, constante au niveau module (près des autres constantes) :

```python
# Etape 41 : entrée par défaut du menu du descripteur d'image ; associée
# à llm_local.SYSTEME_DESCRIPTION_FIN (description fine dédiée).
SENTINELLE_DESCRIPTOR = "(aucun)"
```

4b. ui_prompteur.py, après _thread_description (avant _fin_llm) :

```python
    def _demarrer_descriptor(self):
        """Bouton « Décrire » du descripteur d'image (étape 41) : décrit
        l'image choisie (fichier) avec le mode sélectionné comme angle de
        description, ou avec le prompt de description fin par défaut.
        Mêmes gardes que _demarrer_decrire ; le résultat passe par le
        genre « llm_descriptor » (fenêtre dédiée, jamais d'écrasement
        direct du prompt)."""
        if not self._chemin_descriptor:
            self._statut("Descripteur : choisissez d'abord une image.")
            return
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        titre = self.option_mode_descriptor.get()
        if titre == SENTINELLE_DESCRIPTOR:
            systeme = llm_local.SYSTEME_DESCRIPTION_FIN
        else:
            mode = next((m for m in prompts_lib.charger_modes()
                         if m["titre"] == titre), None)
            if mode is None:
                self._statut("Mode créatif introuvable : modes_prompts.json "
                             "absent ou incomplet.")
                return
            systeme = mode["systeme"]
        self._llm_occupe = True
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_descriptor.configure(state="disabled")
        self._statut(f"Descripteur : analyse « {titre} » (le premier appel "
                     "peut charger le modèle vision, ~1 min)…")
        threading.Thread(
            target=self._thread_descriptor,
            args=(self._chemin_descriptor,
                  self._reglages.get("llm_serveur", ""), systeme),
            daemon=True).start()

    def _thread_descriptor(self, chemin, serveur="", systeme=""):
        """Thread du descripteur (étape 41) : même pattern que
        _thread_description (aucun widget lu, file uniquement, annulation
        vérifiée, VRAM rendue en finally) mais poste « llm_descriptor »
        (texte seul) : le résultat va dans la fenêtre dédiée du
        descripteur, pas dans l'aperçu avant/après."""
        url = None
        try:
            url = llm_local.resoudre_serveur(serveur, timeout=3)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            texte = llm_local.decrire_image(
                chemin, url=url, annulation=self._annulation_llm,
                systeme=systeme)
            if self._annulation_llm.is_set():
                self.file.put(("llm_annule",))
                return
            self.file.put(("llm_descriptor", texte))
        except llm_local.LlmAnnulee:
            self.file.put(("llm_annule",))
        except llm_local.LlmError as exc:
            self.file.put(("llm_erreur", str(exc)))
        finally:
            if url is not None:
                llm_local.liberer_memoire(url)  # best effort, ne lève jamais

    def _copier_descriptor(self):
        """Bouton « Copier dans le prompt » (étape 41) : remplace le prompt
        par le résultat du descripteur (mêmes règles que « Appliquer » et
        le prompt négatif : remplacement, prompt ré-éditable ensuite).
        Résultat vide : statut, aucune écriture."""
        texte = self.zone_descriptor_resultat.get("1.0", "end").strip()
        if not texte:
            self._statut("Descripteur : rien à copier, décrivez d'abord "
                         "une image.")
            return
        self.texte_prompt.delete("1.0", "end")
        self.texte_prompt.insert("1.0", texte)
        self._sauver_config()
        self._statut("Descripteur : résultat copié dans le prompt "
                     "(champ précédent remplacé).")
```

4c. ui_prompteur.py, dans _fin_llm, après la ligne bouton_recrire (~L571) :

```python
        self.bouton_descriptor.configure(state="normal")   # etape 41
```

4d. ui.py, dans _traiter_element, branche après « llm_reecriture » (avant « llm_erreur », ~L423) :

```python
        elif genre == "llm_descriptor":
            # Etape 41 : descripteur d'image : le texte va dans la fenêtre
            # de résultat sous le prompt (pas d'aperçu avant/après).
            self._fin_llm()
            self.zone_descriptor_resultat.delete("1.0", "end")
            self.zone_descriptor_resultat.insert("1.0", element[1])
            self._statut("Descripteur : description prête.")
```

Run: la commande du Step 3. Expected: PASS sur tout le sous-ensemble.

- [ ] **Step 5 : porte complète Tâche 1**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: 355 passed (346 + 9 nouveaux ; le test de garde étendu compte dans les 346).
Run: `python -m pyflakes llm_local.py ui_prompteur.py ui.py`
Expected: aucun warning.

- [ ] **Step 6 : CHANGELOG + commit**

Ajouter l'entrée E41 à CHANGELOG.md (heredoc citant bash, accents UTF-8) décrivant : descripteur d'image (logique), SYSTEME_DESCRIPTION_FIN, genre « llm_descriptor », gardes/Vram comme les autres opérations LLM, 9 tests, docs complètes à l'étape 42.

```bash
git add llm_local.py ui_prompteur.py ui.py tests/test_llm_local.py tests/test_ui.py CHANGELOG.md
git commit -m "Etape 41 : descripteur d'image (logique) : SYSTEME_DESCRIPTION_FIN (prompt système fin/précis, anglais, _REGLE_SORTIE) ; _demarrer_descriptor (gardes image/_occupe/_llm_occupe, sentinelle « (aucun) » => prompt dédié, mode résolu par clic, titre périmé => statut) ; _thread_descriptor (poste « llm_descriptor », VRAM libérée en finally) ; _copier_descriptor (remplace le prompt, résultat vide => rien) ; _fin_llm réactive bouton_descriptor ; consommateur « llm_descriptor » dans ui.py ; double _faux_app_llm_occupe étendu ; 9 tests ; docs à l'étape 42

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2 : Widgets du bloc + documentation — Etape 42

**Files:**
- Modify: `ui_generation.py` (import prompts_lib en tête ~L28 ; helper au niveau module ; bloc dans _construire_zone_generation entre texte_prompt (~L45) et le label « Prompt négatif » (~L47) ; méthode _choisir_image_descriptor)
- Test: `tests/test_ui.py`
- Modify: `readme.txt`, `README.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes (Tâche 1) : SENTINELLE_DESCRIPTOR, Application._demarrer_descriptor, Application._copier_descriptor, Application._thread_descriptor, genre « llm_descriptor », self._chemin_descriptor, self.option_mode_descriptor, self.bouton_descriptor, self.zone_descriptor_resultat.
- Produces : `ui_generation._titres_modes_descripteur()` (list[str]) ; widgets `self.bouton_choisir_descriptor`, `self.option_mode_descriptor`, `self.bouton_descriptor`, `self.zone_descriptor_resultat`, `self.bouton_copier_descriptor` ; attribut `self._chemin_descriptor` initialisé à "".

- [ ] **Step 1 (RED) : test du helper dans tests/test_ui.py**

```python
def test_titres_modes_descripteur_filtre_i2i(monkeypatch):
    """Review Focus 4 : le menu du descripteur liste les 13 modes
    (texte + image) ; le gabarit i2i (réécriture, onglet Édition) en est
    exclu."""
    import prompts_lib
    import ui_generation
    modes = [{"id": "photo", "titre": "Photo réaliste", "type": "texte",
              "systeme": "G1"},
             {"id": "sujet_seul", "titre": "Seulement le sujet",
              "type": "image", "systeme": "G2"},
             {"id": "reecriture_i2i", "titre": "Réécrire le prompt",
              "type": "i2i", "systeme": "G3"}]
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: modes)
    assert ui_generation._titres_modes_descripteur() == [
        "Photo réaliste", "Seulement le sujet"]
```

Run: `.venv/Scripts/python.exe -m pytest tests/test_ui.py -q -k titres_modes_descripteur`
Expected: FAIL, AttributeError (_titres_modes_descripteur absent).

- [ ] **Step 2 (GREEN) : helper dans ui_generation.py**

En tête : ajouter `import prompts_lib` (après `import historique`, avant `from PIL import Image`). Au niveau module (avant class GenerationMixin) :

```python
def _titres_modes_descripteur():
    """Etape 42 : titres des modes éligibles au descripteur d'image
    (les 13 : « texte » + « image ») ; le gabarit i2i est réservé à
    « Réécrire le prompt » (onglet Édition) et en est exclu."""
    return [m["titre"] for m in prompts_lib.charger_modes()
            if m["type"] in ("texte", "image")]
```

Run: la commande du Step 1. Expected: PASS.

- [ ] **Step 3 : bloc widgets dans _construire_zone_generation**

Insérer entre le bloc texte_prompt (après son bind FocusOut) et le label « Prompt négatif » :

```python
        # Etapes 41-42 : descripteur d'image (prompt de description fin
        # dédié ou mode créatif comme angle de description) ; résultat
        # dans une fenêtre sous le bloc, copiable dans le prompt ou non.
        self._chemin_descriptor = ""
        ctk.CTkLabel(s, text="Descripteur d'image", anchor="w",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=8,
                                                     pady=(8, 0))
        ligne_descriptor = ctk.CTkFrame(s, fg_color="transparent")
        ligne_descriptor.pack(fill="x", padx=8, pady=(2, 0))
        self.bouton_choisir_descriptor = ctk.CTkButton(
            ligne_descriptor, text="Choisir une image…", width=140,
            command=self._choisir_image_descriptor)
        self.bouton_choisir_descriptor.pack(side="left")
        self.option_mode_descriptor = ctk.CTkOptionMenu(
            ligne_descriptor,
            values=[SENTINELLE_DESCRIPTOR] + _titres_modes_descripteur(),
            width=200)
        self.option_mode_descriptor.pack(side="left", padx=(6, 0))
        self.bouton_descriptor = ctk.CTkButton(
            ligne_descriptor, text="Décrire", width=100,
            command=self._demarrer_descriptor)
        self.bouton_descriptor.pack(side="left", padx=(6, 0))
        self.zone_descriptor_resultat = ctk.CTkTextbox(
            s, height=70, state="disabled")
        self.zone_descriptor_resultat.pack(fill="x", padx=8, pady=(4, 0))
        self.bouton_copier_descriptor = ctk.CTkButton(
            s, text="Copier dans le prompt", width=170,
            command=self._copier_descriptor)
        self.bouton_copier_descriptor.pack(anchor="w", padx=8, pady=(2, 4))
```

`SENTINELLE_DESCRIPTOR` s'importe depuis ui_prompteur (ui_generation importe déjà ce qui est nécessaire ; ajouter l'import en tête de méthode documenté si l'usage local l'exige, comme les imports paresseux de ce module, sinon en tête du fichier).

Méthode _choisir_image_descriptor (dans GenerationMixin, après _construire_zone_generation) :

```python
    def _choisir_image_descriptor(self):
        """Bouton « Choisir une image… » du descripteur (étape 42) :
        boîte de dialogue fichier ; chemin instantané (le thread ne lit
        jamais les widgets). Pas de glisser-déposer (ruling ui_galerie
        T1.2)."""
        from tkinter import filedialog  # import paresseux : convention du module
        chemin = filedialog.askopenfilename(
            parent=self, title="Choisir une image à décrire",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")],
            initialdir=self._reglages.get("dossier_sortie") or None)
        if chemin:
            self._chemin_descriptor = chemin
            self._statut(f"Descripteur : image choisie "
                         f"({os.path.basename(chemin)}).")
```

Run: `.venv/Scripts/python.exe -m py_compile ui_generation.py` puis `.venv/Scripts/python.exe -m pytest -q`
Expected: compile OK ; suite 356 passed (la construction des widgets n'est pas testée tête nue dans ce dépôt, comme les autres zones ; le suite verte prouve non-régression).

- [ ] **Step 4 : documentation**

- readme.txt : lire les sections ; ajouter une puce au bout de la section décrivant l'onglet Génération / le prompt (à côté des entrants du prompteur) : « Descripteur d'image (étapes 41-42) : sous le prompt, choisir une image (bouton), la décrire avec le prompt de description dédié (très précis, très détaillé) ou un des 13 modes créatifs comme angle de description (adaptation au style imposé, pas fidélité) ; résultat dans une fenêtre dédiée, « Copier dans le prompt » remplace le prompt ou non. » ; mettre à jour la section 19 (LIMITES) : décompte des tests (346 -> valeur réelle de la suite) et ajouter « descripteur d'image » à la liste « testés mais pas réellement exécutés ».
- README.md : titre « Fonctions avancées (étapes 12 à 40) » -> « (étapes 12 à 42) » ; ajouter à la phrase finale « , descripteur d'image sous le prompt (étapes 41-42) ». NE PAS toucher la ligne « 327 au total » (minor différé M4, décision utilisateur).
- CHANGELOG.md : entrée E42 (widgets + docs, 1 test, décompte réel).

- [ ] **Step 5 : porte complète Tâche 2**

Run: `python -m pyflakes ui_generation.py` ; `.venv/Scripts/python.exe -m pytest -q`
Expected: pyflakes sans nouveau warning ; suite 356 passed.

- [ ] **Step 6 : commit**

```bash
git add ui_generation.py tests/test_ui.py readme.txt README.md CHANGELOG.md
git commit -m "Etape 42 : descripteur d'image (interface + docs) : bloc sous le prompt dans l'onglet Génération (« Choisir une image… » via filedialog, menu des 13 modes via _titres_modes_descripteur (i2i exclu), « Décrire », fenêtre de résultat lecture seule, « Copier dans le prompt ») ; 1 test ; readme.txt/README.md/CHANGELOG.md (E42, décompte de tests)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```