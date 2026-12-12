# Plan de portage des procédures Qwen-Image 2.1 de ComfyUI (étapes 35 à 40)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Intégrer dans l'application les procédures de la couche prompts LLM du workflow ComfyUI « Qwen_image_2.1_031126.json » : 13 gabarits créatifs, 2 analyses d'image, la réécriture i2i et les réglages échantillonneur, sans ComfyUI et sans inpainting.

**Architecture:** Portage piloté par données : les gabarits sont extraits une fois dans `modes_prompts.json`, lus par `prompts_lib.charger_modes()` (stdlib, même contrat que `prompts.json`). L'UI réutilise les mécanismes LLM existants : `_thread_llm` étendu d'une surcharge `systeme`, `_thread_description` étendu d'un `systeme`, un nouveau message de file `"llm_reecriture"` pour l'onglet Édition, et l'aperçu avant/après existant. Le moteur de génération (moteur.py, diffusers 0.43.0) n'est pas touché.

**Tech Stack:** Python 3, customtkinter (UI), stdlib uniquement pour prompts_lib.py / llm_local.py / configuration.py, pytest avec doublages (aucun appel LLM réel, aucune génération réelle).

**Spec:** Ce fichier est autonome (demande de l'utilisateur du 12/12/2026 : « ne tient pas compte du plan déjà présent dans le répertoire, fais moi un autre fichier plan »). La section 0 ci-dessous tient lieu de spec validée ; PLAN_CHRONOLOGIQUE.md n'est consulté que pour l'historique des étapes (la numérotation des commits continue après l'étape 34).

## 0. Contexte et périmètre (spec)

### 0.1 Source analysée

`D:\ComfyUI_windows_portable\ComfyUI\user\default\workflows\Qwen_image_2.1_031126.json` (260 Ko) : workflow Qwen-Image-2.1 complet (KSampler [seed, fixed, 25, cfg 1, euler, simple], TextEncodeQwenImage21, QwenImage21Cache, ResolutionSelector, SaveImageAdvanced png/8-bit/sRGB, nœuds Ollama, 13 nœuds JjkText « prompt system », un PrimitiveStringMultiline « Text (System Prompt) » de 10 308 caractères).

Le second workflow trouvé (`image_qwen_image_instantx_inpainting_controlnet.json`) utilise l'ANCIENNE pile Qwen-Image (fp8_e4m3fn + qwen2.5_vl_7b + ancien VAE) et est l'inpainting/ControlNet : EXCLU (choix utilisateur « on va faire a) sans l'inpainting » ; RECHERCHE.md §7.3 confirme par ailleurs qu'aucun pipeline 2.1 ne gère masque/strength).

### 0.2 Constat : le cœur de génération correspond déjà

L'application fait déjà tourner Qwen-Image-2.1 comme ComfyUI (pipeline diffusers `QwenImage21Pipeline`, modèle nvfp4 de config.json, LoRA turbo, VAE texture-fix, aperçus, gestion VRAM, PNG 8-bit sRGB). Nœuds ComfyUI sans équivalent à porter : QwenImage21Cache et PurgeVRAM (perf seule, l'app a `vider_memoire`), SaveImageAdvanced (déjà équivalent), TextGenerate (couvert par Ollama), PromptArchitectAnalyze (SQLite propriétaire), outpainting/upscale/hires-fix (hors périmètre). Le SEUL écart réel est la couche prompts LLM.

### 0.3 Périmètre (6 tâches, étapes 35 à 40)

- É35 / T1 : extraction des 14 gabarits vers `modes_prompts.json` + `prompts_lib.charger_modes()`.
- É36 / T2 : ligne « Mode créatif » dans le prompteur (11 modes texte) via `_thread_llm` surchargé.
- É37 / T3 : modes d'analyse d'image (« sujet_seul », « style_image », type « image ») via `decrire_image(systeme=...)` sur l'image sélectionnée dans la galerie.
- É38 / T4 : bouton « Réécrire le prompt » dans l'onglet Édition (gabarit i2i « Text (System Prompt) »), résultat dans `champ_instruction`.
- É39 / T5 : OPTIONNELLE : case « combiner les analyses » (description complète + sujet seul + style artistique, concaténées).
- É40 / T6 : preset « ComfyUI 2.1 » (25 steps, euler, cfg 1) + documentation (readme.txt, README.md, CHANGELOG.md).

Correspondance des gabarits ComfyUI (titre du nœud vérifié le 12/12/2026) :

| Titre du nœud | id | titre affiché | type |
|---|---|---|---|
| prompt system 1_photo | photo | Photo réaliste | texte |
| prompt system 2_surrealism | surrealisme | Surréalisme | texte |
| prompt system 3_character style | style_personnage | Style de personnage | texte |
| prompt system 4_Prompt variation | variation | Variation de prompt | texte |
| prompt system 5_Prompt_seulement le sujet | sujet_seul | Seulement le sujet (analyse d'image) | image |
| prompt system 6_prompt enhancer | enhancer | Amélioration de prompt | texte |
| prompt system 7_random_prompt | aleatoire | Prompt aléatoire | texte |
| prompt system 8_humour_prompt | humour | Humour | texte |
| prompt system 9_poetic and song_prompt | poesie_chanson | Poésie et chanson | texte |
| prompt system 10_artistique enhancer | enhancer_artistique | Amélioration artistique | texte |
| prompt system 11_style | style_image | Style artistique (analyse d'image) | image |
| prompt system 12_Science-fiction | science_fiction | Science-fiction | texte |
| prompt system 13_Retro futurism | retro_futurisme | Rétro-futurisme | texte |
| Text (System Prompt) (PrimitiveStringMultiline) | reecriture_i2i | Réécriture i2i | i2i |

Le type « i2i » n'apparaît PAS dans le menu du prompteur (il sert à T4). Les gabarits sont recopiés VERBATIM (fidélité à la source, aucune réécriture).

## Global Constraints

- prompts_lib.py, llm_local.py et configuration.py restent 100 % stdlib (aucun import customtkinter/torch/diffusers).
- Messages visibles en français ; identifiants ASCII sans accents (convention du dépôt).
- Aucun appel LLM ni génération réelle dans les tests : doublages monkeypatch, `_FauxThreadLLM` (tests/test_ui.py:541) et `FakePipeline` (tests/conftest.py).
- Gate à chaque tâche : `python -m py_compile *.py`, `python -m pyflakes *.py` (les 2 avis préexistants sont tolérés, aucun nouveau), `python -m pytest -q` (329 passed au 12/12/2026).
- Fichiers de données (modes_prompts.json, presets.json, prompts.json, config.json) jamais édités à la main : générés par code/script puis commités.
- moteur.py, pipeline, diffusers, clés de config.json : NON touchés (le preset est une donnée, pas une clé nouvelle).
- Changements chirurgicaux : les méthodes existantes ne sont modifiées qu'aux ancrages indiqués ; style et commentaires existants préservés.
- Un commit par tâche sur main, message « Etape NN : ... » (numérotation continue après l'étape 34 de PLAN_CHRONOLOGIQUE.md), termine par la ligne `Co-Authored-By: Claude Code <noreply@anthropic.com>`.
- CLAUDE.md : lire avant d'écrire, code minimal, pas d'abstraction speculative.

## Review Focus

1. `modes_prompts.json` absent ou corrompu (clone neuf, suppression manuelle) : l'app doit démarrer, le menu afficher « (aucun) », un clic donner un statut français clair, jamais d'exception. Pinné par T1 (`test_charger_modes_absent_vide`, `test_charger_modes_corrompu_vide`) et T2 (`test_demarrer_mode_mode_absent_statut`).
2. Mode créatif pendant une génération en cours (`_occupe`) : refus par statut, aucun thread (pas de partage VRAM avec le LLM). Pinné par T2 (`_demarrer_mode` ajouté au test existant `test_llm_deja_en_cours_refuse_un_deuxieme_operation`).
3. Annulation Échap pendant une opération de mode : `llm_annule` puis `_fin_llm` doit réactiver `bouton_mode_creatif` et `bouton_recrire` (sinon boutons morts à jamais). Pinné par T2/T4 (extension de `test_fin_llm_remet_letat_occupe` + mise à jour de `_faux_app_llm_occupe`).
4. « Appliquer » de l'aperçu issu de la réécriture doit écrire dans `champ_instruction` (Édition) et NON dans `texte_prompt` : la cible silencieusement erronée corromprait le prompt de génération. Pinné par T4 (`test_consommateur_llm_reecriture_cible_instruction`).
5. Ajout du paramètre `systeme` à `decrire_image` : le comportement par défaut du bouton « Décrire » existant (SYSTEME_DESCRIPTION) ne doit pas changer. Pinné par T3 (`test_decrire_image_systeme_par_defaut_inchange`).

---

### Task 1 (Etape 35) : extraction des gabarits et `prompts_lib.charger_modes()`

**Files:**
- Create: `modes_prompts.json` (à la racine du dépôt, à côté de prompts.json)
- Modify: `prompts_lib.py` (après la fin du fichier, ~ligne 82)
- Test: `tests/test_prompts_lib.py` (ajouter en fin de fichier)

**Interfaces:**
- Produces: `prompts_lib.CHEMIN_MODES` (str, chemin absolu de modes_prompts.json) ; `prompts_lib._TYPES_MODE = ("texte", "image", "i2i")` ; `prompts_lib.charger_modes(chemin: str | None = None) -> list` rendiant une liste de dicts `{"id": str, "titre": str, "type": str, "systeme": str}` triés dans l'ordre du fichier, entrées invalides filtrées, ids dupliqués ignorés (le premier gagne), fichier absent/vide/corrompu -> `[]` sans exception.

- [ ] **Step 1 : générer `modes_prompts.json` (script unique, non conservé)**

Exécuter une fois le snippet Python suivant depuis la racine du dépôt (il lit le workflow ComfyUI et écrit le JSON ; le script n'est PAS commité, seul le JSON l'est) :

```python
import json

WF = r"D:\ComfyUI_windows_portable\ComfyUI\user\default\workflows\Qwen_image_2.1_031126.json"
CORRESPONDANCE = [
    ("prompt system 1_photo", "photo", "Photo réaliste", "texte"),
    ("prompt system 2_surrealism", "surrealisme", "Surréalisme", "texte"),
    ("prompt system 3_character style", "style_personnage", "Style de personnage", "texte"),
    ("prompt system 4_Prompt variation", "variation", "Variation de prompt", "texte"),
    ("prompt system 5_Prompt_seulement le sujet", "sujet_seul", "Seulement le sujet (analyse d'image)", "image"),
    ("prompt system 6_prompt enhancer", "enhancer", "Amélioration de prompt", "texte"),
    ("prompt system 7_random_prompt", "aleatoire", "Prompt aléatoire", "texte"),
    ("prompt system 8_humour_prompt", "humour", "Humour", "texte"),
    ("prompt system 9_poetic and song_prompt", "poesie_chanson", "Poésie et chanson", "texte"),
    ("prompt system 10_artistique enhancer", "enhancer_artistique", "Amélioration artistique", "texte"),
    ("prompt system 11_style", "style_image", "Style artistique (analyse d'image)", "image"),
    ("prompt system 12_Science-fiction", "science_fiction", "Science-fiction", "texte"),
    ("prompt system 13_Retro futurism", "retro_futurisme", "Rétro-futurisme", "texte"),
    ("Text (System Prompt)", "reecriture_i2i", "Réécriture i2i", "i2i"),
]

def gabarit(titre):
    with open(WF, encoding="utf-8") as f:
        donnees = json.load(f)
    for noeud in donnees["nodes"]:
        if noeud.get("title") == titre and noeud.get("widgets_values"):
            return str(noeud["widgets_values"][0])
    raise SystemExit(f"noeud introuvable : {titre}")

modes = [{"id": i, "titre": t, "type": ty, "systeme": gabarit(ti)}
         for ti, i, t, ty in CORRESPONDANCE]
with open("modes_prompts.json", "w", encoding="utf-8") as f:
    json.dump({"modes": modes}, f, indent=2, ensure_ascii=False)
print(len(modes), "modes écrits")
```

- [ ] **Step 2 : vérifier le fichier généré**

Run: `python -c "import prompts_lib, json; d = json.load(open('modes_prompts.json', encoding='utf-8')); assert len(d['modes']) == 14; assert all(m['systeme'].strip() for m in d['modes']); print('ok')"`
Expected: `ok` (14 entrées, toutes avec un gabarit non vide).

- [ ] **Step 3 : écrire les tests qui échouent**

Dans `tests/test_prompts_lib.py` (imports existants conservés ; ajouter `import json` si absent) :

```python
def test_charger_modes_absent_vide(tmp_path):
    assert prompts_lib.charger_modes(str(tmp_path / "absent.json")) == []

def test_charger_modes_corrompu_vide(tmp_path):
    f = tmp_path / "modes.json"
    f.write_text("{pas du json", encoding="utf-8")
    assert prompts_lib.charger_modes(str(f)) == []

def test_charger_modes_roundtrip(tmp_path):
    f = tmp_path / "modes.json"
    donnees = {"modes": [{"id": "photo", "titre": "Photo", "type": "texte",
                          "systeme": "Systeme"}]}
    f.write_text(json.dumps(donnees), encoding="utf-8")
    assert prompts_lib.charger_modes(str(f)) == donnees["modes"]

def test_charger_modes_filtre_entrrees_invalides(tmp_path):
    f = tmp_path / "modes.json"
    donnees = {"modes": [
        {"id": "ok", "titre": "OK", "type": "texte", "systeme": "S"},
        {"id": "", "titre": "sans id", "type": "texte", "systeme": "S"},
        {"id": "x", "titre": "mauvais type", "type": "video", "systeme": "S"},
        "pas un dict",
        {"id": "ok", "titre": "doublon", "type": "texte", "systeme": "S"},
    ]}
    f.write_text(json.dumps(donnees), encoding="utf-8")
    assert [m["id"] for m in prompts_lib.charger_modes(str(f))] == ["ok"]

def test_modes_prompts_livres_complets():
    modes = prompts_lib.charger_modes()  # vrai fichier modes_prompts.json
    assert len(modes) == 14
    assert len({m["id"] for m in modes}) == 14
    comptes = {}
    for m in modes:
        comptes[m["type"]] = comptes.get(m["type"], 0) + 1
        assert m["systeme"].strip()
    assert comptes == {"texte": 11, "image": 2, "i2i": 1}
    assert {m["id"] for m in modes if m["type"] == "i2i"} == {"reecriture_i2i"}
```

- [ ] **Step 4 : vérifier qu'ils échouent**

Run: `python -m pytest tests/test_prompts_lib.py -q`
Expected: FAIL avec AttributeError sur `charger_modes` (les 5 nouveaux tests).

- [ ] **Step 5 : implémenter le chargeur dans `prompts_lib.py`**

Ajouter en fin de fichier, dans le style existant (docstrings françaises, mêmes contrats que `charger`) :

```python
CHEMIN_MODES = os.path.join(_DOSSIER, "modes_prompts.json")

# Types de modes créatifs (étape 35) : « texte » = idée -> prompt via le
# prompteur ; « image » = analyse d'une image de la galerie ; « i2i » =
# réécriture d'instruction dans l'onglet Édition (hors menu du prompteur).
_TYPES_MODE = ("texte", "image", "i2i")


def charger_modes(chemin: str | None = None) -> list:
    """Relit modes_prompts.json (gabarits ComfyUI, étape 35) : liste de
    dicts valides {id, titre, type, systeme} ; absent/vide/corrompu -> []
    (même contrat que charger()). Les entrées invalides sont filtrées ;
    un id dupliqué est ignoré (le premier gagne). Le champ « systeme » est
    rendu BRUT (les gabarits sont recopiés verbatim de la source)."""
    fichier = chemin if chemin is not None else CHEMIN_MODES
    try:
        with open(fichier, "r", encoding="utf-8") as f:
            brut = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(brut, dict) or not isinstance(brut.get("modes"), list):
        return []
    modes, vus = [], set()
    for m in brut["modes"]:
        if not isinstance(m, dict):
            continue
        identifiant = str(m.get("id", "")).strip()
        titre = str(m.get("titre", "")).strip()
        systeme = str(m.get("systeme", ""))
        if not (identifiant and titre and systeme.strip()
                and m.get("type") in _TYPES_MODE and identifiant not in vus):
            continue
        vus.add(identifiant)
        modes.append({"id": identifiant, "titre": titre,
                      "type": m["type"], "systeme": systeme})
    return modes
```

- [ ] **Step 6 : vérifier que les tests passent, puis le gate**

Run: `python -m pytest tests/test_prompts_lib.py -q` puis `python -m pytest -q`
Expected: les 5 nouveaux tests PASS ; suite complète sans régression (329 + 5).

- [ ] **Step 7 : commit**

```bash
git add modes_prompts.json prompts_lib.py tests/test_prompts_lib.py CHANGELOG.md
git commit -m "Etape 35 : extraction des 14 gabarits de prompts du workflow ComfyUI Qwen_image_2.1_031126.json vers modes_prompts.json (13 JjkText + « Text (System Prompt) », verbatim) ; prompts_lib.charger_modes() (stdlib, contrat prompts.json : absent/corrompu -> [], entrées invalides filtrées) + 5 tests ; aucune UI branchée pour l'instant

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

(Inclure une ligne d'entrée CHANGELOG.md au format existant dans ce commit ; lire le haut de CHANGELOG.md pour imiter le format.)

---

### Task 2 (Etape 36) : ligne « Mode créatif » dans le prompteur (modes texte)

**Files:**
- Modify: `ui_prompteur.py` (construction : après le bloc `ligne_llm`, ~lignes 41-58 ; `_thread_llm` : ligne 179 signature + ligne 209-210 ; `_fin_llm` : ~lignes 494-498 ; nouvelle méthode `_demarrer_mode` après `_demarrer_llm`)
- Test: `tests/test_ui.py` (section prompteur ; helper `_faux_app_llm_occupe` :554 à étendre)

**Interfaces:**
- Consumes: `prompts_lib.charger_modes()` (Tâche 1) ; `llm_local.discuter`, `llm_local.resoudre_serveur` (existants).
- Produces: widgets `self.option_mode_creatif` (CTkOptionMenu, valeurs = titres des modes type « texte », « (aucun) » si liste vide) et `self.bouton_mode_creatif` (command `_demarrer_mode`) ; `_thread_llm(self, prompt, modele, style, traduire=False, serveur="", systeme="")` (le `systeme` fourni prime sur `systeme_de_style(style)`) ; `_demarrer_mode(self)` ; message de file existant `("llm_resultat", prompt, texte)` (aperçu avant/après).

- [ ] **Step 1 : étendre le helper de test `_faux_app_llm_occupe` (tests/test_ui.py:554)**

Ajouter au SimpleNamespace rendu (sinon les tests `_fin_llm` existants casseront dès que `_fin_llm` reference les nouveaux boutons) :

```python
        option_mode_creatif=SimpleNamespace(get=lambda: "Photo réaliste"),
        bouton_mode_creatif=boutons,
```

- [ ] **Step 2 : écrire les tests qui échouent**

Dans `tests/test_ui.py`, à la suite des tests du prompteur existants (motif : doubles `llm_local.premier_serveur` / `lister_modeles` / `discuter`, voir tests/test_ui.py:277-295) :

```python
def test_thread_llm_systeme_prioritaire(monkeypatch):
    """Etape 36 : la surcharge `systeme` prime sur le style (modes créatifs)."""
    import llm_local
    import ui
    app = _faux_app_llm()
    systemes = []
    monkeypatch.setattr(llm_local, "premier_serveur", lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "lister_modeles", lambda *a, **k: ["m1"])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        systemes.append(systeme) or "prompt du mode")
    ui.Application._thread_llm(app, "un chat", "m1", "réaliste",
                               systeme="SYS MODE")
    assert systemes == ["SYS MODE"]
    assert app.file.get_nowait() == ("llm_modeles", ["m1"], "")
    assert app.file.get_nowait() == ("llm_resultat", "un chat", "prompt du mode")
```

```python
def test_demarrer_mode_lance_avec_le_systeme_du_mode(monkeypatch):
    """Un clic sur « Appliquer le mode » : instantané du prompt, thread sur
    _thread_llm avec le gabarit du mode en dernier argument, état occupé."""
    import prompts_lib
    import ui
    modes = [{"id": "photo", "titre": "Photo réaliste", "type": "texte",
              "systeme": "GABARIT PHOTO"}]
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: modes)
    app = _faux_app_llm_occupe(monkeypatch, False)
    etats = []
    app._etat_boutons = lambda occupe: etats.append(occupe)
    ui.Application._demarrer_mode(app)
    assert len(_FauxThreadLLM.lances) == 1
    assert app._llm_occupe is True
    assert etats == [True]
    args = _FauxThreadLLM.lances[0]
    assert args[0] == "un chat"          # prompt en instantané
    assert args[-1] == "GABARIT PHOTO"   # gabarit du mode
    assert app.file.empty()

def test_demarrer_mode_mode_absent_statut(monkeypatch):
    """Review Focus 1 : modes_prompts.json absent -> statut clair, pas de thread."""
    import prompts_lib
    import ui
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: [])
    app = _faux_app_llm_occupe(monkeypatch, False)
    statuts = []
    app._statut = statuts.append
    ui.Application._demarrer_mode(app)
    assert _FauxThreadLLM.lances == []
    assert statuts and "modes_prompts.json" in statuts[-1]

def test_fin_llm_reactive_le_bouton_mode(monkeypatch):
    """Review Focus 3 : _fin_llm réactive bouton_mode_creatif (sinon mort
    après la première opération)."""
    from types import SimpleNamespace
    import ui
    app = _faux_app_llm_occupe(monkeypatch, True)
    etats_btn = []
    app.bouton_mode_creatif = SimpleNamespace(
        configure=lambda **k: etats_btn.append(k))
    ui.Application._fin_llm(app)
    assert {"state": "normal"} in etats_btn
```

Puis étendre le tuple de `test_llm_deja_en_cours_refuse_un_deuxieme_operation` (tests/test_ui.py:596) :

```python
    for methode in (ui.Application._demarrer_llm,
                    ui.Application._demarrer_negatif,
                    ui.Application._demarrer_modification,
                    ui.Application._demarrer_serie,
                    ui.Application._demarrer_mode):   # etape 36
```

- [ ] **Step 3 : vérifier qu'ils échouent**

Run: `python -m pytest tests/test_ui.py -q -k "systeme_prioritaire or demarrer_mode or reactive_le_bouton_mode"`
Expected: FAIL (AttributeError `_demarrer_mode` ; `test_thread_llm_systeme_prioritaire` échoue sur le kwarg `systeme` inconnu).

- [ ] **Step 4 : implémenter dans `ui_prompteur.py`**

(a) Dans `_construire_zone_prompteur`, insérer la nouvelle ligne APRÈS le bloc `ligne_llm` (après la ligne 58, `bouton_negatif`) :

```python
        # Etape 36 : modes créatifs (gabarits ComfyUI, modes_prompts.json).
        # Seuls les modes « texte » sont au menu (les modes « image »
        # s'branchent à l'étape 37) ; la ligne est pleine comme les autres.
        ligne_modes = ctk.CTkFrame(s, fg_color="transparent")
        ligne_modes.pack(fill="x", padx=8, pady=(4, 0))
        ctk.CTkLabel(ligne_modes, text="Mode créatif :", anchor="w").pack(
            side="left")
        modes_texte = [m["titre"] for m in prompts_lib.charger_modes()
                       if m["type"] == "texte"]
        self.option_mode_creatif = ctk.CTkOptionMenu(
            ligne_modes, values=modes_texte or ["(aucun)"], width=200)
        self.option_mode_creatif.pack(side="left", padx=(6, 0))
        self.bouton_mode_creatif = ctk.CTkButton(
            ligne_modes, text="Appliquer le mode", width=140,
            command=self._demarrer_mode)
        self.bouton_mode_creatif.pack(side="left", padx=(6, 0))
```

(b) `_thread_llm` : signature ligne 179 -> `def _thread_llm(self, prompt, modele, style, traduire=False, serveur="", systeme=""):` et ligne 209-210 : `llm_local.systeme_de_style(style)` -> `(systeme or llm_local.systeme_de_style(style))`. Mettre à jour la docstring en une ligne (« `systeme` (étape 36) : surcharge du prompt système, prime sur le style »).

(c) Nouvelle méthode `_demarrer_mode` après `_demarrer_llm` (mêmes gardes, ui_prompteur.py:149-163) :

```python
    def _demarrer_mode(self):
        """Bouton « Appliquer le mode » (étape 36) : le mode créatif
        sélectionné remplace le style du prompteur par son gabarit ComfyUI.
        Mêmes gardes que _demarrer_llm ; le résultat passe par l'aperçu
        avant/après existant (llm_resultat)."""
        prompt = self.texte_prompt.get("1.0", "end").strip()
        if not prompt:
            self._statut("Prompteur IA : saisissez d'abord un prompt.")
            return
        if self._occupe:
            self._statut("Prompteur IA : opération en cours, réessayez après.")
            return
        if self._llm_occupe:
            self._statut("Prompteur IA : opération déjà en cours.")
            return
        titre = self.option_mode_creatif.get()
        mode = next((m for m in prompts_lib.charger_modes()
                     if m["titre"] == titre and m["type"] == "texte"), None)
        if mode is None:
            self._statut("Mode créatif introuvable : modes_prompts.json "
                         "absent ou incomplet.")
            return
        self._llm_occupe = True
        self._etat_boutons(True)
        self._annulation_llm.clear()
        self.bouton_mode_creatif.configure(state="disabled")
        self._statut(f"Prompteur IA : mode « {titre} »…")
        threading.Thread(
            target=self._thread_llm,
            args=(prompt, self.option_modele_llm.get(), "", False,
                  self._reglages.get("llm_serveur", ""), mode["systeme"]),
            daemon=True).start()
```

(d) `_fin_llm` : ajouter `self.bouton_mode_creatif.configure(state="normal")` à la liste des boutons réactivés (ui_prompteur.py:494-498).

- [ ] **Step 5 : vérifier que les tests passent, puis le gate**

Run: `python -m pytest tests/test_ui.py -q -k "systeme_prioritaire or demarrer_mode or reactive_le_bouton_mode or deja_en_cours"` puis `python -m pytest -q` et `python -m pyflakes ui_prompteur.py tests/test_ui.py`
Expected: tous PASS ; pas de nouvel avis pyflakes.

- [ ] **Step 6 : commit**

```bash
git add ui_prompteur.py tests/test_ui.py CHANGELOG.md modes_prompts.json
git commit -m "Etape 36 : ligne « Mode créatif » dans le prompteur (11 gabarits ComfyUI type texte via modes_prompts.json) ; _thread_llm accepte une surcharge systeme qui prime sur le style ; _demarrer_mode avec les memes gardes que _demarrer_llm (prompt, _occupe, _llm_occupe) ; _fin_llm reactive le nouveau bouton ; 5 tests dont refus pendant une generation et mode absent -> statut clair

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3 (Etape 37) : modes d'analyse d'image (« sujet_seul », « style_image »)

**Files:**
- Modify: `llm_local.py` (`decrire_image` :298-314) ; `ui_prompteur.py` (filtre du menu : ~ligne 52 de la zone Tâche 2 ; `_demarrer_mode` : branch image ; `_thread_description` :461-485)
- Test: `tests/test_llm_local.py` ; `tests/test_ui.py`

**Interfaces:**
- Consumes: `prompts_lib.charger_modes()` (Tâche 1), `_demarrer_mode`/`_thread_llm` (Tâche 2), `llm_local.decrire_image`/`_modeles_vision`/`liberer_memoire` (existants), `self._historique_selection`/`self._entrees_galerie` (existant, cf. `_demarrer_description` ui_prompteur.py:430-459).
- Produces: `llm_local.decrire_image(image, url=None, timeout=DELAI_CHAT, annulation=None, systeme="") -> str` (`systeme` fourni prime sur SYSTEME_DESCRIPTION, défaut inchangé) ; `_thread_description(self, chemin, prompt_avant, serveur="", systeme="")` ; le menu du prompteur contient désormais aussi les modes type « image » ; `_demarrer_mode` route les modes « image » vers `_thread_description` sur l'image sélectionnée.

- [ ] **Step 1 : écrire les tests qui échouent**

Dans `tests/test_llm_local.py` (motif des tests `decrire_image` existants : doubles `_modeles_vision` et `discuter`) :

```python
def test_decrire_image_systeme_par_defaut_inchange(monkeypatch, tmp_path):
    """Review Focus 5 : sans systeme fourni, decrire_image garde
    SYSTEME_DESCRIPTION (le bouton « Décrire » ne change pas de behavior)."""
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    vus = []
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"}])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        vus.append(systeme) or "texte")
    assert llm_local.decrire_image(str(img), url="http://x") == "texte"
    assert vus == [llm_local.SYSTEME_DESCRIPTION]

def test_decrire_image_systeme_personnalise(monkeypatch, tmp_path):
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    vus = []
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"}])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        vus.append(systeme) or "texte")
    llm_local.decrire_image(str(img), url="http://x", systeme="GABARIT 5")
    assert vus == ["GABARIT 5"]
```

Dans `tests/test_ui.py` :

```python
def test_thread_description_passe_le_systeme(monkeypatch):
    """Etape 37 : le gabarit d'un mode image atteint decrire_image."""
    import llm_local
    import ui
    app = _faux_app_llm()
    appels = {}
    monkeypatch.setattr(llm_local, "premier_serveur", lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url: appels.setdefault("libere", url))
    monkeypatch.setattr(llm_local, "decrire_image",
                        lambda chemin, **k: appels.setdefault("kw", k)
                        or "description")
    ui.Application._thread_description(app, "a.png", "avant", systeme="GAB")
    assert appels["kw"]["systeme"] == "GAB"
    assert appels.get("libere") == "http://x"   # VRAM rendue (existant)
    assert app.file.get_nowait() == ("llm_resultat", "avant", "description")

def test_demarrer_mode_image_exige_une_selection(monkeypatch):
    """Mode « image » sans sélection galerie : statut, pas de thread ;
    avec sélection : thread _thread_description (chemin en instantané)."""
    import prompts_lib
    import ui
    modes = [{"id": "sujet_seul", "titre": "Seulement le sujet",
              "type": "image", "systeme": "GAB IMAGE"}]
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: modes)
    app = _faux_app_llm_occupe(monkeypatch, False)
    app.option_mode_creatif = SimpleNamespace(get=lambda: "Seulement le sujet")
    app._thread_description = lambda *a, **k: None
    statuts = []
    app._statut = statuts.append

    ui.Application._demarrer_mode(app)   # _historique_selection == -1
    assert _FauxThreadLLM.lances == []
    assert statuts and "galerie" in statuts[-1].lower()

    app._historique_selection = 0
    app._entrees_galerie = [{"chemin": "a.png"}]
    ui.Application._demarrer_mode(app)
    assert len(_FauxThreadLLM.lances) == 1
    assert app._llm_occupe is True
    assert _FauxThreadLLM.lances[0][0] == "a.png"
    assert _FauxThreadLLM.lances[0][-1] == "GAB IMAGE"
```

(`SimpleNamespace` est déjà importé dans la plupart des tests de ce fichier ; sinon ajouter l'import local comme aux lignes 607-608.)

- [ ] **Step 2 : vérifier qu'ils échouent**

Run: `python -m pytest tests/test_llm_local.py tests/test_ui.py -q -k "systeme_par_defaut or systeme_personnalise or passe_le_systeme or mode_image_exige"`
Expected: FAIL (TypeError sur le kwarg `systeme` inconnu ; `_demarrer_mode` route encore tout vers le texte).

- [ ] **Step 3 : implémenter**

(a) `llm_local.py` `decrire_image` : signature -> `def decrire_image(image, url=None, timeout=DELAI_CHAT, annulation=None, systeme=""):` ; ligne 312 : `SYSTEME_DESCRIPTION` -> `(systeme or SYSTEME_DESCRIPTION)`. Docstring : une ligne de plus (« `systeme` (étape 37) : gabarit d'analyse personnalisé (modes ComfyUI), défaut inchangé »).

(b) `ui_prompteur.py` `_thread_description` : signature -> `def _thread_description(self, chemin, prompt_avant, serveur="", systeme=""):` ; l'appel ligne 473-474 devient `texte = llm_local.decrire_image(chemin, url=url, annulation=self._annulation_llm, systeme=systeme)`. Le `finally` (`liberer_memoire`) est inchangé.

(c) `ui_prompteur.py` `_construire_zone_prompteur` : le filtre de la liste des modes devient `if m["type"] in ("texte", "image")` (et le commentaire Tâche 2 est ajusté en conséquence).

(d) `ui_prompteur.py` `_demarrer_mode` : la résolution du mode ne filtre plus sur le type (`if m["titre"] == titre`), puis :

```python
        if mode["type"] == "image":
            numero = self._historique_selection
            if not 0 <= numero < len(self._entrees_galerie):
                self._statut("Cliquez d'abord une image de la galerie.")
                return
```

inséré APRÈS la résolution du mode et AVANT `self._llm_occupe = True` (garde commune) ; puis, à la place du `threading.Thread` final de la version Tâche 2 :

```python
        if mode["type"] == "image":
            self._statut(f"Prompteur IA : analyse « {titre} » (le premier "
                         "appel peut charger le modèle vision, ~1 min)…")
            threading.Thread(
                target=self._thread_description,
                args=(self._entrees_galerie[numero]["chemin"], prompt,
                      self._reglages.get("llm_serveur", ""), mode["systeme"]),
                daemon=True).start()
            return
        self._statut(f"Prompteur IA : mode « {titre} »…")
        threading.Thread(
            target=self._thread_llm,
            args=(prompt, self.option_modele_llm.get(), "", False,
                  self._reglages.get("llm_serveur", ""), mode["systeme"]),
            daemon=True).start()
```

- [ ] **Step 4 : vérifier que les tests passent, puis le gate**

Run: `python -m pytest tests/test_llm_local.py tests/test_ui.py -q` puis `python -m pytest -q`
Expected: tous PASS ; `python -m pyflakes llm_local.py ui_prompteur.py` sans nouvel avis.

- [ ] **Step 5 : commit**

```bash
git add llm_local.py ui_prompteur.py tests/test_llm_local.py tests/test_ui.py CHANGELOG.md
git commit -m "Etape 37 : modes d'analyse d'image ComfyUI branchés (sujet_seul, style_image) ; decrire_image accepte un systeme personnalise (defaut SYSTEME_DESCRIPTION inchange, teste) ; _thread_description le transmet ; le menu « Mode créatif » inclut desormais les modes type image et _demarrer_mode les route sur l'image selectionnee de la galerie (garde de selection comme « Décrire ») ; 4 tests

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4 (Etape 38) : « Réécrire le prompt » dans l'onglet Édition (gabarit i2i)

**Files:**
- Modify: `ui_edition.py` (construction : ~lignes 79-82 ; nouvelles méthodes en fin de fichier ; imports : `threading`, `llm_local`, `prompts_lib`) ; `ui_prompteur.py` (`_afficher_apercu_llm` :500-530 ; `_fin_llm` :487-498) ; `ui.py` (consommateur : après la branche `llm_resultat`, ~ligne 415)
- Test: `tests/test_ui.py` (helper `_faux_app_llm_occupe` :554 à étendre)

**Interfaces:**
- Consumes: `prompts_lib.charger_modes()` (Tâche 1, mode id `reecriture_i2i`) ; `llm_local.discuter`/`resoudre_serveur` (existants) ; `self.champ_instruction` (CTkTextbox, ui_edition.py:76), `self.option_modele_llm`, `self._reglages`, `self._etat_boutons`, `self._sauver_config` (existants).
- Produces: widget `self.bouton_recrire` ; méthodes `EditionMixin._demarrer_reecriture(self)`, `EditionMixin._thread_reecriture(self, instruction, modele, serveur="", systeme="")`, `EditionMixin._appliquer_reecriture(self, texte)` ; `_afficher_apercu_llm(self, avant, apres, appliquer=None)` (si `appliquer` est fourni, « Appliquer » l'appelle avec le texte APRÈS au lieu d'écrire dans `texte_prompt`) ; nouveau genre de message `("llm_reecriture", instruction_avant, texte_apres)` ; `_fin_llm` réactive `bouton_recrire`.

- [ ] **Step 1 : étendre le helper `_faux_app_llm_occupe`**

Ajouter : `bouton_recrire=boutons,` (même motif que Tâche 2 pour `bouton_mode_creatif`).

- [ ] **Step 2 : écrire les tests qui échouent**

```python
def test_thread_reecriture_poste_llm_reecriture(monkeypatch):
    """Etape 38 : le thread de réécriture poste « llm_reecriture » avec
    l'instruction d'origine en avant ; le gabarit i2i est utilisé."""
    import llm_local
    import ui
    app = _faux_app_llm()
    systemes = []
    monkeypatch.setattr(llm_local, "premier_serveur", lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        systemes.append(systeme) or "prompt réécrit")
    ui.Application._thread_reecriture(app, "une instruction", "m1",
                                      systeme="GABARIT I2I")
    assert systemes == ["GABARIT I2I"]
    assert app.file.get_nowait() == ("llm_reecriture", "une instruction",
                                     "prompt réécrit")
    assert app.file.empty()

def test_consommateur_llm_reecriture_cible_instruction():
    """Review Focus 4 : la branche « llm_reecriture » appelle _fin_llm puis
    ouvre l'aperçu avec un « Appliquer » ciblé sur champ_instruction (et非
    texte_prompt)."""
    from types import SimpleNamespace
    import ui
    actions = []
    app = SimpleNamespace(
        _fin_llm=lambda: actions.append("fin"),
        _afficher_apercu_llm=lambda avant, apres, appliquer=None:
            actions.append(("apercu", avant, apres, appliquer)),
        _statut=lambda m: None,
        _sauver_config=lambda: actions.append("sauver"),
        champ_instruction=SimpleNamespace(
            delete=lambda *a: actions.append(("delete",)),
            insert=lambda i, t: actions.append(("insert", i, t))),
    )
    app._appliquer_reecriture = (
        lambda t: ui.Application._appliquer_reecriture(app, t))
    ui.Application._traiter_element(
        app, ("llm_reecriture", "avant", "apres"), SimpleNamespace())
    assert actions[0] == "fin"
    _, avant, apres, appliquer = actions[1]
    assert (avant, apres) == ("avant", "apres")
    appliquer("TEXTE")
    assert ("delete",) in actions and ("insert", "1.0", "TEXTE") in actions
    assert "sauver" in actions

def test_demarrer_reecriture_gardes(monkeypatch):
    """Instruction vide, LLM occupé ou mode i2i absent : statut, pas de thread."""
    import prompts_lib
    import ui
    monkeypatch.setattr(prompts_lib, "charger_modes",
                        lambda *a, **k: [{"id": "reecriture_i2i",
                                          "titre": "Réécriture i2i",
                                          "type": "i2i", "systeme": "G"}])
    app = _faux_app_llm_occupe(monkeypatch, False)
    app.champ_instruction = SimpleNamespace(get=lambda *a: "")
    statuts = []
    app._statut = statuts.append
    ui.Application._demarrer_reecriture(app)      # instruction vide
    assert _FauxThreadLLM.lances == []
    assert statuts and "instruction" in statuts[-1]
    app.champ_instruction = SimpleNamespace(get=lambda *a: "une demande")
    app._llm_occupe = True
    ui.Application._demarrer_reecriture(app)      # LLM occupé
    assert _FauxThreadLLM.lances == []
```

- [ ] **Step 3 : vérifier qu'ils échouent**

Run: `python -m pytest tests/test_ui.py -q -k "reecriture"`
Expected: FAIL (méthodes inconnues sur `ui.Application`).

- [ ] **Step 4 : implémenter**

(a) `ui_edition.py` : imports ajoutés en tête (`import threading`, `import llm_local`, `import prompts_lib`, dans l'ordre alphabétique avec les imports existants). Remplacer le bloc bouton_edition (lignes 79-82) par :

```python
        # Etape 38 : réécriture i2i (gabarit ComfyUI « Text (System Prompt) »,
        # mode id « reecriture_i2i ») : l'instruction devient un prompt
        # détaillé ; l'aperçu avant/après cible champ_instruction.
        ligne_actions_edition = ctk.CTkFrame(s_edition, fg_color="transparent")
        ligne_actions_edition.pack(pady=8)
        self.bouton_recrire = ctk.CTkButton(
            ligne_actions_edition, text="Réécrire le prompt", width=150,
            command=self._demarrer_reecriture)
        self.bouton_recrire.pack(side="left", padx=6)
        self.bouton_edition = ctk.CTkButton(
            ligne_actions_edition, text="Générer (édition)",
            command=self._lancer_edition)
        self.bouton_edition.pack(side="left", padx=6)
```

(b) `ui_edition.py` : les trois méthodes de l'Interfaces block, en fin de `EditionMixin`. `_demarrer_reecriture` : même garde que `_demarrer_llm` (ui_prompteur.py:149-163) dans l'ordre instruction non vide -> `_occupe` -> `_llm_occupe` -> mode `reecriture_i2i` présent (sinon statut « Réécriture impossible : mode « reecriture_i2i » absent de modes_prompts.json. ») ; puis `_llm_occupe = True`, `_etat_boutons(True)`, `_annulation_llm.clear()`, `bouton_recrire` désactivé, statut, `threading.Thread(target=self._thread_reecriture, args=(instruction, self.option_modele_llm.get(), self._reglages.get("llm_serveur", ""), mode["systeme"]), daemon=True).start()`. `_thread_reecriture` : même squelette que `_thread_negatif` (ui_prompteur.py:244-263) avec `systeme` fourni à `discuter`, poste `("llm_reecriture", instruction, texte)`, `LlmAnnulee` -> `llm_annule`, `LlmError` -> `llm_erreur`. `_appliquer_reecriture(texte)` : `champ_instruction.delete("1.0", "end")`, `insert("1.0", texte)`, `_sauver_config()`, statut « Édition : instruction réécrite appliquée. ».

(c) `ui_prompteur.py` `_afficher_apercu_llm` : signature -> `def _afficher_apercu_llm(self, avant, apres, appliquer=None):` ; la closure interne `appliquer` est renommée `valider` et commence par :

```python
        def valider():
            if appliquer is not None:
                appliquer(apres)
                fenetre.destroy()
                return
            self.texte_prompt.delete("1.0", "end")
            ...  # corps existant inchangé
```

(le bouton « Appliquer » pointe désormais sur `valider`). La branche `llm_resultat` de ui.py appelle toujours `_afficher_apercu_llm(element[1], element[2])` sans changement (défaut = comportement existant).

(d) `ui_prompteur.py` `_fin_llm` : ajouter `self.bouton_recrire.configure(state="normal")`.

(e) `ui.py` : insérer après la branche `llm_resultat` (~ligne 415) :

```python
        elif genre == "llm_reecriture":
            # Etape 38 : réécriture i2i pour l'onglet Édition : même aperçu
            # avant/après, mais « Appliquer » cible champ_instruction.
            self._fin_llm()
            self._afficher_apercu_llm(element[1], element[2],
                                      appliquer=self._appliquer_reecriture)
            self._statut("Prompteur IA : proposition prête.")
```

- [ ] **Step 5 : vérifier que les tests passent, puis le gate**

Run: `python -m pytest tests/test_ui.py -q -k "reecriture"` puis `python -m pytest -q`
Expected: tous PASS ; `python -m pyflakes ui_edition.py ui_prompteur.py ui.py tests/test_ui.py` sans nouvel avis.

- [ ] **Step 6 : commit**

```bash
git add ui_edition.py ui_prompteur.py ui.py tests/test_ui.py CHANGELOG.md
git commit -m "Etape 38 : bouton « Réécrire le prompt » dans l'onglet Édition (gabarit i2i ComfyUI « Text (System Prompt) », mode reecriture_i2i) ; nouveau message de file llm_reecriture ; _afficher_apercu_llm accepte une cible d'application personnalisee (defaut : texte_prompt, inchangé) ; l'aperçu de réécriture écrit dans champ_instruction ; _fin_llm reactive bouton_recrire ; 3 tests

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5 (Etape 39, OPTIONNELLE) : « combiner les analyses »

> Cette tâche peut être sautée sans rien casser (aucune autre tâche n'en dépend). À confirmer avec l'utilisateur avant exécution ; sinon la noter « reportée » dans le CHANGELOG et passer à Tâche 6.

**Files:**
- Modify: `ui_prompteur.py` (ligne `ligne_modes` de Tâche 2 ; `_demarrer_mode` branch image ; `_thread_description` :461-485)
- Test: `tests/test_ui.py`

**Interfaces:**
- Consumes: `prompts_lib.charger_modes()` (Tâches 1-3), `_thread_description(systeme=...)` (Tâche 3).
- Produces: widget `self.case_analyse_combinee` ; `_thread_description(self, chemin, prompt_avant, serveur="", systeme="", combiner=False)` (si `combiner`, concatène avec « \\n\\n » la description demandée + les analyses « sujet_seul » et « style_image », dédupliquées par gabarit).

- [ ] **Step 1 : écrire le test qui échoue**

```python
def test_thread_description_combiner(monkeypatch):
    """Etape 39 : combiner = 3 analyses (demandée + sujet_seul + style_image)
    concaténées ; un gabarit déjà demandé n'est pas répété."""
    import prompts_lib
    import ui
    app = _faux_app_llm()
    modes = [
        {"id": "sujet_seul", "titre": "S", "type": "image", "systeme": "G1"},
        {"id": "style_image", "titre": "S2", "type": "image", "systeme": "G2"},
    ]
    monkeypatch.setattr(prompts_lib, "charger_modes", lambda *a, **k: modes)
    monkeypatch.setattr(llm_local, "premier_serveur", lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "liberer_memoire", lambda url: None)
    systemes = []
    monkeypatch.setattr(llm_local, "decrire_image",
                        lambda chemin, **k: systemes.append(k["systeme"])
                        or chr(65 + len(systemes)))
    ui.Application._thread_description(app, "a.png", "avant",
                                       systeme="G1", combiner=True)
    assert systemes == ["G1", "G2"]   # G1 (demandé) + G2 ; G1 dédupliqué
    assert app.file.get_nowait() == ("llm_resultat", "avant", "A\n\nB")
```

- [ ] **Step 2 : vérifier qu'il échoue**

Run: `python -m pytest tests/test_ui.py -q -k "combiner"`
Expected: FAIL (kwarg `combiner` inconnu).

- [ ] **Step 3 : implémenter**

(a) Ligne `ligne_modes` (Tâche 2) : ajouter après `bouton_mode_creatif` :

```python
        self.case_analyse_combinee = ctk.CTkCheckBox(
            ligne_modes, text="combiner les analyses", width=160)
        self.case_analyse_combinee.pack(side="left", padx=(6, 0))
```

(b) `_demarrer_mode`, branch image : `combiner` en dernier argument du thread : `args=(..., mode["systeme"], bool(self.case_analyse_combinee.get()))` ; le helper `_faux_app_llm_occupe` gagne `case_analyse_combinee=SimpleNamespace(get=lambda: False),`.

(c) `_thread_description` : signature += `combiner=False` ; dans le corps, après le check d'annulation initial et AVANT l'appel existant :

```python
            if combiner:
                autres = [m["systeme"] for m in prompts_lib.charger_modes()
                          if m["id"] in ("sujet_seul", "style_image")
                          and m["systeme"] != systeme]
                morceaux = [llm_local.decrire_image(
                    chemin, url=url, annulation=self._annulation_llm,
                    systeme=systeme)]
                for s in autres:
                    if self._annulation_llm.is_set():
                        self.file.put(("llm_annule",))
                        return
                    morceaux.append(llm_local.decrire_image(
                        chemin, url=url, annulation=self._annulation_llm,
                        systeme=s))
                texte = "\n\n".join(m for m in morceaux if m)
            else:
                texte = llm_local.decrire_image(
                    chemin, url=url, annulation=self._annulation_llm,
                    systeme=systeme)
```

(le `finally` existant libère toujours la mémoire ; les checks d'annulation inter-appels suivent le motif de `_thread_llm`).

- [ ] **Step 4 : vérifier que le test passe, puis le gate**

Run: `python -m pytest tests/test_ui.py -q` puis `python -m pytest -q`
Expected: tous PASS.

- [ ] **Step 5 : commit**

```bash
git add ui_prompteur.py tests/test_ui.py CHANGELOG.md
git commit -m "Etape 39 : case « combiner les analyses » (optionnelle) : les modes image du prompteur peuvent concaténer la description demandée avec les analyses sujet_seul et style_image (dédupliquées, séparateur ligne vide) ; 1 test

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6 (Etape 40) : preset « ComfyUI 2.1 » et documentation

**Files:**
- Modify: `configuration.py` (PRESETS_DEFAUT :253-274) ; `readme.txt` ; `README.md` ; `CHANGELOG.md`
- Test: `tests/test_configuration.py` (à la suite de :126-140)

**Interfaces:**
- Consumes: rien (donnée + doc).
- Produces: `configuration.PRESETS_DEFAUT["ComfyUI 2.1"]` visible dans le menu des presets (ui_parametres.py:468 lit `charger_presets()`).

- [ ] **Step 1 : écrire le test qui échoue**

```python
def test_preset_comfy_21_libre():
    """Etape 40 : preset calqué sur le KSampler du workflow ComfyUI
    Qwen_image_2.1_031126.json ([seed, fixed, 25, 1, euler, simple])."""
    presets = configuration.charger_presets()
    p = presets["ComfyUI 2.1"]
    assert p["resolution"] == "1:1"
    assert p["steps"] == 25
    assert p["cfg"] == 1.0
    assert p["scheduler"] == "euler"
    assert p["shift"] == 0.0
```

- [ ] **Step 2 : vérifier qu'il échoue**

Run: `python -m pytest tests/test_configuration.py -q -k "comfy"`
Expected: FAIL (KeyError "ComfyUI 2.1").

- [ ] **Step 3 : ajouter le preset dans `configuration.py`**

Dans `PRESETS_DEFAUT`, après « Anti-stries (beta) » :

```python
    "ComfyUI 2.1": {
        "resolution": "1:1", "steps": 25, "cfg": 1.0,
        "scheduler": "euler", "shift": 0.0, "vae_modele": "aucun",
        "offload": "cpu", "suffixe_prompt": "", "prompt_negatif": "",
    },
```

Note (à graver dans la doc, pas dans le code) : le contrat de preset (`_CLES_PRESET`) ne porte PAS les LoRA ; le workflow ComfyUI n'utilise pas de LoRA turbo, alors que config.json en a un. Pour reproduire ComfyUI à l'identique, l'utilisateur désactive la LoRA turbo dans Paramètres ; le preset ne fait que les réglages d'échantillonneur.

- [ ] **Step 4 : vérifier que le test passe**

Run: `python -m pytest tests/test_configuration.py -q`
Expected: tous PASS (y compris `test_presets_defauts_livres_avec_leurs_cles` qui itère sur tous les presets).

- [ ] **Step 5 : documentation**

- `readme.txt` : dans la section du prompteur IA, décrire la ligne « Mode créatif » (11 modes texte + 2 analyses d'image sur l'image sélectionnée, mêmes gardes qu'« Améliorer le prompt », aperçu avant/après, case « combiner les analyses » si Tâche 5 faite) et, dans la section Édition, le bouton « Réécrire le prompt » (gabarit i2i, écrit dans l'instruction) ; dans la section des presets, mentionner « ComfyUI 2.1 » et la note LoRA turbo ; si la section « limites » mentionne des fonctionnalités absentes, les ajuster.
- `README.md` : ajouter les mêmes fonctions en une ligne chacune dans la section « Fonctions avancées ».
- `CHANGELOG.md` : entrée de l'étape 40 au format existant.
- Si la Tâche 5 a été sautée : l'annoter « reportée » dans le CHANGELOG (étape 39 non réalisée).

- [ ] **Step 6 : gate complet**

Run: `python -m py_compile *.py` puis `python -m pyflakes *.py` puis `python -m pytest -q`
Expected: compilation OK ; pyflakes sans nouvel avis (2 préexistants tolérés) ; pytest vert (329 + environ 15 nouveaux selon les tâches exécutées).

- [ ] **Step 7 : commit**

```bash
git add configuration.py readme.txt README.md CHANGELOG.md tests/test_configuration.py
git commit -m "Etape 40 : preset « ComfyUI 2.1 » (25 steps, euler, cfg 1, calqué sur le KSampler du workflow source ; note LoRA turbo hors contrat de preset) + documentation readme.txt/README.md/CHANGELOG.md ; 1 test

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Ordre d'exécution et dépendances

Tâches séquentielles, dans l'ordre T1 -> T2 -> T3 -> T4 -> (T5 optionnelle) -> T6 : T2/T3/T4 touchent toutes `_fin_llm`, `_faux_app_llm_occupe` et la zone prompteur ; T4 dépend du mode `reecriture_i2i` de T1 ; T5 dépend de T3 ; T6 dépend de T5 (doc de la case « combiner »). Un saut de T5 est sans impact sur les autres (l'annoter « reportée » dans la doc de T6).

## Self-review (checklist writing-plans, effectuée le 12/12/2026)

1. Couverture spec : É35->T1, É36->T2, É37->T3, É38->T4, É39->T5, É40->T6 ; inpainting exclu (§0.1) ; aucun nœud ComfyUI pertinent non couvert (§0.2 justifie les exclusions).
2. Scan des étapes : chaque step produit exactement une chose vérifiable (commande + résultat attendu explicites) ; les corps de méthodes ne sont écrits que pour les gardes/branchages non déterminés par signature+tests.
3. Cohérence des types : `charger_modes(chemin=None) -> list[dict{id,titre,type,systeme}]` partout ; `systeme=""` par défaut partout ; `("llm_reecriture", avant, apres)` triplé cohérent producteur/consommateur ; `decrire_image(..., systeme="")` cohérent entre T3 et T5.
4. Review Focus : les 5 lignes sont chacune pinnées par un test nommé dans une tâche (T1 x2, T2 x2, T3 x1, T4 x1, T2/T4 x1).
5. Proportion : le plan embarque sa spec (§0) ; pas de corps de fonctions entiers là où un motif existant est référencé par ancrage de ligne.