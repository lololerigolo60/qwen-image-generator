# Tests de la bibliothèque de prompts et de styles (T3.3) : prompts.json
# (favoris + styles réutilisables) et import de corpus numérotés
# "[n] description" destinés à alimenter le lot T2.2.


# ---------------------------------------------------------------- persistance

def test_charger_absent_vide(tmp_path):
    """Fichier absent : structure vide sans exception (même contrat que
    file_travaux.charger / configuration.charger)."""
    import prompts_lib

    assert prompts_lib.charger(str(tmp_path / "inexistant.json")) == {
        "favoris": [], "styles": []}


def test_sauver_charger_roundtrip(tmp_path):
    """Aller-retour JSON avec accents : favoris et styles sont relus tels
    quels (indent 2, ensure_ascii=False comme le reste du projet)."""
    import prompts_lib

    chemin = str(tmp_path / "prompts.json")
    donnees = {"favoris": ["un été à Paris"],
               "styles": [{"nom": "photo", "texte": ", 50 mm, peu profond"}]}
    prompts_lib.sauver(donnees, chemin)

    assert prompts_lib.charger(chemin) == donnees


def test_charger_corrompu_vide(tmp_path):
    """Fichier corrompu / de mauvais type : structure vide, jamais
    d'exception."""
    import prompts_lib

    chemin = tmp_path / "prompts.json"
    chemin.write_text("{pas du json", encoding="utf-8")
    assert prompts_lib.charger(str(chemin)) == {"favoris": [], "styles": []}
    chemin.write_text('{"favoris": 3}', encoding="utf-8")
    assert prompts_lib.charger(str(chemin)) == {"favoris": [], "styles": []}


# ------------------------------------------------------------------- favoris

def test_ajouter_favori_sans_doublon():
    """Favori : ajouté une seule fois (doublon ignoré, espaces rognés),
    prompt vide ignoré ; la structure est rendue (même dict)."""
    import prompts_lib

    d = {"favoris": [], "styles": []}
    prompts_lib.ajouter_favori(d, " un chat ")
    prompts_lib.ajouter_favori(d, "un chat")   # doublon après rognage
    prompts_lib.ajouter_favori(d, "   ")       # vide ignoré
    assert d["favoris"] == ["un chat"]


# -------------------------------------------------------------------- styles

def test_ajouter_style_remplace_meme_nom(tmp_path):
    """Style (suffixe réutilisable) : même nom -> remplacé, pas dupliqué."""
    import prompts_lib

    d = {"favoris": [], "styles": []}
    prompts_lib.ajouter_style(d, "photo", "v1")
    prompts_lib.ajouter_style(d, "photo", "v2")
    assert d["styles"] == [{"nom": "photo", "texte": "v2"}]


# ----------------------------------------------------------- corpus numéroté

def test_depuis_corpus_enleve_les_numeros():
    """Import T3.3 -> T2.2 : le préfixe « [n] » est retiré de chaque ligne
    numérotée ; une ligne sans numéro est conservée telle quelle ; les
    lignes vides disparaissent (le résultat reste consommable par
    file_travaux.analyser_prompts, mode « un prompt par ligne »)."""
    import prompts_lib

    texte = "[1] un chat qui dort\n[2]  une ville néon\nligne libre\n\n[10] x"
    assert prompts_lib.depuis_corpus(texte) == [
        "un chat qui dort", "une ville néon", "ligne libre", "x"]


# ------------------------------------------------------ modes créatifs (E35)

def test_charger_modes_absent_vide(tmp_path):
    """modes_prompts.json absent : liste vide sans exception (même contrat
    que charger())."""
    import prompts_lib

    assert prompts_lib.charger_modes(str(tmp_path / "absent.json")) == []


def test_charger_modes_corrompu_vide(tmp_path):
    """modes_prompts.json corrompu : liste vide, jamais d'exception."""
    import prompts_lib

    chemin = tmp_path / "modes.json"
    chemin.write_text("{pas du json", encoding="utf-8")
    assert prompts_lib.charger_modes(str(chemin)) == []


def test_charger_modes_roundtrip(tmp_path):
    """Aller-retour JSON : les champs id/titre/type/systeme sont relus
    tels quels."""
    import json

    import prompts_lib

    chemin = tmp_path / "modes.json"
    donnees = {"modes": [{"id": "photo", "titre": "Photo", "type": "texte",
                          "systeme": "Systeme"}]}
    chemin.write_text(json.dumps(donnees), encoding="utf-8")
    assert prompts_lib.charger_modes(str(chemin)) == donnees["modes"]


def test_charger_modes_filtre_entrrees_invalides(tmp_path):
    """Entrées invalides filtrées (id/titre vides, type inconnu, non-dict) ;
    un id dupliqué est ignoré (le premier gagne)."""
    import json

    import prompts_lib

    chemin = tmp_path / "modes.json"
    donnees = {"modes": [
        {"id": "ok", "titre": "OK", "type": "texte", "systeme": "S"},
        {"id": "", "titre": "sans id", "type": "texte", "systeme": "S"},
        {"id": "x", "titre": "mauvais type", "type": "video", "systeme": "S"},
        "pas un dict",
        {"id": "ok", "titre": "doublon", "type": "texte", "systeme": "S"},
    ]}
    chemin.write_text(json.dumps(donnees), encoding="utf-8")
    assert [m["id"] for m in prompts_lib.charger_modes(str(chemin))] == ["ok"]


def test_modes_prompts_livres_complets():
    """Le fichier livré contient les 14 gabarits extraits du workflow
    ComfyUI (11 texte, 2 image, 1 i2i), ids uniques, gabarits non vides."""
    import prompts_lib

    modes = prompts_lib.charger_modes()
    assert len(modes) == 14
    assert len({m["id"] for m in modes}) == 14
    comptes = {}
    for m in modes:
        comptes[m["type"]] = comptes.get(m["type"], 0) + 1
        assert m["systeme"].strip()
    assert comptes == {"texte": 11, "image": 2, "i2i": 1}
    assert {m["id"] for m in modes if m["type"] == "i2i"} == {"reecriture_i2i"}