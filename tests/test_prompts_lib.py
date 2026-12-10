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