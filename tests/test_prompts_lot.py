# Tests T2.2 : parsing d'une liste de prompts (stdlib seule, sans UI ni GPU).
import random

import file_travaux


def test_analyser_prompts_un_par_ligne():
    assert file_travaux.analyser_prompts("un chat\nun chien\n\n") == ["un chat", "un chien"]


def test_analyser_prompts_blocs_separes_par_ligne_vide():
    """Mode « blocs » : les lignes vides séparent des prompts, les lignes
    consécutives d'un bloc sont jointes par des espaces (prompt multiligne).
    Le mode explicite est nécessaire : les deux formats de la spec produisent
    des entrées structurellement identiques, aucun ne peut deviner l'autre."""
    texte = "un chat noir\nqui ronronne\n\nun chien\n"
    assert file_travaux.analyser_prompts(texte, blocs=True) == ["un chat noir qui ronronne", "un chien"]


def test_analyser_prompts_texte_vide_ou_blanc():
    assert file_travaux.analyser_prompts("") == []
    assert file_travaux.analyser_prompts("  \n\n \n") == []


def test_tirer_variables_reste_dans_les_valeurs_proposees():
    rng = random.Random(0)
    for _ in range(20):
        r = file_travaux.tirer_variables("un {chat|chien|oiseau}", rng=rng)
        assert r.split()[1] in ("chat", "chien", "oiseau")


def test_tirer_variables_sans_variable_retourne_le_prompt():
    assert file_travaux.tirer_variables("inchangé") == "inchangé"


def test_produire_variables_sans_variable_retourne_une_entree():
    assert file_travaux.produire_variables("inchangé") == ["inchangé"]


def test_produire_variables_produit_cartesien():
    r = file_travaux.produire_variables("{a|b} et {c|d}")
    assert r == ["a et c", "a et d", "b et c", "b et d"]


def test_groupe_sans_barre_laisse_inchange():
    """Seuls les groupes contenant au moins une barre | sont des variables :
    un {json} littéral dans un prompt ne doit pas être mangé."""
    assert file_travaux.produire_variables('format {json} {a|b}') == ["format {json} a", "format {json} b"]
    assert file_travaux.tirer_variables("format {json}") == "format {json}"