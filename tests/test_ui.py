# Tests UI : decoupage en lots de la galerie (T1.3), conversion meta ->
# reglages (T1.2), alimentation de l'index historique, rotation
# erreurs.log (D9). Sans fenetre Tk : seules les logiques pures sont testees.


# ------------------------------------------------- T1.2 : meta PNG -> reglages

def test_reglages_depuis_meta_seed_aleatoire():
    """Les metadonnees d'un PNG (format _sauver_images) deviennent des
    reglages d'application ; seed aleatoire -> seed -1 (la seed reelle
    42 est ignoree) ; les cles absentes de la meta ne sont pas rendues."""
    import ui

    meta = {"prompt": "un chat", "prompt_negatif": "flou",
            "seed_demandee": -1, "seed_aleatoire": True, "steps": 30,
            "cfg": 7.5, "largeur": 1024, "hauteur": 1024,
            "nombre_images": 2, "seed": 42}
    r = ui._reglages_depuis_meta(meta)

    assert r["prompt"] == "un chat"
    assert r["prompt_negatif"] == "flou"
    assert r["resolution"] == "1:1 (1024)"  # 1024x1024 -> cle RESOLUTIONS
    assert r["steps"] == 30
    assert r["cfg"] == 7.5
    assert r["nombre_images"] == 2
    assert r["seed"] == -1
    assert "offload" not in r  # non grave dans la meta : reste celui de l'UI


def test_reglages_depuis_meta_seed_fixe_et_valeurs_textuelles():
    """Seed fixe : seed_demandee redevient la seed de l'UI. Valeurs sous
    forme de chaines (residu des chunks tEXt) : converties."""
    import ui

    meta = {"prompt": "x", "seed_demandee": 1234, "seed_aleatoire": False,
            "steps": "25", "cfg": "3.5", "largeur": "2048", "hauteur": "2048",
            "nombre_images": 1, "seed": 999}
    r = ui._reglages_depuis_meta(meta)

    assert r["seed"] == 1234
    assert r["steps"] == 25
    assert r["cfg"] == 3.5
    assert r["resolution"] == "1:1"


def test_sauver_images_alimente_index_historique(tmp_path):
    """Chaque PNG ecrit par _sauver_images est aussi note dans l'index
    historique (index.jsonl cote a cote : seed reelle, duree, reglages)."""
    import json
    from types import SimpleNamespace

    from PIL import Image
    import ui

    res = SimpleNamespace(images=[Image.new("RGBA", (8, 8), "red")],
                          seeds=[42], duree_s=1.5, seed_demandee=-1)
    reglages = {
        "dossier_sortie": str(tmp_path), "prompt": "un chat",
        "prompt_negatif": "", "steps": 10, "cfg": 1.0, "largeur": 8,
        "hauteur": 8, "nombre_images": 1, "modele_id": "Qwen/Qwen-Image-2.1",
    }
    chemins = ui.Application._sauver_images(None, res, reglages)

    index = tmp_path / "index.jsonl"
    assert index.is_file()
    entree = json.loads(index.read_text(encoding="utf-8")
                        .splitlines()[0])
    assert entree["chemin"] == chemins[0]
    assert entree["seed"] == 42
    assert entree["duree_s"] == 1.5
    assert entree["reglages"]["prompt"] == "un chat"


# ------------------------------------------------- T1.4 : nommage + sous-dossier

def test_sauver_images_sous_dossier_par_jour_et_nom_modele(tmp_path):
    """T1.4 : sous_dossier_par_jour=True -> PNG dans le sous-dossier date ;
    nom issu du modele nom_modele ({seed} = seed reelle) ; l'index historique
    reste a la racine du dossier de sortie (la galerie y est recursive)."""
    import os
    from types import SimpleNamespace

    from PIL import Image
    import ui

    dossier = tmp_path / "sortie"
    res = SimpleNamespace(images=[Image.new("RGBA", (8, 8), "red")],
                          seeds=[42], duree_s=1.5, seed_demandee=-1)
    reglages = {
        "dossier_sortie": str(dossier), "prompt": "un chat",
        "prompt_negatif": "", "steps": 10, "cfg": 1.0, "largeur": 8,
        "hauteur": 8, "nombre_images": 1, "modele_id": "Qwen/Qwen-Image-2.1",
        "nom_modele": "{date}_{seed}_{prompt10}",
        "sous_dossier_par_jour": True,
    }
    chemins = ui.Application._sauver_images(None, res, reglages)

    chemin = chemins[0]
    assert os.path.isfile(chemin)
    jour = os.path.basename(os.path.dirname(chemin))
    assert len(jour) == 10 and jour[4] == "-" and jour[7] == "-"  # AAAA-MM-JJ
    assert os.path.basename(chemin).startswith(f"{jour}_42_un chat")
    assert (dossier / "index.jsonl").is_file()


# ------------------------------------------------- T1.3 : galerie paresseuse

def test_lot_suivant_decoupe_en_lots_paresseux():
    """Chargement paresseux de la galerie (critere T1.3 : 1000 entrees,
    < 1 s d'affichage initial) : _lot_suivant ne renvoie que le lot
    courant et signale si la liste est epuisee."""
    import ui

    entrees = [{"chemin": str(i)} for i in range(1000)]
    lot, deja, fini = ui._lot_suivant(entrees, 0)
    assert len(lot) == ui._LOT_GALERIE == 60
    assert fini is False
    lot2, deja2, _ = ui._lot_suivant(entrees, deja)
    assert lot2[0]["chemin"] == "60"  # le lot suivant, pas le meme
    assert deja2 == 120
    lot3, _, fini3 = ui._lot_suivant(entrees, 999)  # il reste 1 entree
    assert len(lot3) == 1 and fini3 is True
    assert ui._lot_suivant([], 0) == ([], 0, True)


def test_ecrire_log_rotue_a_un_megao(monkeypatch, tmp_path):
    """D9 : erreurs.log depassant ~1 Mo est rotate vers erreurs.log.1
    (l'ancien contenu y est conserve, le nouveau fichier ne contient que
    la nouvelle entree)."""
    import ui

    chemin = tmp_path / "erreurs.log"
    chemin.write_bytes(b"x" * 1_100_000)
    monkeypatch.setattr(ui, "_CHEMIN_LOG", str(chemin))

    ui._ecrire_log("NOUVEAU\n")

    assert (tmp_path / "erreurs.log.1").read_bytes() == b"x" * 1_100_000
    assert chemin.read_text(encoding="utf-8") == "NOUVEAU\n"


# --------------------------------------- revue finale : finally de _gerer_erreur


def _faux_app_gerer_erreur():
    """Faux self minimal pour tester _gerer_erreur sans fenetre : les appels
    _fin_operation / _demarrer_telechargement sont enregistres, aucun widget
    n'est touche (la fenetre traceback est neutralisee)."""
    from types import SimpleNamespace

    app = SimpleNamespace(_occupe=True)
    events = []

    def _fin_operation(msg):
        events.append("fin")
        app._occupe = False

    def _demarrer_telechargement():
        events.append("dl")
        app._occupe = True

    app._fin_operation = _fin_operation
    app._demarrer_telechargement = _demarrer_telechargement
    app.libelle_statut = SimpleNamespace(cget=lambda *_: "statut")
    app._fenetre_traceback = lambda exc: None
    return app, events


def _faux_module_moteur():
    """Classes d'erreur du moteur doublées pour isinstance()."""
    from types import SimpleNamespace

    return SimpleNamespace(**{
        nom: type(nom, (Exception,), {})
        for nom in ("GenerationAnnulee", "ModeleAbsentError",
                    "MemoireSaturee", "ErreurCUDA")})


def test_gerer_erreur_modele_absent_relance_le_telechargement_sans_repos(monkeypatch):
    """Revue finale (Important 1) : ModeleAbsentError repondu « oui » relance
    le telechargement : le finally ne doit PAS remettre l'UI au repos (le
    thread de telechargement possede desormais _occupe ; « Annuler » doit
    rester actif)."""
    import ui

    app, events = _faux_app_gerer_erreur()
    module = _faux_module_moteur()
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda *a, **k: True)

    ui.Application._gerer_erreur(app, module.ModeleAbsentError("absent"), module)

    assert events == ["fin", "dl"]  # aucun "fin" ne suit la reprise
    assert app._occupe is True


def test_gerer_erreur_autre_remet_l_ui_au_repos():
    """Garde complementaire : toute autre erreur ramene toujours l'UI au
    repos (la branche finally continue de se declencher)."""
    import ui

    app, events = _faux_app_gerer_erreur()

    ui.Application._gerer_erreur(app, RuntimeError("x"), _faux_module_moteur())

    assert app._occupe is False
    assert events[-1] == "fin"

def test_attributs_widgets_ne_sont_pas_le_retour_de_pack():
    """Regression : `self.x = ctk.CTkButton(...).pack(...)` enregistre None
    (pack() renvoie None) ; le .configure() posterior plante alors avec
    'NoneType' object has no attribute 'configure' (bug de la file
    d'attente). Aucun attribut self ne doit recevoir le resultat d'un
    .pack() / .grid(). Etape 8f : tous les modules ui*.py, pas ui.py seul."""
    import ast
    import glob
    import os
    import ui

    fautifs = []
    for chemin in sorted(glob.glob(os.path.join(os.path.dirname(ui.__file__), "ui*.py"))):
        arbre = ast.parse(open(chemin, encoding="utf-8").read())
        fautifs += [
            "%s:%s" % (os.path.basename(chemin), n.lineno)
            for n in ast.walk(arbre)
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr in ("pack", "grid")
            and any(isinstance(cible, ast.Attribute) for cible in n.targets)
        ]
    assert not fautifs, f"attributs self assignes depuis .pack()/.grid() aux lignes : {fautifs}"


def test_galerie_reconstruite_seulement_a_la_fin_de_la_file():
    """Regression (UI figee pendant un lot de prompts) : chaque travail fini
    postait file_travail_fini -> _rafraichir_galerie, qui detruit puis recreer
    toutes les vignettes (~0.5 s sur le thread Tk, x N travaux). La galerie
    ne doit etre reconstruite QU'a file_termine (une seule passe par file)."""
    from types import SimpleNamespace

    import ui

    appels = []
    app = SimpleNamespace(
        _rafraichir_file_travaux=lambda: appels.append("liste"),
        _rafraichir_galerie=lambda: appels.append("galerie"),
        _estimer_file=lambda: None,
        _statut=lambda m: appels.append("statut"),
        _fin_operation=lambda m: appels.append("fin"),
    )
    module = SimpleNamespace()

    ui.Application._traiter_element(app, ("file_travail_fini", "x"), module)
    assert "galerie" not in appels  # pas de galerie par travail
    assert appels == ["liste", "statut"]

    ui.Application._traiter_element(app, ("file_termine", "y"), module)
    assert appels[-2:] == ["galerie", "fin"]  # une passe unique a la fin


# ------------------------------------------------- T3.1 : prompteur IA (LLM local)

def _faux_app_llm():
    """Faux self minimal pour le prompteur LLM : file de messages + event
    d'annulation ; aucun widget (le thread n'en touche jamais)."""
    import queue
    import threading
    from types import SimpleNamespace

    return SimpleNamespace(
        file=queue.Queue(),
        _annulation_llm=threading.Event(),
        _afficher_apercu_llm=lambda *a: None,
    )


def test_thread_llm_poste_resultat(monkeypatch):
    """Le thread du prompteur poste d'abord la liste des modeles (rattrapage
    d'une liste perimee), puis la proposition avant/apres."""
    import llm_local
    import ui

    app = _faux_app_llm()
    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "lister_modeles", lambda *a, **k: ["m1"])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda *a, **k: "prompt amelioré")

    ui.Application._thread_llm(app, "un chat", "m1", "réaliste")

    assert app.file.get_nowait() == ("llm_modeles", ["m1"], "")
    assert app.file.get_nowait() == ("llm_resultat", "un chat",
                                     "prompt amelioré")
    assert app.file.empty()


def test_thread_llm_serveur_absent_message_clair(monkeypatch):
    """Critere T3.1 : serveur LLM absent -> message clair et actionnable en
    file, aucune exception ne s'echappe du thread (le reste de l'app suit)."""
    import llm_local
    import ui

    app = _faux_app_llm()

    def _absent(*a, **k):
        raise llm_local.LlmError(llm_local._MESSAGE_AUCUN_SERVEUR)

    monkeypatch.setattr(llm_local, "premier_serveur", _absent)
    ui.Application._thread_llm(app, "un chat", "", "réaliste")

    import unicodedata
    genre, texte = app.file.get_nowait()
    # Sans accents ni casse : le message doit nommer l'action attendue.
    texte = unicodedata.normalize(
        "NFD", texte).encode("ascii", "ignore").decode().lower()
    assert genre == "llm_erreur" and "demarrez" in texte


def test_thread_llm_modele_introvable(monkeypatch):
    """Modele selectionne absent de la liste : erreur explicite le nommant,
    liste republiee pour rattrapage, et le LLM n'est pas appele."""
    import llm_local
    import ui

    app = _faux_app_llm()
    appels = []
    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "lister_modeles",
                        lambda *a, **k: ["a", "b"])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda *a, **k: appels.append("chat"))

    ui.Application._thread_llm(app, "un chat", "z", "réaliste")

    assert app.file.get_nowait() == ("llm_modeles", ["a", "b"], "")
    genre, texte = app.file.get_nowait()
    assert genre == "llm_erreur" and "z" in texte
    assert not appels  # discuter n'a pas ete atteint


def test_thread_llm_avec_serveur_prefere(monkeypatch):
    """Tache 8 : _thread_llm utilise le serveur prefere passe en argument
    (resoudre_serveur) ; quand le serveur prefere repond, premier_serveur
    n'est PAS appele et discuter recoit l'url du serveur prefere."""
    import llm_local
    import ui

    app = _faux_app_llm()
    urls = []

    def _faux_premier(*a, **k):
        raise AssertionError("premier_serveur ne doit pas etre appele")

    def _faux_discuter(url, modele, systeme, utilisateur, **k):
        urls.append(url)
        return "prompt"

    monkeypatch.setattr(llm_local, "SERVEURS", {"X": "http://x"})
    monkeypatch.setattr(llm_local, "premier_serveur", _faux_premier)
    monkeypatch.setattr(llm_local, "lister_modeles",
                        lambda *a, **k: ["m1"])
    monkeypatch.setattr(llm_local, "discuter", _faux_discuter)

    ui.Application._thread_llm(app, "p", "m1", "réaliste", serveur="X")

    assert urls == ["http://x"]  # discuter a recu l'url du serveur prefere


def test_thread_llm_serveur_prefere_hs_replie(monkeypatch):
    """Tache 8 : serveur prefere injoignable -> repli sur premier_serveur ;
    la discussion utilise l'url de repli (pas celle du serveur hors service)."""
    import llm_local
    import ui

    app = _faux_app_llm()
    urls = []

    def _faux_lister(url, *a, **k):
        if url == "http://x":
            raise llm_local.LlmError("hs")
        return ["m1"]

    def _faux_discuter(url, modele, systeme, utilisateur, **k):
        urls.append(url)
        return "prompt"

    monkeypatch.setattr(llm_local, "SERVEURS", {"X": "http://x"})
    monkeypatch.setattr(llm_local, "lister_modeles", _faux_lister)
    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://y")
    monkeypatch.setattr(llm_local, "discuter", _faux_discuter)

    ui.Application._thread_llm(app, "p", "m1", "réaliste", serveur="X")

    assert urls == ["http://y"]


def test_traiter_element_messages_llm(monkeypatch):
    """Cote thread Tk : llm_modeles alimente le menu deroulant ; llm_resultat
    remet le bouton a l'etat normal et ouvre l'apercu avant/apres ;
    llm_erreur affiche un message clair (messagebox) SANS fenetre traceback
    (critere : le reste de l'application n'est pas affecte)."""
    from types import SimpleNamespace

    import ui

    appels = []
    app = SimpleNamespace(
        option_modele_llm=SimpleNamespace(
            configure=lambda **k: appels.append(("values", list(k["values"]))),
            set=lambda v: appels.append(("set", v))),
        _fin_llm=lambda: appels.append("fin"),
        _afficher_apercu_llm=lambda a, b: appels.append(("apercu", a, b)),
        _statut=lambda m: appels.append(("statut", m)),
        _fenetre_traceback=lambda exc: appels.append("traceback"),
    )
    avertissements = []
    monkeypatch.setattr(ui.messagebox, "showwarning",
                        lambda t, m: avertissements.append((t, m)))

    ui.Application._traiter_element(app, ("llm_modeles", ["m1"], ""), None)
    assert ("values", ["m1"]) in appels and ("set", "m1") in appels

    ui.Application._traiter_element(app, ("llm_resultat", "avant", "apres"),
                                    None)
    assert "fin" in appels and ("apercu", "avant", "apres") in appels

    ui.Application._traiter_element(app, ("llm_erreur", "pb grave"), None)
    assert avertissements and "pb grave" in avertissements[0][1]
    assert "traceback" not in appels


def test_traiter_element_llm_modeles_prefere(monkeypatch):
    """Tache 8 : le gestionnaire « llm_modeles » (3-uplet) preremplit le menu
    et preselectionne modele_prefere s'il est present ; sinon le seul modele
    s'il y en a un (sinon rien)."""
    from types import SimpleNamespace

    import ui

    appels = []
    app = SimpleNamespace(
        option_modele_llm=SimpleNamespace(
            configure=lambda **k: appels.append(("values", list(k["values"]))),
            set=lambda v: appels.append(("set", v))))

    ui.Application._traiter_element(app, ("llm_modeles", ["a", "b"], "b"),
                                    None)
    assert ("values", ["a", "b"]) in appels
    assert ("set", "b") in appels  # preselection du modele prefere

    # Modele prefere absent de la liste -> seul modele (s'il y en a un).
    appels.clear()
    ui.Application._traiter_element(app, ("llm_modeles", ["c"], ""), None)
    assert ("set", "c") in appels


# ------------------------------------------------- T3.2 : traduction + negatif

def test_thread_llm_traduit_avant_le_style(monkeypatch):
    """T3.2 : case « traduire » cochee -> DEUX appels LLM ; le systeme du
    premier est SYSTEME_TRADUCTION et sa sortie alimente le second ;
    l'apercu garde le prompt original comme « avant »."""
    import llm_local
    import ui

    app = _faux_app_llm()
    appels = []

    def _faux_discuter(url, modele, systeme, utilisateur, **k):
        appels.append((systeme, utilisateur))
        return ("traduction" if systeme == llm_local.SYSTEME_TRADUCTION
                else "final")

    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "lister_modeles", lambda *a, **k: ["m1"])
    monkeypatch.setattr(llm_local, "discuter", _faux_discuter)

    ui.Application._thread_llm(app, "un chat", "m1", "réaliste", True)

    assert appels[0] == (llm_local.SYSTEME_TRADUCTION, "un chat")
    assert appels[1][0] == llm_local.systeme_de_style("réaliste")
    assert appels[1][1] == "traduction"
    assert app.file.get_nowait() == ("llm_modeles", ["m1"], "")
    assert app.file.get_nowait() == ("llm_resultat", "un chat", "final")


def test_thread_negatif_poste_suggestion(monkeypatch):
    """T3.2 : « suggérer un négatif » appelle le LLM avec SYSTEME_NEGATIF
    (prompt en entree) et poste la suggestion dans la file."""
    import llm_local
    import ui

    app = _faux_app_llm()
    vus = []

    def _faux_discuter(url, modele, systeme, utilisateur, **k):
        vus.append((systeme, utilisateur))
        return "flou, filigrane"

    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "discuter", _faux_discuter)

    ui.Application._thread_negatif(app, "un chat", "m1")

    assert vus == [(llm_local.SYSTEME_NEGATIF, "un chat")]
    assert app.file.get_nowait() == ("llm_negatif", "flou, filigrane")
    assert app.file.empty()


def test_traiter_element_llm_negatif_remplit_le_champ(monkeypatch):
    """Cote thread Tk : llm_negatif remplit texte_negatif et remet les
    boutons a l'etat normal (aucune fenetre traceback)."""
    from types import SimpleNamespace

    import ui

    appels = []
    app = SimpleNamespace(
        texte_negatif=SimpleNamespace(
            delete=lambda *a: appels.append("delete"),
            insert=lambda a, b: appels.append(("insert", b))),
        _fin_llm=lambda: appels.append("fin"),
        _statut=lambda m: appels.append(("statut", m)),
        _sauver_config=lambda: appels.append("sauve"),
        _fenetre_traceback=lambda exc: appels.append("traceback"),
    )
    monkeypatch.setattr(ui.messagebox, "showwarning", lambda *a: None)

    ui.Application._traiter_element(app, ("llm_negatif", "flou, x"), None)

    assert ("insert", "flou, x") in appels and "fin" in appels
    assert "traceback" not in appels


# ----------------------------------- revue finale : état occupé du prompteur

class _FauxThreadLLM:
    """Remplace threading.Thread dans les tests de _demarrer_llm /
    _demarrer_negatif : enregistre au lieu de démarrer un vrai thread."""
    lances = []

    def __init__(self, target=None, args=(), daemon=None):
        _FauxThreadLLM.lances.append(args)

    def start(self):
        pass


def _faux_app_llm_occupe(monkeypatch, occupe_llm):
    """Faux self pour les gardes « prompteur déjà en cours » ; le Thread
    est doublé, aucun appel réseau ni vrai thread n'est possible."""
    import queue
    import threading
    from types import SimpleNamespace

    import ui

    _FauxThreadLLM.lances = []
    monkeypatch.setattr(ui.threading, "Thread", _FauxThreadLLM)
    boutons = SimpleNamespace(
        configure=lambda **k: None)
    return SimpleNamespace(
        file=queue.Queue(),
        _occupe=False, _llm_occupe=occupe_llm,
        _reglages={},
        texte_prompt=SimpleNamespace(
            get=lambda *a: "un chat", insert=lambda *a: None,
            delete=lambda *a: None),
        _statut=lambda m: None,
        _annulation_llm=threading.Event(),
        bouton_ameliorer=boutons, bouton_negatif=boutons,
        bouton_modifier_llm=boutons,
        bouton_serie=boutons,
        # Etape 36 : la ligne « Mode créatif » (boutons + menu des modes
        # texte) ; _fin_llm reactive bouton_mode_creatif comme les autres.
        option_mode_creatif=SimpleNamespace(get=lambda: "Photo réaliste"),
        bouton_mode_creatif=boutons,
        bouton_recrire=boutons,   # etape 38 (réécriture i2i, onglet Édition)
        # Etape 41 (descripteur) : bloc sous le prompt de l'onglet Génération.
        bouton_descriptor=boutons,
        option_mode_descriptor=SimpleNamespace(get=lambda: "(aucun)"),
        _chemin_descriptor="a.png",
        zone_descriptor_resultat=SimpleNamespace(
            get=lambda *a: "", delete=lambda *a: None,
            insert=lambda *a: None),
        option_modele_llm=SimpleNamespace(get=lambda: "m1"),
        option_style_llm=SimpleNamespace(get=lambda: "réaliste"),
        case_traduire=SimpleNamespace(get=lambda: False),
        champ_instruction_llm=SimpleNamespace(get=lambda: "ciel plus rouge"),
        _etat_boutons=lambda *a: None,
        _thread_llm=lambda *a: None, _thread_negatif=lambda *a: None,
        _thread_modification=lambda *a: None,
        _thread_description=lambda *a: None,
        _thread_descriptor=lambda *a: None,   # etape 41 (descripteur)
        _historique_selection=-1, _entrees_galerie=[],
    )


def test_llm_deja_en_cours_refuse_un_deuxieme_operation(monkeypatch):
    """Revue finale (Important 1) : « Améliorer le prompt » ET « Suggérer un
    négatif » partagent UN état occupé ; un second clic pendant une opération
    LLM en cours est refusé par statut, sans nouveau thread (sinon deux
    propositions / écrasements du champ négatif pouvaient tomber de dos à dos
    et le premier message terminal réactivait les DEUX boutons)."""
    import ui

    for methode in (ui.Application._demarrer_llm,
                    ui.Application._demarrer_negatif,
                    ui.Application._demarrer_modification,
                    ui.Application._demarrer_serie,
                    ui.Application._demarrer_mode,   # etape 36
                    ui.Application._demarrer_descriptor):   # etape 41
        app = _faux_app_llm_occupe(monkeypatch, True)
        methode(app)
        assert _FauxThreadLLM.lances == [], methode.__name__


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


def test_thread_description_passe_le_systeme(monkeypatch):
    """Etape 37 : le gabarit d'un mode image atteint decrire_image.
    Bug 12/12/2026 : le modèle des paramètres y est également transmis."""
    import llm_local
    import ui
    app = _faux_app_llm()
    appels = {}
    monkeypatch.setattr(llm_local, "premier_serveur", lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url: appels.setdefault("libere", url))
    monkeypatch.setattr(llm_local, "decrire_image",
                        lambda chemin, **k: appels.setdefault("kw", k)
                        and "description")   # setdefault renvoie k (vrai)
    ui.Application._thread_description(app, "a.png", "avant", systeme="GAB",
                                       modele="gemma4:31b")
    assert appels["kw"]["systeme"] == "GAB"
    assert appels["kw"]["modele"] == "gemma4:31b"
    assert appels.get("libere") == "http://x"   # VRAM rendue (existant)
    assert app.file.get_nowait() == ("llm_resultat", "avant", "description")

def test_demarrer_mode_image_exige_une_selection(monkeypatch):
    """Mode « image » sans sélection galerie : statut, pas de thread ;
    avec sélection : thread _thread_description (chemin en instantané)."""
    from types import SimpleNamespace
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
    # Bug 12/12/2026 : le modèle des paramètres précède le système.
    assert _FauxThreadLLM.lances[0][-2] == "m1"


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
    ouvre l'aperçu avec un « Appliquer » ciblé sur champ_instruction (et non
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
    from types import SimpleNamespace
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


def test_demarrer_llm_marque_occupe_et_coupe_la_generation(monkeypatch):
    """Un départ réussi pose l'état occupé, coupe bouton_generer et ACTIVE
    bouton_annuler (_etat_boutons(True)) : l'annulation du prompteur LLM est
    atteignable, et « Générer » ne peut plus partager la VRAM pendant le LLM."""
    from types import SimpleNamespace

    import ui

    app = _faux_app_llm_occupe(monkeypatch, False)
    etats = []
    app._etat_boutons = lambda occupe: etats.append(occupe)
    app.bouton_ameliorer = SimpleNamespace(
        configure=lambda **k: None)
    app.bouton_negatif = SimpleNamespace(configure=lambda **k: None)

    ui.Application._demarrer_llm(app)

    assert len(_FauxThreadLLM.lances) == 1
    assert app._llm_occupe is True
    assert etats == [True]


def test_fin_llm_remet_letat_occupe(monkeypatch):
    """_fin_llm relâche l'état occupé partagé et remet bouton_generer /
    bouton_annuler dans leur état normal."""
    from types import SimpleNamespace

    import ui

    app = _faux_app_llm_occupe(monkeypatch, True)
    etats = []
    app._etat_boutons = lambda occupe: etats.append(occupe)
    app._llm_occupe = True

    ui.Application._fin_llm(app)

    assert app._llm_occupe is False
    assert etats == [False]


# ------------------------- bug : messagebox.askstring n'existe pas en tkinter

def test_demander_texte_passe_par_ctk_input_dialog(monkeypatch):
    """Bug réel (l'utilisateur) : tkinter.messagebox n'a PAS d'askstring
    (elle vit dans simpledialog) ; les dialogues texte passent par
    ctk.CTkInputDialog(title=..., text=...).get_input(), qui rend None si
    annulé et la saisie rognée sinon."""
    from types import SimpleNamespace

    import ui

    captures = []
    reponses = iter([" valeur ", None])

    class _FauxDialogue:
        def __init__(self, title=None, text=None):
            captures.append((title, text))

        def get_input(self):
            return next(reponses)

    monkeypatch.setattr(ui.ctk, "CTkInputDialog", _FauxDialogue)

    assert ui._demander_texte("T", "i") == "valeur"
    assert ui._demander_texte("T2", "i2") is None
    assert captures == [("T", "i"), ("T2", "i2")]


def test_nouveau_style_enregistre_via_un_dialogue_texte(monkeypatch):
    """_nouveau_style (T3.3) doit utiliser le dialogue texte au lieu de
    messagebox.askstring (AttributeError au clic réel) et enregistrer le
    style saisi."""
    from types import SimpleNamespace

    import prompts_lib
    import ui

    reponses = iter(["photo", ", 50 mm"])
    monkeypatch.setattr(ui, "_demander_texte",
                        lambda *a: next(reponses))
    # prompts.json du projet n'est plus vide (favoris de l'utilisateur) :
    # le test doit rester hermétique a son contenu.
    monkeypatch.setattr(prompts_lib, "charger",
                        lambda chemin=None: {"favoris": [], "styles": []})
    sauves = []
    monkeypatch.setattr(prompts_lib, "sauver",
                        lambda d, chemin=None: sauves.append(d))
    appels = []
    app = SimpleNamespace(
        _rafraichir_bibliotheque=lambda: appels.append("refresh"),
        _statut=lambda m: appels.append(("statut", m)))

    ui.Application._nouveau_style(app)

    assert sauves == [{"favoris": [], "styles": [
        {"nom": "photo", "texte": ", 50 mm"}]}]
    assert "refresh" in appels


def test_enregistrer_presets_ui_utilise_un_dialogue_texte(monkeypatch):
    """Même bug dans « Enregistrer un preset » (Phase 2, jamais cliqué) :
    le nom et le suffixe passent par le dialogue texte ; None (annulation)
    sur le nom n'enregistre rien."""
    from types import SimpleNamespace

    import configuration
    import ui

    reponses = iter(["mon preset", "suffixe x"])
    monkeypatch.setattr(ui, "_demander_texte",
                        lambda *a: next(reponses))
    enregistres = []
    monkeypatch.setattr(configuration, "sauver_preset",
                        lambda nom, reglages, suffixe_prompt="":
                        enregistres.append((nom, suffixe_prompt)))
    appels = []
    app = SimpleNamespace(
        _reglages={"prompt": "x"},
        _rafraichir_presets=lambda: appels.append("refresh"),
        option_presets=SimpleNamespace(set=lambda v: appels.append(("set", v))),
        _statut=lambda m: appels.append(("statut", m)))

    ui.Application._enregistrer_presets_ui(app)
    assert enregistres == [("mon preset", "suffixe x")]

    # annulation sur le nom -> rien n'est enregistré
    reponses2 = iter([None])
    monkeypatch.setattr(ui, "_demander_texte", lambda *a: next(reponses2))
    enregistres.clear()
    ui.Application._enregistrer_presets_ui(app)
    assert enregistres == []


# ------------------------------------------------- BugFix : débordement favori

def test_vue_favori_numerote_et_tronque():
    """BugFix : une vue pleine élargit le CTkOptionMenu (dynamic_resizing
    par défaut) et pousse les boutons de la ligne hors de la colonne.
    La vue d'un favori doit être courte, préfixée de son numéro."""
    import ui

    vue = ui._vue_favori(2, "x" * 100)
    assert vue.startswith("3. ")
    assert len(vue) <= len("3. ") + 30 + 1
    assert vue.endswith("…")
    assert ui._vue_favori(0, "chat") == "1. chat"


def test_favori_choisi_retrouve_le_texte_complet():
    """La sélection « N. tronqué… » se re-mappe sur le texte COMPLET du
    favori ; « (aucun) » et un numéro hors plage donnent None."""
    import ui

    favoris = ["a", "b" * 100]
    assert ui._favori_choisi(ui._vue_favori(1, "b" * 100), favoris) == "b" * 100
    assert ui._favori_choisi("(aucun)", favoris) is None
    assert ui._favori_choisi("99. x", favoris) is None


def test_rafraichir_bibliotheque_affiche_des_vues_courtes(monkeypatch):
    """Le menu des favoris ne reçoit que des vues tronquées numérotées,
    jamais le texte complet."""
    from types import SimpleNamespace

    import prompts_lib
    import ui

    long = "z" * 200
    monkeypatch.setattr(prompts_lib, "charger",
                        lambda chemin=None: {"favoris": [long], "styles": [
                            {"nom": "n", "texte": "t"}]})
    memo = {}

    class _FauxMenu:
        def __init__(self, cle):
            self._cle = cle

        def configure(self, **kwargs):
            memo[self._cle] = kwargs["values"]

        def set(self, v):
            memo[self._cle + "_set"] = v

    app = SimpleNamespace(option_favoris=_FauxMenu("fav"),
                          option_styles=_FauxMenu("sty"))
    ui.Application._rafraichir_bibliotheque(app)

    assert memo["fav"] == ["1. " + "z" * 30 + "…"]
    assert memo["fav_set"] == "1. " + "z" * 30 + "…"


def test_inserer_favori_insere_le_texte_complet(monkeypatch):
    """« Insérer » depuis une vue tronquée insère le texte COMPLET du
    favori (retrouvé par numéro via prompts_lib)."""
    from types import SimpleNamespace

    import prompts_lib
    import ui

    complet = "y" * 200
    monkeypatch.setattr(prompts_lib, "charger",
                        lambda chemin=None: {"favoris": [complet], "styles": []})
    operations = []
    app = SimpleNamespace(
        option_favoris=SimpleNamespace(get=lambda: ui._vue_favori(0, complet)),
        texte_prompt=SimpleNamespace(
            delete=lambda a, b: operations.append(("del", a, b)),
            insert=lambda a, t: operations.append(("ins", a, t))),
        _statut=lambda m: operations.append(("statut", m)))

    ui.Application._inserer_favori(app)

    assert ("ins", "1.0", complet) in operations
    assert ("statut", "Favori inséré dans le prompt.") in operations


# ------------------------- Menu déroulant défilant (remplace le filtre)

def _menu_sans_tk():
    """_MenuDeroulant sans Tk : ni bouton ni fenêtre construits, seule la
    logique (valeurs, sélection, commande) est exercée."""
    from types import SimpleNamespace

    import ui

    m = ui._MenuDeroulant.__new__(ui._MenuDeroulant)
    m._commande = None
    m._fenetre = None
    m._choix = None
    m.bouton = SimpleNamespace(configure=lambda **kw: None)
    return m


def test_menu_deroulant_configure_selectionne_la_premiere_valeur():
    """L'API configure/set/get du menu défilant tient la sélection :
    première valeur par défaut, « (aucun) » si liste vidée."""
    from types import SimpleNamespace

    m = _menu_sans_tk()
    memo = {}
    m.bouton = SimpleNamespace(configure=lambda **kw: memo.update(kw))

    m.configure(values=["a", "b"])
    assert m.get() == "a"
    assert memo["text"] == "a"
    m.set("b")
    assert m.get() == "b"
    m.configure(values=[])
    assert m.get() == "(aucun)"


def test_menu_deroulant_choisir_met_a_jour_et_declenche_la_commande():
    """Le clic sur une entrée met à jour la sélection et déclenche la
    commande du menu ; fermer sans fenêtre ouverte est sans effet."""
    m = _menu_sans_tk()
    recu = []
    m._commande = recu.append

    m.configure(values=["a", "b"])
    m._choisir("b")
    assert m.get() == "b"
    assert recu == ["b"]
    m._fermer()  # pas de fenêtre : aucun effet, aucune exception


def test_ajouter_prefixe_insere_en_debut_du_prompt(monkeypatch):
    """« Préfixe » : le texte du style sélectionné est inséré au DÉBUT du
    prompt (l'insertion en « 1.0 » laisse le contenu existant en place),
    suivi d'un espace de séparation s'il y déjà du contenu."""
    from types import SimpleNamespace

    import prompts_lib
    import ui

    styles = [{"nom": "Neon Sign", "texte": "neon glow"}]
    monkeypatch.setattr(prompts_lib, "charger",
                        lambda chemin=None: {"favoris": [], "styles": styles})
    operations = []
    app = SimpleNamespace(
        option_styles=SimpleNamespace(get=lambda: "Neon Sign"),
        texte_prompt=SimpleNamespace(
            get=lambda a, b: "chat endormi",
            insert=lambda a, t: operations.append(("ins", a, t))),
        _statut=lambda m: operations.append(("statut", m)))
    app._texte_du_style = lambda: ui.Application._texte_du_style(app)

    ui.Application._ajouter_prefixe(app)

    assert ("ins", "1.0", "neon glow ") in operations
    assert ("statut", "Préfixe « Neon Sign » ajouté au prompt.") in operations


# --------------------- Modification du prompt par instructions (LLM local)

def test_thread_modification_poste_le_resultat_comme_proposition(monkeypatch):
    """« Modifier » : le LLM reçoit SYSTEME_MODIFICATION avec le prompt et
    l'instruction ; le résultat part comme proposition avant/après
    (llm_resultat), jamais en écrasement direct du champ."""
    import llm_local
    import ui

    app = _faux_app_llm()
    vus = []

    def _faux_discuter(url, modele, systeme, utilisateur, **k):
        vus.append((systeme, utilisateur))
        return "un chat noir"

    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "discuter", _faux_discuter)

    ui.Application._thread_modification(app, "un chat", "chat noir", "m1")

    assert vus == [(llm_local.SYSTEME_MODIFICATION,
                    "un chat\n\nREQUESTED CHANGES: chat noir")]
    assert app.file.get_nowait() == ("llm_resultat", "un chat", "un chat noir")
    assert app.file.empty()


def test_demarrer_modification_exige_des_instructions(monkeypatch):
    """« Modifier » sans instruction : simple statut, aucun thread ; avec
    instruction : thread lancé (prompt + instruction + modèle)."""
    from types import SimpleNamespace

    import ui

    app = _faux_app_llm_occupe(monkeypatch, False)
    statuts = []
    app._statut = statuts.append

    # Faux app : l'instruction est vide au départ, saisie après le refus.
    instruction = {"valeur": ""}
    app.champ_instruction_llm = SimpleNamespace(
        get=lambda: instruction["valeur"])
    ui.Application._demarrer_modification(app)
    assert _FauxThreadLLM.lances == []
    assert statuts and "instruction" in statuts[-1].lower()

    instruction["valeur"] = "ciel plus rouge"
    ui.Application._demarrer_modification(app)
    assert len(_FauxThreadLLM.lances) == 1
    assert app._llm_occupe is True


# ------------------------- Etape 20 : « Décrire » l'image selectionnee (vision)

def test_thread_description_poste_proposition_et_libre_vram(monkeypatch):
    """Le thread « Décrire » : decrire_image sur le chemin de l'image
    selectionnee, puis decharge la VRAM (ruling RECHERCHE section 18 : le
    modele vision charge ne doit pas rester en memoire) ; le resultat part
    en llm_resultat (apercu avant/apres existant), jamais d'ecrasement."""
    import llm_local
    import ui

    app = _faux_app_llm()
    appels = []

    def _faux_decrire(image, **k):
        appels.append(image)
        assert k.get("annulation") is app._annulation_llm
        return "un chat gris"

    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "decrire_image", _faux_decrire)
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url, **k: appels.append("libere"))

    ui.Application._thread_description(app, "a.png", "prompt avant")

    assert appels == ["a.png", "libere"]
    assert app.file.get_nowait() == ("llm_resultat", "prompt avant",
                                     "un chat gris")
    assert app.file.empty()


def test_thread_description_erreur_llm_message_clair(monkeypatch):
    """LlmError de decrire_image (modele vision absent, image illisible) :
    message clair en file, et la VRAM est quand meme dechargee (finally)."""
    import llm_local
    import ui

    app = _faux_app_llm()
    libere = []

    def _absent(*a, **k):
        raise llm_local.LlmError("Aucun modele avec la capacite « vision ».")

    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: "http://x")
    monkeypatch.setattr(llm_local, "decrire_image", _absent)
    monkeypatch.setattr(llm_local, "liberer_memoire",
                        lambda url, **k: libere.append(url))

    ui.Application._thread_description(app, "a.png", "prompt avant")

    assert libere == ["http://x"]
    assert app.file.get_nowait() == ("llm_erreur",
                                     "Aucun modele avec la capacite « vision ».")


# --------------------------------- boutons « … » des modeles personnalises

def test_parcourir_fichier_inscrit_le_fichier_choisi(monkeypatch, tmp_path):
    """Le bouton « … » des champs modèle/encodeur ouvre la boîte native de
    choix de fichier (askopenfilename doublé ici) : le fichier choisi est
    inscrit dans le champ et la config est sauvée ; annuler (retour vide) ne
    change rien ; initialdir = dossier du chemin déjà saisi s'il existe."""
    from types import SimpleNamespace

    import ui
    import ui_parametres

    choix = {"fichier": ""}
    vus = {}

    def _faux_askopenfilename(**kw):
        vus.update(kw)
        return choix["fichier"]

    monkeypatch.setattr(ui_parametres.filedialog, "askopenfilename",
                        _faux_askopenfilename)
    saves = []
    app = SimpleNamespace(_sauver_config=lambda: saves.append(1))

    class FauxChamp:
        def __init__(self, texte=""):
            self._t = texte
        def get(self):
            return self._t
        def delete(self, a, b):
            self._t = ""
        def insert(self, i, t):
            self._t += t

    champ = FauxChamp()
    ui.Application._parcourir_fichier(app, champ)  # annulation
    assert champ.get() == "" and saves == []
    assert vus.get("initialdir") is None  # champ vide -> pas d'initialdir

    # Champ déjà rempli avec un chemin existant -> initialdir = son dossier,
    # et le fichier choisi remplace l'ancienne valeur.
    fichier = tmp_path / "modele.safetensors"
    fichier.write_bytes(b"")
    choix["fichier"] = str(fichier)
    vus.clear()
    champ2 = FauxChamp(str(tmp_path / "ancien.safetensors"))
    ui.Application._parcourir_fichier(app, champ2)
    assert champ2.get() == str(fichier)
    assert saves == [1]
    assert vus.get("initialdir") == str(tmp_path)


# --------------------- revue finale : raison du repli visible (finding I-1)

def test_traiter_element_chargement_affiche_le_message_du_moteur():
    """I-1 : le tuple (« chargement », f, m) porte le message du moteur
    (ex. raison du repli bf16) ; le gestionnaire doit l'afficher au lieu du
    libelle fige. Un eventuel 2-uplet sans message garde le libelle fige."""
    from types import SimpleNamespace

    import ui

    libelles = []
    app = SimpleNamespace(
        barre_telechargement=SimpleNamespace(set=lambda v: None),
        libelle_telechargement=SimpleNamespace(
            configure=lambda **k: libelles.append(k["text"])))

    ui.Application._traiter_element(
        app, ("chargement", 0.4,
              "Quantisation native indisponible (GPU sans support natif fp8) : "
              "déquantification bf16"), None)
    assert libelles == ["Quantisation native indisponible (GPU sans support "
                        "natif fp8) : déquantification bf16"]

    ui.Application._traiter_element(app, ("chargement", 0.5), None)
    assert libelles[-1] == "Chargement du modèle"


# --------------------- regression : pages d'onglets vides (post-plan)

# --------------------- Boutons sur image (PNG sans texte, libellé peint)

def test_images_bouton_trois_etats_libelle_peint():
    """Le PNG n'a AUCUN texte : le libellé est peint dans l'image. Les
    trois états existent à la bonne taille et le libellé blanc est présent
    (donc visible) dans les états normal et survol."""
    import ui

    images = ui._images_bouton("Générer", 360, 38)
    assert set(images) == {"normal", "hover", "disabled"}
    for im in images.values():
        assert im.size == (360, 38)

    for etat in ("normal", "hover"):
        im = images[etat].convert("RGBA")
        zone = im.crop((100, 6, 260, 32))  # zone centrale du libellé
        blancs = sum(1 for p in zone.get_flattened_data()
                     if p[0] > 240 and p[1] > 240 and p[2] > 240)
        assert blancs > 50, f"libellé blanc absent de l'état « {etat} »"


def test_images_bouton_desactive_desature_la_base():
    """L'état désactivé désature la forme : une zone de couleur franche
    (loin du libellé) n'est plus dominée par le bleu comme en normal."""
    import ui

    def _zone(im):
        pixels = list(im.convert("RGBA").crop((20, 10, 60, 30))
                      .get_flattened_data())
        return (sum(p[0] for p in pixels), sum(p[2] for p in pixels))

    images = ui._images_bouton("Générer", 360, 38)
    r, b = _zone(images["normal"])
    assert b > r + 100  # normal : bleu franc
    r2, b2 = _zone(images["disabled"])
    assert b2 - r2 < (b - r) / 2  # désactivé : désaturé


def test_images_bouton_teinte_rouge_pour_annuler():
    """Le même PNG sert à « Annuler » en teinte rouge : la zone franche
    est dominée par le rouge (l'ancien fg_color #8a4b4b)."""
    import ui

    images = ui._images_bouton("Annuler", 360, 38, cible=(138, 75, 75))
    im = images["normal"].convert("RGBA")
    pixels = list(im.crop((20, 10, 60, 30)).get_flattened_data())
    r = sum(p[0] for p in pixels)
    b = sum(p[2] for p in pixels)
    assert r > b


def test_bouton_image_desactive_ne_clicque_plus():
    """configure(state=...) comme CTkButton (utilisé par _etat_boutons) :
    le bouton désactivé avale le clic, le bouton normal le déclenche."""
    import ui

    racine = ui.ctk.CTk()
    try:
        clics = []
        bouton = ui.BoutonImage(racine, "Générer", 360, 38,
                                lambda: clics.append(1))
        bouton.grid()
        racine.update_idletasks()

        # Régression « boutons trop petits » : la CTkImage sans size explicite
        # affiche la pastille en 20x20 (défaut de CTkImage) ; elle doit
        # remplir le widget, et le texte par défaut « CTkLabel » être absent.
        image = bouton._label.cget("image")
        assert (int(bouton.tk.call(image, "cget", "-width")),
                int(bouton.tk.call(image, "cget", "-height"))) == (
                    bouton.winfo_width(), bouton.winfo_height())
        assert bouton._label.cget("text") == ""

        bouton.configure(state="disabled")
        bouton._clic(None)
        assert clics == []

        bouton.configure(state="normal")
        bouton._clic(None)
        assert clics == [1]
    finally:
        racine.destroy()


def test_pages_onglets_emboitees_dans_leur_onglet():
    """Regression visuelle : les CTkScrollableFrame des pages « Génération »
    et « Paramètres » ne s'affichent que si leur frame enveloppante interne
    (_parent_frame, geree par les pack()/grid() surcharges) est geree dans
    l'onglet. Sans cela le contenu des deux pages reste invisible (conteneur
    sans gestionnaire de geometrie, reduit a 1x1 px)."""
    import ui

    app = ui.Application()
    try:
        for nom in ("schede", "schede_param"):
            page = getattr(app, nom)
            assert page._parent_frame.winfo_manager() != "", (
                "page « %s » non emboitee : contenu de l'onglet invisible" % nom)
    finally:
        app.destroy()


def test_fond_apercu_damier_sombre_clair():
    """T4.1 : « damier » produit deux teintes alternees (la transparence
    devient lisible), « sombre » et « clair » un aplat uniforme a la taille
    demandee."""
    import ui

    damier = ui._fond_apercu((64, 32), "damier", case=16)
    assert damier.mode == "RGB" and damier.size == (64, 32)
    teintes = {damier.getpixel((x, y)) for x in range(64) for y in range(32)}
    assert len(teintes) == 2

    sombre = ui._fond_apercu((64, 32), "sombre")
    clair = ui._fond_apercu((64, 32), "clair")
    assert {sombre.getpixel((0, 0)), clair.getpixel((63, 31))} == {
        (33, 33, 38), (245, 245, 245)}
    # Un choix inconnu retombe sur le fond sombre (comportement d'origine).
    assert ui._fond_apercu((8, 8), "inconnu").getpixel((0, 0)) == (33, 33, 38)


# ------------------------- Etape 7 : diagnostic copiable

def test_texte_diagnostic_sans_prompt_et_avec_log(tmp_path):
    """Le texte copie : reglages presents sauf prompt/prompt_negatif,
    versions et GPU visibles, 30 dernieres lignes d'erreurs.log seulement."""
    import ui
    log = tmp_path / "erreurs.log"
    log.write_text("".join(f"ligne {i}\n" for i in range(40)), encoding="utf-8")
    reglages = {"prompt": "un chat SECRET", "prompt_negatif": "flou SECRET",
                "steps": 40, "seed": -1}
    versions = {"python": "3.12.10", "torch": "2.5.1",
                "diffusers": "0.36.0", "transformers": "4.57.1"}
    memoire = {"alloue_go": 1.0, "reserve_go": 2.0, "libre_go": 3.0}
    texte = ui._texte_diagnostic(reglages, versions, "GPU teste", memoire,
                                 str(log))
    assert "un chat SECRET" not in texte          # prompt exclu
    assert "flou SECRET" not in texte             # prompt negatif exclu
    assert "steps: 40" in texte and "seed: -1" in texte
    assert "3.12.10" in texte and "GPU teste" in texte
    assert "1.0 Go allou" in texte                # memoire GPU formatee
    assert "ligne 39" in texte and "ligne 10" in texte  # 30 dernieres
    assert "ligne 9" not in texte                 # plus vieilles exclues


def test_texte_diagnostic_log_absent_verser_une_note(tmp_path):
    """Log absent -> note lisible ; memoire None -> VRAM inconnue."""
    import ui
    texte = ui._texte_diagnostic({}, {"python": "3.12.10"}, "aucun GPU CUDA",
                                 None, str(tmp_path / "rien.log"))
    assert "(erreurs.log absent)" in texte
    assert "VRAM : inconnue" in texte
    assert "aucun GPU CUDA" in texte


# ------------------------- Etape 17 : comparateur A/B depuis la galerie

def test_comparer_selection_garde_puis_ouverture(monkeypatch, tmp_path):
    """« Comparateur A/B » : sans selection, statut et rien ne s'ouvre ;
    dialogue annule, rien ne s'ouvre ; dialogue acceptee, le comparateur
    s'ouvre sur l'image selectionnee (A) et le fichier choisi (B)."""
    import ui
    import ui_galerie
    from PIL import Image

    app = ui.Application()
    try:
        app._entrees_galerie = []
        app._historique_selection = -1
        app._comparer_selection()  # sans selection : statut, pas de plantage

        chemin = tmp_path / "b.png"
        Image.new("RGBA", (8, 8), "green").save(chemin)
        app._entrees_galerie = [{"chemin": str(chemin)}]
        app._historique_selection = 0
        monkeypatch.setattr(ui_galerie.filedialog, "askopenfilename",
                            lambda **_k: "")  # dialogue annule
        app._comparer_selection()
        assert not [w for w in app.winfo_children()
                    if w.winfo_class() == "Toplevel"]
        monkeypatch.setattr(ui_galerie.filedialog, "askopenfilename",
                            lambda **_k: str(chemin))
        app._comparer_selection()
        fenetres = [w for w in app.winfo_children()
                    if w.winfo_class() == "Toplevel"]
        assert len(fenetres) == 1
        fenetres[0].destroy()
    finally:
        app.destroy()


# ------------------------- Etape 18 : planche contact (ZIP)

def test_planche_bascule_selection_et_export(monkeypatch, tmp_path):
    """Clic droit > « planche » bascule l'image dans la selection ;
    « Planche contact (ZIP) » exporte sans selection (statut, pas de
    dialogue) puis avec (dialogue monkeypatche) un ZIP complet."""
    import zipfile

    import ui
    import ui_galerie
    from PIL import Image

    app = ui.Application()
    statuts = []
    monkeypatch.setattr(app, "_statut", statuts.append)
    try:
        assert app._planche_selection == set()  # initialisee par __init__
        app._exporter_planche()  # selection vide : statut, pas de dialogue
        assert any("planche" in s.lower() for s in statuts)

        chemin = tmp_path / "a.png"
        Image.new("RGBA", (8, 8), "green").save(chemin)
        app._entrees_galerie = [
            {"chemin": str(chemin), "reglages": {"prompt": "p"},
             "seed": 3, "date": "d"}]
        app._basculer_planche(str(chemin))
        assert len(app._planche_selection) == 1
        app._basculer_planche(str(chemin))  # bascule => retire
        assert not app._planche_selection
        app._basculer_planche(str(chemin))

        dest = tmp_path / "planche.zip"
        monkeypatch.setattr(ui_galerie.filedialog, "asksaveasfilename",
                            lambda **_k: str(dest))
        app._exporter_planche()
        assert dest.is_file()
        with zipfile.ZipFile(dest) as z:
            assert "planche.json" in z.namelist()
    finally:
        app.destroy()


# ------------------------- Etape 32 : tags (filtre galerie + dialogue)

def test_galerie_filtre_tag_et_dialogue_tags(monkeypatch, tmp_path):
    """Le champ « tag… » est passe a lister() par _rafraichir_galerie ;
    « Tags : définir… » remplace les tags via un dialogue (prefill des tags
    courants) ; annuler le dialogue ne change rien."""
    import ui
    import ui_galerie
    import historique
    from PIL import Image

    app = ui.Application()
    statuts = []
    monkeypatch.setattr(app, "_statut", statuts.append)
    try:
        png_a = tmp_path / "a.png"
        png_b = tmp_path / "b.png"
        Image.new("RGBA", (8, 8), "red").save(png_a)
        Image.new("RGBA", (8, 8), "blue").save(png_b)
        app._reglages["dossier_sortie"] = str(tmp_path)
        h = historique.Historique(str(tmp_path))
        h.ajouter({"chemin": str(png_a), "reglages": {"prompt": "a"},
                   "tags": ["chat"], "date": "2026-12-01T10:00:00"})
        h.ajouter({"chemin": str(png_b), "reglages": {"prompt": "b"},
                   "tags": ["chien"], "date": "2026-12-02T10:00:00"})

        app.champ_tag.insert(0, "chat")
        app._rafraichir_galerie()
        assert [e["chemin"] for e in app._entrees_galerie] == [str(png_a)]
        app.champ_tag.delete(0, "end")
        app._rafraichir_galerie()
        assert len(app._entrees_galerie) == 2

        chemin = str(png_a)
        app._entrees_galerie = [{"chemin": chemin, "tags": ["chat"]}]
        captures = {}

        def faux_askstring(*_a, **k):
            captures.update(k)
            return None  # dialogue annule
        monkeypatch.setattr(ui_galerie.simpledialog, "askstring", faux_askstring)
        app._definir_tags(chemin)
        assert "chat" in captures.get("initialvalue", "")  # prefill des tags
        assert h.lister(tag="chat")[0]["chemin"] == chemin  # inchangé

        captures.clear()
        monkeypatch.setattr(ui_galerie.simpledialog, "askstring",
                            lambda *_a, **_k: " animal ")  # remplace tout
        app._definir_tags(chemin)
        assert h.lister(tag="animal")[0]["chemin"] == chemin
        assert h.lister(tag="chat") == []  # l'ancienne liste est remplacee
        assert any("Tags" in s for s in statuts)
    finally:
        app.destroy()


# ------------------------- contrat du message « fin » producteur/consommateur

def test_message_fin_duree_et_seeds_producteur_consommateur():
    """Régression 12/12 (TypeError dans le callback Tk) : l'étape 16
    (d015a57) avait fait perdre resultat.duree_s du message « fin » mis en
    file par _thread_generation. _terminer_generation recevait alors la
    liste des seeds là où la durée était attendue : crash du format
    {duree:.1f} dans le f-string, « copier la seed » restait périmé
    (seeds=None) et _fin_operation ne s'exécutait jamais. Le contrat
    producteur/consommateur est testé de bout en bout ici."""
    import queue
    from types import SimpleNamespace

    import moteur
    import ui
    from ui_generation import GenerationMixin

    file = queue.Queue()
    app = SimpleNamespace(
        file=file,
        moteur=SimpleNamespace(
            est_charge=lambda: True,
            doit_recharger=lambda r: False,
            generer=lambda **kw: moteur.ResultatGeneration(
                images=["img"], seeds=[4242], duree_s=12.5,
                seed_demandee=-1)),
        _liberer_vram_llm=lambda r: None,
        _envoyer_apercu=lambda *a, **k: None,
        _sauver_images=lambda res, r, ref=None: ["a.png"],
        _meilleur_de_n=lambda chemins, r: None,
        _verifier_texte_et_relancer=lambda res, r, kw: res,
    )
    reglages = {"prompt": "p", "prompt_negatif": "", "largeur": 64,
                "hauteur": 64, "steps": 1, "cfg": 1.0, "seed": -1,
                "nombre_images": 1, "dossier_sortie": "sorties"}

    GenerationMixin._thread_generation(app, reglages, False)

    elements = []
    while not file.empty():
        elements.append(file.get_nowait())
    assert [e[0] for e in elements] == ["fin"]
    fin = elements[0]
    # Producteur : « fin » porte (images, chemins, reglages, duree, seeds).
    assert fin[1:] == (["img"], ["a.png"], reglages, 12.5, [4242])

    # Consommateur : _terminer_generation reçoit exactement cet élément et
    # formate la durée, met à jour la seed et le statut sans TypeError.
    statuts = []
    cote = SimpleNamespace(
        _afficher_apercu=lambda img: None,
        _rafraichir_galerie=lambda: None,
        _fin_operation=statuts.append)
    ui.GalerieMixin._terminer_generation(cote, *fin[1:])
    assert "12.5s" in statuts[0]
    assert cote._derniere_seed == 4242


# ------------------------------- etape 41 : descripteur d'image (logique)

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
    from types import SimpleNamespace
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
    from types import SimpleNamespace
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
    _thread_description). Bug 12/12/2026 : le modèle des paramètres est
    également transmis à decrire_image."""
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
    ui.Application._thread_descriptor(app, "a.png", systeme="GAB",
                                      modele="gemma4:31b")
    assert appels["kw"]["systeme"] == "GAB"
    assert appels["kw"]["modele"] == "gemma4:31b"
    assert appels.get("libere") == "http://x"
    assert app.file.get_nowait() == ("llm_descriptor", "description")
    assert app.file.empty()


def test_demarrer_descriptor_passe_le_modele_des_parametres(monkeypatch):
    """Bug 12/12/2026 : le descripteur doit utiliser le modèle choisi dans
    les paramètres (option_modele_llm, lu au clic comme les autres ops LLM) ;
    le placeholder « (aucun serveur) » compte comme « aucun modèle » (« »)."""
    from types import SimpleNamespace
    import ui
    app = _faux_app_llm_occupe(monkeypatch, False)
    ui.Application._demarrer_descriptor(app)
    assert len(_FauxThreadLLM.lances) == 1
    # args = (chemin, serveur, modele, systeme) : systeme reste en dernier.
    assert _FauxThreadLLM.lances[0][-2] == "m1"   # modèle choisi

    app.option_modele_llm = SimpleNamespace(get=lambda: "(aucun serveur)")
    app._llm_occupe = False   # le 1er clic a pose l'état occupé (garde réelle)
    del _FauxThreadLLM.lances[:]
    ui.Application._demarrer_descriptor(app)
    assert len(_FauxThreadLLM.lances) == 1
    assert _FauxThreadLLM.lances[0][-2] == ""     # placeholder => vide


def test_consommateur_llm_descriptor_ecrit_dans_la_fenetre():
    """La branche « llm_descriptor » appelle _fin_llm puis écrit le texte
    dans la fenêtre de résultat (pas d'aperçu avant/après). Bug 12/12/2026 :
    la fenêtre étant en state=\"disabled\", il faut la réactiver autour de
    l'écriture (sinon le texte est silencieusement perdu)."""
    from types import SimpleNamespace
    import ui
    actions = []
    app = SimpleNamespace(
        _fin_llm=lambda: actions.append("fin"),
        _afficher_apercu_llm=lambda *a: actions.append("apercu"),
        zone_descriptor_resultat=SimpleNamespace(
            configure=lambda **k: actions.append(("state", k["state"])),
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
    # séquence : réactiver -> écrire -> remettre en lecture seule
    assert actions.index(("state", "normal")) < actions.index(
        ("insert", "une description")) < actions.index(("state", "disabled"))


def test_consommateur_ecrit_dans_une_vraie_fenetre_desactivee():
    """Racine du bug « rien ne s'affiche » (12/12/2026) : insert() dans une
    CTkTextbox state=\"disabled\" est SILENCIEUSEMENT perdu (Tk 8.6 /
    customtkinter 6.0.0, vérifié en live). Vrai widget : la branche
    consommateur doit laisser le texte ET la lecture seule."""
    from types import SimpleNamespace
    import ui
    racine = ui.ctk.CTk()
    try:
        zone = ui.ctk.CTkTextbox(racine, height=70, state="disabled")
        app = SimpleNamespace(
            _fin_llm=lambda: None,
            _statut=lambda m: None,
            zone_descriptor_resultat=zone,
        )
        ui.Application._traiter_element(
            app, ("llm_descriptor", "une description"), SimpleNamespace())
        assert zone.get("1.0", "end").strip() == "une description"
        assert str(zone.cget("state")) == "disabled"   # toujours lecture seule
    finally:
        racine.destroy()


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


# --------------------------- etape 42 : descripteur d'image (interface)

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


# ----------------- etape 46 : divers reajustements (demande utilisateur,
#                 fichier « divers reajustement.txt », 7 points)

import pytest  # etape 46 : fixture module reelle ci-dessous


@pytest.fixture(scope="module")
def app_reelle():
    """UNE app reelle partagee par les tests de l'etape 46 (build ~4 s ;
    les tests existants en construisent une par test). update() force la
    mise en page : les tests de defilement lisent des geometries reelles.
    Assertions sans dependance entre tests : chacun remet l'etat qu'il
    modifie en fin de test."""
    import ui
    app = ui.Application()
    try:
        app.update()
        yield app
    finally:
        app.destroy()


def test_etape46_valeur_apercu_sur_le_bon_label(app_reelle):
    """Point 1 : la valeur du reglage « Aperçu pendant la génération
    (tous les N pas) » doit etre affichee a cote du curseur, dans SON
    propre libelle (ui_generation.ligne_plage). Avant : le label
    d'apercu galerie (ui_galerie) ecrasait l'attribut libelle_apercu,
    _appliquer_fichier y ecrivait la valeur et le libellé du curseur
    restait vide (le placeholder « CTkLabel » a l'ecran) ; le label
    galerie est renomme _libelle_apercu."""
    app = app_reelle
    assert hasattr(app, "_libelle_apercu")
    assert app._libelle_apercu is not app.libelle_apercu
    assert app.libelle_apercu.cget("text") == str(
        int(float(app.curseur_apercu.get())))


def test_etape46_curseur_k_serie_affiche_sa_valeur(app_reelle):
    """Point 2 : le curseur « k » de la serie affiche sa valeur a cote
    (defaut 4) ; _valeur_k_serie alimente ce libellé (set() du curseur
    ne declenche pas la commande, comme les autres curseurs)."""
    app = app_reelle
    assert app.libelle_k_serie.cget("text") == "4"
    app._valeur_k_serie(6.0)
    assert app.libelle_k_serie.cget("text") == "6"
    app._valeur_k_serie(4.0)   # remet l'etat partage


def test_etape46_apercu_natif_et_defilable(app_reelle, monkeypatch):
    """Point 3 : l'apercu est affiche en TAILLE NATIVE (une image 2048
    n'est plus reduite pour tenir dans la zone) dans une zone
    deplacable (CTkScrollableFrame -> barres de defilement) ; la molette
    le defile."""
    import customtkinter as ctk
    from PIL import Image
    app = app_reelle
    assert isinstance(app.zone_apercu, ctk.CTkScrollableFrame)
    redim = []
    vrai_resize = Image.Image.resize
    # ctk 6.0 : CTkImage reconstruit ses PhotoImage via resize a l'échelle
    # de l'affichage (1.0 ici -> size identique) ; on verifie que rien n'est
    # REDIMENSIONNE en dessous du natif, point du signaler par l'utilisateur.
    monkeypatch.setattr(Image.Image, "resize",
                        lambda self, size, *a, **k: redim.append(size)
                        or vrai_resize(self, size, *a, **k))
    app._afficher_apercu(Image.new("RGB", (2048, 2048), "red"))
    app.update()   # la mise en page / le scrollregion suivent par <Configure>
    assert all(largeur >= 2048 and hauteur >= 2048
               for largeur, hauteur in redim)
    assert app._image_apercu._size == (2048, 2048)
    # la molette defile l'apercu natif (liaison posee sur le label)
    canevas = app.zone_apercu._parent_canvas
    assert canevas.yview() != (0.0, 1.0), "apercu non debordant"
    avant = canevas.yview()[0]
    app._libelle_apercu._canvas.event_generate("<MouseWheel>", delta=-120)
    app.update()
    assert canevas.yview()[0] > avant


def test_etape46_galerie_assez_haute(app_reelle, monkeypatch):
    """Point 4 : la galerie garde la place d'au moins 3 lignes de
    miniatures au lieu d'etre serree par l'apercu. Etape 47 : apercu et
    galerie sont separees par un sash deplacable ; la garantie vit dans
    le minsize du panneau bas — meme poussee a fond, la zone galerie ne
    tombe pas sous 3 lignes (pitch ~122 px)."""
    import configuration
    monkeypatch.setattr(configuration, "sauver", lambda d, *a, **k: "")
    app = app_reelle
    pw = app.pw_apercu
    y0 = pw.sash_coord(0)[1]
    # pousse le sash tout en bas : le minsize du panneau galerie le bloque
    pw.event_generate("<ButtonPress-1>", x=300, y=y0 + 3)
    for d in range(10, 1200, 10):
        pw.event_generate("<B1-Motion>", x=300, y=y0 + 3 + d)
    pw.event_generate("<ButtonRelease-1>", x=300, y=y0 + 3 + 1190)
    app.update()
    hauteur = app.galerie._parent_frame.winfo_height()
    assert hauteur >= 360, hauteur
    # remet l'etat partage
    pw.sash_place(0, 0, y0)
    app._reglages["hauteur_apercu"] = 0
    app.update()


def test_etape46_galerie_defile_a_la_molette(app_reelle):
    """Point 5 : la molette de la souris defile la galerie (contenu
    reellement plus haut que la zone : historique de l'utilisateur). Le
    gestionnaire lie aux cellules defile ~120 px par cran (le lie ctk
    global ne ferait que 20 px) et consomme l'evenement (« break »)."""
    import customtkinter as ctk
    app = app_reelle
    canevas = app.galerie._parent_canvas
    assert canevas.yview() != (0.0, 1.0), "galerie non debordante"
    # cellules = CTkFrame (liees) ; le bouton « charger plus » (CTkButton)
    # ne porte pas la liaison.
    cible = next(w for w in app.galerie.winfo_children()
                 if isinstance(w, ctk.CTkFrame))
    avant = canevas.yview()[0]
    cible._canvas.event_generate("<MouseWheel>", delta=-120)
    app.update()
    apres = canevas.yview()[0]
    assert apres > avant
    # un cran = 120 px (pas les 20 px du gestionnaire ctk global)
    hauteur = canevas.winfo_children()[0].winfo_height()
    deplace = (apres - avant) * hauteur
    assert 100 <= deplace <= 140


def test_etape46_fonctions_inutiles_supprimees(app_reelle):
    """Points 6 et 7 : les boutons « Réutiliser la seed », « Variante
    (nouvelle seed) », « Variation (réf. édition) », « Décrire » (galerie)
    et le bouton de fond de l'apercu ont ete retires, avec leur code mort
    associe ; ce qui est garde reste (garde anti-surplus de zeale)."""
    import ui
    import ui_widgets
    app = app_reelle
    for nom in ("_demarrer_description", "_variation_selection",
                "_changer_fond_apercu", "_ajouter_reference"):
        assert not hasattr(ui.Application, nom), nom
    assert not hasattr(app, "bouton_decrire")
    assert not hasattr(app, "bouton_fond")
    assert not hasattr(app, "_derniere_apercu")
    assert not hasattr(ui_widgets, "FONDS_APERCU")
    assert "FONDS_APERCU" not in ui.__all__
    textes = set()

    def _parcourir(w):
        for c in w.winfo_children():
            try:
                t = c.cget("text")
            except Exception:
                t = None
            if t:
                textes.add(str(t))
            _parcourir(c)

    _parcourir(app)
    for attendu in ("Réutiliser les réglages", "Comparateur A/B",
                    "Planche contact (ZIP)"):
        assert attendu in textes, attendu


# ----------------- etape 47 : separateurs deplacables a la souris
#                 (colonnes reglages/apercu, apercu/galerie) + memorisation
#                 des positions dans config.json (demande utilisateur).


def test_etape47_configuration_borne_separateurs():
    """Les deux positions de sash passent par valider() comme les autres
    reglages : bornées, et survivantes au cycle sauver/charger (sans cela
    la liste blanche de valider() les effacerait a chaque sauvegarde)."""
    import configuration
    d = configuration.valider({})
    assert d["largeur_colonne_reglages"] == 760
    assert d["hauteur_apercu"] == 0
    assert configuration.valider(
        {"largeur_colonne_reglages": 100})["largeur_colonne_reglages"] == 480
    assert configuration.valider(
        {"largeur_colonne_reglages": 99999})["largeur_colonne_reglages"] == 1200
    assert configuration.valider(
        {"hauteur_apercu": -5})["hauteur_apercu"] == 0
    assert configuration.valider(
        {"hauteur_apercu": 99999})["hauteur_apercu"] == 1500
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        chemin = os.path.join(tmp, "config.json")
        configuration.sauver({"largeur_colonne_reglages": 650,
                              "hauteur_apercu": 300}, chemin)
        d = configuration.charger(chemin)
        assert d["largeur_colonne_reglages"] == 650
        assert d["hauteur_apercu"] == 300


def test_etape47_separateurs_presents_et_lies(app_reelle):
    """Deux PanedWindow stdlib (ctk 6.0 n'en fournit aucun) : horizontal
    entre la colonne reglages et la colonne droite, vertical entre
    l'apercu et le bloc galerie. Liaisons : sauvegarde a chaque
    relachement de bouton, retablissement a la cartographie (le
    sash_place avant la 1ere cartographie ne tient pas — sonde Tk)."""
    import tkinter as tk
    app = app_reelle
    assert isinstance(app.pw_layout, tk.PanedWindow)
    assert app.pw_layout.cget("orient") == "horizontal"
    assert isinstance(app.pw_apercu, tk.PanedWindow)
    assert app.pw_apercu.cget("orient") == "vertical"
    assert len(app.pw_layout.panes()) == 2
    assert len(app.pw_apercu.panes()) == 2
    for pw in (app.pw_layout, app.pw_apercu):
        assert pw.bind("<ButtonRelease-1>")
        assert pw.bind("<Map>")


def _glisse_sash(pw, x0, y0, dx, dy):
    """Simule un glissement de sash a la souris (sonde : event_generate
    deplace reellement le sash et declenche <ButtonRelease-1>)."""
    pw.event_generate("<ButtonPress-1>", x=x0, y=y0)
    for d in range(10, 61, 10):
        pw.event_generate("<B1-Motion>", x=x0 + dx * d // 60,
                          y=y0 + dy * d // 60)
    pw.event_generate("<ButtonRelease-1>", x=x0 + dx, y=y0 + dy)


def test_etape47_glisse_horizontale_memorisee(app_reelle, monkeypatch):
    """Glisser le sash vertical des colonnes elargit la colonne reglages
    et memorise la position (config.json non ecrit reellement : le
    monkeypatch capture les appels)."""
    import configuration
    ecrits = []
    monkeypatch.setattr(configuration, "sauver",
                        lambda d, *a, **k: ecrits.append(dict(d)) or "")
    app = app_reelle
    pw = app.pw_layout
    x0 = pw.sash_coord(0)[0]
    _glisse_sash(pw, x0 + 3, pw.winfo_height() // 2, 60, 0)
    app.update()
    x1 = pw.sash_coord(0)[0]
    assert x1 >= x0 + 40
    assert app._reglages["largeur_colonne_reglages"] == x1
    assert ecrits and ecrits[-1]["largeur_colonne_reglages"] == x1
    # remet l'etat partage
    pw.sash_place(0, x0, 0)
    app._reglages["largeur_colonne_reglages"] = x0
    app.update()


def test_etape47_glisse_verticale_memorisee(app_reelle, monkeypatch):
    """Glisser le sash horizontal agrandit l'apercu au depens de la
    galerie, et memorise la hauteur (0 = auto au demarrage)."""
    import configuration
    ecrits = []
    monkeypatch.setattr(configuration, "sauver",
                        lambda d, *a, **k: ecrits.append(dict(d)) or "")
    app = app_reelle
    pw = app.pw_apercu
    y0 = pw.sash_coord(0)[1]
    # vers le haut : le minsize du bloc galerie borne le sens descendant
    _glisse_sash(pw, pw.winfo_width() // 2, y0 + 3, 0, -60)
    app.update()
    y1 = pw.sash_coord(0)[1]
    assert y1 <= y0 - 40
    assert app._reglages["hauteur_apercu"] == y1
    assert ecrits and ecrits[-1]["hauteur_apercu"] == y1
    # remet l'etat partage
    pw.sash_place(0, 0, y0)
    app._reglages["hauteur_apercu"] = 0
    app.update()


def test_etape47_positions_retablies(app_reelle):
    """_appliquer_separateurs repose les sash aux positions memorisees
    (appele au <Map> au lancement ; 0 = moitie par defaut pour l'apercu)."""
    app = app_reelle
    app._reglages["largeur_colonne_reglages"] = 620
    app._reglages["hauteur_apercu"] = 250
    app._appliquer_separateurs()
    app.update()
    assert app.pw_layout.sash_coord(0)[0] == 620
    assert app.pw_apercu.sash_coord(0)[1] == 250
    # remet l'etat partage
    app._reglages["largeur_colonne_reglages"] = 760
    app._reglages["hauteur_apercu"] = 0
    app._appliquer_separateurs()
    app.update()
