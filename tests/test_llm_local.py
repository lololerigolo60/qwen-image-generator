# Tests du prompteur LLM local (T3.1) : mini serveur HTTP factice sur
# 127.0.0.1 (stdlib) pour eprouver les appels reseau de llm_local sans
# dependance externe ni serveur reel.


import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _Serveur:
    """Serveur HTTP factice : routes = {chemin: (statut, dict_json)}.
    Un chemin absent renvoie 404 (comme Ollama/LM Studio sur la mauvaise
    famille d'endpoints). Les corps JSON recus en POST sont enregistres."""

    def __init__(self, routes):
        self.routes = routes
        self.corps_recus = []
        externe = self

        class _Handler(BaseHTTPRequestHandler):
            def _servir(self, methode):
                if methode == "POST":
                    n = int(self.headers.get("Content-Length", 0))
                    externe.corps_recus.append(
                        json.loads(self.rfile.read(n) or b"{}"))
                route = externe.routes.get(self.path)
                if route is None:
                    statut, corps = 404, {}
                else:
                    statut, corps = route
                donnees = json.dumps(corps).encode("utf-8")
                self.send_response(statut)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(donnees)))
                self.end_headers()
                self.wfile.write(donnees)

            def do_GET(self):
                self._servir("GET")

            def do_POST(self):
                self._servir("POST")

            def log_message(self, *_args):
                pass  # pas de bruit dans la sortie des tests

        self._serveur = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self._serveur.serve_forever, daemon=True).start()

    @property
    def url(self):
        h, p = self._serveur.server_address[:2]
        return f"http://{h}:{p}"

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self._serveur.shutdown()
        self._serveur.server_close()


def _port_mort():
    """Un port libre sur 127.0.0.1, immediatement relache (connexion refusee)."""
    with socket.socket() as tmp:
        tmp.bind(("127.0.0.1", 0))
        return tmp.getsockname()[1]


# ------------------------------------------------------------- lister_modeles

def test_lister_modeles_format_ollama():
    """GET /api/tags (Ollama) : la liste des modeles installes est rendue."""
    import llm_local

    with _Serveur({"/api/tags": (200, {"models": [{"name": "a"},
                                                    {"name": "b"}]})}) as s:
        assert llm_local.lister_modeles(s.url, timeout=5) == ["a", "b"]


def test_lister_modeles_repli_lm_studio():
    """/api/tags absent (404) : repli sur /v1/models (format OpenAI de
    LM Studio) ; les modeles viennent de "data"[].id."""
    import llm_local

    with _Serveur({"/v1/models": (200, {"data": [{"id": "m1"}]})}) as s:
        assert llm_local.lister_modeles(s.url, timeout=5) == ["m1"]


def test_lister_modeles_serveur_injoignable_erreur():
    """Serveur absent : LlmError (jamais une URLError nue ni un plantage)."""
    import llm_local

    with pytest.raises(llm_local.LlmError):
        llm_local.lister_modeles(f"http://127.0.0.1:{_port_mort()}", timeout=2)


# ------------------------------------------------------------ premier_serveur

def test_premier_serveur_absent_message_clair():
    """Critere T3.1 : aucun serveur LLM local -> message d'erreur clair et
    actionnable (nommer les serveurs et l'action attendue)."""
    import unicodedata

    import llm_local

    with pytest.raises(llm_local.LlmError) as exc:
        llm_local.premier_serveur(
            {"mort": f"http://127.0.0.1:{_port_mort()}"}, timeout=2)
    # Sans accents ni casse : le message doit nommer le problème et l'action.
    message = unicodedata.normalize(
        "NFD", str(exc.value)).encode("ascii", "ignore").decode().lower()
    assert "serveur" in message and "demarrez" in message


def test_premier_serveur_retourne_le_premier_vivant():
    """Le premier serveur qui repond a /api/tags est elu, meme si un autre
    serait declare avant dans le dictionnaire."""
    import llm_local

    with _Serveur({"/api/tags": (200, {"models": []})}) as s:
        assert llm_local.premier_serveur(
            {"mort": f"http://127.0.0.1:{_port_mort()}", "vivant": s.url},
            timeout=2) == s.url


# ---------------------------------------------------------- resoudre_serveur

def test_resoudre_serveur_prefere_d_abord(monkeypatch):
    """La cle preferee connue est tentee EN PRIORITE : si son url repond,
    premier_serveur n'est pas appele du tout (son double echoue bruyamment,
    le test passerait s'il etait appele)."""
    import llm_local

    monkeypatch.setattr(llm_local, "SERVEURS",
                        {"X": "http://x", "Y": "http://y"})
    monkeypatch.setattr(llm_local, "lister_modeles",
                        lambda url, timeout=None: ["m"])
    monkeypatch.setattr(llm_local, "premier_serveur",
                        lambda *a, **k: pytest.fail("premier_serveur appele"))

    assert llm_local.resoudre_serveur("X") == "http://x"


def test_resoudre_serveur_prefere_injoignable_replie(monkeypatch):
    """Le prefere est connu mais son url ne repond pas : repli sur le
    comportement actuel (premier_serveur repercutera l'echec du prefere et
    eliguera le serveur suivant)."""
    import llm_local

    monkeypatch.setattr(llm_local, "SERVEURS",
                        {"X": "http://x", "Y": "http://y"})

    def _lister(url, timeout=None):
        if url == "http://x":
            raise llm_local.LlmError("injoignable")
        return ["m"]

    monkeypatch.setattr(llm_local, "lister_modeles", _lister)
    assert llm_local.resoudre_serveur("X") == "http://y"


def test_resoudre_serveur_vide_comportement_actuel(monkeypatch):
    """Sans cle preferee : delegue a premier_serveur (nom resolu sur le
    module au moment de l'appel, comme les doubles de tests/test_ui.py) ;
    si strictement aucun serveur ne repond, LlmError avec le message
    existant _MESSAGE_AUCUN_SERVEUR."""
    import llm_local

    # (a) La delegation passe par le nom de module : un double la prouve.
    appeles = []

    def _double(services=None, timeout=2):
        appeles.append(timeout)
        return "http://double"

    reel_premier_serveur = llm_local.premier_serveur
    monkeypatch.setattr(llm_local, "premier_serveur", _double)
    assert llm_local.resoudre_serveur("") == "http://double"
    assert appeles == [2]  # timeout par defaut transmis

    # (b) Tout echoue (vrais premier_serveur + lister_modeles, port mort) :
    # LlmError avec le message existant, inchange.
    monkeypatch.setattr(llm_local, "premier_serveur", reel_premier_serveur)
    monkeypatch.setattr(llm_local, "SERVEURS",
                        {"mort": f"http://127.0.0.1:{_port_mort()}"})
    with pytest.raises(llm_local.LlmError) as exc:
        llm_local.resoudre_serveur("")
    assert str(exc.value) == llm_local._MESSAGE_AUCUN_SERVEUR


# -------------------------------------------------------------------- discuter

def test_discuter_format_ollama():
    """POST /api/chat (Ollama) : reponse lue dans message.content ; le corps
    envoye porte le modele, stream=false et les roles system/user."""
    import llm_local

    with _Serveur({"/api/chat": (200, {"message": {"content": "bonjour"}})}) as s:
        r = llm_local.discuter(s.url, "modele", "systeme", "utilisateur",
                               timeout=5)

    assert r == "bonjour"
    corps = s.corps_recus[0]
    assert corps["model"] == "modele" and corps["stream"] is False
    assert [m["role"] for m in corps["messages"]] == ["system", "user"]


def test_discuter_repli_format_openai():
    """/api/chat absent (404) : repli sur /v1/chat/completions (LM Studio) ;
    reponse lue dans choices[0].message.content."""
    import llm_local

    with _Serveur({"/v1/chat/completions":
                   (200, {"choices": [{"message": {"content": "x"}}]})}) as s:
        assert llm_local.discuter(s.url, "m", "sys", "usr", timeout=5) == "x"


def test_discuter_reponse_vide_erreur():
    """Une reponse vide du modele est une erreur explicite, pas un "" silencieux."""
    import llm_local

    with _Serveur({"/api/chat": (200, {"message": {"content": "   "}})}) as s:
        with pytest.raises(llm_local.LlmError):
            llm_local.discuter(s.url, "m", "sys", "usr", timeout=5)


def test_discuter_serveur_injoignable_erreur():
    import llm_local

    with pytest.raises(llm_local.LlmError):
        llm_local.discuter(f"http://127.0.0.1:{_port_mort()}", "m", "s", "u",
                           timeout=2)


def test_discuter_annulation_avant_appel():
    """Annulation deja demandee : aucun appel reseau, LlmAnnulee (sous-classe
    de LlmError pour que l'appelant puisse la distinguer)."""
    import llm_local

    assert issubclass(llm_local.LlmAnnulee, llm_local.LlmError)
    ev = threading.Event()
    ev.set()
    with pytest.raises(llm_local.LlmAnnulee):
        llm_local.discuter(f"http://127.0.0.1:{_port_mort()}", "m", "s", "u",
                           annulation=ev)


# ---------------------------------------------------------------------- styles

def test_styles_couverts_et_systeme_inconnu():
    """Les styles nommes par le plan existent avec un systeme substantiel ;
    le style RGBA porte le preambule OFFICIEL de transparence (RECHERCHE 4.5) ;
    un style inconnu est une erreur."""
    import llm_local

    for libelle in ("réaliste", "illustration", "affiche / texte",
                    "rgba (transparence)"):
        systeme = llm_local.systeme_de_style(libelle)
        assert len(systeme) > 100 and "prompt" in systeme.lower()
    assert "transparency" in llm_local.systeme_de_style("rgba (transparence)")
    with pytest.raises(llm_local.LlmError):
        llm_local.systeme_de_style("inconnu")


# ----------------------------------------------------- T3.2 : traduction / négatif

def test_systemes_traduction_et_negatif():
    """T3.2 : les prompts systeme de traduction FR->EN et de suggestion de
    prompt negatif existent, sont substantiels et passent par `discuter`
    (aucun nouveau mecanisme reseau)."""
    import llm_local

    assert len(llm_local.SYSTEME_TRADUCTION) > 50
    assert "english" in llm_local.SYSTEME_TRADUCTION.lower()
    assert len(llm_local.SYSTEME_NEGATIF) > 50
    assert "negative prompt" in llm_local.SYSTEME_NEGATIF.lower()

# ------------------------------------------- revue finale : trafic localhost

def test_lister_modeles_ignores_le_proxy(monkeypatch):
    """Contrainte « aucun appel réseau hors localhost » : meme avec
    http_proxy defini vers un port mort, les requetes de llm_local vont
    EN DIRECT au serveur local (opener sans proxy) ; l'urlopen par defaut
    routerait localhost via le proxy du systeme et la requete echouerait."""
    import http.server
    import threading

    import llm_local

    recu = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            recu.append(self.path)
            corps = b'{"models": []}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def log_message(self, *args):
            pass

    serveur = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    port = serveur.server_address[1]
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("no_proxy", raising=False)
    try:
        # timeout elargi : sous la charge de la suite complete, le thread du
        # serveur peut rester etoile plusieurs secondes (TimeoutError observe
        # en lecture de la reponse) ; l'intention du test (requete directe,
        # sans proxy) ne depend pas de la valeur.
        assert llm_local.lister_modeles(f"http://127.0.0.1:{port}",
                                        timeout=30) == []
        assert recu == ["/api/tags"]
    finally:
        serveur.shutdown()


# ------------------------------------- etape 20 : « Décrire » (modèle vision)

def test_systeme_description_existe():
    """Etape 20 : le systeme de description d'image existe, substantiel, avec
    la regle de sortie commune aux autres prompts systeme."""
    import llm_local

    assert len(llm_local.SYSTEME_DESCRIPTION) > 50
    assert "describe" in llm_local.SYSTEME_DESCRIPTION.lower()
    assert llm_local.SYSTEME_DESCRIPTION.endswith(llm_local._REGLE_SORTIE)


def test_systeme_description_fin_exige_precision():
    """Etape 41 : prompt système dédié du descripteur d'image ; il doit
    insister sur la finesse (très précise, beaucoup de détails) et se
    terminer par _REGLE_SORTIE comme tous les prompts système."""
    import llm_local

    assert len(llm_local.SYSTEME_DESCRIPTION_FIN) > 50
    assert "precision" in llm_local.SYSTEME_DESCRIPTION_FIN.lower()
    assert llm_local.SYSTEME_DESCRIPTION_FIN.endswith(llm_local._REGLE_SORTIE)


def test_discuter_avec_images_ollama():
    """Format VERIFIE en live (RECHERCHE section 18) : le base64 brut des
    images voyage dans le message user ("images"), cote a cote du texte."""
    import llm_local

    with _Serveur({"/api/chat": (200, {"message": {"content": "ok"}})}) as s:
        r = llm_local.discuter(s.url, "m", "sys", "usr", images=["QUJD"],
                               timeout=5)
    assert r == "ok"
    user = s.corps_recus[0]["messages"][1]
    assert user["images"] == ["QUJD"] and user["content"] == "usr"


def test_discuter_images_repli_openai_erreur():
    """Le repli OpenAI ne connait pas le format d'images (NON VERIFIE,
    RECHERCHE section 18) : erreur claire plutot qu'une description d'une
    image jamais envoyee."""
    import llm_local

    routes = {"/v1/chat/completions": (200,
                                       {"choices": [{"message": {"content": "x"}}]})}
    with _Serveur(routes) as s:
        with pytest.raises(llm_local.LlmError):
            llm_local.discuter(s.url, "m", "sys", "usr", images=["QUJD"],
                               timeout=5)


def _faux_png(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nfaux-contenu")
    return str(p)


_ROUTES_VISION = {
    "/api/tags": (200, {"models": [
        {"name": "texte-gros", "size": 30, "capabilities": ["completion"]},
        {"name": "vision-gros", "size": 20, "capabilities": ["vision"]},
        {"name": "vision-petit", "size": 2,
         "capabilities": ["vision", "completion"]}]}),
    "/api/chat": (200, {"message": {"content": "un chat gris"}}),
}


def test_decrire_image_petit_modele_vision_et_base64(tmp_path):
    """Selection mecanique du modele vision (capabilities, jamais un nom code
    en dur) : le plus PETIT eligibe — le 1er de /api/tags peut faire 20-30
    Go (RECHERCHE sections 18-19). L'image part en base64 brut."""
    import base64

    import llm_local

    with _Serveur(_ROUTES_VISION) as s:
        r = llm_local.decrire_image(_faux_png(tmp_path), url=s.url, timeout=5)
    assert r == "un chat gris"
    corps = s.corps_recus[0]
    assert corps["model"] == "vision-petit"
    avec_fichier = open(_faux_png(tmp_path), "rb").read()
    assert corps["messages"][1]["images"] == [
        base64.b64encode(avec_fichier).decode("ascii")]


def test_decrire_image_sans_url_resout_le_serveur(monkeypatch, tmp_path):
    """Signature du plan : decrire_image(image) ; url=None resout le serveur
    (resoudre_serveur lu sur le module au moment de l'appel)."""
    import llm_local

    appeles = []
    with _Serveur(_ROUTES_VISION) as s:
        def _faux_resoudre(*a, **k):
            appeles.append(a)
            return s.url

        monkeypatch.setattr(llm_local, "resoudre_serveur", _faux_resoudre)
        assert llm_local.decrire_image(_faux_png(tmp_path), timeout=5) == \
            "un chat gris"
    assert appeles  # resoudre_serveur a ete appele (signature du plan)


def test_decrire_image_aucun_modele_vision_erreur(tmp_path):
    """Aucun modele « vision » installe : erreur claire (jamais un modele
    texte charge par defaut) ; idem pour un serveur sans /api/tags (les
    capacites sont illisibles — LM Studio, NON VERIFIE)."""
    import llm_local

    sans_vision = {"/api/tags": (200, {"models": [{"name": "t", "size": 1}]})}
    with _Serveur(sans_vision) as s:
        with pytest.raises(llm_local.LlmError) as exc:
            llm_local.decrire_image(_faux_png(tmp_path), url=s.url, timeout=5)
    assert "vision" in str(exc.value)
    with _Serveur({}) as s:
        with pytest.raises(llm_local.LlmError):
            llm_local.decrire_image(_faux_png(tmp_path), url=s.url, timeout=5)


# ---------------------------------------- etape 37 : systeme personnalise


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


# ----------------------- descripteur (étapes 41-42) : modèle des paramètres

def test_decrire_image_modele_des_parametres_utilise(monkeypatch, tmp_path):
    """Bug réel (12/12/2026) : le descripteur ignorait le modèle choisi dans
    les paramètres (_modeles_vision[0], le plus petit) ; `modele` fourni et
    éligible vision : c'est LUI qui doit servir."""
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    vus = []
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"},
                                     {"name": "gemma4:31b"}])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        vus.append(modele) or "texte")
    assert llm_local.decrire_image(str(img), url="http://x",
                                   modele="gemma4:31b") == "texte"
    assert vus == ["gemma4:31b"]


def test_decrire_image_modele_sans_vision_erreur(monkeypatch, tmp_path):
    """Modèle des paramètres sans capacité vision (ou absent) : erreur claire
    le nommant, jamais un autre modèle chargé silencieusement à sa place."""
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"}])
    with pytest.raises(llm_local.LlmError) as exc:
        llm_local.decrire_image(str(img), url="http://x", modele="qwen-solo")
    assert "qwen-solo" in str(exc.value)


# ---------------------------------------- etape 21 : « Noter » (juge vision)

def test_systeme_note_exige_json():
    """Etape 21 : le systeme de notation exige un JSON STRICT (score +
    remarques) ; pas _REGLE_SORTIE (qui, lui, interdit le JSON)."""
    import llm_local

    assert len(llm_local.SYSTEME_NOTE) > 50
    assert "json" in llm_local.SYSTEME_NOTE.lower()
    assert "score" in llm_local.SYSTEME_NOTE.lower()


def _routes_note(content):
    return {"/api/tags": _ROUTES_VISION["/api/tags"],
            "/api/chat": (200, {"message": {"content": content}})}


def test_noter_image_retourne_score_et_remarques(tmp_path):
    """JSON strict renvoye : {score, remarques} ; le prompt et l'image
    (base64) voyagent dans le message user, modele vision electionne."""
    import llm_local

    reponse = json.dumps({"score": 7, "remarques": "belle lumiere"})
    with _Serveur(_routes_note(reponse)) as s:
        r = llm_local.noter_image(_faux_png(tmp_path), "un chat",
                                  url=s.url, timeout=5)
    assert r == {"score": 7, "remarques": "belle lumiere"}
    corps = s.corps_recus[0]
    assert corps["model"] == "vision-petit"
    assert "un chat" in corps["messages"][1]["content"]
    assert corps["messages"][1]["images"]


def test_noter_image_tolere_derives_de_format(tmp_path):
    """Derives courantes d'un LLM : clotures de code, texte autour de
    l'objet, score en chaine ("8/10"), remarques absentes."""
    import llm_local

    derives = [
        ('```json\n{"score": 8, "remarques": "ok"}\n```',
         {"score": 8, "remarques": "ok"}),
        ('Voici ma note: {"score": 9.5, "remarques": "x"} Merci.',
         {"score": 9.5, "remarques": "x"}),
        ('{"score": "8/10"}', {"score": 8, "remarques": ""}),
    ]
    for brut, attendu in derives:
        with _Serveur(_routes_note(brut)) as s:
            r = llm_local.noter_image(_faux_png(tmp_path), "p",
                                      url=s.url, timeout=5)
        assert r == attendu, brut


def test_noter_image_json_irrecuperable_erreur(tmp_path):
    """Reponse sans objet JSON recuperable, ou score non numerique :
    LlmError (jamais un score invente)."""
    import llm_local

    for brut in ("aucun json ici",
                 '{"score": "beaucoup", "remarques": "x"}'):
        with _Serveur(_routes_note(brut)) as s:
            with pytest.raises(llm_local.LlmError):
                llm_local.noter_image(_faux_png(tmp_path), "p",
                                      url=s.url, timeout=5)


# ------------------------------------------------------------ liberer_memoire

def test_liberer_memoire_decharge_chaque_modele_charge():
    """Bug 2048x2048 : Ollama peut garder ~22 Go en VRAM ; avant une
    generation, /api/ps liste les modeles charges et chacun recoit un
    POST /api/generate keep_alive=0 (decharge immediate)."""
    import llm_local

    routes = {"/api/ps": (200, {"models": [{"name": "gemma4:31b"},
                                            {"name": "qwen4:32b"}]}),
              "/api/generate": (200, {"done": True})}
    with _Serveur(routes) as s:
        assert llm_local.liberer_memoire(s.url, timeout=5) == 2
        assert s.corps_recus == [{"model": "gemma4:31b", "keep_alive": 0},
                                 {"model": "qwen4:32b", "keep_alive": 0}]


def test_liberer_memoire_serveur_sans_api_ps():
    """LM Studio (ou tout serveur sans /api/ps, 404) : 0, jamais d'exception."""
    import llm_local

    with _Serveur({}) as s:
        assert llm_local.liberer_memoire(s.url, timeout=5) == 0


def test_liberer_memoire_serveur_injoignable():
    """Best effort : port mort -> 0, jamais d'exception (la generation ne
    doit pas être bloquee par l'incapacite a décharger un LLM absent)."""
    import llm_local

    assert llm_local.liberer_memoire(f"http://127.0.0.1:{_port_mort()}",
                                     timeout=1) == 0


# --------------------- etape 23 : « verifier le texte des affiches » (vision)

def test_extraire_texts_cites():
    """Le texte demande est cite (guillemets FR «...», doubles "...",
    courbes “...” — convention du style « affiche / texte »). L'apostrophe
    simple N'est PAS une citation (apostrophes françaises). Ordre d'origine,
    doublons retires, segments < 2 caracteres ignores."""
    import llm_local
    f = llm_local.extraire_texts_cites
    assert f("Affiche « Bonjour » en rouge") == ["Bonjour"]
    assert f('poster "Hello" world') == ["Hello"]
    assert f("carte “Salut” ici") == ["Salut"]
    assert f("l'image de l'affiche n'est pas une citation") == []
    assert f("rien à citer") == []
    assert f("« Chat » et « Chat » et « Chien »") == ["Chat", "Chien"]
    assert f("«  Billet  »") == ["Billet"]
    assert f("« a »") == []
    assert f("") == []


def test_systeme_verification_texte_existe():
    """Etape 23 : le systeme de verification exige un JSON STRICT
    (conforme/texte_lu/remarques) ; pas _REGLE_SORTIE (comme SYSTEME_NOTE,
    la regle de sortie des autres prompts interdit le JSON)."""
    import llm_local

    assert len(llm_local.SYSTEME_VERIFICATION_TEXTE) > 50
    assert "json" in llm_local.SYSTEME_VERIFICATION_TEXTE.lower()
    assert "conforme" in llm_local.SYSTEME_VERIFICATION_TEXTE.lower()
    assert not llm_local.SYSTEME_VERIFICATION_TEXTE.endswith(
        llm_local._REGLE_SORTIE)


def _routes_verification(content):
    return {"/api/tags": _ROUTES_VISION["/api/tags"],
            "/api/chat": (200, {"message": {"content": content}})}


def test_verifier_texte_affiche_repond_conformite(tmp_path):
    """JSON strict renvoye : {conforme, texte_lu, remarques} ; le texte
    demande et le prompt complet voyagent dans le message user, modele
    vision electionne mecaniquement, image en base64 brut."""
    import base64

    import llm_local

    reponse = json.dumps({"conforme": True, "texte_lu": "Bonjour",
                          "remarques": ""})
    with _Serveur(_routes_verification(reponse)) as s:
        r = llm_local.verifier_texte_affiche(_faux_png(tmp_path), ["Bonjour"],
                                             "affiche « Bonjour »", url=s.url,
                                             timeout=5)
    assert r == {"conforme": True, "texte_lu": "Bonjour", "remarques": ""}
    corps = s.corps_recus[0]
    assert corps["model"] == "vision-petit"
    assert "Bonjour" in corps["messages"][1]["content"]
    assert "affiche" in corps["messages"][1]["content"]
    avec_fichier = open(_faux_png(tmp_path), "rb").read()
    assert corps["messages"][1]["images"] == [
        base64.b64encode(avec_fichier).decode("ascii")]


def test_verifier_texte_affiche_tolere_derives_de_format(tmp_path):
    """Memes derives que le juge de l'etape 21 : clotures de code, texte
    autour de l'objet, conforme en chaine (« true », « oui », « non ») ou
    en 1/0."""
    import llm_local

    derives = [
        ('```json\n{"conforme": true, "texte_lu": "x"}\n```', (True, "x")),
        ('Verdict: {"conforme": false, "texte_lu": "y"} Merci.', (False, "y")),
        ('{"conforme": "OUI"}', (True, "")),
        ('{"conforme": "non"}', (False, "")),
        ('{"conforme": 1}', (True, "")),
        ('{"conforme": 0}', (False, "")),
    ]
    for brut, (attendu_conforme, attendu_texte) in derives:
        with _Serveur(_routes_verification(brut)) as s:
            r = llm_local.verifier_texte_affiche(_faux_png(tmp_path), ["p"],
                                                 "", url=s.url, timeout=5)
        assert (r["conforme"], r["texte_lu"]) == (attendu_conforme,
                                                  attendu_texte), brut


def test_verifier_texte_affiche_json_irrecuperable_erreur(tmp_path):
    """Reponse sans objet JSON recuperable, ou conforme absent / non
    binaire : LlmError (jamais une conformite inventee)."""
    import llm_local

    for brut in ("aucun json ici", "{}",
                 '{"conforme": "peut-etre", "texte_lu": "x"}'):
        with _Serveur(_routes_verification(brut)) as s:
            with pytest.raises(llm_local.LlmError):
                llm_local.verifier_texte_affiche(_faux_png(tmp_path), ["p"],
                                                 "", url=s.url, timeout=5)


# --- correctif 12/12/2026 : modele des parametres pour les juges vision
# (memes regles que le descripteur, etape 43 : `modele` prioritaire sur la
# selection mecanique, LlmError le nommant s'il n'est pas eligble vision).

def test_noter_image_modele_des_parametres_utilise(monkeypatch, tmp_path):
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    vus = []
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"},
                                     {"name": "gemma4:31b"}])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        vus.append(modele)
                        or '{"score": 7, "remarques": "ok"}')
    r = llm_local.noter_image(str(img), "un chat", url="http://x",
                              modele="gemma4:31b")
    assert r == {"score": 7, "remarques": "ok"}
    assert vus == ["gemma4:31b"]


def test_noter_image_modele_sans_vision_erreur(monkeypatch, tmp_path):
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"}])
    with pytest.raises(llm_local.LlmError) as exc:
        llm_local.noter_image(str(img), "p", url="http://x",
                              modele="qwen-solo")
    assert "qwen-solo" in str(exc.value)


def test_verifier_texte_affiche_modele_des_parametres_utilise(monkeypatch,
                                                               tmp_path):
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    vus = []
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"},
                                     {"name": "gemma4:31b"}])
    monkeypatch.setattr(llm_local, "discuter",
                        lambda url, modele, systeme, utilisateur, **k:
                        vus.append(modele)
                        or '{"conforme": true, "texte_lu": "", "remarques": ""}')
    r = llm_local.verifier_texte_affiche(str(img), ["Bonjour"],
                                         url="http://x", modele="gemma4:31b")
    assert r["conforme"] is True
    assert vus == ["gemma4:31b"]


def test_verifier_texte_affiche_modele_sans_vision_erreur(monkeypatch,
                                                          tmp_path):
    import llm_local
    img = tmp_path / "a.png"
    img.write_bytes(b"faux png")
    monkeypatch.setattr(llm_local, "_modeles_vision",
                        lambda url: [{"name": "vision-1"}])
    with pytest.raises(llm_local.LlmError) as exc:
        llm_local.verifier_texte_affiche(str(img), ["p"], url="http://x",
                                         modele="qwen-solo")
    assert "qwen-solo" in str(exc.value)
