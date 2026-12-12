# -*- coding: utf-8 -*-
"""Prompteur IA : appels au LLM local (Ollama / LM Studio) — T3.1/T3.2.

Stdlib uniquement (urllib) : ce module doit rester importable SANS
customtkinter ni aucune dépendance lourde (gate « imports légers » du
projet). Aucun appel réseau hors localhost par défaut (SERVEURS).

Les styles sont des adaptations condensées des prompts système de
l'utilisateur (onglet « Prompteur IA » de qwen_gui.py, STYLE_NODE_IDS) :
voir RECHERCHE.md §6quater. Règle de sortie reprise du nœud 492 :
« give only the prompt, no categories, no titles ».
"""
import base64
import json
import re
import urllib.error
import urllib.request

# Serveurs LLM locaux essayés dans cet ordre (aucun hors localhost).
SERVEURS = {
    "Ollama": "http://localhost:11434",
    "LM Studio": "http://localhost:1234",
}

# Délais par défaut (s) : la liste est rapide, la génération de texte
# locale peut être longue sur un gros modèle.
DELAI_LISTE = 5
DELAI_CHAT = 300

_MESSAGE_AUCUN_SERVEUR = (
    "Aucun serveur LLM local ne répond (Ollama http://localhost:11434, "
    "LM Studio http://localhost:1234). Démarrez l'un des deux, puis "
    "réessayez.")


class LlmError(RuntimeError):
    """Erreur du prompteur LLM, toujours avec un message français."""


class LlmAnnulee(LlmError):
    """Requête annulée avant l'envoi (annulation demandée par l'utilisateur)."""


# ------------------------------------------------------------ styles (T3.1)

_REGLE_SORTIE = (
    "OUTPUT: reply with ONLY the final prompt text — no categories, no "
    "titles, no JSON, no explanations.")

STYLES = {
    "réaliste": (
        "ROLE: you are a master of prompts for generative AI image creation. "
        "Transform the user's idea into ONE ultra-realistic photographic "
        "prompt: treat the scene as a physical, three-dimensional reality "
        "captured through a camera lens. Enrich it with 4-5 atmospheric "
        "elements (lighting, reflections, materials, weather, time of day) "
        "and 2-3 visual tensions (shadow vs light, movement vs stillness), "
        "plus photographic specifics: focal length, lens type, grain, depth "
        "of field, colour palette. Keep the user's subject and intent "
        "unchanged.\n" + _REGLE_SORTIE),
    "illustration": (
        "ROLE: you are a master of prompts for generative AI image creation. "
        "Transform the user's idea into ONE artwork prompt that faithfully "
        "reproduces the visual language of a major historical artistic "
        "movement chosen to fit the mood, era and composition of the scene "
        "(Impressionism, Art Nouveau, Ukiyo-e, Surrealism, ...). Re-render "
        "the subject through that movement's brushwork, palette, materials "
        "and pictorial logic. Keep the user's subject and intent unchanged.\n"
        + _REGLE_SORTIE),
    "affiche / texte": (
        "ROLE: you are a master of prompts for generative AI image creation, "
        "specialising in posters and image-with-text. Transform the user's "
        "idea into ONE poster prompt: bold legible typography that embeds "
        "the requested text EXACTLY as written, clear graphic composition "
        "with hierarchy (title, subtext, focal image), balanced layout and "
        "a coherent print aesthetic. Keep the user's subject and any quoted "
        "text unchanged.\n" + _REGLE_SORTIE),
    "rgba (transparence)": (
        "ROLE: you are a master of prompts for generative AI image creation, "
        "specialising in RGBA images with transparency. Transform the user's "
        "idea into ONE prompt that STARTS with the official preamble "
        "\"This is an RGBA image with transparency.\" then describes an "
        "isolated subject on a clean, fully transparent background (no "
        "background elements, no shadow plate, crisp edges) so the result "
        "can be saved as PNG with an alpha channel. Keep the user's subject "
        "and intent unchanged.\n" + _REGLE_SORTIE),
}


# T3.2 : prompts système dédiés, réutilisés via discuter() (aucun nouveau
# mécanisme réseau). Traduction opt-in (case cochée, défaut non).
SYSTEME_TRADUCTION = (
    "Translate the user's image prompt into English for a text-to-image "
    "model. Keep the meaning, style keywords and any quoted text intact; "
    "add nothing that is not in the original.\n" + _REGLE_SORTIE)

SYSTEME_NEGATIF = (
    "The user gives you the prompt of an image they want to generate. "
    "Suggest ONE short negative prompt (comma-separated terms only) listing "
    "what the image should AVOID to match the prompt well (unwanted "
    "elements, artifacts, quality issues).\n" + _REGLE_SORTIE)

# Modification d'un prompt existant sur instruction de l'utilisateur (il
# regarde l'image générée et demande des changements concrets).
SYSTEME_MODIFICATION = (
    "The user gives you the prompt of an image they generated, followed by "
    "change instructions. Apply ONLY the requested changes: return the FULL "
    "prompt, every unchanged part verbatim, with the requested elements "
    "modified or added. Add nothing that was not asked for.\n"
    + _REGLE_SORTIE)

# Etape 20 : description d'une image par un modèle vision local.
SYSTEME_DESCRIPTION = (
    "The user sends you ONE image. Describe it as a text-to-image prompt: "
    "subject, pose, composition, lighting, materials, colours and style — "
    "only concrete visual elements visible in the image.\n"
    + _REGLE_SORTIE)

# Etape 41 : descripteur d'image : description FINE dédiée (prompt système
# de l'entrée « (aucun) » du menu du descripteur ; insistance sur la
# précision et le détail, comme demandé par l'utilisateur).
SYSTEME_DESCRIPTION_FIN = (
    "The user sends you ONE image. Describe it with extreme precision and "
    "rich detail, as a text-to-image prompt: every visible subject, pose, "
    "expression, clothing and accessories, composition, camera angle, "
    "lighting and its direction, materials, textures, exact colour shades "
    "and background details, down to the small marks a close observer "
    "would notice. Only concrete visual elements visible in the image.\n"
    + _REGLE_SORTIE)


def systeme_de_style(style):
    """Prompt système (anglais) du style demandé ; LlmError si inconnu."""
    try:
        return STYLES[style]
    except KeyError:
        raise LlmError(f"Style inconnu : « {style} ».") from None


# ----------------------------------------------------------------- HTTP (urllib)

# Opener SANS proxy : le trafic du prompteur doit rester sur localhost meme
# si un proxy systeme / http_proxy est configuré (sinon urlopen le routerait
# au travers et les prompts transiteraient par un tiers).
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(url, timeout):
    with _OPENER.open(url, timeout=timeout) as reponse:
        return json.loads(reponse.read().decode("utf-8"))


def _post(url, donnees, timeout):
    requete = urllib.request.Request(
        url, data=json.dumps(donnees).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with _OPENER.open(requete, timeout=timeout) as reponse:
        return json.loads(reponse.read().decode("utf-8"))


def lister_modeles(url, timeout=DELAI_LISTE):
    """Noms des modèles installés sur le serveur local. Format Ollama
    (/api/tags) ; repli OpenAI (/v1/models, LM Studio) si 404.
    LlmError si le serveur ne répond pas."""
    base = url.rstrip("/")
    try:
        try:
            donnees = _get(base + "/api/tags", timeout)
            return [m["name"] for m in donnees.get("models", [])
                    if m.get("name")]
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise LlmError(f"Serveur {url} : erreur HTTP {exc.code}.") from exc
            donnees = _get(base + "/v1/models", timeout)
            return [m["id"] for m in donnees.get("data", []) if m.get("id")]
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LlmError(f"Serveur LLM injoignable ({url}) : {exc}") from exc


def premier_serveur(services=None, timeout=2):
    """Premier serveur local qui répond ; LlmError (message clair) si aucun.
    `services` permet aux tests de doubler la liste SERVEURS."""
    for nom, url in (services if services is not None else SERVEURS).items():
        try:
            lister_modeles(url, timeout)
            return url
        except LlmError:
            continue
    raise LlmError(_MESSAGE_AUCUN_SERVEUR)


def resoudre_serveur(prefere="", timeout=2):
    """Url du serveur LLM à utiliser : la clé `prefere` de SERVEURS si elle
    est connue ET joignable (vérifiée via lister_modeles), sinon le
    comportement actuel (premier_serveur). LlmError (_MESSAGE_AUCUN_SERVEUR)
    si strictement aucun serveur ne répond.

    SERVEURS, lister_modeles et premier_serveur sont lus sur ce module au
    moment de l'appel : les doubles des tests (monkeypatch) interceptent
    toujours."""
    url_preferee = SERVEURS.get(prefere)
    if url_preferee is not None:
        try:
            lister_modeles(url_preferee, timeout)
            return url_preferee
        except LlmError:
            pass
    return premier_serveur(timeout=timeout)


def liberer_memoire(url, timeout=DELAI_LISTE):
    """Décharge de la VRAM les modèles qu'Ollama garde chargés (GET /api/ps
    puis POST /api/generate keep_alive=0 sur chacun). Best effort pour la
    génération d'images : renvoie le nombre de modèles déchargés et ne lève
    JAMAIS (serveur absent, API inconnue type LM Studio -> 0)."""
    base = url.rstrip("/")
    try:
        donnees = _get(base + "/api/ps", timeout)
    except Exception:
        return 0  # pas de Ollama joignable : rien à décharger
    nombre = 0
    for modele in donnees.get("models", []):
        nom = modele.get("name")
        if not nom:
            continue
        try:
            _post(base + "/api/generate", {"model": nom, "keep_alive": 0},
                  timeout)
            nombre += 1
        except Exception:
            pass
    return nombre


def discuter(url, modele, systeme, utilisateur, timeout=DELAI_CHAT,
             annulation=None, images=None):
    """Un échange system+user vers le LLM local ; renvoie le texte produit.
    Format Ollama (/api/chat) ; repli OpenAI (/v1/chat/completions) si 404.
    `annulation` (threading.Event) est vérifiée AVANT l'envoi : urllib n'est
    pas interruptible en cours d'appel — l'appelant revérifie après le retour.
    LlmAnnulee si déjà annulé ; LlmError sinon (réseau, HTTP, réponse vide).
    Etape 20 — `images` : base64 BRUT par image, dans le message user
    (format Ollama vérifié en live, RECHERCHE section 18). Le repli OpenAI
    ignore les images : LlmError plutôt qu'une description d'une image
    jamais envoyée (format OpenAI NON vérifié)."""
    if annulation is not None and annulation.is_set():
        raise LlmAnnulee("Requête LLM annulée.")
    base = url.rstrip("/")
    messages = [{"role": "system", "content": systeme},
                {"role": "user", "content": utilisateur}]
    if images:
        messages[1]["images"] = list(images)
    try:
        try:
            donnees = _post(base + "/api/chat",
                            {"model": modele, "messages": messages,
                             "stream": False}, timeout)
            texte = (donnees.get("message") or {}).get("content", "")
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise LlmError(f"Serveur {url} : erreur HTTP {exc.code}.") from exc
            if images:
                raise LlmError(
                    "Vision : ce serveur ne connaît pas /api/chat ; le "
                    "format d'images OpenAI n'est pas vérifié "
                    "(RECHERCHE section 18).") from exc
            donnees = _post(base + "/v1/chat/completions",
                            {"model": modele, "messages": messages}, timeout)
            choix = donnees.get("choices") or [{}]
            texte = (choix[0].get("message") or {}).get("content", "")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LlmError(f"Serveur LLM injoignable ({url}) : {exc}") from exc
    texte = texte.strip()
    if not texte:
        raise LlmError(f"Réponse vide du modèle « {modele} ».")
    return texte


# ------------------------------------------- etape 20 : « Décrire » (vision)

def _modeles_vision(url, timeout=DELAI_LISTE):
    """Modèles éligibles à la vision sur le serveur Ollama : ceux dont
    /api/tags annonce la capacité « vision » (jamais un nom codé en dur —
    RECHERCHE sections 18-19), triés du plus PETIT au plus gros (nom à
    taille égale : ordre déterministe). Le plus petit d'abord : le premier
    de la liste peut faire 20-30 Go, inutile pour décrire une image.
    LlmError si /api/tags absent (capacités illisibles, ex. LM Studio)."""
    base = url.rstrip("/")
    try:
        donnees = _get(base + "/api/tags", timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise LlmError(
                "Vision : serveur sans /api/tags (capacités illisibles) ; "
                "seul Ollama est vérifié pour décrire des images "
                "(RECHERCHE section 18).") from exc
        raise LlmError(f"Serveur {url} : erreur HTTP {exc.code}.") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LlmError(f"Serveur LLM injoignable ({url}) : {exc}") from exc
    eligibles = [m for m in donnees.get("models", [])
                 if m.get("name")
                 and "vision" in (m.get("capabilities") or [])]
    if not eligibles:
        raise LlmError("Aucun modèle avec la capacité « vision » n'est "
                       "installé sur le serveur.")
    return sorted(eligibles,
                  key=lambda m: (m.get("size") or 0, m["name"]))


def _modele_vision_eligu(url, modele=""):
    """Le modèle retenu pour un appel vision : celui choisi dans les
    paramètres s'il est éligible (capacité « vision », correctif 12/12/2026 ;
    LlmError le nommant sinon, jamais un autre modèle chargé à sa place),
    sinon la sélection mécanique des étapes 20-21-23 (le plus petit
    éligible, _modeles_vision). Vide : mécanique inchangée."""
    eligibles = [m["name"] for m in _modeles_vision(url)]
    if modele and modele not in eligibles:
        raise LlmError(
            f"Le modèle « {modele} » choisi dans les paramètres n'est pas "
            "éligible à la vision sur ce serveur (capacité « vision » "
            "requise) ; choisissez un modèle vision dans les paramètres.")
    return modele or eligibles[0]


def decrire_image(image, url=None, timeout=DELAI_CHAT, annulation=None,
                  systeme="", modele=""):
    """Etape 20 : décrit une image (chemin local) en texte prêt à servir de
    prompt. Stdlib uniquement : le fichier est lu et envoyé en base64 brut
    (format Ollama vérifié en live, RECHERCHE section 18). Le modèle vision
    est choisi mécaniquement (_modeles_vision, le plus petit éligible) ;
    `url` non fournie : résolution par resoudre_serveur.
    `systeme` (étape 37) : gabarit d'analyse personnalisé (modes ComfyUI),
    défaut inchangé.
    `modele` (correctif 12/12/2026, descripteur) : modèle choisi dans les
    paramètres, prioritaire sur la sélection mécanique ; il DOIT être éligible
    vision (LlmError le nommant sinon, jamais un autre modèle chargé à sa
    place). Vide (défaut) : sélection mécanique inchangée (étape 20)."""
    if url is None:
        url = resoudre_serveur()
    try:
        with open(image, "rb") as f:
            brut = f.read()
    except OSError as exc:
        raise LlmError(f"Image illisible ({image}) : {exc}.") from exc
    modele_retenu = _modele_vision_eligu(url, modele)
    return discuter(url, modele_retenu, (systeme or SYSTEME_DESCRIPTION),
                    "Describe this image.",
                    timeout=timeout, annulation=annulation,
                    images=[base64.b64encode(brut).decode("ascii")])


# ------------------------------------------ etape 21 : « Noter » (juge vision)

# PAS _REGLE_SORTIE ici : ce juge-ci DOIT répondre en JSON (interdit par
# la règle de sortie des autres prompts système).
SYSTEME_NOTE = (
    "The user gives you ONE image (base64, in the \"images\" field) and the "
    "text prompt used to generate it. Judge how faithfully the image matches "
    "that prompt and how good it looks. Reply with STRICT JSON ONLY — no "
    "code fences, no markdown, no text before or after:\n"
    '{"score": <number from 0 to 10>, "remarques": "<short text>"}')


def _lire_base64(image):
    """Contenu d'un fichier image en base64 brut ; LlmError si illisible."""
    try:
        with open(image, "rb") as f:
            brut = f.read()
    except OSError as exc:
        raise LlmError(f"Image illisible ({image}) : {exc}.") from exc
    return base64.b64encode(brut).decode("ascii")


def _parser_note(texte):
    """Le juge répond en JSON strict ; tolérance aux dérives de format
    courantes : clotures de code, texte autour de l'objet (premier « { »
    au dernier « } »), score en chaine (« 8/10 »), remarques absentes.
    LlmError si aucun objet JSON recuperable ou score non numerique."""
    debut, fin = texte.find("{"), texte.rfind("}")
    if debut == -1 or fin <= debut:
        raise LlmError(f"Réponse du juge sans JSON : {texte[:80]!r}.")
    try:
        donnees = json.loads(texte[debut:fin + 1])
    except ValueError as exc:
        raise LlmError(f"JSON du juge illisible : {texte[:80]!r}.") from exc
    brut_score = donnees.get("score")
    score = brut_score.partition("/")[0].strip() if \
        isinstance(brut_score, str) else brut_score
    try:
        score = float(score)
    except (TypeError, ValueError):
        raise LlmError(f"Score du juge absent ou non numerique : "
                       f"{brut_score!r}.") from None
    return {"score": score, "remarques": str(donnees.get("remarques") or "")}


def noter_image(image, prompt, url=None, timeout=DELAI_CHAT, annulation=None,
                modele=""):
    """Etape 21 : note une image générée avec le prompt qui l'a produite :
    {"score": nombre, "remarques": texte}. Le juge est un modèle vision
    local choisi mécaniquement (_modeles_vision, comme l'étape 20) ; la
    réponse est exigée en JSON strict mais le parsing tolère les dérives
    de format (RECHERCHE section 20). `url` non fournie : resoudre_serveur.
    La VRAM n'est pas déchargée ici (l'appelant le fait, étape 22).
    `modele` (correctif 12/12/2026) : modèle choisi dans les paramètres,
    prioritaire sur la sélection mécanique ; DOIT être éligible vision
    (LlmError le nommant sinon). Vide : mécanique inchangée."""
    if url is None:
        url = resoudre_serveur()
    modele = _modele_vision_eligu(url, modele)
    texte = discuter(url, modele, SYSTEME_NOTE, f"Prompt: {prompt}",
                     timeout=timeout, annulation=annulation,
                     images=[_lire_base64(image)])
    return _parser_note(texte)


# ------------------ etape 23 : « verifier le texte des affiches » (juge vision)

def extraire_texts_cites(prompt):
    """Segments cites (guillemets FR «...», doubles "...", courbes “...”) :
    la convention du style « affiche / texte » demande que le texte a rendre
    soit cite tel quel. L'apostrophe simple N'est PAS une citation (les
    apostrophes françaises). Ordre d'origine conserve, doublons retires,
    segments de moins de 2 caracteres ignores."""
    cites = []
    for groupe in re.findall(r"«([^»]+)»|\"([^\"]+)\"|“([^”]+)”",
                             prompt or ""):
        texte = next(partie for partie in groupe if partie).strip()
        if len(texte) >= 2 and texte not in cites:
            cites.append(texte)
    return cites


# PAS _REGLE_SORTIE ici (comme SYSTEME_NOTE) : ce juge-ci DOIT répondre en
# JSON. Il doit répondre conforme=true quand le texte cite n'est pas destine
# a etre rendu dans l'image (il nomme par exemple un sujet ou un style).
SYSTEME_VERIFICATION_TEXTE = (
    "The user gives you ONE image (base64, in the \"images\" field), the "
    "text that must be rendered in it, and the full generation prompt. Read "
    "the text VISIBLE in the image and check it matches the required text "
    "exactly (spelling, accents, digits). If the required text is not meant "
    "to be rendered in the image, answer conforme=true. Reply with STRICT "
    "JSON ONLY — no code fences, no markdown, no text before or after:\n"
    '{"conforme": true or false, "texte_lu": "<the text you actually read '
    'in the image>", "remarques": "<short text>"}')


def _parser_verification(texte):
    """Le juge repond en JSON strict ; memes tolerances de derive que
    _parser_note (etape 21) : clotures de code, texte autour de l'objet,
    conforme en chaine (« true », « oui »...) ou en 1/0. LlmError si aucun
    objet JSON recuperable ou conforme non binaire."""
    debut, fin = texte.find("{"), texte.rfind("}")
    if debut == -1 or fin <= debut:
        raise LlmError(f"Réponse du juge sans JSON : {texte[:80]!r}.")
    try:
        donnees = json.loads(texte[debut:fin + 1])
    except ValueError as exc:
        raise LlmError(f"JSON du juge illisible : {texte[:80]!r}.") from exc
    brut = donnees.get("conforme")
    if isinstance(brut, str):
        valeur = brut.strip().lower()
        if valeur in ("true", "oui", "yes", "1"):
            brut = True
        elif valeur in ("false", "non", "no", "0"):
            brut = False
        else:
            brut = None
    if not isinstance(brut, bool) and brut not in (0, 1):
        raise LlmError(f"Conformite du juge absente ou non binaire : "
                       f"{brut!r}.")
    return {"conforme": bool(brut),
            "texte_lu": str(donnees.get("texte_lu") or ""),
            "remarques": str(donnees.get("remarques") or "")}


def verifier_texte_affiche(image, cites, prompt="", url=None,
                           timeout=DELAI_CHAT, annulation=None, modele=""):
    """Etape 23 : verifie que le texte demande (`cites`, extrait du prompt
    par extraire_texts_cites) est bien rendu dans l'image : renvoie
    {"conforme": bool, "texte_lu": str, "remarques": str}. Le juge est un
    modele vision local choisi mecaniquement (comme les etapes 20-21) ; la
    VRAM n'est pas dechargee ici (l'appelant le fait, comme l'etape 22).
    `modele` (correctif 12/12/2026) : modele choisi dans les parametres,
    prioritaire sur la selection mecanique ; DOIT etre eligible vision
    (LlmError le nommant sinon). Vide : mecanique inchangee."""
    if url is None:
        url = resoudre_serveur()
    modele = _modele_vision_eligu(url, modele)
    demande = ("Text that MUST be rendered in the image, exactly: "
               + " | ".join(cites))
    if prompt:
        demande += "\nFull generation prompt: " + prompt
    texte = discuter(url, modele, SYSTEME_VERIFICATION_TEXTE, demande,
                     timeout=timeout, annulation=annulation,
                     images=[_lire_base64(image)])
    return _parser_verification(texte)


# ------------------------------- etape 26 : série cohérente (LLM texte)

# PAS _REGLE_SORTIE ici : ce modèle DOIT répondre en JSON (même remarque
# que SYSTEME_NOTE).
SYSTEME_SERIE = (
    "The user gives you ONE idea for a coherent series of images and the "
    "number N. Build the series: ONE constant subject block describing the "
    "subject that must stay IDENTICAL in every image (same character, same "
    "product, same scene identity), then EXACTLY N image prompts sharing "
    "that subject block verbatim at their start, each adding ONE variation "
    "of its own (angle, lighting, time of day, setting, mood...). Reply "
    "with STRICT JSON ONLY — no code fences, no markdown, no text before "
    "or after:\n"
    '{"sujet": "<constant subject block>", "prompts": ["<prompt 1>", '
    '"<prompt 2>", ...]}')


def _parser_serie(texte, k):
    """Le modèle répond en JSON strict ; tolérance aux dérives de format
    courantes (clotures de code, texte autour de l'objet : premier « { » au
    dernier « } », comme _parser_note). LlmError si le sujet constant est
    absent/vide ou si les prompts ne sont pas EXACTEMENT k non vides (jamais
    de série tronquée)."""
    debut, fin = texte.find("{"), texte.rfind("}")
    if debut == -1 or fin <= debut:
        raise LlmError(f"Réponse du LLM sans JSON : {texte[:80]!r}.")
    try:
        donnees = json.loads(texte[debut:fin + 1])
    except ValueError as exc:
        raise LlmError(f"JSON du LLM illisible : {texte[:80]!r}.") from exc
    sujet = donnees.get("sujet")
    if not isinstance(sujet, str) or not sujet.strip():
        raise LlmError(f"Sujet constant absent ou vide : {sujet!r}.")
    prompts = donnees.get("prompts")
    if (not isinstance(prompts, list) or len(prompts) != k
            or not all(isinstance(p, str) and p.strip() for p in prompts)):
        raise LlmError(f"Le modèle doit rendre exactement {k} prompts non "
                       f"vides (reçu : {len(prompts) if isinstance(prompts, list) else type(prompts).__name__}).")
    return {"sujet": sujet.strip(), "prompts": [p.strip() for p in prompts]}


def generer_serie(url, modele, idee, k, timeout=DELAI_CHAT, annulation=None):
    """Etape 26 : depuis UNE idée, k prompts d'une série cohérente (bloc
    sujet constant + une variation par plan), JSON strict validé
    (_parser_serie). Modèle TEXTE (pas vision : aucune VRAM à décharger,
    comme les opérations T3.x)."""
    reponse = discuter(url, modele, SYSTEME_SERIE, f"{idee}\n\nN: {k}",
                       timeout=timeout, annulation=annulation)
    return _parser_serie(reponse, k)