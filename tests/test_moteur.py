# Tests du moteur sans generation reelle (T0.3+) : pipeline et VAE doublés,
# etat du modèle force « complet ». Aucun téléchargement, aucun GPU requis
# au-dela du torch deja installe (PLAN_AGENT.md §0).
import os

import pytest
import torch

import moteur
import telechargement
from tests.conftest import FakePipeline, FauxVAEComplet


class FauxVAE(FauxVAEComplet):
    """VAE complet (étape 10) plus le tracé des parametres passes a
    enable_tiling (le VAE reel de diffusers n'a pas de disable_tiling :
    use_tiling est l'attribut direct)."""

    def __init__(self):
        super().__init__()
        self.params_tuiles = None  # derniers parametres passes a enable_tiling

    def enable_tiling(self, *args):
        super().enable_tiling(*args)
        if args:
            self.params_tuiles = args


def _faux_autoencoder(monkeypatch, appel=None):
    """Dubl AutoencoderKLQwenImage21 dont from_pretrained renvoie un FauxVAE."""
    import diffusers

    def _from_pretrained(dossier, subfolder=None, torch_dtype=None, **kw):
        if appel is not None:
            appel.append((dossier, subfolder))
        return FauxVAE()

    classe = type("AutoencoderKLQwenImage21Faux", (), {
        "from_pretrained": staticmethod(_from_pretrained)})
    monkeypatch.setattr(diffusers, "AutoencoderKLQwenImage21", classe)


def _prepare(monkeypatch, tmp_path, vae=None):
    """Patche etat_modele/dossier_modele et le pipeline (doubl)."""
    import diffusers

    monkeypatch.setattr(
        telechargement, "etat_modele", lambda r: {"complet": True, "manquant": []})
    monkeypatch.setattr(telechargement, "dossier_modele", lambda r: str(tmp_path))
    classe = type("QwenImage21PipelineFaux", (), {})
    classe.from_pretrained = staticmethod(
        lambda dossier, **kw: FakePipeline(vae=vae))
    monkeypatch.setattr(diffusers, "QwenImage21Pipeline", classe)


def _moteur(tmp_path, **surclassements):
    reglages = {
        "dossier_modele": str(tmp_path),
        "chemin_modele": "",
        "offload": "cpu",
        "vram_tiling": False,
        "vae_modele": "aucun",
    }
    reglages.update(surclassements)
    return moteur.Moteur(reglages)


def test_charger_garde_un_vae_toujours_charge(monkeypatch, tmp_path):
    """D4 : si le pipeline revient sans VAE, le garde-fou le charge depuis vae/
    et le pose AVANT l'offload memoire."""
    charges = []
    _faux_autoencoder(monkeypatch, appel=charges)
    _prepare(monkeypatch, tmp_path, vae=None)
    os.makedirs(tmp_path / "vae", exist_ok=True)

    m = _moteur(tmp_path)
    m.charger(m.reglages)

    assert isinstance(m._pipe.vae, FauxVAE)
    assert charges == [(str(tmp_path), "vae")]
    # Le VAE doit etre en place au moment de l'offload (contrat PLAN_AGENT §1).
    assert m._pipe.offload_applique
    assert m._pipe.vae_au_moment_offload is not None


def test_charger_sans_dossier_vae_leve_modele_absent(monkeypatch, tmp_path):
    """Pas de sous-dossier vae/ : erreur explicite, jamais un pipeline muet."""
    _prepare(monkeypatch, tmp_path, vae=None)
    m = _moteur(tmp_path)
    with pytest.raises(moteur.ModeleAbsentError, match="vae"):
        m.charger(m.reglages)


def test_charger_ne_recharge_pas_un_vae_deja_charge(monkeypatch, tmp_path):
    """Si from_pretrained rend deja un VAE, le garde-fou ne toucha a rien."""
    charges = []
    _faux_autoencoder(monkeypatch, appel=charges)
    v = FauxVAE()
    _prepare(monkeypatch, tmp_path, vae=v)
    os.makedirs(tmp_path / "vae", exist_ok=True)

    m = _moteur(tmp_path)
    m.charger(m.reglages)

    assert m._pipe.vae is v
    assert charges == []


def test_charger_met_a_jour_les_reglages(monkeypatch, tmp_path):
    """D3 : charger(reglages) met a jour self.reglages (plus de figeage)."""
    _faux_autoencoder(monkeypatch)
    _prepare(monkeypatch, tmp_path, vae=None)
    os.makedirs(tmp_path / "vae", exist_ok=True)

    m = _moteur(tmp_path)
    frais = dict(m.reglages)
    frais["offload"] = "sequentiel"
    m.charger(frais)

    assert m.reglages["offload"] == "sequentiel"


def test_doit_recharger_detecte_les_reglages_structurants(monkeypatch, tmp_path):
    """offload/vae/tiling/dossier -> True ; steps/cfg/seed/prompt -> False."""
    m = _moteur(tmp_path)
    assert m.doit_recharger(m.reglages) is False
    for cle, valeur in (("offload", "sequentiel"),
                        ("vae_modele", "madebyollin/texture-fix-vae-for-qwen-image-2.1"),
                        ("vram_tiling", True),
                        ("dossier_modele", str(tmp_path / "autre")),
                        ("chemin_modele", "Qwen/autre-modele"),
                        ("transformer_modele", "moi/modele-custom"),
                        ("encodeur_modele", "moi/encodeur-custom")):
        frais = dict(m.reglages)
        frais[cle] = valeur
        assert m.doit_recharger(frais) is True, cle
    for cle, valeur in (("steps", 99), ("cfg", 7.5), ("seed", 42),
                        ("prompt", "un chat pixelise")):
        frais = dict(m.reglages)
        frais[cle] = valeur
        assert m.doit_recharger(frais) is False, cle


def test_doit_recharger_detecte_quantisation(monkeypatch, tmp_path):
    """Tâche 5 : « quantisation » est un réglage structurant : le moteur
    chargé avec quantisation="auto" doit recharger si les réglages frais
    demandent "fp4" (le transformer est chargé dans une mémoire quantisée
    différente) ; la même valeur -> pas de rechargement."""
    m = _moteur(tmp_path, quantisation="auto")
    assert m.doit_recharger(m.reglages) is False
    frais = dict(m.reglages)
    frais["quantisation"] = "fp4"
    assert m.doit_recharger(frais) is True
    assert m.doit_recharger(dict(m.reglages, quantisation="auto")) is False


def test_raison_repli_auto_mode(monkeypatch):
    """Tâche 5 (correctif revue) : en mode « auto », la raison de repli
    résout le format effectif comme chemin_quantification (nvfp4 -> fp4,
    sinon fp8) : un canaire en échec doit être annoncé sous ce format, pas
    « auto » (scénarios : nvfp4 + canaire fp4 en échec ; fp8 + canaire fp8
    en échec). Pur, GPU patché pour être déterministe partout."""
    monkeypatch.setattr(moteur.torch.cuda, "get_device_capability",
                        lambda i: (12, 0))
    monkeypatch.setattr(moteur, "capacites_depuis_cap",
                        lambda cap: {"fp8": True, "fp4": True})
    sonde_fp4_hs = {"fp8": True, "fp4": False, "gpu": "RTX test"}
    sonde_fp8_hs = {"fp8": False, "fp4": True, "gpu": "RTX test"}
    assert moteur._raison_repli("nvfp4", "auto", sonde_fp4_hs) == \
        "canaire fp4 en échec"
    assert moteur._raison_repli("fp8", "auto", sonde_fp8_hs) == \
        "canaire fp8 en échec"
    # Modes explicites et « aucune » : inchangés par le correctif.
    assert moteur._raison_repli("nvfp4", "fp8", sonde_fp4_hs) == \
        "fichier en nvfp4, mode demandé fp8"
    assert moteur._raison_repli("fp8", "aucune", sonde_fp8_hs) == \
        "mode « quantisation » sur aucune"


def test_charger_passe_modele_et_encodeur_customs_au_pipeline(monkeypatch, tmp_path):
    """transformer_modele / encodeur_modele non vides : les composants sont
    charges (dépôt HF ou dossier local) et passés à from_pretrained en kwargs
    (le sous-dossier officiel n'est pas lu) ; vides -> kwargs absents."""
    import diffusers
    import transformers

    charges, vus = [], {}

    class Composant:
        pass

    def _faux_from_pretrained(src, **kw):
        charges.append(src)
        composant = Composant()
        composant.src = src
        return composant

    for module, nom in ((diffusers, "QwenImage21Transformer2DModel"),
                        (transformers, "Qwen3VLForConditionalGeneration")):
        monkeypatch.setattr(
            module, nom,
            type("Faux" + nom, (), {
                "from_pretrained": staticmethod(_faux_from_pretrained)}))

    monkeypatch.setattr(
        telechargement, "etat_modele", lambda r: {"complet": True, "manquant": []})
    monkeypatch.setattr(telechargement, "dossier_modele", lambda r: str(tmp_path))
    classe = type("QwenImage21PipelineFaux", (), {})
    classe.from_pretrained = staticmethod(
        lambda dossier, **kw: (vus.update(kw), FakePipeline(vae=FauxVAE()))[1])
    monkeypatch.setattr(diffusers, "QwenImage21Pipeline", classe)

    m = _moteur(tmp_path, transformer_modele="moi/modele-custom",
                encodeur_modele="moi/encodeur-custom")
    m.charger(m.reglages)

    assert charges == ["moi/modele-custom", "moi/encodeur-custom"]
    assert vus["transformer"].src == "moi/modele-custom"
    assert vus["text_encoder"].src == "moi/encodeur-custom"

    # Vides : aucun kwarg composant (composants officiels du dépôt).
    vus.clear()
    charges.clear()
    m2 = _moteur(tmp_path)
    m2.charger(m2.reglages)
    assert charges == []
    assert "transformer" not in vus and "text_encoder" not in vus


def test_generer_rend_un_resultat_avec_seed_reelle():
    """D5 : seed demandee -1 -> une seed reelle est tiree AVANT l'appel,
    passee au generator, et rendue par image (jamais -1 dans le resultat)."""
    m = moteur.Moteur({})
    pipe = FakePipeline()
    m._pipe = pipe

    res = m.generer("chat", "", 64, 64, 2, 1.0, -1, 1)

    assert isinstance(res, moteur.ResultatGeneration)
    assert len(res.seeds) == len(res.images)
    assert all(isinstance(s, int) and s >= 0 for s in res.seeds)
    assert res.seed_demandee == -1
    assert res.duree_s >= 0.0
    gen = pipe.derniers_kwargs["generator"]
    assert gen is not None
    assert gen.initial_seed() == res.seeds[0]


def test_generer_meme_seed_fixee_produit_le_meme_generator():
    """Reproductibilite : meme seed fixee => meme graine, deux fois de suite."""
    m = moteur.Moteur({})
    pipe = FakePipeline()
    m._pipe = pipe

    r1 = m.generer("chat", "", 64, 64, 1, 1.0, 1234, 1)
    g1 = pipe.derniers_kwargs["generator"].initial_seed()
    r2 = m.generer("chat", "", 64, 64, 1, 1.0, 1234, 1)
    g2 = pipe.derniers_kwargs["generator"].initial_seed()

    assert g1 == g2 == 1234
    assert r1.seeds == r2.seeds == [1234]
    assert r1.seed_demandee == 1234


def test_generer_seed_par_image_produit_des_seeds_consecutives():
    """T2.3 : seed_par_image=True, seed fixee 100, 3 images -> un appel
    pipeline par image (num_images_per_prompt=1) avec les graines 100, 101,
    102 ; la progression est globale (k * steps + pas, sur nombre*steps)."""
    m = moteur.Moteur({})
    pipe = FakePipeline()
    m._pipe = pipe

    progres = []
    res = m.generer("chat", "", 64, 64, 2, 1.0, 100, 3,
                    on_progres=lambda k, n: progres.append((k, n)),
                    seed_par_image=True)

    assert res.seeds == [100, 101, 102]
    assert len(res.images) == 3
    assert res.seed_demandee == 100
    assert len(pipe.appels) == 3
    assert [a["num_images_per_prompt"] for a in pipe.appels] == [1, 1, 1]
    assert [a["generator"].initial_seed() for a in pipe.appels] == [100, 101, 102]
    assert progres == [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]


def test_generer_seed_par_image_aleatoire_tire_une_base():
    """T2.3 : seed -1 -> une base tiree (>= 0), puis base, base+1 par image."""
    m = moteur.Moteur({})
    pipe = FakePipeline()
    m._pipe = pipe

    res = m.generer("chat", "", 64, 64, 1, 1.0, -1, 2, seed_par_image=True)

    assert len(res.seeds) == 2
    s0, s1 = res.seeds
    assert s0 >= 0 and s1 == s0 + 1
    assert [a["generator"].initial_seed() for a in pipe.appels] == [s0, s1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
def test_generer_fonctionne_quand_le_pipe_rend_meta():
    """Bug 2026-12-09 : offload «sequentiel» -> les composants du pipeline
    sont sur «meta» (poids reels dans les hooks accelerate) et pipe.device
    rendait meta, que torch.Generator refuse («META device type not an
    accelerator»). Moteur.device doit alors rendre le GPU."""
    m = moteur.Moteur({})
    pipe = FakePipeline()
    pipe.device = torch.device("meta")
    m._pipe = pipe

    res = m.generer("chat", "", 64, 64, 1, 1.0, 1234, 2, seed_par_image=True)

    assert len(res.seeds) == 2
    assert [a["generator"].device.type for a in pipe.appels] == ["cuda", "cuda"]


class FauxPipelineOom(FakePipeline):
    """Pipeline dont les premiers appels lèvent un OOM CUDA : `oom` appels en
    échec, puis succès (oom=-1 : échec permanent). Simule l'épuisement de
    VRAM pendant le débruitage d'une grande résolution (l'étape 10 a déplacé
    le décodage hors du pipeline ; un OOM y revient par le débruitage)."""

    def __init__(self, vae=None, oom=1):
        super().__init__(vae=vae)
        self.oom = oom

    def __call__(self, **kwargs):
        if self.oom != 0:
            self.appels.append(kwargs)
            if self.oom > 0:
                self.oom -= 1
            raise torch.cuda.OutOfMemoryError("oom simulé")
        return super().__call__(**kwargs)


def test_generer_repli_tuiles_apres_oom():
    """OOM pendant le débruitage (2048x2048, même malgré le tiling forcé de
    _regler_tiling_vae, ex. fragmentation) : le moteur
    libère les réserves, active le tiling du VAE et retente UNE fois au
    lieu de tuer la génération ; la graine rendue reste reproductible."""
    m = moteur.Moteur({})
    vae = FauxVAE()
    pipe = FauxPipelineOom(vae=vae, oom=1)
    m._pipe = pipe

    res = m.generer("chat", "", 2048, 2048, 10, 1.0, 1234, 1)

    assert len(res.images) == 1
    assert len(pipe.appels) == 2
    assert vae.tiling is True
    # La reprise rejoue la MÊME graine initiale (contrat D5).
    assert [a["generator"].initial_seed() for a in pipe.appels] == [1234, 1234]


def test_generer_seed_par_image_repli_tuiles_apres_oom():
    """Même repli sur le chemin T2.3 (un appel pipeline par image) : seul
    l'appel en échec est rejoué, les graines des autres images sont gardées."""
    m = moteur.Moteur({})
    vae = FauxVAE()
    pipe = FauxPipelineOom(vae=vae, oom=1)
    m._pipe = pipe

    res = m.generer("chat", "", 2048, 2048, 2, 1.0, 7, 2, seed_par_image=True)

    assert res.seeds == [7, 8]
    assert len(res.images) == 2
    assert vae.tiling is True
    assert [a["generator"].initial_seed() for a in pipe.appels] == [7, 7, 8]


def test_generer_oom_toujours_present_leve_memoire_saturee():
    """Un second OOM (même avec tuiles) remonte en MemoireSaturee : le
    repli ne boucle jamais."""
    m = moteur.Moteur({})
    pipe = FauxPipelineOom(vae=FauxVAE(), oom=-1)
    m._pipe = pipe

    with pytest.raises(moteur.MemoireSaturee):
        m.generer("chat", "", 2048, 2048, 2, 1.0, 5, 1)

    assert len(pipe.appels) == 2  # une tentative + une seule reprise


class FauxVAEDecodeOom(FauxVAE):
    """VAE dont le PREMIER décodage lève un OOM, puis réussit (étape 10)."""

    def decode(self, latents, return_dict=False):
        self.decode_attempts += 1
        if self.decode_attempts == 1:
            raise torch.cuda.OutOfMemoryError("oom au décodage simulé")
        return [latents]


def test_generer_oom_au_decodage_ne_refait_pas_les_steps():
    """Etape 10 : le pipeline est appelé en latents puis décodé à part ; un
    OOM PENDANT le décodage active le tiling et re-décode SEUL : le pipeline
    (les steps) n'est pas rappelé, la graine rendue reste reproductible."""
    m = moteur.Moteur({})
    vae = FauxVAEDecodeOom()
    pipe = FakePipeline(vae=vae)
    m._pipe = pipe

    res = m.generer("chat", "", 64, 64, 4, 1.0, 1234, 1)

    assert len(res.images) == 1
    assert len(pipe.appels) == 1       # les steps ne sont PAS refaits
    assert vae.decode_attempts == 2    # le décodage est retenté une fois
    assert vae.tiling is True          # le repli a activé le tiling
    assert pipe.derniers_kwargs["output_type"] == "latent"


class FauxVAEParametre(FauxVAE):
    """VAE imitant le comportement diffusers : les poids chargés par
    from_pretrained gardent requires_grad=True (vérifié dans l'installe
    0.43.0 : aucun requires_grad_(False) dans le chemin de chargement), donc
    un décodage à grad ouvert rend des tenseurs exigeant le grad."""

    def __init__(self):
        super().__init__()
        self.poids = torch.nn.Parameter(torch.ones(1))

    def decode(self, latents, return_dict=False):
        self.decode_attempts += 1
        return [latents * self.poids]


def test_decoder_latents_vraie_vae_avec_parametres_grad():
    """Régression 12/12 (crash dans erreurs.log) : le décodage FINAL a lieu
    HORS du @torch.no_grad() du pipeline (décodage séparé, étape 10). Le VAE
    réel chargé par from_pretrained a des poids requires_grad=True : sans
    enveloppe no_grad, vae.decode rend un tenseur à grad et le postprocess
    diffusers (.numpy(), image_processor.py:204) plante sur « Can't call
    numpy() on Tensor that requires grad ». Les APERÇUS, décodés dans le
    callback (donc sous no_grad), passaient : seuls la miniature « bruit »
    et le crash final correspondaient à ce chemin."""
    from types import SimpleNamespace

    m = moteur.Moteur({})
    vae = FauxVAEParametre()
    pipe = FakePipeline(vae=vae)
    # postprocess imite le réel : .numpy() sur le tenseur décodé.
    pipe.image_processor = SimpleNamespace(
        postprocess=lambda image, output_type:
            image.cpu().permute(0, 2, 3, 1).float().numpy())
    m._pipe = pipe

    images = m._decoder_latents(torch.zeros(1, 16, 16),
                                {"height": 64, "width": 64})

    assert len(images) == 1


def test_sauver_images_grave_la_seed_reelle(tmp_path):
    """D5 : le PNG et le JSON portent la seed REELLE utilisee (jamais -1) ;
    la seed demandee (-1 = aleatoire) est conservee a cote."""
    import json

    import ui
    from PIL import Image

    res = moteur.ResultatGeneration(
        images=[Image.new("RGBA", (8, 8), "red")],
        seeds=[4242], duree_s=1.5, seed_demandee=-1)
    reglages = {
        "dossier_sortie": str(tmp_path), "prompt": "un chat",
        "prompt_negatif": "", "steps": 10, "cfg": 1.0, "largeur": 8,
        "hauteur": 8, "nombre_images": 1, "modele_id": "Qwen/Qwen-Image-2.1",
    }
    chemins = ui.Application._sauver_images(None, res, reglages)

    with open(chemins[0] + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["seed"] == 4242
    assert meta["seed_demandee"] == -1
    assert Image.open(chemins[0]).text.get("seed") == "4242"


def test_fond_transparent_prefixe_le_preamble_rgba():
    """T4.1 : la case « fond transparent » prefixe le preambule officiel au
    prompt passe au pipeline ; sans elle le prompt est intact, et le prefixe
    n'est jamais double (le style LLM « rgba » peut l'avoir deja ajoute)."""
    m = moteur.Moteur({})
    pipe = FakePipeline()
    m._pipe = pipe

    m.generer("un chat", "", 64, 64, 1, 1.0, 1, 1)
    assert pipe.derniers_kwargs["prompt"] == "un chat"

    m.generer("un chat", "", 64, 64, 1, 1.0, 1, 1, fond_transparent=True)
    assert pipe.derniers_kwargs["prompt"] == moteur.PREAMBLE_RGBA + "un chat"

    m.generer(moteur.PREAMBLE_RGBA + "un chat", "", 64, 64, 1, 1.0, 1, 1,
              fond_transparent=True)
    assert pipe.derniers_kwargs["prompt"] == moteur.PREAMBLE_RGBA + "un chat"


def test_sauver_images_ecrit_toujours_du_rgba_et_le_masque_alpha(tmp_path):
    """T4.1 : un PNG en RVB en entree est exporte en RGBA (canal alpha
    garanti), et l'option « masque alpha » ecrit en plus un PNG de niveaux
    de gris portant exactement ce canal."""
    import ui
    from PIL import Image

    res = moteur.ResultatGeneration(
        images=[Image.new("RGB", (8, 8), "red")],
        seeds=[7], duree_s=0.1, seed_demandee=7)
    reglages = {
        "dossier_sortie": str(tmp_path), "prompt": "x", "prompt_negatif": "",
        "steps": 1, "cfg": 1.0, "largeur": 8, "hauteur": 8, "nombre_images": 1,
        "modele_id": "m", "exporter_masque_alpha": True,
    }
    chemin = ui.Application._sauver_images(None, res, reglages)[0]

    assert Image.open(chemin).mode == "RGBA"
    masque = chemin[:-4] + "_alpha.png"
    assert Image.open(masque).mode == "L"
    assert Image.open(masque).getpixel((0, 0)) == 255


def test_sauver_images_grave_les_references(tmp_path):
    """Etape 16 : une generation avec images de reference grave leurs chemins
    et empreintes (sha256 des donnees pixels) sous la cle « references »
    (valeur JSON), a la fois dans le PNG (tEXt) et le .json, pour rejouer.
    Sans reference : aucune cle « references » (sortie inchangee)."""
    import hashlib
    import json

    import ui
    from PIL import Image

    # une reference « reelle » : fichier PNG sur disque, rouvert comme l'UI
    chemin_ref = tmp_path / "ref.png"
    Image.new("RGB", (16, 8), "blue").save(chemin_ref)
    ref = Image.open(chemin_ref)
    ref.load()

    res = moteur.ResultatGeneration(
        images=[Image.new("RGBA", (8, 8), "red")],
        seeds=[7], duree_s=0.1, seed_demandee=7)
    reglages = {
        "dossier_sortie": str(tmp_path / "sortie"), "prompt": "x",
        "prompt_negatif": "", "steps": 1, "cfg": 1.0, "largeur": 8,
        "hauteur": 8, "nombre_images": 1, "modele_id": "m",
    }
    chemin = ui.Application._sauver_images(
        None, res, reglages, images_ref=[ref])[0]

    attendu = json.dumps(
        [{"chemin": str(chemin_ref),
          "empreinte": hashlib.sha256(ref.tobytes()).hexdigest()}],
        ensure_ascii=False)
    with open(chemin + ".json", encoding="utf-8") as f:
        assert json.load(f)["references"] == attendu
    assert Image.open(chemin).text.get("references") == attendu

    # sans reference : aucune cle « references » (sortie inchangee)
    chemin2 = ui.Application._sauver_images(None, res, reglages)[0]
    with open(chemin2 + ".json", encoding="utf-8") as f:
        assert "references" not in json.load(f)
    assert "references" not in Image.open(chemin2).text


def test_construire_scheduler_euler_conserve_la_config_officielle():
    """Revue finale (Important 2) : « euler » et « euler_stochastique »
    copient la config du scheduler du modele (ici : officielle
    Qwen-Image-2.1) au lieu des defauts de classe ; shift manuel > 0
    desactive le decalage dynamique (comme « beta »)."""
    from types import SimpleNamespace

    from diffusers import FlowMatchEulerDiscreteScheduler

    m = moteur.Moteur({})
    officielle = FlowMatchEulerDiscreteScheduler.from_config({
        "num_train_timesteps": 1000, "shift": 1.0,
        "use_dynamic_shifting": True, "base_shift": 0.5, "max_shift": 0.9,
        "base_image_seq_len": 256, "max_image_seq_len": 8192,
        "shift_terminal": 0.02, "time_shift_type": "exponential",
    })
    m._pipe = SimpleNamespace(scheduler=officielle)

    sch = m._construire_scheduler("euler", 0.0)
    assert sch.config.max_shift == 0.9
    assert sch.config.max_image_seq_len == 8192
    assert sch.config.shift_terminal == 0.02
    assert sch.config.use_dynamic_shifting is True

    manuel = m._construire_scheduler("euler", 2.5)
    assert manuel.config.use_dynamic_shifting is False
    assert manuel.config.shift == 2.5

    stochastic = m._construire_scheduler("euler_stochastique", 0.0)
    assert stochastic.config.stochastic_sampling is True
    assert stochastic.config.max_shift == 0.9


def test_construire_scheduler_heun():
    """« heun » : Heun (ordre 2) doit accepter l'appel du pipeline
    set_timesteps(sigmas=..., mu=...) (la classe native diffusers le refuse),
    reproduire la courbe de sigmas officielle (décalage exponentiel mu) et
    respecter un shift manuel > 0 (décalage constant, mu ignoré)."""
    from types import SimpleNamespace

    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler

    m = moteur.Moteur({})
    officielle = FlowMatchEulerDiscreteScheduler.from_config({
        "num_train_timesteps": 1000, "shift": 1.0,
        "use_dynamic_shifting": True, "base_shift": 0.5, "max_shift": 0.9,
        "base_image_seq_len": 256, "max_image_seq_len": 8192,
    })
    m._pipe = SimpleNamespace(scheduler=officielle)

    sch = m._construire_scheduler("heun", 0.0)
    assert sch.order == 2
    # Le pipeline calcule mu avec ces clés : elles doivent venir du modèle
    # (sinon la courbe en 2K diffère de celle du scheduler officiel).
    assert sch.config.max_image_seq_len == 8192
    assert sch.config.base_shift == 0.5
    assert sch.config.use_dynamic_shifting is True

    n = 10
    sigmas = np.linspace(1.0, 1.0 / n, n)
    sch.set_timesteps(n, device="cpu", sigmas=sigmas, mu=1.3)
    # Ordre 2 : chaque sigmas visité deux fois (sauf premier et dernier).
    assert len(sch.timesteps) == 2 * n - 1
    assert bool((sch.timesteps[1:] <= sch.timesteps[:-1]).all())
    # mu > 0 repousse la courbe vers les sigmas élevés (vs sans décalage).
    sans = m._construire_scheduler("heun", 0.0)
    sans.set_timesteps(n, device="cpu", sigmas=sigmas, mu=None)
    assert float(sch.sigmas[1]) > float(sans.sigmas[1])

    # Un step (même appel que la boucle de débruitage du pipeline).
    x = torch.randn(1, 4, 8, 8)
    sortie = sch.step(torch.zeros_like(x), sch.timesteps[0], x, return_dict=False)[0]
    assert sortie.shape == x.shape

    # Shift manuel > 0 : décalage constant, mu ignoré, pas d'erreur.
    manuel = m._construire_scheduler("heun", 3.0)
    assert manuel.config.shift == 3.0
    assert manuel.config.use_dynamic_shifting is False
    manuel.set_timesteps(n, device="cpu", sigmas=sigmas, mu=1.3)
    assert len(manuel.timesteps) == 2 * n - 1


def test_callback_pas_borne_a_steps():
    """Heun (ordre 2) déclenche plus de callbacks que d'étapes : la barre
    de progression et le « étape x/y » ne doivent jamais dépasser 100 %."""
    m = moteur.Moteur({})
    recu = []
    cb = m._callback_pas(10, lambda i, n: recu.append((i, n)), None)
    cb(None, 25, None)
    assert recu[-1] == (10, 10)


def test_callback_pas_total_reel_ordre_2():
    """Heun (ordre 2) : 2N-1 timesteps pour N steps. La progression doit
    utiliser le TOTAL REEL d'iterations (2N-1), pas « steps » : sinon la barre
    atteignait 100 % a mi-parcours (etape N/N) puis figeait pendant la 2e passe.
    Doubl : pipe.scheduler.timesteps a 2N-1 entrees (comme _HeunQwen)."""
    from types import SimpleNamespace

    m = moteur.Moteur({})
    n = 10
    recu = []
    pipe = SimpleNamespace(
        scheduler=SimpleNamespace(timesteps=list(range(2 * n - 1))))
    cb = m._callback_pas(n, lambda i, t: recu.append((i, t)), None)
    for i in range(2 * n - 1):
        cb(pipe, i, None)
    # Le dernier callback annonce 100 % : (2N-1)/(2N-1), jamais plus.
    assert recu[-1] == (2 * n - 1, 2 * n - 1)
    # A l'ancienne « 100 % » (etape N), le total reel est encore a ~53 % :
    # la barre n'a pas fige avant la fin de la vraie 2e passe.
    assert recu[n - 1] == (n, 2 * n - 1)
    assert all(k <= t for k, t in recu)


def test_charger_desactive_le_tqdm_console(monkeypatch, tmp_path):
    """L'app a sa propre barre de progression (ui.barre_generation) : charger()
    coupe le tqdm console de diffusers (set_progress_bar_config(disable=True)),
    qui coexistait avec elle et divergeait (scheduler d'ordre 2 : barre console
    plafonnee a ~50 %)."""
    _faux_autoencoder(monkeypatch)
    _prepare(monkeypatch, tmp_path, vae=None)
    os.makedirs(tmp_path / "vae", exist_ok=True)

    m = _moteur(tmp_path)
    m.charger(m.reglages)

    assert m._pipe.progress_bar_config == {"disable": True}


def test_offload_aucun_deplace_vers_cuda(monkeypatch, tmp_path):
    """Revue finale (Critique) : l'offload « aucun » doit déplacer le pipeline
    vers CUDA. pipe.device est trompeur ici : from_pretrained charge sur CPU
    et .device rend le device du premier module, donc pipe.to(pipe.device)
    était un no-op silencieux (tout restait sur CPU)."""
    _faux_autoencoder(monkeypatch)
    _prepare(monkeypatch, tmp_path, vae=None)
    os.makedirs(tmp_path / "vae", exist_ok=True)

    m = _moteur(tmp_path, offload="aucun")
    m.charger(m.reglages)

    assert m._pipe.derniers_to is not None
    assert "cuda" in str(m._pipe.derniers_to)


def test_tiling_reglé_par_génération_selon_reglages(monkeypatch, tmp_path):
    """Revue finale (Important) + source unique : le tiling est réglé par
    _regler_tiling_vae à CHAQUE génération (plus au chargement). Basse
    résolution : vram_tiling s'applique hors offload « cpu » (les tuiles
    laissent une ligne de jonction visible ; la 5090 décode sans tuiles)."""
    _faux_autoencoder(monkeypatch)
    _prepare(monkeypatch, tmp_path, vae=None)
    os.makedirs(tmp_path / "vae", exist_ok=True)

    m = _moteur(tmp_path, offload="cpu", vram_tiling=True)
    m.charger(m.reglages)
    m.generer("chat", "", 1024, 1024, 1, 1.0, 1, 1)
    assert m._pipe.vae.tiling is False  # offload « cpu » : jamais de tuiles

    m2 = _moteur(tmp_path, offload="sequentiel", vram_tiling=True)
    m2.charger(m2.reglages)
    m2.generer("chat", "", 1024, 1024, 1, 1.0, 1, 1)
    assert m2._pipe.vae.tiling is True  # réglage utilisateur honoré

    m3 = _moteur(tmp_path, offload="sequentiel", vram_tiling=False)
    m3.charger(m3.reglages)
    m3.generer("chat", "", 1024, 1024, 1, 1.0, 1, 1)
    assert m3._pipe.vae.tiling is False  # case décochée : décodage entier


def test_tuiles_forcees_anti_coutures_en_haute_res():
    """Haute résolution (>= SEUIL_HAUTE_RES_PX, tous les formats 2K) : tiling
    FORCÉ en UNE seule passe avec les tuiles anti-coutures (512 px, pas 256 px
    => recouvrement 256 px au lieu des 64 px par défaut qui laissent des
    traces verticales) : le décodage tient en VRAM dès le départ, donc plus
    de double génération via le repli OOM."""
    m = moteur.Moteur({})  # réglages vides : le forcage ne dépend d'aucune case
    vae = FauxVAE()
    pipe = FakePipeline(vae=vae)
    m._pipe = pipe

    for largeur, hauteur in [(2048, 2048), (2752, 1536), (1792, 2400)]:
        pipe.appels.clear()
        m.generer("chat", "", largeur, hauteur, 1, 1.0, 5, 1)
        assert len(pipe.appels) == 1  # une seule passe : aucun repli OOM
        assert vae.tiling is True
        assert vae.params_tuiles == (moteur.TUILE_ANTI_COUTURE_PX,
                                     moteur.TUILE_ANTI_COUTURE_PX,
                                     moteur.PAS_ANTI_COUTURE_PX,
                                     moteur.PAS_ANTI_COUTURE_PX)


# --------------------- fichiers .safetensors uniques (format ComfyUI)

def test_deplier_gate_up_separe_gate_et_proj():
    """La moitie haute de gate_up -> gate_layer, la moitie basse -> proj ;
    le reste des poids est laisse intact."""
    import torch
    poids = {"b.img_mlp.gate_up.weight": torch.arange(8).float().reshape(4, 2),
             "b.autre": torch.ones(1)}
    out = moteur._deplier_gate_up(poids)
    assert "b.img_mlp.gate_up.weight" not in out
    assert torch.equal(out["b.img_mlp.gate_layer.weight"],
                       torch.tensor([[0., 1.], [2., 3.]]))
    assert torch.equal(out["b.img_mlp.proj.weight"],
                       torch.tensor([[4., 5.], [6., 7.]]))
    assert torch.equal(out["b.autre"], torch.ones(1))


def test_cles_encodeur_officiel_reindexe_seulement_le_modele_plate():
    """« model.X » plat -> « model.language_model.X » ; visuels, cles
    deja imbriquees et lm_head sont conserves tels quels."""
    poids = {"model.layers.0.poids": 1, "model.visual.pos": 2,
             "model.language_model.deja": 3, "lm_head.weight": 4}
    assert moteur._cles_encodeur_officiel(poids) == {
        "model.language_model.layers.0.poids": 1, "model.visual.pos": 2,
        "model.language_model.deja": 3, "lm_head.weight": 4}


def test_dequantiser_fp8_remultiplie_par_l_echelle_et_nettoie():
    """Marqueur comfy_quant : poids F8_E4M3 x echelle scalaire -> bf16 ;
    les cles weight_scale/comfy_quant disparaissent ; le reste est intact."""
    import torch
    poids = {
        "model.layers.0.mlp.down_proj.weight":
            torch.tensor([1.0, -2.0]).to(torch.float8_e4m3fn),
        "model.layers.0.mlp.down_proj.weight_scale": torch.tensor(0.5),
        "model.layers.0.mlp.down_proj.comfy_quant":
            torch.zeros(64, dtype=torch.uint8),
        "model.norm.weight": torch.ones(2),
    }
    out = moteur._dequantiser_fp8(poids)
    assert torch.equal(out["model.layers.0.mlp.down_proj.weight"],
                       torch.tensor([0.5, -1.0], dtype=torch.bfloat16))
    assert not any(c.endswith(("comfy_quant", "weight_scale")) for c in out)
    assert torch.equal(out["model.norm.weight"], torch.ones(2))


def test_dequantiser_nvfp4_dequantifie_nibbles_et_echelles_bloquees():
    """Sans weight_scale_2 : no-op. Sinon : nibble HAUT = élément pair
    (0x2 -> 1.0, 0x3 -> 1.5), échelle de bloc débloquée (agencement
    « blocked » de comfy/float.py, variante miniature) et échelle globale
    multiplicatives ; les clés de quantification sont retirées."""
    import torch
    simple = {"x": 1}
    assert moteur._dequantiser_nvfp4(simple) is simple

    n, k = 128, 16  # 1 bloc de colonnes (k/16 = 1, padé à 4)
    logique = torch.full((n, k // 16), 1.0)
    logique[1::2, 0] = 0.5
    import torch.nn.functional as F
    bloquee = (F.pad(logique, (0, 3)).view(1, 128, 1, 4)  # to_blocked (pad cols)
               .permute(0, 2, 1, 3)
               .reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
               .reshape(n, 4))
    poids = {
        "b.weight": torch.full((n, k // 2), 0x23, dtype=torch.uint8),
        "b.weight_scale": bloquee.to(torch.float8_e4m3fn),
        "b.weight_scale_2": torch.tensor(2.0),
        "b.comfy_quant": torch.tensor(list(b'{"format":"nvfp4"}'),
                                      dtype=torch.uint8),
        "autre.weight": torch.ones(2),
    }
    out = moteur._dequantiser_nvfp4(poids)
    assert torch.equal(out["b.weight"][0],
                       torch.tensor([1.0, 1.5] * (k // 2)).to(torch.bfloat16) * 2.0)
    assert torch.equal(out["b.weight"][1],
                       torch.tensor([1.0, 1.5] * (k // 2)).to(torch.bfloat16) * 1.0)
    assert not any(c.endswith(("comfy_quant", "weight_scale",
                               "weight_scale_2")) for c in out)
    assert torch.equal(out["autre.weight"], torch.ones(2))


# --------------------- détection des capacités de quantification (Tâche 2)

def test_capacites_depuis_cap():
    assert moteur.capacites_depuis_cap((12, 0)) == {"fp8": True, "fp4": True}
    assert moteur.capacites_depuis_cap((8, 9)) == {"fp8": True, "fp4": False}
    assert moteur.capacites_depuis_cap((8, 6)) == {"fp8": False, "fp4": False}
    assert moteur.capacites_depuis_cap((9, 0)) == {"fp8": True, "fp4": False}


_NVFP4_REAL = "D:/models_commun/models/diffusion_models/qwen_image_2.1_nvfp4.safetensors"
_BF16_REAL = "D:/models_commun/models/diffusion_models/qwen_image_2.1_bf16.safetensors"


@pytest.mark.skipif(not (os.path.isfile(_NVFP4_REAL) and os.path.isfile(_BF16_REAL)),
                    reason="modeles locaux qwen_image_2.1 absents")
def test_dequantiser_nvfp4_fichier_reel_conforme_au_manifeste():
    """Sonde sur les vrais fichiers : to_q nvfp4 déquantifié contre le bf16
    source -> relative_rmse ~= 0.0944 (valeur du manifeste du modèle)."""
    from safetensors import safe_open
    nom = "transformer_blocks.0.attn.to_q.weight"
    base = nom[: -len(".weight")]
    with safe_open(_NVFP4_REAL, framework="pt") as f:
        poids = {c: f.get_tensor(c) for c in
                 (base + ".weight", base + ".weight_scale",
                  base + ".weight_scale_2", base + ".comfy_quant")}
    out = moteur._dequantiser_nvfp4(poids)
    with safe_open(_BF16_REAL, framework="pt") as f:
        orig = f.get_tensor(nom).float()
    rel = ((out[base + ".weight"].float() - orig).norm() / orig.norm()).item()
    assert 0.09 < rel < 0.10


def test_charger_transformer_fichier_unique(monkeypatch, tmp_path):
    """src = fichier existant : config lue dans <base>/transformer/config.json,
    poids charges (load_file double) et deplies, modele construit via
    from_config et verse strictement ; from_pretrained n'est pas appele."""
    import diffusers
    import safetensors.torch
    import torch

    os.makedirs(tmp_path / "transformer")
    (tmp_path / "transformer" / "config.json").write_text(
        '{"num_layers": 1}', encoding="utf-8")
    fichier = tmp_path / "modele.safetensors"
    fichier.write_bytes(b"")
    vus = {}

    class FauxModele:
        def load_state_dict(self, sd, strict=False):
            vus["sd"] = sd
            vus["strict"] = strict

    class FauxClasse:
        @staticmethod
        def from_config(config):
            vus["config"] = config
            return FauxModele()

        @staticmethod
        def from_pretrained(*a, **kw):
            raise AssertionError("from_pretrained ne doit pas etre appele")

    monkeypatch.setattr(diffusers, "QwenImage21Transformer2DModel", FauxClasse)
    monkeypatch.setattr(
        safetensors.torch, "load_file",
        lambda p: {"b.img_mlp.gate_up.weight": torch.zeros(4, 2)})
    monkeypatch.setattr(
        telechargement, "dossier_modele", lambda r: str(tmp_path))

    assert isinstance(moteur._charger_transformer_alternatif(
        {"transformer_modele": str(fichier)}), FauxModele)
    assert vus["config"] == {"num_layers": 1}
    assert vus["strict"] is True
    assert set(vus["sd"]) == {"b.img_mlp.gate_layer.weight",
                              "b.img_mlp.proj.weight"}


def test_charger_encodeur_fichier_unique_reindexe_et_verse(monkeypatch, tmp_path):
    """Fichier .safetensors : cles plates reindexees, from_pretrained appele
    avec config=<base>/text_encoder et state_dict (pas de chemin de poids)."""
    import safetensors.torch
    import torch
    import transformers

    fichier = tmp_path / "encodeur.safetensors"
    fichier.write_bytes(b"")
    os.makedirs(tmp_path / "text_encoder")
    (tmp_path / "text_encoder" / "config.json").write_text(
        '{"text_config": {"hidden_size": 4096}}', encoding="utf-8")
    vus = {}

    def _faux_from_pretrained(*a, config=None, state_dict=None, **kw):
        vus.update(config=config, state_dict=state_dict, kwargs=kw)
        return "ENCODEUR"

    monkeypatch.setattr(
        transformers, "Qwen3VLForConditionalGeneration",
        type("FauxEnc", (), {
            "from_pretrained": staticmethod(_faux_from_pretrained)}))
    monkeypatch.setattr(
        safetensors.torch, "load_file",
        lambda p: {"model.layers.0.poids": 1, "model.visual.pos": 2})
    monkeypatch.setattr(
        telechargement, "dossier_modele", lambda r: str(tmp_path))

    assert moteur._charger_encodeur_alternatif(
        {"encodeur_modele": str(fichier)}) == "ENCODEUR"
    assert vus["config"] == str(tmp_path / "text_encoder")
    assert vus["state_dict"] == {"model.language_model.layers.0.poids": 1,
                                 "model.visual.pos": 2}
    assert vus["kwargs"]["dtype"] is torch.bfloat16


def test_charger_encodeur_fichier_incompatible_erreur_explicite(
        monkeypatch, tmp_path):
    """Poids 4B (hidden 2560) face a la config officielle (hidden 4096) :
    le garde-fou dimensionnel rejette TOUT DE SUITE (pas ~7 min de
    chargement) avec un ModeleAbsentError franc ; from_pretrained n'est
    jamais atteint."""
    import safetensors.torch
    import torch
    import transformers

    fichier = tmp_path / "encodeur4b.safetensors"
    fichier.write_bytes(b"")
    os.makedirs(tmp_path / "text_encoder")
    (tmp_path / "text_encoder" / "config.json").write_text(
        '{"text_config": {"hidden_size": 4096}}', encoding="utf-8")

    def _foa(*a, **kw):
        raise AssertionError("from_pretrained ne doit pas etre atteint")

    monkeypatch.setattr(
        transformers, "Qwen3VLForConditionalGeneration",
        type("FauxEnc", (), {"from_pretrained": staticmethod(_foa)}))
    monkeypatch.setattr(
        safetensors.torch, "load_file",
        lambda p: {"model.embed_tokens.weight": torch.zeros(151936, 2560)})
    monkeypatch.setattr(
        telechargement, "dossier_modele", lambda r: str(tmp_path))

    with pytest.raises(moteur.ModeleAbsentError, match="incompatible"):
        moteur._charger_encodeur_alternatif({"encodeur_modele": str(fichier)})


# ---------------- format du fichier et chemin de quantification (Tâche 3)

def test_detecter_format_quant():
    assert moteur.detecter_format_quant(
        {"a.weight_scale_2": 1}) == "nvfp4"
    assert moteur.detecter_format_quant(
        {"a.comfy_quant": 1, "a.weight_scale": 1}) == "fp8"
    assert moteur.detecter_format_quant({"a.weight": 1}) == "aucun"


def test_chemin_quantification():
    caps_ok = {"fp8": True, "fp4": True}
    caps_non = {"fp8": False, "fp4": False}
    r = lambda q: {"quantisation": q}
    assert moteur.chemin_quantification("aucun", r("auto"), caps_ok) == "bf16"
    assert moteur.chemin_quantification("nvfp4", r("auto"), caps_ok) == "natif"
    assert moteur.chemin_quantification("fp8", r("fp8"), caps_ok) == "natif"
    assert moteur.chemin_quantification("fp8", r("fp4"), caps_ok) == "bf16"
    assert moteur.chemin_quantification("nvfp4", r("auto"), caps_non) == "bf16"
    assert moteur.chemin_quantification("nvfp4", r("aucune"), caps_ok) == "bf16"

# ---------------- GEMM quantifié natif : LinearQuant (Tâche 4)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
@pytest.mark.skipif(not moteur.sonder_quant()["fp8"], reason="fp8 natif requis")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
@pytest.mark.skipif(not moteur.sonder_quant()["fp4"], reason="fp4 natif requis")
def test_linearquant_fp8_et_fp4_confirme_dequantisation():
    """LinearQuant fp8 et fp4 : sortie du GEMM natif vs référence fp32.
    fp8 comparé à x @ w.T (mesure sonde : 0.036) ; fp4 comparé à la
    référence DÉQUANTIFIÉ F5 (via _dequantiser_nvfp4, jalon du brief).
    Tolérances : fp8 <= 0.05 (contrat) ; fp4 <= 0.12 (calibré : plancher
    e2m1 ~0.095, voir commentaire plus bas). Vérifie aussi R3 : les tampons
    suivent .to("cpu") puis .to("cuda")."""
    gen = torch.Generator().manual_seed(7)
    m, k, n = 32, 128, 64
    w = torch.randn(n, k, generator=gen).to(torch.bfloat16)
    x = torch.randn(m, k, generator=gen).to(torch.bfloat16)
    xc = x.to("cuda")
    ref8 = x.float() @ w.float().t()

    # --- fp8 : q=(w/ech).to(fp8), ech=amax(|w|)/448 (inverse de _dequantiser_fp8)
    ech8 = w.float().abs().max() / 448.0
    q8 = (w.float() / ech8).to(torch.float8_e4m3fn)
    l8 = moteur.LinearQuant("fp8")
    l8.verser(q8, ech8)
    l8 = l8.to("cuda")
    out8 = l8(xc).float()
    rel8 = ((out8 - ref8.to("cuda")).norm() / ref8.to("cuda").norm()).item()
    assert rel8 <= 0.05, f"fp8 : erreur relative {rel8:.4f} > 0.05"

    # --- fp4 : globale=amax/(6*448), échelle de bloc par 16 le long de K =
    # amax_bloc/(6*globale) bornée à 448, nibble HAUT=paire (F5) ; la
    # référence est la déquantification F5 du tenseur quantifié lui-même.
    g = w.float().abs().max() / (6.0 * 448.0)
    xb = w.float().view(n, k // 16, 16)
    s_log = (xb.abs().amax(-1) / (6.0 * g)).clamp(max=448.0)
    s_eff = s_log.to(torch.float8_e4m3fn).float()  # grille e4m3 effective
    v = w.float() / (s_eff.repeat_interleave(16, 1) * g)
    paq = moteur._paqueter_fp4(v)
    s_bloq = moteur._echelles_bloquees(s_eff)
    d = {"t.weight": paq, "t.weight_scale": s_bloq,
         "t.weight_scale_2": g.clone(),
         "t.comfy_quant": torch.tensor(list(b"{}"), dtype=torch.uint8)}
    ref_w = moteur._dequantiser_nvfp4(d)["t.weight"].float()
    ref4 = (x.float() @ ref_w.t()).to("cuda")
    l4 = moteur.LinearQuant("fp4")
    l4.verser(paq, g.clone(), s_bloq)
    l4 = l4.to("cuda")
    out4 = l4(xc).float()
    rel4 = ((out4 - ref4).norm() / ref4.norm()).item()
    # Plancher inhérent au format : la quantification d'activation e2m1
    # (amax/6 par bloc de 16, convention F5 du plan) donne ~0.095 d'erreur
    # relative sur des données gaussiennes ; le GEMM natif lui-même est
    # fidèle à ~0.003 (balayage des diviseurs : aucun n'atteint 0.05, cf.
    # rapport tâche 4). Tolérance calibrée à 0.12 : garde-fou contre les
    # régressions structurelles (agencements, nibbles, globale), qui font
    # sauter bien au-dessus.
    assert rel4 <= 0.12, f"fp4 : erreur relative {rel4:.4f} > 0.12"

    # --- R3 : les tampons suivent .to("cpu") puis .to("cuda")
    assert l8.to("cpu").poids.device.type == "cpu"
    assert l4.to("cpu").echelle_bloc.device.type == "cpu"
    l8 = l8.to("cpu").to("cuda")
    l4 = l4.to("cpu").to("cuda")
    assert torch.allclose(l8(xc).float(), out8, atol=1e-2)
    assert torch.allclose(l4(xc).float(), out4, atol=1e-2)


def test_vers_poids_natifs_decoupe_gate_up():
    """Découpe gate_up (R5) : les deux moitiés re-déquantifiées (formule F5
    via _dequantiser_nvfp4) donnent EXACTEMENT les poids bf16 obtenus en
    déquantifiant le tenseur fusionné ENTIER d'un coup. Sans GPU."""
    # --- cas fp8 : poids fp8 [2N,K] fusionné + échelle scalaire commune
    n, k = 32, 64
    w8 = torch.randn(2 * n, k).to(torch.float8_e4m3fn)
    ech = torch.tensor(0.0125, dtype=torch.float32)
    d8 = {"x.img_mlp.gate_up.weight": w8,
          "x.img_mlp.gate_up.weight_scale": ech,
          "x.img_mlp.gate_up.comfy_quant": torch.tensor(list(b"{}"),
                                                         dtype=torch.uint8)}
    nat8, mod8 = moteur._vers_poids_natifs(d8, "fp8")
    assert mod8 == {"x.img_mlp.gate_layer": "fp8", "x.img_mlp.proj": "fp8"}
    # torch.equal non implémenté sur fp8 CPU : comparaison en fp32, tout aussi stricte.
    assert torch.equal(nat8["x.img_mlp.gate_layer.poids"].float(), w8[:n].float())
    assert torch.equal(nat8["x.img_mlp.proj.poids"].float(), w8[n:].float())
    assert torch.equal(nat8["x.img_mlp.gate_layer.echelle"], ech)
    assert torch.equal(nat8["x.img_mlp.proj.echelle"], ech)

    # --- cas nvfp4 : uint8 [2N,K/2] + échelles blocked + globale.
    # 2N=96 (padded à 128), K=96 -> kc=6 (padded à 8) : le padding est exercé.
    nf, kf = 96, 96
    w = torch.randint(0, 256, (nf, kf // 2), dtype=torch.uint8)
    logique = 2.0 ** ((torch.arange(nf)[:, None]
                        + 3 * torch.arange(kf // 16)[None, :]) % 5 - 2)
    d4 = {"y.img_mlp.gate_up.weight": w,
          "y.img_mlp.gate_up.weight_scale": moteur._echelles_bloquees(logique),
          "y.img_mlp.gate_up.weight_scale_2": torch.tensor(0.03),
          "y.img_mlp.gate_up.comfy_quant": torch.tensor(list(b"{}"),
                                                         dtype=torch.uint8)}
    ref = moteur._dequantiser_nvfp4(dict(d4))["y.img_mlp.gate_up.weight"]
    nat4, mod4 = moteur._vers_poids_natifs(d4, "nvfp4")
    assert mod4 == {"y.img_mlp.gate_layer": "fp4", "y.img_mlp.proj": "fp4"}
    assert torch.equal(nat4["y.img_mlp.gate_layer.poids"], w[: nf // 2])
    assert torch.equal(nat4["y.img_mlp.proj.poids"], w[nf // 2:])
    for sortie, decoupe in (("gate_layer", slice(0, nf // 2)),
                            ("proj", slice(nf // 2, nf))):
        dh = {"t.weight": nat4[f"y.img_mlp.{sortie}.poids"],
              "t.weight_scale": nat4[f"y.img_mlp.{sortie}.echelle_bloc"],
              "t.weight_scale_2": nat4[f"y.img_mlp.{sortie}.echelle"],
              "t.comfy_quant": torch.tensor(list(b"{}"), dtype=torch.uint8)}
        deq = moteur._dequantiser_nvfp4(dh)["t.weight"]
        assert torch.equal(deq, ref[decoupe]), f"moitié {sortie} != fusionné"


def test_echelles_bloquees_roundtrip():
    """_echelles_bloquees puis inverse de to_blocked (formule de
    _dequantiser_nvfp4) -> égalité élément par élément. Sans GPU."""
    n, kc = 300, 6  # non multiples : padding 128x4 exercé des deux côtés
    s = 2.0 ** ((torch.arange(n)[:, None]
                 + 3 * torch.arange(kc)[None, :]) % 7 - 3)  # exact en fp8_e4m3
    s = s.float()
    b = moteur._echelles_bloquees(s)
    assert b.dtype == torch.float8_e4m3fn
    nb, nc = (n + 127) // 128, (kc + 3) // 4
    assert b.numel() == nb * 128 * nc * 4
    rec = (b.view(torch.float8_e4m3fn).float().flatten()
           .reshape(nb * nc, 32, 4, 4).transpose(1, 2)
           .reshape(nb, nc, 128, 4).permute(0, 2, 1, 3)
           .reshape(nb * 128, nc * 4)[:n, :kc])
    assert torch.equal(rec, s)


@pytest.mark.skipif(not os.path.isfile(_NVFP4_REAL),
                    reason="modele local qwen_image_2.1_nvfp4 absent")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU requis")
@pytest.mark.skipif(not moteur.sonder_quant()["fp4"], reason="fp4 natif requis")
def test_linearquant_fichier_reel_nvfp4():
    """Fige la sonde réelle (étape 5) : GEMM fp4 natif sur les vraies
    matrices du fichier nvfp4 (to_q + les deux moitiés du gate_up fusionné,
    R5) contre la déquantification F5 bf16 de la même matrice. Erreur
    relative end-to-end mesurée ~0.095 (plancher e2m1 inhérent à la
    quantification d'activation amax/6 par bloc, le GEMM natif est fidèle à
    ~0.003 ; cf. rapport tâche 4) ; tolérance calibrée à 0.12. Fige aussi
    la forme d'appel : format détecté nvfp4, chemin « natif »."""
    from safetensors import safe_open
    bases = ["transformer_blocks.0.attn.to_q",
             "transformer_blocks.0.img_mlp.gate_up"]
    suffixes = (".weight", ".weight_scale", ".weight_scale_2", ".comfy_quant")
    with safe_open(_NVFP4_REAL, framework="pt") as f:
        poids = {c: f.get_tensor(c) for b in bases for s in suffixes
                 if (c := b + s) in f.keys()}
    assert moteur.detecter_format_quant(poids) == "nvfp4"
    sonde = moteur.sonder_quant()
    assert moteur.chemin_quantification(
        "nvfp4", {"quantisation": "auto"}, sonde) == "natif"
    natifs, modules = moteur._vers_poids_natifs(poids, "nvfp4")
    assert modules == {"transformer_blocks.0.attn.to_q": "fp4",
                       "transformer_blocks.0.img_mlp.gate_layer": "fp4",
                       "transformer_blocks.0.img_mlp.proj": "fp4"}
    ref = moteur._dequantiser_nvfp4(dict(poids))  # copie : entrée mutée
    torch.manual_seed(0)
    for mod in sorted(modules):
        lq = moteur.LinearQuant("fp4")
        lq.verser(natifs[mod + ".poids"], natifs[mod + ".echelle"],
                  natifs[mod + ".echelle_bloc"])
        lq = lq.to("cuda")
        n, k = lq.poids.shape[0], lq.poids.shape[1] * 2
        if mod.endswith(("gate_layer", "proj")):
            cle_ref = "transformer_blocks.0.img_mlp.gate_up.weight"
            j = 0 if mod.endswith("gate_layer") else 1
        else:
            cle_ref, j = mod + ".weight", 0
        w_ref = ref[cle_ref].float()[j * n:(j + 1) * n].to("cuda")
        x = torch.randn(1024, k, device="cuda", dtype=torch.bfloat16)
        ref_out = x.float() @ w_ref.t()
        rel = ((lq(x).float() - ref_out).norm() / ref_out.norm()).item()
        assert rel <= 0.12, f"{mod} : erreur relative {rel:.4f} > 0.12"


# ------------------------------------------------- etape 12 : estimation de VRAM

def _reglages_vram(offload="cpu", fp8=True):
    return {"offload": offload, "encodeur_fp8_natif": fp8, "vram_max": 0.92}


def test_estimation_vram_pic_poids_selon_offload():
    # Petites dimensions (~0,001 Mpx) : l'estimation se reduit au pic de
    # poids. RECHERCHE §11.2 : « aucun » = somme de tous les poids ;
    # sinon = plus gros composant SEUL en VRAM.
    e_aucun_bf16 = moteur.estimation_vram_gib(32, 32, _reglages_vram("aucun", fp8=False))
    e_aucun_fp8 = moteur.estimation_vram_gib(32, 32, _reglages_vram("aucun"))
    e_cpu_bf16 = moteur.estimation_vram_gib(32, 32, _reglages_vram("cpu", fp8=False))
    e_cpu_fp8 = moteur.estimation_vram_gib(32, 32, _reglages_vram("cpu"))
    assert 30.80 < e_aucun_bf16 < 30.86   # 13,25 + 16,31 + 1,26
    assert 22.65 < e_aucun_fp8 < 22.70    # 13,25 + 8,16 + 1,26
    assert 16.30 < e_cpu_bf16 < 16.35     # encodeur seul (plus gros composant)
    assert 13.24 < e_cpu_fp8 < 13.29      # fp8 natif : le transformer devient le plus gros
    assert moteur.estimation_vram_gib(32, 32, _reglages_vram("sequentiel")) == e_cpu_fp8


def test_estimation_vram_monotone_et_depassement_2048():
    budget = 32 * 0.92  # carte 32 Gio, vram_max 0,92 (RECHERCHE §11.2)
    est_petite = moteur.estimation_vram_gib(1024, 1024, _reglages_vram())
    est_grande = moteur.estimation_vram_gib(2048, 2048, _reglages_vram())
    assert est_grande > est_petite
    assert est_petite < budget < est_grande  # ~23,6 < 29,4 < ~45,7


def test_resolution_suggeree_plus_grande_qui_tient():
    budget = 32 * 0.92
    # 1:1 (2048x2048), « cpu » bf16 : la plus grande resolution strictement
    # inferieure qui tient est 4:3 (1024) = 1200x896 (est. ~23,8 <= 29,4).
    sug = moteur.resolution_suggeree(2048, 2048, _reglages_vram(fp8=False), budget)
    assert sug == "4:3 (1024)"
    # Budget trop serre : rien ne tient.
    assert moteur.resolution_suggeree(2048, 2048, _reglages_vram(fp8=False), 16.0) is None


def test_avertissement_vram(monkeypatch):
    import torch
    from types import SimpleNamespace
    r = dict(_reglages_vram(fp8=False), largeur=2048, hauteur=2048)
    # Sans CUDA (machine de test) : pas d'alerte, la generation suit son cours.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert moteur.avertissement_vram(r) is None

    def _gpu(gib):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda *a, **k: SimpleNamespace(total_memory=gib * 1024 ** 3))

    # Carte 32 Gio, 2048x2048 « cpu » bf16 : depassement, resolution proposee.
    _gpu(32)
    verdict = moteur.avertissement_vram(r)
    assert verdict is not None
    message, sug = verdict
    assert sug == "4:3 (1024)"
    assert "2048" in message
    # Memes reglages, 1024x1024 : dans le budget -> pas d'alerte.
    assert moteur.avertissement_vram(
        dict(r, largeur=1024, hauteur=1024)) is None


# --------------------------------------- Etape 13 : apercu intermediaire

def test_apercu_etape_tous_n_pas_et_heun():
    """« Tous les N pas » : un apercu par frontiere logique (logique =
    i * steps // total), jamais a la logique 0 (bruit pur), deduplique sous
    Heun (2N-1 iterations pour N steps), et inoffensif quand N = 0."""
    from types import SimpleNamespace
    from PIL import Image

    recu = []
    m = moteur.Moteur({})
    pipe = FakePipeline()
    # postprocess reelle -> PIL : le moteur appelle img.thumbnail() dessus.
    pipe.image_processor = SimpleNamespace(
        postprocess=lambda image, output_type: [Image.new("RGB", (32, 32))])
    m._pipe = pipe
    # Latents paquets (B, L, C) : L = h*w avec h = w = 2*(64//32) = 4,
    # C = z_dim (broadcast de latents_mean/std dans _decoder_latents).
    latents = torch.zeros(1, 16, 16)

    # Euler : FauxScheduler n'a pas d'attribut timesteps -> total = steps.
    cb = m._callback_pas(10, None, None, on_apercu=recu.append,
                         apercu_n=5, hauteur=64, largeur=64)
    for i in range(10):
        cb(pipe, i, 0, {"latents": latents})
    assert len(recu) == 1  # seule la logique 5 declenche (0 = bruit pur)
    assert recu[0].size == (32, 32)  # thumbnail ne grossit jamais

    # Heun : 2N-1 = 19 iterations pour N = 10 ; la logique 5 est atteinte
    # aux i = 10 et 11 -> la dedup ne doit envoyer qu'un seul apercu.
    recu2 = []
    pipe.scheduler.timesteps = [0] * 19  # attribut d'instance sur FauxScheduler
    cb2 = m._callback_pas(10, None, None, on_apercu=recu2.append,
                          apercu_n=5, hauteur=64, largeur=64)
    for i in range(19):
        cb2(pipe, i, 0, {"latents": latents})
    assert len(recu2) == 1

    # Off (N = 0) : aucun apercu, meme avec des latents presents.
    recu3 = []
    cb3 = m._callback_pas(10, None, None, on_apercu=recu3.append,
                          apercu_n=0, hauteur=64, largeur=64)
    for i in range(10):
        cb3(pipe, i, 0, {"latents": latents})
    assert recu3 == []

# ------------------------- Etape 14 : generation conditionnee par reference

def test_taille_sortie_reference_arrondi_au_multiple_de_32():
    """Format de la DERNIERE reference, arrondi inferieur au multiple de 32
    (pipeline installe :640-642, vae_scale_factor=16), plancher a 32 px."""
    from PIL import Image
    assert moteur.taille_sortie_reference(
        [Image.new("RGB", (100, 70)), Image.new("RGB", (65, 50))]) == (64, 32)
    assert moteur.taille_sortie_reference(
        [Image.new("RGB", (1024, 1024))]) == (1024, 1024)
    assert moteur.taille_sortie_reference([Image.new("RGB", (10, 5))]) == (32, 32)


def test_generer_avec_images_reference():
    """images_ref : envoyees au pipeline en `image=` ; height/width explicites
    = derniere reference arrondie a 32 (y compris par image en mode
    seed_par_image) ; sans reference, aucune cle `image` (avant d'origine)."""
    from PIL import Image
    m = moteur.Moteur({})
    pipe = FakePipeline()
    m._pipe = pipe
    refs = [Image.new("RGB", (100, 70)), Image.new("RGB", (65, 50))]

    m.generer("instruction", "", 512, 512, 4, 1.0, 42, 1, images_ref=refs)
    kw = pipe.derniers_kwargs
    assert kw["prompt"] == "instruction"
    assert kw["image"] == refs
    assert kw["height"] == 32 and kw["width"] == 64  # 65->64, 50->32

    # seed_par_image : un appel par image, chacun avec les memes references.
    m.generer("instruction", "", 512, 512, 2, 1.0, 7, 2,
              seed_par_image=True, images_ref=refs)
    assert len(pipe.appels) == 3
    assert all(a["image"] == refs and a["height"] == 32 for a in pipe.appels[1:])

    # Sans reference : pas de cle `image` (regression du chemin d'origine).
    m.generer("chat", "", 64, 64, 1, 1.0, 1, 1)
    assert "image" not in pipe.derniers_kwargs
