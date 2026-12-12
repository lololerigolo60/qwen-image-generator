# Doublures legeres pour les tests sans GPU (PLAN_AGENT.md §0 : aucune
# generation reelle ni telechargement pendant le dev). torch est utilisé
# depuis l'étape 10 : le pipeline rend des latents paquetés (vrais tenseurs)
# que le moteur décode à part (RECHERCHE §9.2).
from types import SimpleNamespace

import pytest
import torch
import tkinter.font

# Correctif banc (constate avec faulthandler le 12/12/2026) : Font.__del__
# appelle Tcl (« font delete ») depuis le thread qui declenche le GC. Les
# tests creent et detruisent des racines Tk (test_comparateur) ; une Font
# fuitlee peut alors etre collectee PLUS TARD, dans le thread d'un serveur
# HTTP de test, ou l'appel Tcl bloque plusieurs secondes : une requête
# loopback triviale passait au-dela de son timeout (test_llm_local).
# Supprimer des polices n'apporte rien a un test : on neutralise __del__.
tkinter.font.Font.__del__ = lambda self: None


class FakeResultat:
    """Ressemble un objet de retour de pipeline (attribut .images : images
    PIL, ou latents paquetés avec output_type="latent")."""

    def __init__(self, images):
        self.images = images


class FauxVAEComplet:
    """Dubl de VAE COMPLET (étape 10) : decode est identité (rend son
    entrée, 5D à T=1) ; dtype/config reproduisent les attributs lus par
    moteur._decoder_latents (RECHERCHE §9.2). z_dim=16 assorti aux latents
    construits par FakePipeline."""
    use_tiling = False
    dtype = torch.float32

    def __init__(self):
        self.decode_attempts = 0  # trace les appels de decode()
        self.config = SimpleNamespace(z_dim=16,
                                      latents_mean=[0.0] * 16,
                                      latents_std=[1.0] * 16)

    @property
    def tiling(self):
        return self.use_tiling

    def enable_tiling(self, *args):
        self.use_tiling = True

    def decode(self, latents, return_dict=False):
        self.decode_attempts += 1
        return [latents]


class FauxScheduler:
    """Scheduler minimal : n'expose que `.config`, ce que tout lit dans
    moteur._construire_scheduler. Le VRAI pipeline a toujours un scheduler
    (composant requis), donc le doubl en a un par defaut."""
    config = {"num_train_timesteps": 1000, "shift": 3.0,
              "use_dynamic_shifting": True}


class _Defaut:
    """Marqueur d'argument : vae ABSENT -> FauxVAEComplet par defaut (etape
    10, le decodage separe a besoin d'un VAE) ; vae=None EXPLICITE =
    « le pipeline revient sans VAE », scénario du garde-fou D4."""


class FakePipeline:
    """Doubl leger de QwenImage21Pipeline pour les tests unitaires.

    Simule la boucle de steps : rappelle `callback_on_step_end(pipe, i, t, {})`
    pour chaque step, comme le fait le vrai pipeline. Enregistre les kwargs
    du dernier appel (`derniers_kwargs`) pour les assertions de test.
    """

    def __init__(self, vae=_Defaut(), scheduler=None):
        self.vae = FauxVAEComplet() if isinstance(vae, _Defaut) else vae
        self.scheduler = scheduler if scheduler is not None else FauxScheduler()
        # Attributs lus par moteur._decoder_latents (pipeline installe 0.43.0).
        self.vae_scale_factor = 16
        self.image_processor = SimpleNamespace(postprocess=self._postprocess)
        self.device = "cpu"
        self.derniers_kwargs = None
        self.derniers_to = None  # trace les arguments de to() (revue finale)
        self.offload_applique = False
        self.vae_au_moment_offload = None
        self.appels = []  # T2.3 : kwargs de TOUS les appels (pas seulement le dernier)
        self.progress_bar_config = None  # trace set_progress_bar_config() (tqdm console)

    def set_progress_bar_config(self, **kwargs):
        # Le vrai pipeline (DiffusionPipeline) a cette methode : le doubl la
        # trace pour verifier que charger() desactive le tqdm console.
        self.progress_bar_config = kwargs

    # Offload : no-op traque (l'etat du VAE au moment de l'offload est exige
    # par T0.3 : le VAE doit etre pose AVANT enable_model_cpu_offload).
    def enable_model_cpu_offload(self):
        self.offload_applique = True
        self.vae_au_moment_offload = self.vae

    def enable_sequential_cpu_offload(self):
        self.offload_applique = True

    def to(self, *args, **kwargs):
        self.derniers_to = args
        return self

    def __call__(self, **kwargs):
        self.derniers_kwargs = kwargs
        self.appels.append(kwargs)
        steps = int(kwargs.get("num_inference_steps", 1))
        nb = int(kwargs.get("num_images_per_prompt", 1))
        cb = kwargs.get("callback_on_step_end")
        # Le vrai pipeline appelle set_timesteps(...) AVANT la boucle : le
        # doubl doit faire pareil, sinon scheduler.timesteps garde la valeur
        # perimee du constructeur (moteur._callback_pas lit sa longueur comme
        # total de progression). mu : requis si decalage dynamique actif,
        # ignore sinon. FauxScheduler n'a pas set_timesteps -> saute.
        set_ts = getattr(self.scheduler, "set_timesteps", None)
        if set_ts is not None:
            set_ts(steps, mu=1.3)
        for i in range(steps):
            if cb is not None:
                cb(self, i, 999 - i, {})
        # Etape 10 : le pipeline est appelé en output_type="latent" et rend
        # des latents paquetés (aplatissement spatial plat, _pack_latents
        # installe :416-418) ; les dimensions spatiales suivent la formule
        # de _unpack_latents (:421-426) pour que le moteur puisse les
        # remélanger. Le batch reste num_images_per_prompt PAR APPEL (T2.3).
        hauteur = int(kwargs.get("height") or 64)
        largeur = int(kwargs.get("width") or 64)
        h = 2 * (hauteur // (self.vae_scale_factor * 2))
        w = 2 * (largeur // (self.vae_scale_factor * 2))
        return FakeResultat(torch.zeros(nb, h * w, 16))

    def _postprocess(self, image, output_type):
        # Le vrai image_processor convertit le tenseur décodé en PIL ; le
        # doubl rend un marqueur par image du batch (shape[0]).
        return ["image-%d" % j for j in range(image.shape[0])]


@pytest.fixture
def fake_pipeline():
    """Fabrique de FakePipeline (les tests instancient avec vae=None etc.)."""
    return FakePipeline