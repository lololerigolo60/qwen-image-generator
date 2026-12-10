# Doublures legeres pour les tests sans GPU (PLAN_AGENT.md §0 : aucune
# generation reelle ni telechargement pendant le dev). Stdlib uniquement.
import pytest


class FakeResultat:
    """Ressemble un objet de retour de pipeline (attribut .images)."""

    def __init__(self, images):
        self.images = images


class FauxScheduler:
    """Scheduler minimal : n'expose que `.config`, ce que tout lit dans
    moteur._construire_scheduler. Le VRAI pipeline a toujours un scheduler
    (composant requis), donc le doubl en a un par defaut."""
    config = {"num_train_timesteps": 1000, "shift": 3.0,
              "use_dynamic_shifting": True}


class FakePipeline:
    """Doubl leger de QwenImage21Pipeline pour les tests unitaires.

    Simule la boucle de steps : rappelle `callback_on_step_end(pipe, i, t, {})`
    pour chaque step, comme le fait le vrai pipeline. Enregistre les kwargs
    du dernier appel (`derniers_kwargs`) pour les assertions de test.
    """

    def __init__(self, vae=None, scheduler=None):
        self.vae = vae
        self.scheduler = scheduler if scheduler is not None else FauxScheduler()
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
        # Le vrai pipeline rend num_images_per_prompt images PAR APPEL
        # (pas une image par step) : le doubl doit faire pareil (T2.3).
        return FakeResultat(["image-%d" % j for j in range(nb)])


@pytest.fixture
def fake_pipeline():
    """Fabrique de FakePipeline (les tests instancient avec vae=None etc.)."""
    return FakePipeline