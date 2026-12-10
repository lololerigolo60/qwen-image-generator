# Smoke test : prouve que l'outillage pytest + doublure fonctionnent.
from tests.conftest import FakePipeline


def test_fake_pipeline_simule_les_steps():
    pipe = FakePipeline()
    etapes = []
    resultat = pipe(
        num_inference_steps=3,
        num_images_per_prompt=1,
        callback_on_step_end=lambda p, i, t, kw: etapes.append(i) or {},
    )
    assert etapes == [0, 1, 2]
    # Comme le vrai pipeline : num_images_per_prompt images PAR APPEL (T2.3).
    assert len(resultat.images) == 1