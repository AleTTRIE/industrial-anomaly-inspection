import pytest
from PIL import Image

from inspection.config import DATA_ROOT, MODEL_PATH

DEFAULT_IMAGE = DATA_ROOT / "screw" / "test" / "good" / "000.png"

if not MODEL_PATH.exists():
    pytest.skip(
        f"ONNX model not found at {MODEL_PATH}, skipping inference tests.", allow_module_level=True
    )
elif not DEFAULT_IMAGE.exists():
    pytest.skip(
        f"Test image not found at {DEFAULT_IMAGE}, skipping inference tests.",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def model():
    from inspection.inference import AnomalyModel

    return AnomalyModel(MODEL_PATH)


def test_predict_on_a_good_screw(model):
    image = Image.open(DEFAULT_IMAGE)
    score, anomaly_map = model.predict(image)
    assert isinstance(score, float)
    # Why we approximate:
    #       the ONNX model is deterministic when using the same engine and the same number of
    #       threads so the score may vary slightly between runs if those change.
    # Why 1e-3 and not 1e-6:
    #       the calculation noise is in the order of 1e-5, so the tolerance should be above that
    #       otherwise the test will fail without bug.
    #       This test should be able to catch the uint8 resizing bug and the anti-aliasing bug as
    #       they would introduce significant differences in the output
    #       (+2.2 and +8.6 on the score, séance 7).
    assert score == pytest.approx(28.590092, abs=1e-3)
    assert anomaly_map.shape == (256, 256)


def test_predict_rgb_image(model):
    image = Image.open(DEFAULT_IMAGE).convert("RGB")  # Convert to RGB
    score, anomaly_map = model.predict(image)
    assert isinstance(score, float)
    assert score == pytest.approx(28.590092, abs=1e-3)
    assert anomaly_map.shape == (256, 256)
