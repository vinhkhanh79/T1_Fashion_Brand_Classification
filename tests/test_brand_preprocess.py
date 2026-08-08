from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import app as app_module


def test_preprocess_brand_image_returns_expected_shape():
    image = Image.new("RGB", (64, 64), color=(255, 0, 0))

    processed = app_module.preprocess_brand_image(image)

    assert processed.mode == "RGB"
    assert processed.size == (224, 224)
