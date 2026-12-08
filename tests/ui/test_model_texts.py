import json
from importlib import resources

from gotha.ui.model_texts import _TEXTS


def test_every_manifest_text_is_listed_for_translation():
    manifest = json.loads(resources.files("gotha").joinpath("models/manifest.json").read_text(encoding="utf-8"))
    texts = {model[key] for model in manifest["models"] for key in ("description", "training_data_note")}
    assert texts == set(_TEXTS)
