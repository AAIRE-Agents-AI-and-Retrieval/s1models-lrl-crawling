"""GlotLID v3 wrapper; same call as GlotWeb language_predict."""
import os
import re

from src.paths import data_path

# GlotLID v3 (not shipped). Env LRL_GLOTLID_MODEL, else <data root>/models/model_v3.bin (src.paths).
DEFAULT_MODEL_PATH = os.environ.get("LRL_GLOTLID_MODEL") or data_path("models", "model_v3.bin")
_LABEL_RE = re.compile(r"__label__(.+)")


def load_model(path: str = DEFAULT_MODEL_PATH):
    import fasttext
    return fasttext.load_model(path)


def predict(model, text):
    """Return (label, prob) top-1, or (None, None) if text is None."""
    if text is None:
        return None, None
    labels, probs = model.predict(text.replace("\n", ""))
    m = _LABEL_RE.match(labels[0])
    return (m.group(1) if m else labels[0]), float(probs[0])
