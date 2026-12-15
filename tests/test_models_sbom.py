"""Check that models.cdx.json lists exactly the models and commits the image is built with."""

import json
import re
from pathlib import Path

from app.model_revisions import MODELS

SBOM = Path(__file__).resolve().parents[1] / "src" / "app" / "models.cdx.json"


def _components() -> list[dict]:
    return json.loads(SBOM.read_text(encoding="utf-8"))["components"]


def test_every_model_is_pinned_to_a_commit():
    """Each model is downloaded at a full commit hash, not a branch or tag that can move."""
    for repo, commit, _ in MODELS:
        assert re.fullmatch(r"[0-9a-f]{40}", commit), f"{repo}: {commit!r} is not a full commit hash"


def test_sbom_matches_the_pinned_commits():
    """models.cdx.json names the same models at the same commits; regenerate it with src/scripts/models_sbom.py."""
    pinned = {f"pkg:huggingface/{repo}@{commit}" for repo, commit, _ in MODELS}
    listed = {component["purl"] for component in _components()}
    assert listed == pinned


def test_sbom_gives_the_weights_hash():
    """Every model carries the SHA-256 of its weights file."""
    for component in _components():
        weights = [file for file in component["components"] if file["name"] == "model.safetensors"]
        assert len(weights) == 1, component["name"]
        assert re.fullmatch(r"[0-9a-f]{64}", weights[0]["hashes"][0]["content"])
