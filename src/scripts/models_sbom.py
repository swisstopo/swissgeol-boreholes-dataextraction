"""Write src/app/models.cdx.json, the CycloneDX list of the Hugging Face models the image is built with.

    python src/scripts/models_sbom.py

Run it after changing a commit in src/app/model_revisions.py. Each model is listed with its repository and commit
(pkg:huggingface purl), its licence and the SHA-256 of every file the commit holds. Hugging Face gives the SHA-256 of
large (LFS) files; the small files are downloaded and hashed. The hashes describe the files as published at that
commit; prepare_models.py splits them into a shared backbone and per-model heads when the image is built.

SBOM tools that read SBOM files inside an image (syft, used by ``docker build --sbom=true``) then list these models
too.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model_revisions import MODELS  # noqa: E402

HUB = "https://huggingface.co"
OUT = Path(__file__).resolve().parents[1] / "app" / "models.cdx.json"
COMMIT = re.compile(r"^[0-9a-f]{40}$")
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
# Hugging Face writes licences in lower case; CycloneDX accepts only the SPDX spelling as an id.
SPDX = {"apache-2.0": "Apache-2.0", "mit": "MIT", "cc-by-4.0": "CC-BY-4.0", "cc-by-sa-4.0": "CC-BY-SA-4.0"}


def _file_sha256(client: httpx.Client, repo: str, commit: str, name: str) -> str:
    digest = hashlib.sha256()
    with client.stream("GET", f"{HUB}/{repo}/resolve/{commit}/{name}") as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            digest.update(chunk)
    return digest.hexdigest()


def _component(client: httpx.Client, repo: str, commit: str) -> dict:
    """The model at ``commit``, with every file of the commit and its SHA-256."""
    if not (REPO.match(repo) and COMMIT.match(commit)):
        sys.exit(f"{repo}@{commit}: expected org/name and a full 40-character commit hash")
    response = client.get(f"{HUB}/api/models/{repo}/revision/{commit}", params={"blobs": "true"})
    response.raise_for_status()
    info = response.json()
    if info.get("sha") != commit:
        sys.exit(f"{repo}@{commit}: Hugging Face answered with commit {info.get('sha')}")
    files = []
    for sibling in sorted(info.get("siblings", []), key=lambda s: s["rfilename"]):
        name = sibling["rfilename"]
        sha256 = (sibling.get("lfs") or {}).get("sha256") or _file_sha256(client, repo, commit, name)
        if not SHA256.match(sha256):
            sys.exit(f"{repo}@{commit}: no SHA-256 for {name}")
        files.append({"type": "file", "name": name, "hashes": [{"alg": "SHA-256", "content": sha256}]})
    purl = f"pkg:huggingface/{repo}@{commit}"
    component = {
        "type": "machine-learning-model",
        "bom-ref": purl,
        "name": repo,
        "version": commit,
        "purl": purl,
        "externalReferences": [{"type": "distribution", "url": f"{HUB}/{repo}/tree/{commit}"}],
        "components": files,
    }
    licence = (info.get("cardData") or {}).get("license")
    if isinstance(licence, str) and licence:
        spdx = SPDX.get(licence.lower())
        component["licenses"] = [{"license": {"id": spdx} if spdx else {"name": licence}}]
    return component


def main() -> None:
    """Write the SBOM for the models in MODELS."""
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        components = [_component(client, repo, commit) for repo, commit, _ in sorted(MODELS)]
    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "metadata": {
            "tools": {
                "components": [{"type": "application", "name": "swissgeol-boreholes-dataextraction models_sbom.py"}]
            }
        },
        "components": components,
    }
    OUT.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(components)} models)")


if __name__ == "__main__":
    main()
