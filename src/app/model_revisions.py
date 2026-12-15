"""The Hugging Face models the image is built with, each pinned to a commit.

Kept apart from prepare_models.py so that the SBOM script and the tests can read the list without the deep-learning
dependencies.

To update a model, replace its commit with the new one (shown on the model's "Files and versions" page on Hugging
Face, or at https://huggingface.co/api/models/<id>/revision/main under "sha"), then regenerate models.cdx.json:

    python src/scripts/models_sbom.py
"""

from pathlib import Path

# HuggingFace model IDs, the commit each is downloaded at, and the output head directory.
# The backbone is extracted from the first entry and reused for all subsequent ones.
MODELS: list[tuple[str, str, Path]] = [
    (
        "swissgeol/accessory_components",
        "c8bea73b544a6edd334d22a0e53aa2ec04bd831e",
        Path("models/accessory_components_head"),
    ),
    (
        "swissgeol/alteration_degree_consolidated",
        "4007765c74100302e783943a32da6d182540ad1e",
        Path("models/alteration_degree_consolidated_head"),
    ),
    ("swissgeol/borehole_type", "a015e24bb4d15f25dbf4e6012a64494a3754e843", Path("models/borehole_type")),
    ("swissgeol/cementation", "3f177a556b5a6593a1e28ed6a8b422b3b3945b52", Path("models/cementation_head")),
    ("swissgeol/color", "def3fb7c6ee5936ae441aa6d49c11add42a2d8bd", Path("models/color_head")),
    ("swissgeol/debris", "93fa5f988dc9d8b909ac7875d837538ca00b4f6e", Path("models/debris_head")),
    ("swissgeol/en_main", "a155850b22f65efe29f16223ca44c35e661cfd41", Path("models/en_main_head")),
    ("swissgeol/en_secondary", "37d46e7ab7c91903890d212493adf2e0d10875c7", Path("models/en_secondary_head")),
    ("swissgeol/grain_angularity", "61bb5f5c90abef02772daac391d66174bbb3e5bd", Path("models/grain_angularity_head")),
    ("swissgeol/grain_shape", "31440b9bdc77b8697f9f321e574732e03d721324", Path("models/grain_shape_head")),
    ("swissgeol/lithology", "b1f2528b1559fe3351c445b7c72195c584baf071", Path("models/lithology_head")),
    (
        "swissgeol/mineral_components",
        "2ccbbd275c3b749b4d4deae6753db7b73cc83a7d",
        Path("models/mineral_components_head"),
    ),
    (
        "swissgeol/organic_components",
        "2e8effefb30ca009f21f414a9a1df1703ec3ddd9",
        Path("models/organic_components_head"),
    ),
    ("swissgeol/uscs", "01159ff8c9379ca4707e77827f20c729e93ff43a", Path("models/uscs_head")),
]
