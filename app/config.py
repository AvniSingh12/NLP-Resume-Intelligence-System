
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config():
    """Load and validate application settings from config/config.yaml."""

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    if not isinstance(settings, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")

    matching = settings.get("matching", {})
    limits = settings.get("limits", {})

    weight_keys = [
        "semantic_weight",
        "tfidf_weight",
        "keyword_weight",
        "skill_weight",
        "requirement_weight",
    ]

    weights = {}

    for key in weight_keys:
        value = matching.get(key)

        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"Invalid or missing matching weight: {key}")

        weights[key] = float(value)

    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError("Matching weights must add up to 1.0.")

    max_resume_chars = limits.get("max_resume_chars")
    max_jd_chars = limits.get("max_jd_chars")

    if not isinstance(max_resume_chars, int) or max_resume_chars <= 0:
        raise ValueError("max_resume_chars must be a positive integer.")

    if not isinstance(max_jd_chars, int) or max_jd_chars <= 0:
        raise ValueError("max_jd_chars must be a positive integer.")

    return settings
