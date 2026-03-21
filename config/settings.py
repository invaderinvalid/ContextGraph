import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    model_name: str = "stepfun/step-3.5-flash:free"

    # Ingestion
    min_heading_font_ratio: float = 1.15
    max_paragraph_chars: int = 2000

    # Query pipeline
    tiny_index_max_chars: int = 3500
    traversal_max_hops: int = 2
    traversal_max_nodes: int = 50
    context_target_chars: int = 60_000
    context_hard_limit_chars: int = 220_000

    # Scoring weights
    keyword_overlap_weight: float = 0.4
    entity_overlap_weight: float = 0.35
    structural_proximity_weight: float = 0.25

    # Semantic edge thresholds
    keyword_link_threshold: float = 0.15
    entity_link_min_shared: int = 2

    # Summary generation
    summary_max_input_chars: int = 4000
    summary_concurrency: int = 15
    summary_model_name: str = ""  # empty = use model_name

    # Scaledown (optional context compression)
    scaledown_api_key: str = ""
    scaledown_base_url: str = "https://api.scaledown.xyz/compress/raw/"
    scaledown_rate: str = "auto"


def load_settings() -> Settings:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    return Settings(
        openrouter_api_key=api_key,
        openrouter_base_url=os.environ.get(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),
        model_name=os.environ.get("MODEL_NAME", "stepfun/step-3.5-flash:free"),
        context_target_chars=int(os.environ.get("CONTEXT_TARGET_CHARS", 60_000)),
        context_hard_limit_chars=int(
            os.environ.get("CONTEXT_HARD_LIMIT_CHARS", 220_000)
        ),
        scaledown_api_key=os.environ.get("SCALEDOWN_API_KEY", ""),
        scaledown_rate=os.environ.get("SCALEDOWN_RATE", "auto"),
        summary_model_name=os.environ.get("SUMMARY_MODEL_NAME", ""),
    )
