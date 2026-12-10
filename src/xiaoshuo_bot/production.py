"""Single entry point for building the chapter-production engine.

Every production path (CLI ``run``/``resume``, the server matrix scheduler, pilot and
repair) builds its engine here, so the story-fact gate is always on: there is no switch to
turn it off. When the project has a ``blueprint.yaml`` it is loaded too.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from .blueprint import BookBlueprint, load_blueprint
from .engine import NovelGenerationEngine
from .llm.base import LLMProvider
from .llm.router import RoleModelRouter
from .models import NovelProject
from .story_facts import FactExtractor

logger = logging.getLogger(__name__)

FACT_EXTRACTOR_ROLE = "planner"


class ProductionEngineConfigError(ValueError):
    """Raised when a production engine cannot be wired with its mandatory gates."""


def build_fact_extractor(provider: LLMProvider | RoleModelRouter) -> FactExtractor:
    """Fact extractor on the strong planner model (router) or the single configured provider."""
    if isinstance(provider, RoleModelRouter):
        if not provider.has_role(FACT_EXTRACTOR_ROLE):
            raise ProductionEngineConfigError(
                f"RoleModelRouter has no '{FACT_EXTRACTOR_ROLE}' role; the story-fact extractor "
                "needs the strong planner model. Configure the planner role before producing chapters."
            )
        return FactExtractor(
            provider.as_provider(FACT_EXTRACTOR_ROLE),
            model_label=provider.get_active_model(FACT_EXTRACTOR_ROLE),
        )
    if not callable(getattr(provider, "generate", None)):
        raise ProductionEngineConfigError(
            f"provider must implement generate(LLMRequest), got {type(provider).__name__}."
        )
    model_label = str(getattr(provider, "model", "") or "")
    logger.warning(
        "Single-provider production: story-fact extractor uses the writer's provider (%s).",
        model_label or type(provider).__name__,
    )
    return FactExtractor(provider, model_label=model_label)


def build_production_engine(
    project: NovelProject,
    provider: LLMProvider | RoleModelRouter,
    output_dir: str | Path,
    *,
    project_dir: Optional[str | Path] = None,
    blueprint: Optional[BookBlueprint] = None,
    **engine_kwargs: Any,
) -> NovelGenerationEngine:
    if "fact_extractor" in engine_kwargs:
        raise ProductionEngineConfigError(
            "build_production_engine always wires the story-fact extractor; do not pass fact_extractor."
        )
    resolved_blueprint = blueprint
    if resolved_blueprint is None and project_dir is not None:
        bp_path = Path(project_dir) / "blueprint.yaml"
        if bp_path.is_file():
            resolved_blueprint = load_blueprint(bp_path)
    return NovelGenerationEngine(
        project=project,
        provider=provider,
        output_dir=output_dir,
        blueprint=resolved_blueprint,
        fact_extractor=build_fact_extractor(provider),
        **engine_kwargs,
    )
