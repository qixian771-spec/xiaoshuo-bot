"""Offline story-fact extraction for tests that drive the production engine with fake LLMs.

The production engine always runs the story-fact gate. Tests about other features (repair,
scheduler, model routing, usage ledgers) use fake providers that cannot answer a fact
extraction request, so they wrap their run in ``offline_facts()``: facts are then derived
from the outline itself (plan-consistent, no LLM call) while every fact gate still runs.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List
from unittest import mock

from xiaoshuo_bot.engine import NovelGenerationEngine
from xiaoshuo_bot.llm.base import LLMProvider, LLMRequest, LLMResponse
from xiaoshuo_bot.models import SceneOutline
from xiaoshuo_bot.story_facts import ChapterFacts, FactExtractor, parse_chapter_facts_payload


class _NeverCalled(LLMProvider):
    def generate(self, request: LLMRequest) -> LLMResponse:  # pragma: no cover - guarded
        raise AssertionError("offline fact extractor must not call an LLM")


OFFLINE_FACT_EXTRACTOR = FactExtractor(_NeverCalled(), model_label="offline-facts")


def offline_chapter_facts(engine: NovelGenerationEngine, scene: SceneOutline, text: str) -> ChapterFacts:
    status_by_id = {
        m.character_id: {"deceased": "dead", "missing": "missing"}.get(str(m.status or ""), "")
        for m in scene.character_mutations
    }
    characters: List[Dict[str, Any]] = []
    for cid, ch in engine.project.characters.items():
        prev = engine.fact_ledger.characters.get(ch.name)
        status = status_by_id.get(cid) or (prev.status if prev is not None else "free")
        characters.append(
            {
                "name": ch.name,
                "aliases": [],
                "status": status,
                "location": "",
                "acted": status in ("free", "injured") and cid in scene.active_characters,
                "status_change": "",
            }
        )
    items = []
    for am in scene.post_scene_asset_mutations:
        asset = engine.project.assets.get(am.asset_id)
        if asset is None or not am.holder:
            continue
        holder = engine.project.characters[am.holder].name if am.holder in engine.project.characters else am.holder
        prev_item = engine.fact_ledger.items.get(asset.name)
        giver = str(prev_item.get("holder", "")) if prev_item else asset.holder
        items.append(
            {"name": asset.name, "holder": holder, "transferred": True, "transfer_detail": f"按章纲由{giver}交到{holder}手里"}
        )
    from xiaoshuo_bot.ledger_audit import _classify_ledger_key

    owner_id = engine.project.meta.default_pov_character
    owner = engine.project.characters[owner_id].name if owner_id in engine.project.characters else owner_id
    money_events = []
    for lm in scene.ledger_mutations:
        if _classify_ledger_key(lm.ledger_key) != "cash" or not lm.delta:
            continue
        if lm.delta > 0:
            money_events.append({"payer": "外部", "payee": owner, "amount": lm.delta, "reason": lm.reason})
        else:
            money_events.append({"payer": owner, "payee": "外部", "amount": -lm.delta, "reason": lm.reason})
    day = scene.chapter
    payload = {
        "start_clock": {"day": day, "time": ""},
        "end_clock": {"day": day, "time": ""},
        "is_flashback": False,
        "end_location": scene.location_id,
        "characters": characters,
        "items": items,
        "money_events": money_events,
        "revealed_secrets": [],
        "addressed_hooks": [],
        "closed_hooks": [],
        "open_hooks": [],
        "conflicts": [],
        "summary": (text.strip().replace("\n", " ")[:120] or scene.internal_title),
        "missed_events": [],
    }
    facts = parse_chapter_facts_payload(payload, chapter=scene.chapter, context="offline-facts")
    facts.model = "offline-facts"
    return facts


@contextmanager
def offline_facts() -> Iterator[None]:
    """Every engine built inside (production builder or direct) runs the fact gate offline."""
    orig_init = NovelGenerationEngine.__init__

    def _init(self: NovelGenerationEngine, *args: Any, fact_extractor: Any = None, **kwargs: Any) -> None:
        orig_init(self, *args, fact_extractor=fact_extractor or OFFLINE_FACT_EXTRACTOR, **kwargs)

    def _extract(self: NovelGenerationEngine, scene: SceneOutline, text: str, *, attempt: int) -> ChapterFacts:
        return offline_chapter_facts(self, scene, text)

    with mock.patch.object(NovelGenerationEngine, "__init__", _init), mock.patch.object(
        NovelGenerationEngine, "_extract_chapter_facts", _extract
    ), mock.patch("xiaoshuo_bot.production.build_fact_extractor", return_value=OFFLINE_FACT_EXTRACTOR):
        yield


def with_offline_facts(fn: Any) -> Any:
    import functools

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with offline_facts():
            return fn(*args, **kwargs)

    return _wrapped


def seed_offline_fact_snapshots(project: Any, snapshots_dir: Any, texts_by_chapter: Dict[int, str]) -> None:
    """Write story_facts_0000..N snapshots for a hand-built output dir (fixture helper)."""
    from pathlib import Path
    from types import SimpleNamespace

    from xiaoshuo_bot.story_facts import StoryFactLedger, save_fact_snapshot

    snaps = Path(snapshots_dir)
    holder = SimpleNamespace(project=project, fact_ledger=StoryFactLedger())
    save_fact_snapshot(snaps, holder.fact_ledger, None)
    scene_map = {s.chapter: s for s in project.scenes}
    for ch in sorted(texts_by_chapter):
        facts = offline_chapter_facts(holder, scene_map[ch], texts_by_chapter[ch])  # type: ignore[arg-type]
        holder.fact_ledger = holder.fact_ledger.apply(facts)
        save_fact_snapshot(snaps, holder.fact_ledger, facts)
