from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from test_audit_engine_e1e2 import (  # noqa: E402
    GOOD_TEXT,
    _PassChecker,
    _ScriptedProvider,
    _project,
    _scene,
    _text,
)
from xiaoshuo_bot.engine import NovelGenerationEngine, ProductionGateFailure  # noqa: E402
from xiaoshuo_bot.llm.base import LLMRequest, LLMResponse  # noqa: E402
from xiaoshuo_bot.models import AssetMutation, CharacterAnchor, CharacterMutation  # noqa: E402
from xiaoshuo_bot.story_facts import (  # noqa: E402
    FactExtractionError,
    FactExtractor,
    FactLedgerError,
    StoryFactLedger,
    check_facts_against_plan,
    fact_snapshot_path,
    load_fact_snapshot,
    parse_chapter_facts_payload,
)


def facts_payload(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "start_clock": {"day": 1, "time": "18:00"},
        "end_clock": {"day": 1, "time": "19:30"},
        "is_flashback": False,
        "end_location": "老街",
        "characters": [
            {"name": "陈屿", "status": "free", "location": "老街", "acted": True, "status_change": ""}
        ],
        "items": [
            {"name": "玄铁令牌", "holder": "陈屿", "transferred": False, "transfer_detail": ""}
        ],
        "money_events": [],
        "revealed_secrets": [],
        "addressed_hooks": [],
        "open_hooks": [{"key": "敲门人", "content": "门外有人敲门", "urgent": True}],
        "conflicts": [],
        "summary": "陈屿在老街摸到铜铃，推门走进雨里。",
    }
    base.update(overrides)
    return base


def _facts_json(**overrides: Any) -> Callable[[LLMRequest], LLMResponse]:
    content = json.dumps(facts_payload(**overrides), ensure_ascii=False)
    return lambda req: LLMResponse(request_id=req.request_id, content=content, model="judge-fake", provider="fake")


class TestParseAndLedger(unittest.TestCase):
    def test_parse_valid_payload(self) -> None:
        facts = parse_chapter_facts_payload(facts_payload(), chapter=1, context="t")
        self.assertEqual(facts.end_clock.time, "19:30")
        self.assertEqual(facts.character("陈屿").status, "free")
        self.assertEqual(facts.open_hooks[0].key, "敲门人")

    def test_parse_rejects_bad_status_and_clock(self) -> None:
        bad_status = facts_payload(
            characters=[{"name": "陈屿", "status": "arrested", "location": "", "acted": True, "status_change": ""}]
        )
        with self.assertRaises(FactExtractionError):
            parse_chapter_facts_payload(bad_status, chapter=1, context="t")
        with self.assertRaises(FactExtractionError):
            parse_chapter_facts_payload(
                facts_payload(end_clock={"day": 1, "time": "7pm"}), chapter=1, context="t"
            )
        with self.assertRaises(FactExtractionError):
            parse_chapter_facts_payload(
                facts_payload(end_clock={"day": 1, "time": "17:00"}), chapter=1, context="t"
            )
        missing = facts_payload()
        del missing["summary"]
        with self.assertRaises(FactExtractionError):
            parse_chapter_facts_payload(missing, chapter=1, context="t")

    def test_ledger_apply_tracks_state_secrets_hooks(self) -> None:
        f1 = parse_chapter_facts_payload(
            facts_payload(
                characters=[
                    {"name": "陈屿", "status": "free", "location": "老街", "acted": True, "status_change": ""},
                    {"name": "潘怀安", "status": "detained", "location": "警车", "acted": True, "status_change": "被铐上警车"},
                ],
                revealed_secrets=[{"key": "潘的身份", "content": "潘怀安是通缉犯", "first_time": True}],
            ),
            chapter=1,
            context="t",
        )
        ledger = StoryFactLedger().apply(f1)
        self.assertEqual(ledger.characters["潘怀安"].status, "detained")
        self.assertEqual(ledger.characters["潘怀安"].since_chapter, 1)
        self.assertIn("潘的身份", ledger.revealed_secrets)
        self.assertIn("敲门人", ledger.open_hooks)

        f2 = parse_chapter_facts_payload(
            facts_payload(
                start_clock={"day": 2, "time": "08:00"},
                end_clock={"day": 2, "time": "09:00"},
                addressed_hooks=["敲门人"],
                open_hooks=[],
                summary="第二天早上。",
            ),
            chapter=2,
            context="t",
        )
        ledger2 = ledger.apply(f2)
        self.assertNotIn("敲门人", ledger2.open_hooks)
        self.assertEqual(ledger2.characters["潘怀安"].status, "detained")  # not re-stated -> unchanged
        self.assertEqual(ledger2.clock.day, 2)
        text = ledger2.format_for_prompt()
        self.assertIn("潘怀安：在押/被控制", text)
        self.assertIn("严禁当成新发现再揭一次", text)
        # The original ledger is untouched.
        self.assertIn("敲门人", ledger.open_hooks)

        roundtrip = StoryFactLedger.from_dict(json.loads(json.dumps(ledger2.to_dict(), ensure_ascii=False)))
        self.assertEqual(roundtrip.to_dict(), ledger2.to_dict())

    def test_ledger_rejects_out_of_sequence_chapter(self) -> None:
        f3 = parse_chapter_facts_payload(facts_payload(), chapter=3, context="t")
        with self.assertRaises(FactLedgerError):
            StoryFactLedger().apply(f3)


class TestExtractor(unittest.TestCase):
    def test_contract_retry_then_success(self) -> None:
        provider = _ScriptedProvider([_text("不是JSON"), _facts_json()])
        facts = FactExtractor(provider).extract(
            chapter=1, chapter_text=GOOD_TEXT, ledger=StoryFactLedger(), known_characters=["陈屿"], known_items=[]
        )
        self.assertEqual(facts.model, "judge-fake")
        self.assertEqual(len(provider.requests), 2)
        self.assertIn("上一次输出不合格", provider.requests[1].user_prompt)
        self.assertEqual(provider.requests[0].purpose, "facts")

    def test_contract_failure_raises_no_fallback(self) -> None:
        provider = _ScriptedProvider([_text("{}"), _text("{}")])
        with self.assertRaises(FactExtractionError):
            FactExtractor(provider).extract(
                chapter=1, chapter_text=GOOD_TEXT, ledger=StoryFactLedger(), known_characters=[], known_items=[]
            )
        self.assertEqual(len(provider.requests), 2)

    def test_prompt_carries_established_facts(self) -> None:
        ledger = StoryFactLedger().apply(
            parse_chapter_facts_payload(
                facts_payload(revealed_secrets=[{"key": "潘的身份", "content": "潘怀安是通缉犯", "first_time": True}]),
                chapter=1,
                context="t",
            )
        )
        provider = _ScriptedProvider([_facts_json()])
        FactExtractor(provider).extract(
            chapter=2, chapter_text=GOOD_TEXT, ledger=ledger, known_characters=["陈屿"], known_items=["玄铁令牌"]
        )
        prompt = provider.requests[0].user_prompt
        self.assertIn("[潘的身份]", prompt)
        self.assertIn("玄铁令牌", prompt)
        self.assertIn(GOOD_TEXT, prompt)


class TestPlanAlignment(unittest.TestCase):
    def test_dead_in_outline_must_be_dead_in_prose(self) -> None:
        villain = CharacterAnchor(id="villain", name="潘怀安", role="反派", personality="-", speech_style="-")
        scene = _scene(1, active=["hero", "villain"])
        scene.character_mutations = [CharacterMutation(character_id="villain", status="deceased")]
        proj = _project(scenes=[scene], extra_characters={"villain": villain})
        facts = parse_chapter_facts_payload(
            facts_payload(
                characters=[
                    {"name": "陈屿", "status": "free", "location": "", "acted": True, "status_change": ""},
                    {"name": "潘怀安", "status": "detained", "location": "", "acted": True, "status_change": ""},
                ]
            ),
            chapter=1,
            context="t",
        )
        ids = [v.rule_id for v in check_facts_against_plan(facts, scene, proj)]
        self.assertEqual(ids, ["FACT_PLAN_CHAR_STATUS"])

    def test_pov_absent_and_item_holder(self) -> None:
        scene = _scene(1)
        scene.post_scene_asset_mutations = [AssetMutation(asset_id="token", holder="hero")]
        proj = _project(scenes=[scene])
        facts = parse_chapter_facts_payload(
            facts_payload(
                characters=[{"name": "路人", "status": "free", "location": "", "acted": True, "status_change": ""}],
                items=[{"name": "玄铁令牌", "holder": "路人", "transferred": True, "transfer_detail": "被抢"}],
            ),
            chapter=1,
            context="t",
        )
        ids = sorted(v.rule_id for v in check_facts_against_plan(facts, scene, proj))
        self.assertEqual(ids, ["FACT_PLAN_ITEM_HOLDER", "FACT_PLAN_POV_ABSENT"])


class TestEngineFactGate(unittest.TestCase):
    def test_fact_gate_rejects_then_locks_with_ledger_snapshot(self) -> None:
        proj = _project(scenes=[_scene(1), _scene(2)], max_rewrite_retries=1)
        writer = _ScriptedProvider([_text(GOOD_TEXT)])
        no_pov = [{"name": "路人", "status": "free", "location": "", "acted": True, "status_change": ""}]
        fact_provider = _ScriptedProvider([_facts_json(characters=no_pov), _facts_json()])
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            )
            engine.run(target_chapters=[1])
            out = Path(tmp)
            self.assertEqual(len(writer.requests), 2)
            self.assertEqual(writer.requests[1].purpose, "rewrite")
            self.assertIn("FACT_PLAN_POV_ABSENT", writer.requests[1].user_prompt)
            a1 = json.loads((out / "audit" / "ch0001_attempt1_facts.json").read_text(encoding="utf-8"))
            self.assertFalse(a1["passed"])
            ledger, cf = load_fact_snapshot(out / "snapshots", 1)
            self.assertEqual(ledger.last_chapter, 1)
            self.assertIn("敲门人", ledger.open_hooks)
            self.assertEqual(cf.summary, "陈屿在老街摸到铜铃，推门走进雨里。")
            self.assertTrue(fact_snapshot_path(out / "snapshots", 0).is_file())
            self.assertEqual(engine.memory.l1_recent[-1].summary, cf.summary)

    def test_fact_gate_exhausted_leaves_no_chapter(self) -> None:
        proj = _project(scenes=[_scene(1)], max_rewrite_retries=1)
        writer = _ScriptedProvider([_text(GOOD_TEXT)])
        no_pov = [{"name": "路人", "status": "free", "location": "", "acted": True, "status_change": ""}]
        fact_provider = _ScriptedProvider([_facts_json(characters=no_pov)])
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            )
            with self.assertRaises(ProductionGateFailure):
                engine.run(target_chapters=[1])
            self.assertFalse((Path(tmp) / "chapters" / "chapter_0001.txt").exists())
            self.assertFalse(fact_snapshot_path(Path(tmp) / "snapshots", 1).exists())

    def test_extraction_failure_propagates(self) -> None:
        proj = _project(scenes=[_scene(1)])
        writer = _ScriptedProvider([_text(GOOD_TEXT)])
        fact_provider = _ScriptedProvider([_text("oops")])
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            )
            with self.assertRaises(FactExtractionError):
                engine.run(target_chapters=[1])
            self.assertFalse((Path(tmp) / "chapters" / "chapter_0001.txt").exists())

    def test_next_chapter_restores_ledger_and_missing_snapshot_errors(self) -> None:
        proj = _project(scenes=[_scene(1), _scene(2)])
        writer = _ScriptedProvider([_text(GOOD_TEXT)])
        fact_provider = _ScriptedProvider(
            [_facts_json(), _facts_json(start_clock={"day": 2, "time": "08:00"}, end_clock={"day": 2, "time": "09:00"}, open_hooks=[], addressed_hooks=["敲门人"])]
        )
        with tempfile.TemporaryDirectory() as tmp:
            NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            ).run(target_chapters=[1])
            # Fresh engine per chapter, like the server scheduler.
            engine2 = NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            )
            engine2.run(target_chapters=[2])
            self.assertEqual(engine2.fact_ledger.last_chapter, 2)
            self.assertNotIn("敲门人", engine2.fact_ledger.open_hooks)
            # The extractor for chapter 2 saw chapter 1's established facts.
            self.assertIn("敲门人", fact_provider.requests[1].user_prompt)

            fact_snapshot_path(Path(tmp) / "snapshots", 2).unlink()
            proj3 = _project(scenes=[_scene(1), _scene(2), _scene(3)])
            engine3 = NovelGenerationEngine(
                proj3, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            )
            with self.assertRaises(FactLedgerError):
                engine3.run(target_chapters=[3])


if __name__ == "__main__":
    unittest.main()
