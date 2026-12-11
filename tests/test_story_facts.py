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
from xiaoshuo_bot.models import AssetMutation, CharacterAnchor, CharacterMutation, LedgerMutation  # noqa: E402
from xiaoshuo_bot.story_facts import (  # noqa: E402
    FactExtractionError,
    FactExtractor,
    FactLedgerError,
    StoryFactLedger,
    check_facts_against_ledger,
    check_facts_against_plan,
    fact_snapshot_path,
    invalidate_fact_snapshots_after,
    load_fact_snapshot,
    backfill_story_facts,
    check_outline_scenes_against_ledger,
    parse_chapter_facts_payload,
    save_fact_snapshot,
)


def facts_payload(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "start_clock": {"day": 1, "time": "18:00"},
        "end_clock": {"day": 1, "time": "19:30"},
        "is_flashback": False,
        "end_location": "老街",
        "characters": [
            {"name": "陈屿", "aliases": [], "status": "free", "location": "老街", "acted": True, "status_change": ""}
        ],
        "items": [
            {"name": "玄铁令牌", "holder": "陈屿", "transferred": False, "transfer_detail": ""}
        ],
        "money_events": [],
        "revealed_secrets": [],
        "addressed_hooks": [],
        "closed_hooks": [],
        "open_hooks": [{"key": "敲门人", "content": "门外有人敲门", "urgent": True}],
        "conflicts": [],
        "summary": "陈屿在老街摸到铜铃，推门走进雨里。",
        "missed_events": [],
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
            characters=[{"name": "陈屿", "aliases": [], "status": "arrested", "location": "", "acted": True, "status_change": ""}]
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
                    {"name": "陈屿", "aliases": [], "status": "free", "location": "老街", "acted": True, "status_change": ""},
                    {"name": "潘怀安", "aliases": [], "status": "detained", "location": "警车", "acted": True, "status_change": "被铐上警车"},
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
                    {"name": "陈屿", "aliases": [], "status": "free", "location": "", "acted": True, "status_change": ""},
                    {"name": "潘怀安", "aliases": [], "status": "detained", "location": "", "acted": True, "status_change": ""},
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
                characters=[{"name": "路人", "aliases": [], "status": "free", "location": "", "acted": True, "status_change": ""}],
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
        no_pov = [{"name": "路人", "aliases": [], "status": "free", "location": "", "acted": True, "status_change": ""}]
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
        no_pov = [{"name": "路人", "aliases": [], "status": "free", "location": "", "acted": True, "status_change": ""}]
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


class TestMoneyAliasesHooks(unittest.TestCase):
    """Cards E/F: findings from the 30-chapter cloud trial."""

    def _money_facts(self, events: List[Dict[str, Any]]):
        return parse_chapter_facts_payload(facts_payload(money_events=events), chapter=1, context="t")

    def test_amount_must_be_a_number(self) -> None:
        for bad in ("2.1万", "", "两万", -5, 0, True):
            with self.assertRaises(FactExtractionError, msg=repr(bad)):
                self._money_facts([{"payer": "银行", "payee": "陈屿", "amount": bad, "reason": "返现"}])
        facts = self._money_facts([{"payer": "银行", "payee": "陈屿", "amount": "21000", "reason": "返现"}])
        self.assertEqual(facts.money_events[0].amount, 21000.0)

    def test_plan_cash_must_match_prose_net(self) -> None:
        # Trial chapter 24: the outline said +50000, the prose only paid out 21000.
        scene = _scene(1)
        scene.ledger_mutations = [LedgerMutation(ledger_key="cash", delta=50000, reason="返现")]
        proj = _project(scenes=[scene])
        short = self._money_facts([{"payer": "银行", "payee": "陈屿", "amount": 21000, "reason": "返现一成"}])
        violations = check_facts_against_plan(short, scene, proj)
        self.assertEqual([v.rule_id for v in violations], ["FACT_PLAN_MONEY"])
        self.assertIn("+50,000", violations[0].context_snippet)
        self.assertIn("+21,000", violations[0].context_snippet)

        exact = self._money_facts(
            [
                {"payer": "银行", "payee": "陈屿", "amount": 60000, "reason": "返现"},
                {"payer": "陈屿", "payee": "房东", "amount": 10000, "reason": "房租"},
            ]
        )
        self.assertEqual(check_facts_against_plan(exact, scene, proj), [])

        # Money that the plan never booked is a mismatch too.
        no_plan = _scene(1)
        self.assertEqual(
            [v.rule_id for v in check_facts_against_plan(short, no_plan, _project(scenes=[no_plan]))],
            ["FACT_PLAN_MONEY"],
        )
        # Money between other people does not touch the protagonist's cash.
        others = self._money_facts([{"payer": "房东", "payee": "路人", "amount": 500, "reason": "找零"}])
        self.assertEqual(check_facts_against_plan(others, no_plan, _project(scenes=[no_plan])), [])

    def test_alias_merges_two_names_into_one_person(self) -> None:
        # Trial: 夹克男 (unnamed) and 马海涛 stayed two people in the ledger.
        f1 = parse_chapter_facts_payload(
            facts_payload(
                characters=[
                    {"name": "陈屿", "aliases": [], "status": "free", "location": "老街", "acted": True, "status_change": ""},
                    {"name": "夹克男", "aliases": [], "status": "free", "location": "门口", "acted": True, "status_change": ""},
                ],
                items=[{"name": "玄铁令牌", "holder": "夹克男", "transferred": True, "transfer_detail": "陈屿被夹克男抢走"}],
            ),
            chapter=1,
            context="t",
        )
        ledger = StoryFactLedger().apply(f1)
        f2 = parse_chapter_facts_payload(
            facts_payload(
                start_clock={"day": 2, "time": "08:00"},
                end_clock={"day": 2, "time": "09:00"},
                characters=[
                    {"name": "陈屿", "aliases": [], "status": "free", "location": "老街", "acted": True, "status_change": ""},
                    {"name": "马海涛", "aliases": ["夹克男"], "status": "detained", "location": "派出所", "acted": True, "status_change": "被带走"},
                ],
                items=[{"name": "玄铁令牌", "holder": "马海涛", "transferred": False, "transfer_detail": ""}],
                addressed_hooks=["敲门人"],
                open_hooks=[],
            ),
            chapter=2,
            context="t",
        )
        self.assertEqual(check_facts_against_ledger(f2, ledger), [])
        ledger2 = ledger.apply(f2)
        self.assertNotIn("夹克男", ledger2.characters)
        self.assertEqual(ledger2.characters["马海涛"].status, "detained")
        self.assertEqual(ledger2.items["玄铁令牌"]["holder"], "马海涛")
        self.assertIn("马海涛（又称：夹克男）", ledger2.format_for_prompt())
        # A later chapter that still says 夹克男 means the same detained person.
        f3 = parse_chapter_facts_payload(
            facts_payload(
                start_clock={"day": 3, "time": "08:00"},
                end_clock={"day": 3, "time": "09:00"},
                characters=[
                    {"name": "陈屿", "aliases": [], "status": "free", "location": "老街", "acted": True, "status_change": ""},
                    {"name": "夹克男", "aliases": [], "status": "free", "location": "街口", "acted": True, "status_change": ""},
                ],
                items=[],
                open_hooks=[],
            ),
            chapter=3,
            context="t",
        )
        self.assertEqual([v.rule_id for v in check_facts_against_ledger(f3, ledger2)], ["FACT_CHAR_STATE"])
        roundtrip = StoryFactLedger.from_dict(json.loads(json.dumps(ledger2.to_dict(), ensure_ascii=False)))
        self.assertEqual(roundtrip.aliases, {"夹克男": "马海涛"})

    def test_one_name_cannot_belong_to_two_people(self) -> None:
        with self.assertRaises(FactExtractionError):
            parse_chapter_facts_payload(
                facts_payload(
                    characters=[
                        {"name": "陈屿", "aliases": ["夹克男"], "status": "free", "location": "", "acted": True, "status_change": ""},
                        {"name": "马海涛", "aliases": ["夹克男"], "status": "free", "location": "", "acted": True, "status_change": ""},
                    ]
                ),
                chapter=1,
                context="t",
            )

    def test_closed_hooks_leave_the_ledger(self) -> None:
        ledger = _ledger_after_ch1()
        f2 = _ch2(
            addressed_hooks=["敲门人"],
            open_hooks=[{"key": "第三行一横", "content": "名单第三行被划掉的名字", "urgent": False}],
        )
        ledger2 = ledger.apply(f2)
        f3 = parse_chapter_facts_payload(
            facts_payload(
                start_clock={"day": 2, "time": "08:00"},
                end_clock={"day": 2, "time": "09:00"},
                closed_hooks=[{"key": "第三行一横", "reason": "名字第2章已经揭晓"}],
                open_hooks=[],
            ),
            chapter=3,
            context="t",
        )
        self.assertNotIn("第三行一横", ledger2.apply(f3).open_hooks)

    def test_extractor_retries_on_unknown_hook_key(self) -> None:
        ledger = _ledger_after_ch1()
        provider = _ScriptedProvider(
            [
                _facts_json(start_clock={"day": 1, "time": "20:00"}, end_clock={"day": 1, "time": "21:00"}, addressed_hooks=["敲门的人"], open_hooks=[]),
                _facts_json(start_clock={"day": 1, "time": "20:00"}, end_clock={"day": 1, "time": "21:00"}, addressed_hooks=["敲门人"], open_hooks=[]),
            ]
        )
        facts = FactExtractor(provider).extract(
            chapter=2, chapter_text=GOOD_TEXT, ledger=ledger, known_characters=["陈屿"], known_items=[]
        )
        self.assertEqual(facts.addressed_hooks, ["敲门人"])
        self.assertIn("敲门的人", provider.requests[1].user_prompt)
        self.assertIn("只能填账本里列出的 key", provider.requests[1].user_prompt)

    def test_outline_events_missing_from_prose_are_flagged(self) -> None:
        # Trial: the outline said the bank handed over account records; the prose had the
        # bank say "Monday". Nothing compared the two.
        scene = _scene(1)
        scene.events = ["银行提供开户资料", "陈屿把令牌收好"]
        proj = _project(scenes=[scene])
        provider = _ScriptedProvider(
            [_facts_json(missed_events=["银行给了开户资料"]), _facts_json(missed_events=["银行提供开户资料"])]
        )
        facts = FactExtractor(provider).extract(
            chapter=1,
            chapter_text=GOOD_TEXT,
            ledger=StoryFactLedger(),
            known_characters=["陈屿"],
            known_items=[],
            planned_events=scene.events,
        )
        self.assertIn("银行提供开户资料", provider.requests[0].user_prompt)
        self.assertIn("原样抄", provider.requests[1].user_prompt)
        ids = [v.rule_id for v in check_facts_against_plan(facts, scene, proj)]
        self.assertEqual(ids, ["FACT_PLAN_EVENT_MISSING"])

    def test_secret_repeat_by_content_and_follow_up_with_new_key(self) -> None:
        ledger = _ledger_after_ch1()  # [潘的身份] 潘怀安是通缉犯
        same_content_new_key = _ch2(
            revealed_secrets=[{"key": "通缉犯身份", "content": "潘怀安是通缉犯", "first_time": True}]
        )
        self.assertEqual(
            [v.rule_id for v in check_facts_against_ledger(same_content_new_key, ledger)], ["FACT_SECRET_REPEAT"]
        )
        # Trial chapter 30: a new detail about a revealed matter is not a repeat.
        follow_up = _ch2(
            revealed_secrets=[{"key": "潘的身份·后续", "content": "潘怀安当年替钱国栋顶了罪", "first_time": True}]
        )
        self.assertEqual(check_facts_against_ledger(follow_up, ledger), [])


def _ledger_after_ch1() -> StoryFactLedger:
    return StoryFactLedger().apply(
        parse_chapter_facts_payload(
            facts_payload(
                characters=[
                    {"name": "陈屿", "aliases": [], "status": "free", "location": "老街", "acted": True, "status_change": ""},
                    {"name": "潘怀安", "aliases": [], "status": "detained", "location": "警车", "acted": True, "status_change": "被铐走"},
                ],
                revealed_secrets=[{"key": "潘的身份", "content": "潘怀安是通缉犯", "first_time": True}],
            ),
            chapter=1,
            context="t",
        )
    )


def _ch2(**overrides: Any):
    base = dict(
        start_clock={"day": 1, "time": "20:00"},
        end_clock={"day": 1, "time": "21:00"},
        addressed_hooks=["敲门人"],
        open_hooks=[],
    )
    base.update(overrides)
    return parse_chapter_facts_payload(facts_payload(**base), chapter=2, context="t")


class TestLedgerChecks(unittest.TestCase):
    def test_clean_chapter_passes(self) -> None:
        self.assertEqual(check_facts_against_ledger(_ch2(), _ledger_after_ch1()), [])

    def test_time_reversal(self) -> None:
        ids = [v.rule_id for v in check_facts_against_ledger(
            _ch2(start_clock={"day": 1, "time": "08:00"}, end_clock={"day": 1, "time": "09:00"}),
            _ledger_after_ch1(),
        )]
        self.assertEqual(ids, ["FACT_TIME_REVERSED"])
        flashback = _ch2(start_clock={"day": 1, "time": "08:00"}, end_clock={"day": 1, "time": "09:00"}, is_flashback=True)
        self.assertEqual(check_facts_against_ledger(flashback, _ledger_after_ch1()), [])

    def test_detained_character_walking_free(self) -> None:
        free_pan = [{"name": "潘怀安", "aliases": [], "status": "free", "location": "夜市", "acted": True, "status_change": ""}]
        ids = [v.rule_id for v in check_facts_against_ledger(_ch2(characters=free_pan), _ledger_after_ch1())]
        self.assertEqual(ids, ["FACT_CHAR_STATE"])
        released = [{"name": "潘怀安", "aliases": [], "status": "free", "location": "夜市", "acted": True, "status_change": "取保候审被放出来"}]
        self.assertEqual(check_facts_against_ledger(_ch2(characters=released), _ledger_after_ch1()), [])

    def test_item_teleport_secret_repeat_hook_drop_conflict(self) -> None:
        f = _ch2(
            items=[{"name": "玄铁令牌", "holder": "路人", "transferred": False, "transfer_detail": ""}],
            revealed_secrets=[{"key": "潘的身份", "content": "原来他就是潘怀安", "first_time": True}],
            addressed_hooks=[],
            conflicts=[
                {"severity": "P0", "established": "押金已付", "chapter_text": "又付了一次押金", "explanation": "付了两次"},
                {"severity": "P2", "established": "x", "chapter_text": "y", "explanation": "小瑕疵"},
            ],
        )
        ids = sorted(v.rule_id for v in check_facts_against_ledger(f, _ledger_after_ch1()))
        self.assertEqual(
            ids, ["FACT_CONFLICT", "FACT_HOOK_DROPPED", "FACT_ITEM_HOLDER", "FACT_SECRET_REPEAT"]
        )
        mention_only = _ch2(revealed_secrets=[{"key": "潘的身份", "content": "大家都知道他是潘怀安", "first_time": False}])
        self.assertEqual(check_facts_against_ledger(mention_only, _ledger_after_ch1()), [])

    def test_transfer_must_start_from_previous_holder(self) -> None:
        # Cloud trial ch4: the item showed up in another person's hands; the extractor marked it
        # "transferred" but the hand-over it described never started from the real holder.
        jumped = _ch2(items=[{"name": "玄铁令牌", "holder": "路人", "transferred": True, "transfer_detail": "路人把它放到桌上"}])
        ids = [v.rule_id for v in check_facts_against_ledger(jumped, _ledger_after_ch1())]
        self.assertEqual(ids, ["FACT_ITEM_HOLDER"])
        handed = _ch2(items=[{"name": "玄铁令牌", "holder": "路人", "transferred": True, "transfer_detail": "陈屿把它交给路人"}])
        self.assertEqual(check_facts_against_ledger(handed, _ledger_after_ch1()), [])

    def test_engine_rejects_ledger_conflict_then_accepts(self) -> None:
        proj = _project(scenes=[_scene(1), _scene(2)], max_rewrite_retries=1)
        writer = _ScriptedProvider([_text(GOOD_TEXT)])
        fact_provider = _ScriptedProvider(
            [
                _facts_json(),
                _facts_json(start_clock={"day": 1, "time": "08:00"}, end_clock={"day": 1, "time": "09:00"}, addressed_hooks=["敲门人"], open_hooks=[]),
                _facts_json(start_clock={"day": 1, "time": "20:00"}, end_clock={"day": 1, "time": "21:00"}, addressed_hooks=["敲门人"], open_hooks=[]),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            )
            engine.run(target_chapters=[1, 2])
            self.assertEqual(len(writer.requests), 3)
            self.assertIn("FACT_TIME_REVERSED", writer.requests[2].user_prompt)
            self.assertEqual(engine.fact_ledger.clock.time, "21:00")

    def test_invalidate_after_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snaps = Path(tmp) / "snapshots"
            snaps.mkdir()
            for ch in (1, 2, 3):
                (snaps / f"story_facts_{ch:04d}.json").write_text("{}", encoding="utf-8")
            moved = invalidate_fact_snapshots_after(snaps, 1, Path(tmp) / "_archive" / "x")
            self.assertEqual(sorted(p.name for p in moved), ["story_facts_0002.json", "story_facts_0003.json"])
            self.assertEqual(sorted(p.name for p in snaps.iterdir()), ["story_facts_0001.json"])


class TestProductionBuilder(unittest.TestCase):
    def test_builder_always_wires_fact_gate(self) -> None:
        from xiaoshuo_bot.production import ProductionEngineConfigError, build_production_engine

        proj = _project()
        with tempfile.TemporaryDirectory() as tmp:
            engine = build_production_engine(proj, _ScriptedProvider([_text(GOOD_TEXT)]), tmp)
            self.assertIsNotNone(engine.fact_extractor)
            with self.assertRaises(ProductionEngineConfigError):
                build_production_engine(proj, _ScriptedProvider([_text(GOOD_TEXT)]), tmp, fact_extractor=None)

    def test_router_without_planner_role_is_rejected(self) -> None:
        from unittest import mock

        from xiaoshuo_bot.llm.router import RoleModelRouter
        from xiaoshuo_bot.production import ProductionEngineConfigError, build_fact_extractor

        router = mock.create_autospec(RoleModelRouter, instance=True)
        router.has_role.return_value = False
        with self.assertRaises(ProductionEngineConfigError):
            build_fact_extractor(router)
        router.has_role.return_value = True
        router.get_active_model.return_value = "mimo-strong"
        extractor = build_fact_extractor(router)
        router.as_provider.assert_called_once_with("planner")
        self.assertEqual(extractor.model_label, "mimo-strong")



class TestWriterContext(unittest.TestCase):
    """Card C: the writer sees the real previous chapter, the established facts and the blueprint."""

    def _compile(self, **kwargs: Any):
        from xiaoshuo_bot.compiler import PromptCompiler
        from xiaoshuo_bot.state import WorldStateManager

        proj = _project(scenes=[_scene(1), _scene(2), _scene(3)])
        prev_text = "第一章正文开头。\n\n" + "中段内容。" * 50 + "\n\n门外传来三下敲门声。"
        return PromptCompiler(proj).compile_scene_prompt(
            proj.scenes[1],
            WorldStateManager(proj),
            recent_chapter_texts=[prev_text],
            **kwargs,
        ), prev_text, proj

    def test_previous_chapter_full_text_next_outline_and_facts(self) -> None:
        ledger = _ledger_after_ch1()
        (sys_p, user_p), prev_text, proj = self._compile(fact_ledger=ledger, next_scene=_scene(3))
        self.assertIn("[Previous_Chapter]", user_p)
        self.assertIn(prev_text.strip(), user_p)
        self.assertIn("下一章章纲", user_p)
        self.assertIn("第3章核心事件", user_p)
        self.assertIn("[Established_Facts]", user_p)
        self.assertIn("潘怀安：在押/被控制", user_p)
        self.assertIn("【紧迫】[敲门人]", user_p)
        self.assertNotIn("前章结尾衔接锚点", user_p)

    def test_ledger_must_match_chapter(self) -> None:
        with self.assertRaises(ValueError):
            self._compile(fact_ledger=StoryFactLedger())
        with self.assertRaises(ValueError):
            self._compile(next_scene=_scene(5))

    def test_blueprint_golden_finger_and_volume_goal(self) -> None:
        from xiaoshuo_bot.blueprint import load_blueprint

        bp = load_blueprint(ROOT / "tests" / "fixtures" / "blueprint_valid.yaml")
        (sys_p, user_p), _, _ = self._compile(blueprint=bp)
        self.assertIn("[Book_Blueprint]", user_p)
        self.assertIn(bp.golden_finger.rules, user_p)
        self.assertIn(bp.golden_finger.cost, user_p)
        vol1 = next(v for v in bp.volumes if v.chapter_start <= 2 <= v.chapter_end)
        self.assertIn(vol1.protagonist_goal, user_p)

    def test_engine_passes_ledger_and_next_scene_to_writer(self) -> None:
        proj = _project(scenes=[_scene(1), _scene(2)])
        writer = _ScriptedProvider([_text(GOOD_TEXT)])
        fact_provider = _ScriptedProvider([_facts_json()])
        with tempfile.TemporaryDirectory() as tmp:
            NovelGenerationEngine(
                proj, writer, tmp, checker=_PassChecker(), fact_extractor=FactExtractor(fact_provider)
            ).run(target_chapters=[1])
            first = writer.requests[0].user_prompt
            self.assertIn("[Established_Facts]", first)
            self.assertIn("尚无已写章节", first)
            self.assertIn("第2章核心事件", first)


class TestOutlineAgainstLedger(unittest.TestCase):
    CHAR_NAMES = {"hero": "陈屿", "pan": "潘怀安"}

    def _scene(self, ch: int, *, active: List[str], events: List[str]) -> Dict[str, Any]:
        return {"chapter": ch, "pov_character": "hero", "active_characters": active, "events": events}

    def test_detained_character_needs_release_in_events(self) -> None:
        ledger = _ledger_after_ch1()
        errs = check_outline_scenes_against_ledger(
            [self._scene(2, active=["hero", "pan"], events=["潘怀安在夜市拦住陈屿"])],
            ledger, self.CHAR_NAMES, report_range=(2, 2),
        )
        self.assertEqual(len(errs), 1)
        self.assertIn("潘怀安", errs[0])
        self.assertIn("在押", errs[0])
        released = [
            self._scene(2, active=["hero", "pan"], events=["潘怀安取保候审被放出来，在夜市拦住陈屿"]),
            self._scene(3, active=["hero", "pan"], events=["潘怀安约陈屿喝茶"]),
        ]
        self.assertEqual(
            check_outline_scenes_against_ledger(released, ledger, self.CHAR_NAMES, report_range=(2, 3)), []
        )

    def test_release_in_earlier_batch_carries_forward_and_range_limits_reports(self) -> None:
        ledger = _ledger_after_ch1()
        scenes = [
            self._scene(2, active=["hero"], events=["潘怀安被保释"]),
            self._scene(3, active=["hero", "pan"], events=["两人对峙"]),
        ]
        self.assertEqual(check_outline_scenes_against_ledger(scenes, ledger, self.CHAR_NAMES, report_range=(3, 3)), [])
        not_released = [self._scene(2, active=["hero", "pan"], events=["两人对峙"]), self._scene(3, active=["hero"], events=["x"])]
        self.assertEqual(
            check_outline_scenes_against_ledger(not_released, ledger, self.CHAR_NAMES, report_range=(3, 3)), []
        )

    def test_revealed_secret_may_not_be_revealed_again(self) -> None:
        ledger = _ledger_after_ch1()
        errs = check_outline_scenes_against_ledger(
            [self._scene(2, active=["hero"], events=["陈屿终于揭开潘的身份：他是通缉犯"])],
            ledger, self.CHAR_NAMES, report_range=(2, 2),
        )
        self.assertEqual(len(errs), 1)
        self.assertIn("潘的身份", errs[0])
        uses = check_outline_scenes_against_ledger(
            [self._scene(2, active=["hero"], events=["陈屿拿潘的身份去要挟他的同伙"])],
            ledger, self.CHAR_NAMES, report_range=(2, 2),
        )
        self.assertEqual(uses, [])


class TestExtendVolumeReadsFactLedger(unittest.TestCase):
    """Card D: the rolling outline continues from the written prose, not from the old outline."""

    def _setup(self, tmp: Path) -> Path:
        from test_staged_planner import TestStagedExtendAndFinalePlanner as T

        proj_dir = T._create_vol1_project(tmp / "ledger_ext_book", num_chapters=60)
        chapters = proj_dir / "output" / "chapters"
        chapters.mkdir(parents=True)
        for ch in (1, 2):
            (chapters / f"chapter_{ch:04d}.txt").write_text(GOOD_TEXT, encoding="utf-8")
        return proj_dir

    def test_written_book_without_ledger_stops_with_backfill_hint(self) -> None:
        from xiaoshuo_bot.planner import AutoNovelPlanner

        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = self._setup(Path(tmp))
            planner = AutoNovelPlanner(_ScriptedProvider([]))
            with self.assertRaises(FactLedgerError) as ctx:
                planner.extend_volume(proj_dir, batch_size=2)
            self.assertIn("facts-backfill", str(ctx.exception))

    def test_prompt_carries_facts_and_outline_is_checked_against_them(self) -> None:
        from test_staged_planner import TestStagedExtendAndFinalePlanner as T
        from xiaoshuo_bot.planner import AutoNovelPlanner

        ch1 = parse_chapter_facts_payload(
            facts_payload(
                characters=[
                    {"name": "许明远", "aliases": [], "status": "free", "location": "交易所", "acted": True, "status_change": ""},
                    {"name": "赵志强", "aliases": [], "status": "detained", "location": "看守所", "acted": True, "status_change": "被带走"},
                ],
                items=[],
                open_hooks=[],
                revealed_secrets=[{"key": "黑账", "content": "赵志强做了三年黑账", "first_time": True}],
                summary="正文第一章：赵志强被带走。",
            ),
            chapter=1,
            context="t",
        )
        ch2 = parse_chapter_facts_payload(
            facts_payload(characters=[], items=[], open_hooks=[], summary="正文第二章：许明远接手清算。"),
            chapter=2,
            context="t",
        )
        ledger = StoryFactLedger().apply(ch1).apply(ch2)

        def _payload(req: LLMRequest, bad: bool) -> LLMResponse:
            meta = dict(req.metadata or {})
            scenes = [T._make_scene(ch, volume=int(meta["target_volume"])) for ch in range(int(meta["start_chapter"]), int(meta["end_chapter"]) + 1)]
            if not bad:
                for sc in scenes:
                    sc["active_characters"] = ["mc"]
            else:
                scenes[0]["events"] = ["许明远终于揭开黑账真相"]
            payload: Dict[str, Any] = {
                "scenes": scenes,
                "map_name": "京州国际金融交易所",
                "location_id": "jingzhou_exchange",
                "soft_identity_reboot": "以独立清算顾问身份空降京州总行",
                "volume_cap_locks": [{"ledger_key": "cash", "volume": int(meta["target_volume"]), "max_value": 5_000_000_000.0, "unit": "元"}],
            }
            return LLMResponse(request_id=req.request_id, content=json.dumps(payload, ensure_ascii=False), model="f", provider="f")

        provider = _ScriptedProvider([lambda r: _payload(r, True), lambda r: _payload(r, False)])
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = self._setup(Path(tmp))
            save_fact_snapshot(proj_dir / "output" / "snapshots", ledger, ch2)
            res = AutoNovelPlanner(provider).extend_volume(proj_dir, batch_size=2)
            self.assertEqual((res.start_chapter, res.end_chapter), (61, 62))
            first, second = provider.requests
            self.assertIn("已确立事实", first.user_prompt)
            self.assertIn("赵志强：在押", first.user_prompt)
            self.assertIn("严禁当成新发现再揭", first.user_prompt)
            self.assertIn("· 第2章：正文第二章：许明远接手清算。", first.user_prompt)
            self.assertIn("只作方向参考", first.user_prompt)
            self.assertIn("赵志强（rival）自第1章起在押", second.user_prompt)
            self.assertIn("[黑账]", second.user_prompt)


class TestPriorSummaries(unittest.TestCase):
    def test_written_chapters_use_prose_facts_not_outline(self) -> None:
        from types import SimpleNamespace

        from xiaoshuo_bot.planner import _format_prior_summaries_with_facts

        ledger = StoryFactLedger(last_chapter=2, summaries={1: "正文一", 2: "正文二"})
        existing = [
            SimpleNamespace(chapter=ch, events=[f"章纲{ch}"], public_title=f"题{ch}", internal_title="")
            for ch in (1, 2, 3)
        ]
        out = _format_prior_summaries_with_facts(ledger, existing, [{"chapter": 4, "events": ["新排"], "public_title": "题4"}])
        self.assertEqual(
            out.splitlines(),
            [
                "- 第1章（已写，正文事实）：正文一",
                "- 第2章（已写，正文事实）：正文二",
                "- 第3章《题3》（已排未写，章纲）：章纲3",
                "- 第4章《题4》（本次新排，章纲）：新排",
            ],
        )


class TestBackfill(unittest.TestCase):
    def test_backfill_is_sequential_and_resumes(self) -> None:
        proj = _project()
        calls: List[int] = []

        def _resp(req: LLMRequest) -> LLMResponse:
            calls.append(req.chapter)
            return LLMResponse(
                request_id=req.request_id,
                content=json.dumps(facts_payload(open_hooks=[], summary=f"第{req.chapter}章正文事实"), ensure_ascii=False),
                model="f",
                provider="f",
            )

        with tempfile.TemporaryDirectory() as tmp:
            chapters = Path(tmp) / "chapters"
            snaps = Path(tmp) / "snapshots"
            chapters.mkdir()
            for ch in (1, 2, 3):
                (chapters / f"chapter_{ch:04d}.txt").write_text(GOOD_TEXT, encoding="utf-8")
            res = backfill_story_facts(
                proj, FactExtractor(_ScriptedProvider([_resp] * 2)), chapters_dir=chapters, snapshots_dir=snaps, to_chapter=2
            )
            self.assertEqual((res.first_chapter, res.last_chapter, res.chapters_extracted), (1, 2, 2))
            res2 = backfill_story_facts(proj, FactExtractor(_ScriptedProvider([_resp])), chapters_dir=chapters, snapshots_dir=snaps)
            self.assertEqual((res2.first_chapter, res2.last_chapter), (3, 3))
            self.assertEqual(calls, [1, 2, 3])
            ledger, facts = load_fact_snapshot(snaps, 3)
            self.assertEqual(ledger.summaries[3], "第3章正文事实")
            self.assertTrue(fact_snapshot_path(snaps, 0).is_file())

    def test_backfill_refuses_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chapters = Path(tmp) / "chapters"
            chapters.mkdir()
            for ch in (1, 3):
                (chapters / f"chapter_{ch:04d}.txt").write_text(GOOD_TEXT, encoding="utf-8")
            with self.assertRaises(FactLedgerError):
                backfill_story_facts(
                    _project(), FactExtractor(_ScriptedProvider([])), chapters_dir=chapters, snapshots_dir=Path(tmp) / "s"
                )


if __name__ == "__main__":
    unittest.main()
