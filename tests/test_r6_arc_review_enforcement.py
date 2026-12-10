"""Offline unit & integration tests for R6:
strict_arc_review enforcement (zero silent bypass), absolute chapter_numbers in arc_review,
persistent arc_review_pending_repair lock blocking resume=True with 0 tokens,
repair_context_by_chapter bidirectional prompt injection,
single-chapter deterministic ledger/continuity prechecks & optional strong-judge continuity gate,
rebuild_manuscript_artifacts, and static guard against strict_arc_review=False in src/.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence
import unittest

from xiaoshuo_bot.blueprint import BookBlueprint, load_blueprint
from xiaoshuo_bot.engine import (
    ARC_REVIEW_PENDING_REPAIR_FILENAME,
    ArcReviewBrakeError,
    NovelGenerationEngine,
    ProductionGateFailure,
    assert_no_blocking_arc_review_pending_repair,
    clear_arc_review_pending_repair,
    load_arc_review_pending_repairs,
    rebuild_manuscript_artifacts,
)
from xiaoshuo_bot.judge import PairwiseJudge
from xiaoshuo_bot.llm.base import LLMProvider, LLMRequest, LLMResponse
from xiaoshuo_bot.models import (
    AssetState,
    CharacterAnchor,
    LedgerMutation,
    NovelProject,
    ProjectMeta,
    ScanReport,
    SceneOutline,
    StyleProfile,
    Violation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BLUEPRINT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "blueprint_valid.yaml"


def _load_valid_blueprint() -> BookBlueprint:
    return load_blueprint(BLUEPRINT_FIXTURE)


def _scene(
    chapter: int,
    *,
    location_time: str = "傍晚，南桥夜市",
    ledger_mutations: Optional[List[LedgerMutation]] = None,
) -> SceneOutline:
    return SceneOutline(
        chapter=chapter,
        scene_id=f"ch{chapter:04d}_r6",
        internal_title=f"第{chapter}章场景",
        public_title=f"第{chapter}章 夜市断案",
        pov_character="mc",
        active_characters=["mc"],
        active_assets=[],
        style_profile_ids=["default_style"],
        location_time=location_time,
        events=[f"第{chapter}章核心事件"],
        stop_condition="止于悬念",
        location_id=f"loc_{chapter}",
        calendar_days_elapsed=1,
        volume=1,
        ledger_mutations=ledger_mutations or [],
    )


def _project(
    *,
    num_chapters: int = 4,
    scenes: Optional[List[SceneOutline]] = None,
    max_rewrite_retries: int = 1,
) -> NovelProject:
    meta = ProjectMeta(
        project_id="r6_test_book",
        title="阶段审制动测试录",
        genre="都市脑洞",
        synopsis="验证阶段审不可放行与返修闭环。",
        default_pov_character="mc",
        contract_track="serial_20k",
        max_rewrite_retries=max_rewrite_retries,
    )
    characters = {
        "mc": CharacterAnchor(
            id="mc",
            name="许青川",
            role="主角",
            personality="沉稳",
            speech_style="简练",
        ),
    }
    return NovelProject(
        meta=meta,
        characters=characters,
        assets={
            "scale": AssetState(
                id="scale",
                name="因果秤",
                location="摊位木盒",
                holder="许青川",
                condition="完好",
                physical_details="旧铜秤",
            )
        },
        foreshadows={},
        style_profiles={
            "default_style": StyleProfile(
                id="default_style",
                name="白描",
                granularity_notes="短句推进",
                sample_text="夜市灯亮。",
            )
        },
        scenes=scenes or [_scene(i) for i in range(1, num_chapters + 1)],
    )


class _SentinelChecker:
    """Passes unless text contains [FORCE_FAIL]."""

    def scan(self, text: str, **_: object) -> ScanReport:
        if "[FORCE_FAIL]" in text:
            return ScanReport(
                passed=False,
                char_count=len(text),
                paragraph_count=text.count("\n\n") + 1,
                violations=[
                    Violation(
                        rule_id="TEST_FORCE_FAIL",
                        category="TEST_GATE",
                        severity="CRITICAL",
                        matched_text="[FORCE_FAIL]",
                        line_number=1,
                        context_snippet=text[:80],
                        fix_hint="删除 [FORCE_FAIL] 标记",
                    )
                ],
            )
        return ScanReport(
            passed=True,
            char_count=len(text),
            paragraph_count=text.count("\n\n") + 1,
        )


class _ScriptedWriter(LLMProvider):
    def __init__(self, fn: Callable[[LLMRequest], str], *, model: str = "wb/deepseek-v4.1-flash") -> None:
        self._fn = fn
        self.model = model
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            request_id=request.request_id,
            content=self._fn(request),
            model=self.model,
            provider="fake_r6_writer",
        )


class _QueuedJudgeProvider(LLMProvider):
    def __init__(self, payloads: Sequence[Dict[str, Any]], *, model: str = "wb/mimo-v2.6-pro") -> None:
        self._payloads = list(payloads)
        self.model = model
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        idx = min(len(self.requests) - 1, len(self._payloads) - 1)
        return LLMResponse(
            request_id=request.request_id,
            content=json.dumps(self._payloads[idx], ensure_ascii=False),
            model=self.model,
            provider="fake_r6_judge",
        )


class TestR6ArcReviewEnforcement(unittest.TestCase):
    def test_arc_review_fail_default_strict_creates_repair_plan_and_pending_lock_with_absolute_chapters(self) -> None:
        bp = _load_valid_blueprint()
        proj = _project(num_chapters=5, max_rewrite_retries=0)
        writer = _ScriptedWriter(
            lambda req: f"傍晚南桥夜市，第{req.chapter}章许青川摆摊算卦观气，独立线索编号{req.chapter * 37}。"
        )
        judge_prov = _QueuedJudgeProvider(
            [
                {"verdict": "PASS", "problems": [], "summary": "第1-2章节奏良好。"},
                {
                    "verdict": "FAIL",
                    "problems": [
                        {
                            "type": "同质化",
                            "chapters": [3, 4],
                            "evidence": "第3与第4章冲突推进高度雷同。",
                        }
                    ],
                    "summary": "第3-4章出现结构复读，必须返修后才可继续写第5章。",
                },
            ]
        )
        judge = PairwiseJudge(
            judge_prov,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(
                proj,
                writer,
                tmp,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge,
                arc_review_interval=2,
            )
            # Default strict_arc_review=True MUST raise at chapter 4 and block chapter 5!
            with self.assertRaises(ArcReviewBrakeError) as ctx:
                engine.run()

            out = Path(tmp)
            self.assertEqual(ctx.exception.chapter, 4)
            self.assertEqual(ctx.exception.target_chapters, [3, 4])
            self.assertTrue(Path(ctx.exception.repair_plan_file).is_file())
            self.assertFalse((out / "chapters" / "chapter_0005.txt").exists())

            # Verify judge received real absolute chapter headers for window [3, 4]
            self.assertEqual(len(judge_prov.requests), 2)
            self.assertIn("--- 第 3 章 ---", judge_prov.requests[1].user_prompt)
            self.assertIn("--- 第 4 章 ---", judge_prov.requests[1].user_prompt)
            self.assertEqual(judge_prov.requests[1].chapter, 4)

            # Verify repair plan JSON and persistent pending repair lock
            repair_plan = json.loads(Path(ctx.exception.repair_plan_file).read_text(encoding="utf-8"))
            self.assertEqual(repair_plan["checkpoint_chapter"], 4)
            self.assertEqual(repair_plan["reviewed_chapters"], [3, 4])
            self.assertEqual(repair_plan["target_chapters"], [3, 4])
            self.assertIn("xiaoshuo-bot repair", repair_plan["recommended_command"])
            self.assertIn("3,4", repair_plan["recommended_command"])

            pending = load_arc_review_pending_repairs(out / "audit")
            self.assertIn("4", pending["pending"])
            self.assertEqual(pending["pending"]["4"]["target_chapters"], [3, 4])

    def test_strict_arc_review_false_without_aligned_trial_checkpoint_is_hard_blocked(self) -> None:
        bp = _load_valid_blueprint()
        proj = _project(num_chapters=4, max_rewrite_retries=0)
        judge = PairwiseJudge(
            _QueuedJudgeProvider([{"verdict": "PASS", "problems": [], "summary": "OK"}]),
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )

        # Case 1: strict_arc_review=False with NO trial_checkpoint_interval -> ValueError with 0 LLM calls
        with tempfile.TemporaryDirectory() as tmp:
            writer = _ScriptedWriter(lambda req: f"第{req.chapter}章正文。")
            engine = NovelGenerationEngine(
                proj,
                writer,
                tmp,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge,
                arc_review_interval=2,
            )
            with self.assertRaises(ValueError):
                engine.run(strict_arc_review=False)
            self.assertEqual(len(writer.requests), 0)

        # Case 2: strict_arc_review=False with MISALIGNED trial_checkpoint_interval (arc=2, trial=3) -> ValueError
        with tempfile.TemporaryDirectory() as tmp:
            writer = _ScriptedWriter(lambda req: f"第{req.chapter}章正文。")
            engine = NovelGenerationEngine(
                proj,
                writer,
                tmp,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge,
                arc_review_interval=2,
                trial_checkpoint_interval=3,
            )
            with self.assertRaises(ValueError):
                engine.run(strict_arc_review=False)
            self.assertEqual(len(writer.requests), 0)

    def test_resume_after_arc_review_fail_is_blocked_with_zero_tokens_until_cleared(self) -> None:
        bp = _load_valid_blueprint()
        proj = _project(num_chapters=4, max_rewrite_retries=0)
        writer1 = _ScriptedWriter(
            lambda req: f"傍晚南桥夜市，第{req.chapter}章许青川算卦观气，编号{req.chapter * 19}。"
        )
        judge_fail = PairwiseJudge(
            _QueuedJudgeProvider(
                [
                    {
                        "verdict": "FAIL",
                        "problems": [
                            {"type": "跑偏", "chapters": [2], "evidence": "第2章偏离主线。"}
                        ],
                        "summary": "第2章需返修。",
                    }
                ]
            ),
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            engine1 = NovelGenerationEngine(
                proj,
                writer1,
                out,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge_fail,
                arc_review_interval=2,
            )
            with self.assertRaises(ArcReviewBrakeError):
                engine1.run()
            self.assertTrue((out / "audit" / ARC_REVIEW_PENDING_REPAIR_FILENAME).is_file())

            # Attempt to bypass with resume=True across [1, 2, 3, 4] -> MUST fail at ch 3 with 0 writer calls!
            writer_bypass = _ScriptedWriter(lambda req: f"偷跑第{req.chapter}章。")
            engine_bypass = NovelGenerationEngine(
                proj,
                writer_bypass,
                out,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge_fail,
                arc_review_interval=2,
            )
            with self.assertRaises(ArcReviewBrakeError) as ctx_bypass:
                engine_bypass.run(target_chapters=[1, 2, 3, 4], resume=True)
            self.assertEqual(ctx_bypass.exception.chapter, 2)
            self.assertEqual(len(writer_bypass.requests), 0)
            self.assertFalse((out / "chapters" / "chapter_0003.txt").exists())

            # Repairing chapter 2 (<= checkpoint_chapter 2) with unlock=True IS allowed!
            writer_repair = _ScriptedWriter(
                lambda req: f"傍晚南桥夜市，返修后第{req.chapter}章主线收紧，编号{req.chapter * 29}。"
            )
            judge_pass = PairwiseJudge(
                _QueuedJudgeProvider([{"verdict": "PASS", "problems": [], "summary": "返修后复检通过。"}]),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            engine_repair = NovelGenerationEngine(
                proj,
                writer_repair,
                out,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge_pass,
                arc_review_interval=2,
            )
            rep_manifest = engine_repair.run(target_chapters=[2], unlock=True)
            self.assertTrue(rep_manifest["all_gates_passed"])
            # Passing arc review at chapter 2 automatically cleared pending repair lock!
            self.assertEqual(load_arc_review_pending_repairs(out / "audit")["pending"], {})
            assert_no_blocking_arc_review_pending_repair(out / "audit", 3)

            # Now advancing to chapter 3 succeeds!
            writer_next = _ScriptedWriter(
                lambda req: f"傍晚南桥夜市，第{req.chapter}章顺利续写，编号{req.chapter * 41}。"
            )
            engine_next = NovelGenerationEngine(
                proj,
                writer_next,
                out,
                checker=_SentinelChecker(),
                blueprint=bp,
                arc_judge=judge_pass,
                arc_review_interval=2,
            )
            next_manifest = engine_next.run(target_chapters=[3], resume=True)
            self.assertEqual(next_manifest["chapter_count"], 1)
            self.assertTrue((out / "chapters" / "chapter_0003.txt").is_file())

    def test_repair_context_by_chapter_injects_bidirectional_constraints_into_prompts(self) -> None:
        proj = _project(num_chapters=2, max_rewrite_retries=1)
        attempt_seen = {"ch2": 0}

        def _write(req: LLMRequest) -> str:
            if req.chapter == 1:
                return "傍晚南桥夜市，第1章结尾许青川将铜牌收入木盒。"
            attempt_seen["ch2"] += 1
            if attempt_seen["ch2"] == 1:
                return "[FORCE_FAIL] 第2章初稿触发一次重写以验证 rewrite prompt 透传。"
            return "傍晚古玩巷口，第2章顺利承接木盒铜牌并衔接到下一章开头。"

        writer = _ScriptedWriter(_write)
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(proj, writer, tmp, checker=_SentinelChecker())
            prev_anchor = "【上一章尾锚点】许青川扣紧木盒铜牌，抬头望向旧仓西墙。"
            next_anchor = "【下一章头锚点】次日午后老街青瓦铺开门，铜牌摆在桌面中央。"
            directives = ["禁止出现假账本", "保持铜牌始终在许青川手中"]
            manifest = engine.run(
                repair_context_by_chapter={
                    2: {
                        "prev_chapter_ending_constraint": prev_anchor,
                        "next_chapter_opening_constraint": next_anchor,
                        "repair_directives": directives,
                    }
                }
            )
            self.assertTrue(manifest["all_gates_passed"])
            # 1 request for ch1, 2 requests for ch2 (draft + rewrite)
            ch2_reqs = [r for r in writer.requests if r.chapter == 2]
            self.assertEqual(len(ch2_reqs), 2)
            for req in ch2_reqs:
                self.assertIn(prev_anchor, req.user_prompt)
                self.assertIn(next_anchor, req.user_prompt)
                self.assertIn("禁止出现假账本", req.user_prompt)
                self.assertIn("保持铜牌始终在许青川手中", req.user_prompt)

    def test_single_chapter_deterministic_ledger_and_continuity_prechecks_trigger_rewrite(self) -> None:
        # 1. Deterministic ledger precheck catches empty follower account and triggers rewrite
        scenes_ledger = [
            _scene(
                1,
                ledger_mutations=[LedgerMutation(ledger_key="followers", delta=3000, reason="直播爆火")],
            )
        ]
        proj_l = _project(scenes=scenes_ledger, max_rewrite_retries=1)
        calls_l = {"n": 0}

        def _write_ledger(req: LLMRequest) -> str:
            calls_l["n"] += 1
            if calls_l["n"] == 1:
                return "傍晚南桥夜市，许青川独自收拾木桌回家，街上冷清无事。"
            return "傍晚南桥夜市，许青川开播连麦当场破局，直播间热度飙升，账号一举涨粉三千人。"

        writer_l = _ScriptedWriter(_write_ledger)
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(proj_l, writer_l, tmp, checker=_SentinelChecker())
            manifest = engine.run()
            self.assertTrue(manifest["all_gates_passed"])
            self.assertEqual(len(writer_l.requests), 2)
            self.assertEqual(manifest["chapters"][0]["attempts_used"], 2)

        # 2. Deterministic continuity precheck catches time-of-day contradiction and triggers rewrite
        scenes_cont = [
            _scene(1, location_time="傍晚六点，南桥夜市"),
            _scene(2, location_time="次日清晨七点，古玩巷早市"),
        ]
        proj_c = _project(scenes=scenes_cont, max_rewrite_retries=1)
        calls_c = {"ch2": 0}

        def _write_cont(req: LLMRequest) -> str:
            if req.chapter == 1:
                return "傍晚六点，晚霞映亮南桥夜市，许青川收起旧木牌。\n\n夜摊刚落幕，巷口归于平静。"
            calls_c["ch2"] += 1
            if calls_c["ch2"] == 1:
                return "子时后半夜，夜色正浓，路灯下古玩巷空无一人。\n\n许青川摸黑走进暗巷查探。"
            return "次日清晨七点，晨光洒满古玩巷早市，许青川早早推开木门查账。\n\n街坊陆续路过摊前。"

        writer_c = _ScriptedWriter(_write_cont)
        with tempfile.TemporaryDirectory() as tmp:
            engine = NovelGenerationEngine(proj_c, writer_c, tmp, checker=_SentinelChecker())
            manifest = engine.run()
            self.assertTrue(manifest["all_gates_passed"])
            ch2_reqs = [r for r in writer_c.requests if r.chapter == 2]
            self.assertEqual(len(ch2_reqs), 2)

    def test_optional_continuity_judge_blocks_adjacent_gap_and_triggers_rewrite(self) -> None:
        proj = _project(num_chapters=2, max_rewrite_retries=1)
        calls = {"ch2": 0}

        def _write(req: LLMRequest) -> str:
            if req.chapter == 1:
                return "傍晚南桥夜市，许青川把那枚铜牌锁进仓库铁箱后转身离开。"
            calls["ch2"] += 1
            if calls["ch2"] == 1:
                return "傍晚古玩巷口，许青川直接从裤兜掏出那枚铜牌摆在桌面。"
            return "傍晚古玩巷口，许青川先回仓库打开铁箱取出铜牌，再折返摆摊。"

        writer = _ScriptedWriter(_write)
        cont_prov = _QueuedJudgeProvider(
            [
                {
                    "verdict": "FAIL",
                    "issues": [
                        {
                            "prev_chapter": 1,
                            "next_chapter": 2,
                            "dimension": "props",
                            "severity": "P0",
                            "evidence": "第1章铜牌已锁进铁箱，第2章直接从裤兜掏出造成吃书。",
                            "repair_hint": "补写回仓库开箱取铜牌的过程。",
                        }
                    ],
                    "summary": "第1->2章核心道具位置矛盾。",
                },
                {
                    "verdict": "PASS",
                    "issues": [],
                    "summary": "重写后道具承接严密。",
                },
            ]
        )
        cont_judge = PairwiseJudge(
            cont_prov,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            engine = NovelGenerationEngine(
                proj,
                writer,
                out,
                checker=_SentinelChecker(),
                continuity_judge=cont_judge,
                enforce_continuity_gate=True,
            )
            manifest = engine.run()
            self.assertTrue(manifest["all_gates_passed"])
            self.assertEqual(len(cont_prov.requests), 2)
            self.assertEqual(manifest["chapters"][1]["attempts_used"], 2)
            self.assertTrue((out / "audit" / "ch0002_attempt1_continuity.json").is_file())
            self.assertTrue((out / "audit" / "ch0002_attempt2_continuity.json").is_file())

    def test_rebuild_manuscript_artifacts_reconstructs_pure_and_reader_files(self) -> None:
        proj = _project(num_chapters=2, max_rewrite_retries=0)
        writer = _ScriptedWriter(lambda req: f"傍晚南桥夜市，第{req.chapter}章原始正文。")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            NovelGenerationEngine(proj, writer, out, checker=_SentinelChecker()).run()
            ch2_path = out / "chapters" / "chapter_0002.txt"
            ch2_path.write_text("傍晚古玩巷口，第2章返修后的新正文。", encoding="utf-8")

            rebuilt = rebuild_manuscript_artifacts(proj, out)
            self.assertEqual(rebuilt["completed_chapters"], [1, 2])
            pure_txt = Path(rebuilt["manuscript_pure"]).read_text(encoding="utf-8")
            reader_md = Path(rebuilt["manuscript_reader"]).read_text(encoding="utf-8")
            self.assertIn("第2章返修后的新正文", pure_txt)
            self.assertIn("第2章返修后的新正文", reader_md)
            self.assertIn("## 第 2 章", reader_md)

    def test_static_guard_no_strict_arc_review_false_in_production_src(self) -> None:
        import ast

        offenders: List[str] = []
        for py_file in sorted((REPO_ROOT / "src" / "xiaoshuo_bot").rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if (
                            kw.arg == "strict_arc_review"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is False
                        ):
                            offenders.append(
                                f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: call passes strict_arc_review=False"
                            )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args_all = list(node.args.args) + list(node.args.kwonlyargs)
                    pos_defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(
                        node.args.defaults
                    )
                    defaults_all = pos_defaults + list(node.args.kw_defaults)
                    for arg_obj, default_val in zip(args_all, defaults_all):
                        if (
                            arg_obj.arg == "strict_arc_review"
                            and isinstance(default_val, ast.Constant)
                            and default_val.value is False
                        ):
                            offenders.append(
                                f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: def {node.name} defaults strict_arc_review=False"
                            )
        self.assertEqual(
            offenders,
            [],
            f"Production source code must NEVER disable strict_arc_review=False: {offenders}",
        )


if __name__ == "__main__":
    unittest.main()
