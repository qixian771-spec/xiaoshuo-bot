from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Callable, List
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xiaoshuo_bot.continuity import extract_adjacent_slice
from xiaoshuo_bot.judge import (
    ContinuityJudgeResult,
    JudgeResponseError,
    LedgerAlignmentResult,
    PairwiseJudge,
    SameModelJudgeError,
    VALID_VOLUME_HEALTH_CHECK_IDS,
)
from xiaoshuo_bot.llm.base import LLMProvider, LLMRequest, LLMResponse


class _StubJudgeProvider(LLMProvider):
    def __init__(self, responder: Callable[[LLMRequest, int], str]) -> None:
        self._responder = responder
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            request_id=request.request_id,
            content=self._responder(request, len(self.requests)),
            model=str(request.metadata.get("model") or "wb/mimo-v2.6-pro"),
            provider="stub",
        )


class TestR4ArcReviewAbsoluteChapterNumbers(unittest.TestCase):
    def test_arc_review_uses_absolute_chapter_numbers_and_rejects_relative_indices_with_retry(self) -> None:
        # Attempt 1 erroneously returns relative indices [1, 2] instead of [12..22]; Attempt 2 fixes to [15, 16]
        def _responder(req: LLMRequest, n: int) -> str:
            if n == 1:
                return json.dumps(
                    {
                        "verdict": "FAIL",
                        "problems": [
                            {"type": "同质化", "chapters": [1, 2], "evidence": "误输出相对章号1和2"}
                        ],
                        "summary": "第1~2章同质化。",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "verdict": "FAIL",
                    "problems": [
                        {"type": "同质化", "chapters": [15, 16], "evidence": "第15与第16章连续重复水军闹摊套路"}
                    ],
                    "summary": "第15~16章存在同质化，需按真实章号返修。",
                },
                ensure_ascii=False,
            )

        provider = _StubJudgeProvider(_responder)
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        ch_nums = list(range(12, 23))
        chapters = [f"第{ch}章夜市正文内容。" for ch in ch_nums]
        verdict = judge.arc_review(
            chapters,
            {"index": 1, "protagonist_goal": "破局古玩仓"},
            chapter_numbers=ch_nums,
        )
        self.assertEqual(verdict.verdict, "FAIL")
        self.assertEqual(verdict.problems[0]["chapters"], [15, 16])
        self.assertEqual(len(provider.requests), 2)
        # Prompt must annotate absolute chapter numbers "--- 第 12 章 ---" .. "--- 第 22 章 ---"
        self.assertIn("--- 第 12 章 ---", provider.requests[0].user_prompt)
        self.assertIn("--- 第 22 章 ---", provider.requests[0].user_prompt)
        self.assertNotIn("第 1 章样本", provider.requests[0].user_prompt)
        # Accounting LLMRequest.chapter must record window end chapter (22), NOT len(chapters) (11)
        self.assertEqual(provider.requests[0].chapter, 22)
        self.assertEqual(provider.requests[0].metadata["chapter_numbers"], ch_nums)
        self.assertIn("禁止使用相对序号", provider.requests[1].user_prompt)

    def test_arc_review_fails_after_exhausting_retry_on_persistent_relative_chapter_numbers(self) -> None:
        provider = _StubJudgeProvider(
            lambda req, n: json.dumps(
                {
                    "verdict": "FAIL",
                    "problems": [{"type": "原地踏步", "chapters": [2, 3], "evidence": "坚持用相对序号"}],
                    "summary": "相对序号错误。",
                },
                ensure_ascii=False,
            )
        )
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        with self.assertRaises(JudgeResponseError) as ctx:
            judge.arc_review(
                ["第23章正文。", "第24章正文。"],
                {"index": 1},
                chapter_numbers=[23, 24],
            )
        self.assertIn("窗口外非法章号", str(ctx.exception))
        self.assertEqual(len(provider.requests), 2)

    def test_arc_review_validates_chapter_numbers_length_and_duplicates(self) -> None:
        provider = _StubJudgeProvider(lambda req, n: "{}")
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        with self.assertRaises(ValueError):
            judge.arc_review(["a", "b"], {"index": 1}, chapter_numbers=[12])
        with self.assertRaises(ValueError):
            judge.arc_review(["a", "b"], {"index": 1}, chapter_numbers=[12, 12])
        with self.assertRaises(ValueError):
            judge.arc_review(["a"], {"index": 1}, chapter_numbers=[True])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            judge.arc_review(["a"], {"index": 1}, chapter_numbers="12")  # type: ignore[arg-type]


class TestR4LedgerAlignmentReview(unittest.TestCase):
    def test_ledger_alignment_pass_fail_and_contract_retry(self) -> None:
        entries = [
            {
                "chapter": 4,
                "title": "后巷查账",
                "text": "他收了一百五十元卦金，随即付给陈阿强一千二百五十元带路费。",
                "ledger_mutations": [{"ledger_key": "cash", "delta": 150, "reason": "当夜三卦"}],
                "deterministic_flags": [{"rule_id": "LEDGER_DIRECTION_SUSPECT", "severity": "WARNING"}],
            },
            {
                "chapter": 15,
                "title": "拆穿水军",
                "text": "老头放了两张大票，陈阿强说两千块明儿转你。",
                "ledger_mutations": [{"ledger_key": "cash", "delta": 2200, "reason": ""}],
            },
        ]

        # Attempt 1 returns invalid chapter 99 -> retries once -> Attempt 2 returns valid FAIL
        def _responder(req: LLMRequest, n: int) -> str:
            if n == 1:
                return json.dumps(
                    {
                        "verdict": "FAIL",
                        "issues": [
                            {
                                "chapter": 99,
                                "ledger_key": "cash",
                                "evidence": "章号写错了",
                                "repair_hint": "修正章号",
                            }
                        ],
                        "summary": "存在问题。",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "verdict": "FAIL",
                    "issues": [
                        {
                            "chapter": 4,
                            "ledger_key": "cash",
                            "evidence": "实付陈阿强1250元却记净增+150元，方向倒挂",
                            "repair_hint": "将第4章cash改为净-1100元并补全reason",
                        },
                        {
                            "chapter": 15,
                            "ledger_key": "cash",
                            "evidence": "两千元跑腿费明确写明儿转，不应计入当章入账",
                            "repair_hint": "扣除提前记账的两千元并严守看事五十摊规",
                        },
                    ],
                    "summary": "第4章方向倒挂、第15章延迟到账提前入账。",
                },
                ensure_ascii=False,
            )

        provider = _StubJudgeProvider(_responder)
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        res = judge.ledger_alignment_review(entries)
        self.assertIsInstance(res, LedgerAlignmentResult)
        self.assertEqual(res.verdict, "FAIL")
        self.assertEqual(len(res.issues), 2)
        self.assertEqual([i["chapter"] for i in res.issues], [4, 15])
        self.assertEqual(len(provider.requests), 2)
        self.assertEqual(provider.requests[0].chapter, 15)
        self.assertEqual(provider.requests[0].metadata["judge_task"], "ledger_alignment_review")

        # Clean PASS path
        pass_provider = _StubJudgeProvider(
            lambda req, n: json.dumps(
                {"verdict": "PASS", "issues": [], "summary": "全部章节账实一致。"},
                ensure_ascii=False,
            )
        )
        judge_ok = PairwiseJudge(
            pass_provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        res_ok = judge_ok.ledger_alignment_review([entries[0]])
        self.assertEqual(res_ok.verdict, "PASS")
        self.assertEqual(res_ok.issues, [])

    def test_ledger_alignment_blocks_same_family_self_review_and_invalid_inputs(self) -> None:
        provider = _StubJudgeProvider(lambda req, n: "{}")
        with self.assertRaises(SameModelJudgeError):
            PairwiseJudge(
                provider,
                judge_model="wb/deepseek-v4.1-flash",
                writer_model="deepseek-chat",
            )
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        # Even if judge_model attribute is mutated post-init, method still blocks self-judging
        judge.judge_model = "deepseek-v4.1-flash"
        with self.assertRaises(SameModelJudgeError):
            judge.ledger_alignment_review(
                [{"chapter": 1, "text": "正文。", "ledger_mutations": []}]
            )
        judge.judge_model = "wb/mimo-v2.6-pro"
        with self.assertRaises(ValueError):
            judge.ledger_alignment_review([])
        with self.assertRaises(ValueError):
            judge.ledger_alignment_review([{"chapter": 1, "text": "   ", "ledger_mutations": []}])


class TestR4ContinuityReviewAndVolumeHealthUpgrade(unittest.TestCase):
    def test_continuity_review_p0_p1_fail_vs_p2_only_pass_and_contract_retry(self) -> None:
        slc = extract_adjacent_slice(
            prev_chapter=23,
            prev_text="杂物筐里翻出沾猪血工装与假账，全程没有直播也没有铜牌。",
            next_chapter=24,
            next_text="灯串刚亮，围观人群开口追问昨晚直播切片与摊箱夹缝里的铜牌。",
        )

        # 1. P0 props contradiction -> FAIL
        def _responder(req: LLMRequest, n: int) -> str:
            if n == 1:
                # Invalid verdict PASS despite P0 -> triggers 1 schema retry
                return json.dumps(
                    {
                        "verdict": "PASS",
                        "issues": [
                            {
                                "prev_chapter": 23,
                                "next_chapter": 24,
                                "dimension": "props",
                                "severity": "P0",
                                "evidence": "23章为血衣假账无铜牌，24章追问铜牌与直播切片",
                                "repair_hint": "24章开篇改为承接血衣栽赃",
                            }
                        ],
                        "summary": "矛盾裁决。",
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "verdict": "FAIL",
                    "issues": [
                        {
                            "prev_chapter": 23,
                            "next_chapter": 24,
                            "dimension": "props",
                            "severity": "P0",
                            "evidence": "23章为血衣假账无铜牌，24章追问铜牌与直播切片",
                            "repair_hint": "24章开篇改为承接血衣栽赃并呼应明晚烧墙",
                        }
                    ],
                    "summary": "23->24存在P0级核心道具与剧情吃书。",
                },
                ensure_ascii=False,
            )

        provider = _StubJudgeProvider(_responder)
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        res = judge.continuity_review([slc])
        self.assertIsInstance(res, ContinuityJudgeResult)
        self.assertEqual(res.verdict, "FAIL")
        self.assertEqual(res.issues[0]["dimension"], "props")
        self.assertEqual(res.issues[0]["severity"], "P0")
        self.assertEqual(len(provider.requests), 2)
        self.assertEqual(provider.requests[0].chapter, 24)
        self.assertEqual(provider.requests[0].metadata["pairs"], [[23, 24]])

        # 2. P2-only issue -> PASS (only P0/P1 trigger FAIL)
        p2_provider = _StubJudgeProvider(
            lambda req, n: json.dumps(
                {
                    "verdict": "PASS",
                    "issues": [
                        {
                            "prev_chapter": 23,
                            "next_chapter": 24,
                            "dimension": "timeline",
                            "severity": "P2",
                            "evidence": "转场略快，但无逻辑矛盾",
                            "repair_hint": "",
                        }
                    ],
                    "summary": "无P0/P1冲突，仅1处轻微P2建议。",
                },
                ensure_ascii=False,
            )
        )
        judge_p2 = PairwiseJudge(
            p2_provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        res_p2 = judge_p2.continuity_review([slc])
        self.assertEqual(res_p2.verdict, "PASS")
        self.assertEqual(len(res_p2.issues), 1)
        self.assertEqual(res_p2.issues[0]["severity"], "P2")

        # 3. Unknown dimension or out-of-range pair fails after retry
        bad_provider = _StubJudgeProvider(
            lambda req, n: json.dumps(
                {
                    "verdict": "FAIL",
                    "issues": [
                        {
                            "prev_chapter": 1,
                            "next_chapter": 2,
                            "dimension": "props",
                            "severity": "P1",
                            "evidence": "越界章对",
                            "repair_hint": "修",
                        }
                    ],
                    "summary": "越界。",
                },
                ensure_ascii=False,
            )
        )
        judge_bad = PairwiseJudge(
            bad_provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        with self.assertRaises(JudgeResponseError):
            judge_bad.continuity_review([slc])
        self.assertEqual(len(bad_provider.requests), 2)

    def test_volume_health_review_uses_chapter_end_accounting_and_mentions_ledger_and_continuity_audit(self) -> None:
        provider = _StubJudgeProvider(
            lambda req, n: json.dumps(
                {
                    "verdict": "PASS",
                    "checks": [
                        {
                            "id": cid,
                            "status": "PASS",
                            "chapters": [],
                            "evidence": "通过",
                            "repair_hint": "",
                        }
                        for cid in VALID_VOLUME_HEALTH_CHECK_IDS
                    ],
                    "summary": "全卷六项达标。",
                },
                ensure_ascii=False,
            )
        )
        judge = PairwiseJudge(
            provider,
            judge_model="wb/mimo-v2.6-pro",
            writer_model="wb/deepseek-v4.1-flash",
        )
        judge.volume_health_review(
            ["第41章正文。", "第42章正文。"],
            {"index": 2, "title": "茶室连麦", "chapter_start": 41, "chapter_end": 75},
            deterministic_summary={"ledger_audit": {"passed": True}, "continuity_audit": {"passed": True}},
        )
        req = provider.requests[0]
        self.assertEqual(req.chapter, 75)
        self.assertIn("ledger_audit", req.system_prompt)
        self.assertIn("continuity_audit", req.system_prompt)


if __name__ == "__main__":
    unittest.main()
