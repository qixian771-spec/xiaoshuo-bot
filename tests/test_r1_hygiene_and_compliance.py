from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xiaoshuo_bot.checker import AITicChecker
from xiaoshuo_bot.models import ProjectMeta, ProjectValidationError
from xiaoshuo_bot.sanitizers import (
    TEXT_HYGIENE_PATTERNS,
    fictionalize_modern_terms,
    scan_compliance,
    scan_modern_identifiers,
    scan_text_hygiene,
)


def _tomato_meta(*, panel_policy: str = "forbid", contract_track: str = "serial_20k") -> ProjectMeta:
    return ProjectMeta(
        project_id="r1_hygiene_proj",
        title="南门夜市旧账",
        genre="都市脑洞",
        synopsis="测试文本卫生与合规门禁",
        default_pov_character="mc",
        author_level="lv2_plus",
        contract_track=contract_track,
        pov_mode="third_limited",
        panel_policy=panel_policy,
        genre_id="urban_brainhole",
    )


class TestR1ComplianceLawEnforcementPatch(unittest.TestCase):
    def test_catches_standalone_jingyuan_and_gongan_without_duplicate_gonganbu(self) -> None:
        # 1. 警员 -> ORG_LAW_ENFORCEMENT + SAFE_001
        hits_jy = scan_modern_identifiers("门口站着两名警员，手里拿着登记簿。")
        self.assertEqual([h.rule_id for h in hits_jy], ["ORG_LAW_ENFORCEMENT"])
        self.assertEqual(hits_jy[0].matched_text, "警员")
        self.assertEqual(hits_jy[0].severity, "CRITICAL")
        self.assertIn("巡捕", hits_jy[0].suggestion)

        # 2. 独立公安 -> ORG_LAW_ENFORCEMENT
        hits_ga = scan_modern_identifiers("摊主急得要找公安来评理，旁边人连忙拦住。")
        self.assertEqual([h.rule_id for h in hits_ga], ["ORG_LAW_ENFORCEMENT"])
        self.assertEqual(hits_ga[0].matched_text, "公安")
        self.assertEqual(hits_ga[0].severity, "CRITICAL")

        # 3. 公安部 -> 仅命中 ORG_GOV_PARTY，不与 ORG_LAW_ENFORCEMENT 重复命中
        hits_gab = scan_modern_identifiers("文件落款盖着公安部的印章。")
        self.assertEqual([h.rule_id for h in hits_gab], ["ORG_GOV_PARTY"])
        self.assertEqual(hits_gab[0].matched_text, "公安部")

        # 4. 公安局 / 公安干警 保持完整词匹配（不被短词截断）
        hits_full = scan_modern_identifiers("他从公安局出来时，门口几名公安干警正在核对证件。")
        self.assertEqual([h.matched_text for h in hits_full], ["公安局", "公安干警"])
        self.assertTrue(all(h.rule_id == "ORG_LAW_ENFORCEMENT" for h in hits_full))

        # 5. scan_compliance 与 AITicChecker 均以 CRITICAL 拦截
        checker = AITicChecker(contract_track="serial_20k", panel_policy="forbid")
        for sample in ("巷口来了两位警员。", "老周转身就去叫公安。"):
            with self.subTest(sample=sample):
                comp_hits = scan_compliance(sample)
                self.assertEqual(len(comp_hits), 1)
                self.assertEqual(comp_hits[0].severity, "CRITICAL")
                rep = checker.scan(sample, chapter=2)
                self.assertFalse(rep.passed)
                self.assertIn("SAFE_001", {v.rule_id for v in rep.violations})

    def test_benign_police_adjacent_words_and_fictionalize_safety(self) -> None:
        clean = "他警惕地按下桌角警铃，拨通报警电话，又把市局巡捕的联系卡收进兜里。"
        self.assertEqual(scan_compliance(clean), [])

        replaced = fictionalize_modern_terms("警员和公安赶到现场，与公安部无关。")
        self.assertIn("巡捕和巡捕赶到现场", replaced)
        self.assertIn("公安部无关", replaced)


class TestR1ScanTextHygiene(unittest.TestCase):
    def test_text_hygiene_patterns_constant_exposed(self) -> None:
        rule_ids = {rid for rid, _, _ in TEXT_HYGIENE_PATTERNS}
        self.assertEqual(
            rule_ids,
            {"HYG_META_WORD", "HYG_ASCII_PUNCT", "HYG_BRACKET", "HYG_CORNER_QUOTE"},
        )

    def test_meta_words_caught_as_critical(self) -> None:
        for word in ("金手指", "主角", "反派", "爽点", "套路", "工具人"):
            with self.subTest(word=word):
                hits = scan_text_hygiene(f"他心里嘀咕这{word}设计得不对劲。")
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].rule_id, "HYG_META_WORD")
                self.assertEqual(hits[0].category, "TEXT_HYGIENE")
                self.assertEqual(hits[0].severity, "CRITICAL")
                self.assertEqual(hits[0].matched_text, word)

    def test_meta_words_in_dialogue_are_not_narration_leaks(self) -> None:
        # Trial chapter 27: a character saying "主角" in dialogue was rejected.
        self.assertEqual(scan_text_hygiene("他笑了笑：“你当自己是电影主角？”"), [])
        hits = scan_text_hygiene("“走吧。”主角转身离开。")
        self.assertEqual([h.rule_id for h in hits], ["HYG_META_WORD"])

    def test_ascii_punctuation_caught_while_exempting_time_plate_and_decimal(self) -> None:
        for ch in (",", ";", "?", "!", '"'):
            with self.subTest(char=ch):
                hits = scan_text_hygiene(f"许青川抬头看了他一眼{ch}没有说话。")
                self.assertEqual([h.rule_id for h in hits], ["HYG_ASCII_PUNCT"])
                self.assertEqual(hits[0].matched_text, ch)
                self.assertEqual(hits[0].severity, "CRITICAL")

        clean = (
            "手机屏幕停在 22:59，巷口那辆黑色轿车的车牌写着江A·7K3F2。\n\n"
            "过磅单上的净重标着 3.5 公斤，许青川把单据折进兜里，开口道：“记清楚了。”"
        )
        self.assertEqual(scan_text_hygiene(clean), [])

    def test_brackets_respect_panel_policy(self) -> None:
        text_full = "【提示：当前功德加五十】\n\n他抬眼看向门口。"
        hits_forbid = scan_text_hygiene(text_full, panel_policy="forbid")
        self.assertEqual([h.rule_id for h in hits_forbid], ["HYG_BRACKET", "HYG_BRACKET"])

        hits_allow = scan_text_hygiene(text_full, panel_policy="allow_system_tag")
        self.assertEqual(hits_allow, [])

        # ASCII brackets [ ] are ALWAYS blocked regardless of panel_policy
        text_sq = "他在本子上写下[待核对]三个字。"
        for policy in ("forbid", "allow_system_tag"):
            with self.subTest(policy=policy):
                hits_sq = scan_text_hygiene(text_sq, panel_policy=policy)
                self.assertEqual([h.rule_id for h in hits_sq], ["HYG_BRACKET", "HYG_BRACKET"])

    def test_corner_quotes_and_unbalanced_chinese_quotes(self) -> None:
        corner_text = "账册扉页上印着「相面篇」与『旧录』两行墨字。"
        hits_corner = scan_text_hygiene(corner_text)
        self.assertEqual(len(hits_corner), 4)
        self.assertTrue(all(h.rule_id == "HYG_CORNER_QUOTE" for h in hits_corner))
        self.assertEqual(scan_text_hygiene(corner_text, allow_corner_quotes=True), [])

        # Missing closing quote
        missing_close = "“今晚子时别走这条巷子。\n\n许青川压低帽檐快步拐进灯影里。"
        hits_open = scan_text_hygiene(missing_close)
        self.assertEqual([h.rule_id for h in hits_open], ["HYG_UNBALANCED_QUOTE"])
        self.assertEqual(hits_open[0].severity, "CRITICAL")
        self.assertEqual(hits_open[0].start, 0)

        # Extra closing quote
        extra_close = "许青川把木牌拍在青布上：“五十块，先扫码。””"
        hits_close = scan_text_hygiene(extra_close)
        self.assertEqual([h.rule_id for h in hits_close], ["HYG_UNBALANCED_QUOTE"])
        self.assertEqual(hits_close[0].start, len(extra_close) - 1)

        # Balanced multi-turn quotes pass cleanly
        balanced = "“先扫码。”他说。\n\n“扫完了，你快看。”妇人把手机递到灯下。"
        self.assertEqual(scan_text_hygiene(balanced), [])

    def test_invalid_arguments_raise_without_fallback(self) -> None:
        with self.assertRaises(TypeError):
            scan_text_hygiene(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scan_text_hygiene("正文。", panel_policy="invalid")
        with self.assertRaises(TypeError):
            scan_text_hygiene("正文。", allow_corner_quotes="yes")  # type: ignore[arg-type]


class TestR1CheckerTextHygieneIntegration(unittest.TestCase):
    def test_non_legacy_track_enables_text_hygiene_by_default(self) -> None:
        checker = AITicChecker()
        meta = _tomato_meta(panel_policy="forbid", contract_track="serial_20k")

        cases = [
            ("他嘟囔这套路早看腻了。", "HYG_META_WORD"),
            ("“真的假的?”陈阿强瞪着手机屏幕。", "HYG_ASCII_PUNCT"),
            ("账簿首页写着「相面篇」三个字。", "HYG_CORNER_QUOTE"),
            ("“今夜别去旧码头。", "HYG_UNBALANCED_QUOTE"),
            ("桌角压着一张[旧单据]复印件。", "HYG_BRACKET"),
        ]
        for text, expected_rule in cases:
            with self.subTest(expected_rule=expected_rule):
                rep = checker.scan(text, project_meta=meta, chapter=2)
                self.assertFalse(rep.passed, f"Expected {expected_rule} to block: {text}")
                matched = [v for v in rep.violations if v.rule_id == expected_rule]
                self.assertTrue(matched, f"Missing {expected_rule} in {rep.violations}")
                self.assertEqual(matched[0].category, "TEXT_HYGIENE_VIOLATION")
                self.assertEqual(matched[0].severity, "CRITICAL")

    def test_allow_system_tag_and_clean_format_exemptions_pass(self) -> None:
        checker = AITicChecker()
        meta_panel = _tomato_meta(panel_policy="allow_system_tag", contract_track="serial_20k")
        good_panel = (
            "【叮！当前功德值增加五十点，解锁近距辨伪。】\n\n"
            "手机跳到 22:59，窗外驶过一辆车牌江A·7K3F2的货车，过磅单写着 3.5 吨。\n\n"
            "“收摊吧。”许青川把木尺压在青布边沿。"
        )
        rep_ok = checker.scan(good_panel, project_meta=meta_panel, chapter=2)
        self.assertTrue(rep_ok.passed, f"Unexpected violations: {rep_ok.violations}")

        # ASCII [ ] still rejected even under allow_system_tag
        bad_sq = "【叮！系统已开启】\n\n他在单据角落写下[补录]二字。"
        rep_sq = checker.scan(bad_sq, project_meta=meta_panel, chapter=2)
        self.assertFalse(rep_sq.passed)
        self.assertIn("HYG_BRACKET", {v.rule_id for v in rep_sq.violations})

    def test_legacy_track_defaults_off_but_explicit_override_works(self) -> None:
        legacy_checker = AITicChecker(contract_track="legacy")
        corner_sample = "「你终于来了。」林晚把铜壳怀表放在绒布上。"
        rep_default = legacy_checker.scan(corner_sample)
        self.assertTrue(rep_default.passed, f"Legacy default should allow corner quotes: {rep_default.violations}")

        rep_override = legacy_checker.scan(corner_sample, check_text_hygiene=True)
        self.assertFalse(rep_override.passed)
        self.assertIn("HYG_CORNER_QUOTE", {v.rule_id for v in rep_override.violations})

        strict_legacy = AITicChecker(contract_track="legacy", check_text_hygiene=True)
        rep_strict = strict_legacy.scan(corner_sample)
        self.assertFalse(rep_strict.passed)
        self.assertIn("HYG_CORNER_QUOTE", {v.rule_id for v in rep_strict.violations})

        with self.assertRaises(ProjectValidationError):
            AITicChecker(check_text_hygiene="yes")  # type: ignore[arg-type]
        with self.assertRaises(ProjectValidationError):
            legacy_checker.scan("正文。", check_text_hygiene=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
