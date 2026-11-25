from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xiaoshuo_bot.blueprint import load_blueprint
from xiaoshuo_bot.blueprint_planner import (
    collect_blueprint_scene_errors,
    expand_blueprint_chapters,
)
from xiaoshuo_bot.blueprint_project import materialize_project
from xiaoshuo_bot.ledger_audit import (
    ChapterLedgerAuditInput,
    extract_chapter_ledger_manifest,
    mask_character_names,
    run_deterministic_ledger_check,
)
from xiaoshuo_bot.llm.base import LLMProvider, LLMRequest, LLMResponse
from xiaoshuo_bot.loader import load_project
from xiaoshuo_bot.models import CharacterAnchor, LedgerMutation, SceneOutline


BLUEPRINT_FIXTURE = ROOT / "tests" / "fixtures" / "blueprint_valid.yaml"
EXTRAS_FIXTURE = ROOT / "tests" / "fixtures" / "blueprint_project_extras.yaml"
OUTLINE_FIXTURE = ROOT / "tests" / "fixtures" / "blueprint_project_outline.yaml"


def _make_scene(
    chapter: int,
    mutations: List[LedgerMutation],
    *,
    title: str = "测试章",
) -> SceneOutline:
    return SceneOutline(
        chapter=chapter,
        scene_id=f"ch{chapter:04d}_audit",
        internal_title=title,
        public_title=title,
        pov_character="mc",
        active_characters=["mc", "qian"],
        active_assets=[],
        style_profile_ids=[],
        location_time="秋夜，南门夜市",
        events=["推进核心事件"],
        stop_condition="悬念落定停笔",
        ledger_mutations=mutations,
    )


def _make_bp_scene(chapter: int, *, ledger_mutations: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "chapter": chapter,
        "scene_id": f"ch{chapter:04d}_r2_scene",
        "internal_title": f"账实强检测试{chapter}",
        "public_title": f"夜市核账反杀{chapter}",
        "beat_type": "反手破局",
        "emotion_polarity": "mixed",
        "pov_character": "mc",
        "active_characters": ["mc", "detective_ally"],
        "active_assets": ["stall_wooden_sign"],
        "style_profile_ids": ["book_style"],
        "location_time": f"第{chapter}日夜，南桥夜市东口",
        "location_id": f"loc_r2_zone_{(chapter - 1) % 3 + 1}",
        "min_chars": 2100,
        "max_chars": 2500,
        "scene_goal": "核对古玩仓账本并固定物证",
        "scene_obstacle": "托儿阻拦摊前验货",
        "scene_outcome": "当众拆穿伪造单据并拿到新线索",
        "events": [
            "开摊后对方故意将做旧木牌拍在青布上挑衅。",
            "许青川转动算盘珠点破对方单据日期与墨痕矛盾。",
            "宋海潮带队登记物证，新的冷库线索在手机里弹出。",
        ],
        "stop_condition": "手机弹出威胁彩信时停笔。",
        "cliffhanger_hook": "手机屏幕弹出陌生监控截图，古玩仓后门正抬出铁箱。",
        "segment_comment_cue": "当场反杀假单据",
        "volume": 1,
        "calendar_days_elapsed": 1,
        "post_scene_asset_mutations": [],
        "ledger_mutations": ledger_mutations,
        "character_mutations": [],
        "expectation_directives": [],
    }


class _RetryBlueprintProvider(LLMProvider):
    def __init__(self) -> None:
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        import json

        self.requests.append(request)
        attempt = int(request.metadata["attempt"])
        if attempt == 1:
            muts = [{"ledger_key": "cash", "delta": 500}]  # missing reason!
        else:
            muts = [{"ledger_key": "cash", "delta": 500, "reason": "当晚实收十卦卦金"}]
        payload = {"scenes": [_make_bp_scene(4, ledger_mutations=muts)]}
        return LLMResponse(
            request_id=request.request_id,
            content=json.dumps(payload, ensure_ascii=False),
            model="fake-r2-planner",
            provider="fake",
            latency_sec=0.01,
        )


class TestR2DeterministicLedgerAudit(unittest.TestCase):
    def test_masks_person_names_like_qian_wanshun_and_catches_ch23_ch28_empty_ledgers(self) -> None:
        characters = {
            "mc": CharacterAnchor(id="mc", name="许青川", role="主角", personality="冷静", speech_style="简短"),
            "qian": CharacterAnchor(id="qian", name="钱万顺", role="反派", personality="阴狠", speech_style="嚣张"),
        }

        # Ch 23 style: mentions 钱万顺 / 钱老板 and 杂物筐血衣假账, ZERO real cash payment or livestream!
        ch23_text = (
            "灯串刚亮起来，摊边杂物筐里翻出一件沾着猪血的工装和半本假账。\n\n"
            "围观摊贩交头接耳，纷纷提起钱万顺和钱老板前几天放出的狠话。\n\n"
            "许青川合上蓝皮旧卦簿，冷眼盯住街口方向，手机屏幕亮起钱老板三个字。"
        )
        masked, resolved = mask_character_names(ch23_text, character_names=characters)
        self.assertIn("钱万顺", resolved)
        self.assertNotIn("钱万顺", masked)
        self.assertNotIn("钱老板", masked)

        ch23_scene = _make_scene(
            23,
            [
                LedgerMutation(ledger_key="cash", delta=5200.0, reason=""),
                LedgerMutation(ledger_key="followers", delta=12000.0, reason=""),
            ],
            title="杂物筐血衣栽赃",
        )
        res23 = run_deterministic_ledger_check(ch23_scene, ch23_text, character_names=characters)
        self.assertFalse(res23.passed)
        crit_ids = {f.rule_id for f in res23.critical_flags}
        warn_ids = {f.rule_id for f in res23.warning_flags}
        self.assertIn("LEDGER_CASH_EVENT_ABSENT", crit_ids)
        self.assertIn("LEDGER_FOLLOWER_EVENT_ABSENT", crit_ids)
        self.assertIn("LEDGER_REASON_MISSING", warn_ids)

        # Ch 28 style: late-night stakeout behind antique warehouse, zero stall income & zero video upload
        ch28_text = (
            "深夜十一点零七分，许青川蹲在货运斜坡对面的电线杆影子里。\n\n"
            "后门黄灯泡照出三道轮胎印，院里升起一阵烧纸焦味，阿强压低声音汇报铁箱抬进了西墙。"
        )
        ch28_scene = _make_scene(
            28,
            [
                LedgerMutation(ledger_key="cash", delta=300.0, reason="摊前临时卦金"),
                LedgerMutation(ledger_key="followers", delta=6500.0, reason="烧账剪辑流出涨粉"),
            ],
            title="夜蹲古玩仓",
        )
        res28 = run_deterministic_ledger_check(ch28_scene, ch28_text, character_names=characters)
        self.assertFalse(res28.passed)
        self.assertEqual(
            {f.rule_id for f in res28.critical_flags},
            {"LEDGER_CASH_EVENT_ABSENT", "LEDGER_FOLLOWER_EVENT_ABSENT"},
        )

    def test_catches_debt_event_absent_as_critical(self) -> None:
        text = "许青川收起青布折进挎包，穿过老街巷口回到出租屋，顺手拉上铁门插销。"
        scene = _make_scene(
            10,
            [LedgerMutation(ledger_key="yin_debt", delta=-1.0, reason="核销一笔阴债")],
        )
        res = run_deterministic_ledger_check(scene, text)
        self.assertFalse(res.passed)
        self.assertEqual([f.rule_id for f in res.critical_flags], ["LEDGER_DEBT_EVENT_ABSENT"])

    def test_flags_ch4_direction_reversal_and_ch15_delayed_payment_and_ch27_rejected_cash_as_warnings(self) -> None:
        # Ch 4 style: protagonist actually pays out 1250 to Chen Aqiang, only collects 150 -> net outflow, yet ledger claims +150
        ch4_text = (
            "收摊前许青川收了三卦共一百五十元卦金。\n\n"
            "进后巷前，他直接付给陈阿强一千二百五十元带路跑腿费，又在垃圾堆边核对货运单。"
        )
        ch4_scene = _make_scene(
            4,
            [LedgerMutation(ledger_key="cash", delta=150.0, reason="当夜三卦卦金")],
        )
        res4 = run_deterministic_ledger_check(ch4_scene, ch4_text)
        self.assertTrue(res4.passed)  # WARNING goes to strong model, not false CRITICAL
        self.assertIn("LEDGER_DIRECTION_SUSPECT", {f.rule_id for f in res4.warning_flags})

        # Ch 15 style: "两千整，打我卡上了，明儿转你" delayed payment recorded as immediate +2200 cash
        ch15_text = (
            "对方拍下两张大票放桌上。陈阿强又补了一句：“宋队把你两趟跑腿的账结了，两千整，打我卡上了，明儿转你。”\n\n"
            "直播间里水军带节奏被当场反转，弹幕瞬间刷屏涨粉。"
        )
        ch15_scene = _make_scene(
            15,
            [
                LedgerMutation(ledger_key="cash", delta=2200.0, reason=""),
                LedgerMutation(ledger_key="followers", delta=8000.0, reason="直播反转涨粉"),
            ],
        )
        res15 = run_deterministic_ledger_check(ch15_scene, ch15_text)
        self.assertTrue(res15.passed)
        warn_ids15 = {f.rule_id for f in res15.warning_flags}
        self.assertIn("LEDGER_DIRECTION_SUSPECT", warn_ids15)
        self.assertIn("LEDGER_REASON_MISSING", warn_ids15)

        # Ch 27 style: rejects 10,000 expedited cash yet ledger claims +5000
        ch27_text = "对方将一万元现金拍在青布上要插队加急，许青川连眼皮都没抬，直接原样退回桌上，连一分钱都没收。"
        ch27_scene = _make_scene(
            27,
            [LedgerMutation(ledger_key="cash", delta=5000.0, reason="误记加急费")],
        )
        res27 = run_deterministic_ledger_check(ch27_scene, ch27_text)
        self.assertIn("LEDGER_DIRECTION_SUSPECT", {f.rule_id for f in res27.warning_flags})

    def test_ch1_ch2_ch3_positive_samples_pass_with_zero_flags(self) -> None:
        ch1 = _make_scene(1, [LedgerMutation(ledger_key="cash", delta=50.0, reason="第1卦五十元卦金")])
        txt1 = "“看事五十，先扫码。”顾客扫完收款码付了五十元，许青川抬头点破对方袖口里的暗纹。"

        ch2 = _make_scene(
            2,
            [
                LedgerMutation(ledger_key="cash", delta=50.0, reason="第2卦五十元卦金"),
                LedgerMutation(ledger_key="yin_debt", delta=-2.0, reason="巡捕坐实两卦，阴债减二"),
            ],
        )
        txt2 = (
            "陈阿强拍下五十元现金在青布上。巡捕当场押走通缉犯后，"
            "许青川右手腕内侧一凉，暗墨旧印里第二道黑线化了，剩三十四笔。"
        )

        ch3 = _make_scene(
            3,
            [
                LedgerMutation(ledger_key="cash", delta=1422.0, reason="卦金加激励金扣房租与面钱净增"),
                LedgerMutation(ledger_key="yin_debt", delta=-1.0, reason="第3卦坐实消一笔阴债"),
                LedgerMutation(ledger_key="followers", delta=12000.0, reason="同城热搜与官方通报涨粉"),
            ],
        )
        txt3 = (
            "巡捕房到账三千元线索激励金，加上五十元卦金，他先补交了一千六百元房租，又吃了碗二十八元的牛肉面。\n\n"
            "手腕上的阴债红印再次淡了一分，旧卦簿第一页渗出墨字。\n\n"
            "同一晚同城热搜与官方通报刷屏，评论区转发破万，他的账号一夜涨粉。"
        )

        manifest = extract_chapter_ledger_manifest(
            [ch1, ch2, ch3],
            {1: txt1, 2: txt2, 3: txt3},
            character_names=["许青川", "钱万顺"],
        )
        self.assertTrue(manifest["passed"], f"Unexpected flags: {manifest}")
        self.assertEqual(manifest["chapter_count"], 3)
        self.assertEqual(manifest["chapters_with_mutations"], 3)
        self.assertEqual(manifest["critical_count"], 0)
        self.assertEqual(manifest["warning_count"], 0)
        self.assertTrue(manifest["chapters"][0]["evidence_sentences"]["cash"])
        self.assertTrue(manifest["chapters"][1]["evidence_sentences"]["yin_debt"])
        self.assertTrue(manifest["chapters"][2]["evidence_sentences"]["followers"])

    def test_extract_manifest_supports_audit_input_and_rejects_bad_types(self) -> None:
        entry = ChapterLedgerAuditInput(
            chapter=6,
            title="空账测试",
            text="老太太把香灰包放在矮凳边，低声问起儿子失踪当晚的旧事。",
            ledger_mutations=({"ledger_key": "cash", "delta": 200.0, "reason": "无源卦金", "breakthrough": False},),
        )
        manifest = extract_chapter_ledger_manifest([entry])
        self.assertFalse(manifest["passed"])
        self.assertEqual(manifest["critical_count"], 1)
        self.assertEqual(manifest["critical_flags"][0]["rule_id"], "LEDGER_CASH_EVENT_ABSENT")

        with self.assertRaises(TypeError):
            run_deterministic_ledger_check(entry, 123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            extract_chapter_ledger_manifest([_make_scene(1, [])])  # missing chapter_texts
        with self.assertRaises(KeyError):
            extract_chapter_ledger_manifest([_make_scene(1, [])], {})


class TestR2BlueprintPlannerReasonEnforcement(unittest.TestCase):
    def test_collect_errors_rejects_missing_or_blank_reason_on_nonzero_delta_but_allows_zero_delta(self) -> None:
        with tempfile.TemporaryDirectory(prefix="xsb_r2_bp_") as tmp:
            proj_dir = materialize_project(
                blueprint_path=BLUEPRINT_FIXTURE,
                extras_path=EXTRAS_FIXTURE,
                outline_path=OUTLINE_FIXTURE,
                out_dir=Path(tmp) / "proj",
                existing_cast_names=[],
            )
            project = load_project(proj_dir)
            blueprint = load_blueprint(proj_dir / "blueprint.yaml")
            vol1 = blueprint.volumes[0]

            scenes_bad = [
                _make_bp_scene(
                    4,
                    ledger_mutations=[
                        {"ledger_key": "cash", "delta": 500},
                        {"ledger_key": "followers", "delta": 1000, "reason": "   "},
                        {"ledger_key": "cash", "delta": 0},  # zero delta allowed without reason
                    ],
                )
            ]
            errs = collect_blueprint_scene_errors(
                scenes_bad,
                blueprint=blueprint,
                project=project,
                volume=vol1,
                start_chapter=4,
                end_chapter=4,
            )
            reason_errs = [e for e in errs if "requires a non-empty 'reason'" in e]
            self.assertEqual(len(reason_errs), 2, f"Expected 2 reason errors, got: {errs}")
            self.assertTrue(any("ledger_mutations[0]" in e for e in reason_errs))
            self.assertTrue(any("ledger_mutations[1]" in e for e in reason_errs))
            self.assertFalse(any("ledger_mutations[2]" in e for e in reason_errs))

            scenes_ok = [
                _make_bp_scene(
                    4,
                    ledger_mutations=[
                        {"ledger_key": "cash", "delta": 500, "reason": "当晚实收十卦卦金"},
                    ],
                )
            ]
            errs_ok = collect_blueprint_scene_errors(
                scenes_ok,
                blueprint=blueprint,
                project=project,
                volume=vol1,
                start_chapter=4,
                end_chapter=4,
            )
            self.assertEqual(errs_ok, [])

    def test_expand_blueprint_chapters_retries_missing_reason_and_injects_prompt_rule(self) -> None:
        with tempfile.TemporaryDirectory(prefix="xsb_r2_retry_") as tmp:
            proj_dir = materialize_project(
                blueprint_path=BLUEPRINT_FIXTURE,
                extras_path=EXTRAS_FIXTURE,
                outline_path=OUTLINE_FIXTURE,
                out_dir=Path(tmp) / "proj",
                existing_cast_names=[],
            )
            provider = _RetryBlueprintProvider()
            res = expand_blueprint_chapters(
                project_dir=proj_dir,
                start_chapter=4,
                end_chapter=4,
                provider=provider,
                max_retries=2,
            )
            self.assertEqual(res.attempts_used, 2)
            self.assertEqual(len(provider.requests), 2)
            self.assertIn("严禁机械填写非零", provider.requests[0].system_prompt)
            self.assertIn("requires a non-empty 'reason'", provider.requests[1].user_prompt)

            loaded = load_project(proj_dir)
            ch4 = next(s for s in loaded.scenes if s.chapter == 4)
            self.assertEqual(ch4.ledger_mutations[0].reason, "当晚实收十卦卦金")


if __name__ == "__main__":
    unittest.main()
