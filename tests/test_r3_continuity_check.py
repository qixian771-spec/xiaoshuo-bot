from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xiaoshuo_bot.compiler import PromptCompiler
from xiaoshuo_bot.continuity import (
    AdjacentChapterSlice,
    extract_adjacent_slice,
    format_boundary_excerpt,
    run_deterministic_continuity_check,
)
from xiaoshuo_bot.models import (
    CharacterAnchor,
    NovelProject,
    ProjectMeta,
    ScanReport,
    SceneOutline,
    StyleProfile,
    Violation,
)
from xiaoshuo_bot.state import WorldStateManager


def _make_scene(
    chapter: int,
    *,
    location_time: str = "秋夜十点，南门夜市",
    location_id: str = "loc_market",
    calendar_days_elapsed: int = 1,
    cliffhanger_hook: str = "",
    stop_condition: str = "悬念落定停笔",
) -> SceneOutline:
    return SceneOutline(
        chapter=chapter,
        scene_id=f"ch{chapter:04d}_cont",
        internal_title=f"第{chapter}章测试",
        public_title=f"夜市交锋{chapter}",
        pov_character="mc",
        active_characters=["mc", "ally"],
        active_assets=[],
        style_profile_ids=["book_style"],
        location_time=location_time,
        events=[f"第{chapter}章事件一", f"第{chapter}章事件二"],
        stop_condition=stop_condition,
        cliffhanger_hook=cliffhanger_hook,
        location_id=location_id,
        calendar_days_elapsed=calendar_days_elapsed,
    )


def _build_compiler_project() -> NovelProject:
    meta = ProjectMeta(
        project_id="r3_compiler_proj",
        title="南门夜市返修录",
        genre="都市脑洞",
        genre_id="urban_brainhole",
        synopsis="测试双向返修约束编译",
        default_pov_character="mc",
        author_level="lv2_plus",
        contract_track="serial_20k",
        pov_mode="third_limited",
        panel_policy="forbid",
    )
    characters = {
        "mc": CharacterAnchor(
            id="mc",
            name="许青川",
            role="夜市算卦摊主",
            personality="冷静克制",
            speech_style="简短干脆",
        ),
        "ally": CharacterAnchor(
            id="ally",
            name="宋海潮",
            role="刑侦副队长",
            personality="干练务实",
            speech_style="短陈述句",
        ),
    }
    styles = {
        "book_style": StyleProfile(
            id="book_style",
            name="夜市白描样本",
            granularity_notes="动作与器物细节驱动",
            sample_text="他把镇纸尺横压在青布上沿，抬眼盯住来人的袖口。",
        )
    }
    scenes = [
        _make_scene(ch, location_time=f"第{ch}日入夜，南门夜市", location_id=f"loc_{ch}")
        for ch in range(1, 5)
    ]
    return NovelProject(
        meta=meta,
        characters=characters,
        assets={},
        foreshadows={},
        style_profiles=styles,
        scenes=scenes,
    )


class TestR3ContinuitySliceAndDeterministicChecks(unittest.TestCase):
    def test_extract_adjacent_slice_counts_paragraphs_and_renders_judge_block(self) -> None:
        prev_paras = [f"前章第{i}段，夜色压过巷口青石板。" for i in range(1, 9)]
        next_paras = [f"后章第{i}段，灯光落在古玩仓后门铁皮上。" for i in range(1, 11)]
        slc = extract_adjacent_slice(
            prev_chapter=4,
            prev_text="\n\n".join(prev_paras),
            next_chapter=5,
            next_text="\n\n".join(next_paras),
            prev_scene=_make_scene(4, location_time="子时刚过，古玩仓后巷", cliffhanger_hook="后巷传来急促哨声"),
            next_scene=_make_scene(5, location_time="子时后半夜，南门夜市", calendar_days_elapsed=0),
        )
        self.assertIsInstance(slc, AdjacentChapterSlice)
        self.assertEqual(len(slc.prev_tail_paragraphs), 5)
        self.assertEqual(slc.prev_tail_paragraphs[0], prev_paras[3])
        self.assertEqual(len(slc.curr_head_paragraphs), 6)
        self.assertEqual(slc.curr_head_paragraphs[-1], next_paras[5])
        self.assertEqual(len(slc.curr_tail_paragraphs), 3)
        self.assertEqual(slc.curr_tail_paragraphs[0], next_paras[7])

        rendered = slc.format_for_judge()
        self.assertIn("第 4 章 -> 第 5 章", rendered)
        self.assertIn("后巷传来急促哨声", rendered)
        self.assertIn(next_paras[9], rendered)

        excerpt_tail = format_boundary_excerpt("\n\n".join(prev_paras), side="tail", max_paragraphs=4, min_chars=50)
        self.assertIn(prev_paras[-1], excerpt_tail)
        self.assertNotIn(prev_paras[0], excerpt_tail)

    def test_catches_ch4_to_ch5_time_conflict_and_unanswered_urgent_raid_hook(self) -> None:
        # Case A: Ch 5 outline says 次日清晨六点, but Ch 5 opening 3 paragraphs say 夜色刚沉 (direct contradiction)
        ch4_text = (
            "子时刚过，古玩仓后巷弥漫着铁锈味。\n\n"
            "陈阿强打来急电，说假管理办带着混混正往南门摊上贴封条、掀桌撕裂青布。\n\n"
            "许青川抓起帆布包冲出后巷，一路朝夜市南口狂奔。"
        )
        ch5_text_conflict = (
            "夜色刚沉，南门夜市灯串一排排亮起来。\n\n"
            "许青川把折叠桌摆平稳，从兜里掏出旧账本开始算今天第一单。\n\n"
            "街边老头端着保温杯走过来，慢悠悠问起明早天气。"
        )
        res_a = run_deterministic_continuity_check(
            prev_chapter=4,
            prev_text=ch4_text,
            next_chapter=5,
            next_text=ch5_text_conflict,
            prev_scene=_make_scene(4, location_time="子时刚过，古玩仓后巷", cliffhanger_hook="假管理办正贴封条撕裂青布"),
            next_scene=_make_scene(5, location_time="次日清晨六点，南门早市", calendar_days_elapsed=0),
        )
        self.assertFalse(res_a.passed)
        self.assertTrue(res_a.needs_judge_review)
        rule_ids_a = {i.rule_id for i in res_a.issues}
        self.assertIn("CONT_DET_TIME_CONFLICT", rule_ids_a)
        self.assertIn("CONT_DET_URGENT_UNANSWERED", rule_ids_a)

        # Case B: calendar_days_elapsed == 0 after Ch 4 night scene jumping straight to 次日清晨早市晨光
        ch5_text_morning_jump = (
            "次日清晨六点，早市晨光洒在青石板上，摊位前的青布叠得整整齐齐。\n\n"
            "早起买菜的大妈拎着竹篮经过，招呼许青川吃豆浆油条。\n\n"
            "他擦了擦桌面，翻开账册等第一位客人。"
        )
        res_b = run_deterministic_continuity_check(
            prev_chapter=4,
            prev_text=ch4_text,
            next_chapter=5,
            next_text=ch5_text_morning_jump,
            prev_scene=_make_scene(4, location_time="子时刚过，古玩仓后巷"),
            next_scene=_make_scene(5, location_time="次日清晨六点，南门早市", calendar_days_elapsed=0),
        )
        self.assertFalse(res_b.passed)
        self.assertIn("CONT_DET_TIME_CONFLICT", {i.rule_id for i in res_b.critical_issues})

    def test_catches_ch27_to_ch28_hook_collision_with_opposing_box_direction(self) -> None:
        ch27_text = (
            "人群慢慢散开，陈阿强压低声音把手机屏递到许青川眼皮底下。\n\n"
            "屏幕里是刚才扫拍到的录像，他手指一划把画面放大。\n\n"
            "古玩仓后门外，一辆黑色轿车尾门半开着，几个人正把一只木箱往里塞。箱角露出半截铁皮，上面‘七号船’三个字的钢印清清楚楚。"
        )
        ch28_text = (
            "深夜十一点零七分，许青川蹲在货运斜坡对面的电线杆影子里盯住仓库后门。\n\n"
            "院里飘出焦糊味，阿强猫着腰退回巷口把偷拍画面传到备用机里。\n\n"
            "阿强压低声音补了一句：今晚后门进的那辆黑色轿车里，还抬下来一只铁箱，箱角包着铁皮，上面刻着‘七号船’钢印，被直接送进西墙那边了。"
        )
        res = run_deterministic_continuity_check(
            prev_chapter=27,
            prev_text=ch27_text,
            next_chapter=28,
            next_text=ch28_text,
            prev_scene=_make_scene(27, location_time="入夜，南门夜市", cliffhanger_hook="后门黑轿车尾门塞进七号船钢印木箱"),
            next_scene=_make_scene(28, location_time="深夜十一点，旧古玩仓后门", calendar_days_elapsed=1, cliffhanger_hook="后门黑车抬下七号船铁箱送进西墙"),
        )
        self.assertTrue(res.needs_judge_review)
        collisions = [i for i in res.issues if i.rule_id == "CONT_DET_HOOK_COLLISION"]
        self.assertEqual(len(collisions), 1)
        self.assertEqual(collisions[0].dimension, "hook_collision")
        self.assertIn("七号船", collisions[0].matched_terms)
        self.assertIn("方向相反", collisions[0].evidence)

    def test_catches_ch14_to_ch15_unanswered_west_wall_countdown_hook(self) -> None:
        ch14_text = (
            "旧码头仓库灯灭了，对讲机里传来压低的声音。\n\n"
            "“钱老板交代了，明晚搬空西墙，把旧货全部清走。”\n\n"
            "许青川握紧手机退出暗影，心知留给他们的时间只剩一夜。"
        )
        ch15_text = (
            "入夜灯串刚亮，矮个西装男拿着起诉状副本拍在折叠桌上。\n\n"
            "“退钱！”几个戴鸭舌帽的男子站在外圈齐声喊叫。\n\n"
            "许青川翻开手里的棉麻线装本，当众拆穿对方复印出来的伪造页脚。"
        )
        res = run_deterministic_continuity_check(
            prev_chapter=14,
            prev_text=ch14_text,
            next_chapter=15,
            next_text=ch15_text,
            prev_scene=_make_scene(14, location_time="深夜，旧码头仓库", cliffhanger_hook="明晚搬空西墙的倒计时逼近"),
            next_scene=_make_scene(15, location_time="入夜，南门夜市", calendar_days_elapsed=1),
        )
        self.assertTrue(res.needs_judge_review)
        self.assertIn("CONT_DET_URGENT_UNANSWERED", {i.rule_id for i in res.warning_issues})

    def test_clean_ch1_to_ch2_transition_passes_with_zero_issues(self) -> None:
        ch1_text = (
            "许青川左手按紧蓝皮旧卦簿，右手反扣住桌角的枣木镇纸尺。\n\n"
            "老周脸色骤变，猛地拉开黑色工具袋拉链，右手探进袋口摸向磨尖的螺丝刀。\n\n"
            "拉链齿咬住老周袖口，袋底传出金属摩擦的细响。"
        )
        ch2_text = (
            "枣木尺头砸在老周右腕骨上，闷响一声。\n\n"
            "磨尖的螺丝刀脱手飞出，黑色工具袋哗啦落地，滚出带血丝的断线钳和碎金镯。\n\n"
            "围观摊主齐齐后退一步，宋海潮带着巡捕立刻冲上前反剪住老周胳膊。\n\n"
            "一小时后，夜市南口传来刺耳急刹，一辆无牌黑车横着刹死在巷口，远光灯直打在矿运铜牌上。"
        )
        res = run_deterministic_continuity_check(
            prev_chapter=1,
            prev_text=ch1_text,
            next_chapter=2,
            next_text=ch2_text,
            prev_scene=_make_scene(1, location_time="秋夜九点十五分，南门夜市", cliffhanger_hook="通缉犯摸向磨尖螺丝刀一触即发"),
            next_scene=_make_scene(2, location_time="秋夜九点四十分，南门夜市", calendar_days_elapsed=0, cliffhanger_hook="无牌黑车远光灯打在矿运铜牌上"),
        )
        self.assertTrue(res.passed)
        self.assertFalse(res.needs_judge_review)
        self.assertEqual(res.issues, ())

    def test_invalid_continuity_arguments_raise_without_fallback(self) -> None:
        with self.assertRaises(ValueError):
            extract_adjacent_slice(prev_chapter=5, prev_text="前文。", next_chapter=5, next_text="后文。")
        with self.assertRaises(ValueError):
            extract_adjacent_slice(prev_chapter=1, prev_text="   ", next_chapter=2, next_text="后文。")
        with self.assertRaises(ValueError):
            run_deterministic_continuity_check()
        with self.assertRaises(TypeError):
            run_deterministic_continuity_check("not-a-slice")  # type: ignore[arg-type]


class TestR3TimeBuckets(unittest.TestCase):
    def test_bare_clock_time_is_not_night(self) -> None:
        # Trial chapter 24: "九点二十" in the morning was read as night.
        from xiaoshuo_bot.continuity import _detect_time_buckets

        self.assertEqual(_detect_time_buckets("九点二十，他推开营业厅的门。")[0], set())
        self.assertEqual(_detect_time_buckets("上午九点二十，他推开营业厅的门。")[0], {"morning"})
        self.assertEqual(_detect_time_buckets("十点了，银行还没开门。")[0], set())
        self.assertEqual(_detect_time_buckets("晚上十点，巷子里没人。")[0], {"night"})
        self.assertEqual(_detect_time_buckets("深夜十一点，他还在对账。")[0], {"night"})


class TestR3CompilerBidirectionalRepairConstraints(unittest.TestCase):
    def test_omitting_new_params_is_100_percent_identical_to_legacy_output(self) -> None:
        proj = _build_compiler_project()
        state = WorldStateManager(proj)
        compiler = PromptCompiler(proj)
        scene = proj.scenes[1]

        sys_default, usr_default = compiler.compile_scene_prompt(
            scene, state, recent_chapter_texts=("第1章正文。",)
        )
        sys_none, usr_none = compiler.compile_scene_prompt(
            scene,
            state,
            recent_chapter_texts=("第1章正文。",),
            prev_chapter_ending_constraint=None,
            next_chapter_opening_constraint=None,
            repair_directives=None,
        )
        self.assertEqual(sys_default, sys_none)
        self.assertEqual(usr_default, usr_none)
        self.assertNotIn("硬性前章末尾衔接约束", usr_default)
        self.assertNotIn("硬性后章开头衔接约束", usr_default)
        self.assertNotIn("本次返修强制指令", usr_default)
        self.assertNotIn("返修双向衔接硬约束", usr_default)

    def test_injects_bidirectional_constraints_and_directives_into_scene_and_rewrite_prompts(self) -> None:
        proj = _build_compiler_project()
        state = WorldStateManager(proj)
        compiler = PromptCompiler(proj)
        scene = proj.scenes[1]

        prev_excerpt = "【第1章结尾】陈阿强喘着粗气冲回摊前，说后巷地痞正趁夜剪灯线。"
        next_excerpt = "【第3章开头】清晨薄雾未散，老太太拎着香灰包在折叠桌前坐下。"
        directives = [
            "开篇无缝承接陈阿强急电，严禁切到次日早市",
            "删除旧卦簿记零钱桥段，确保账本 cash=+150 与正文三卦一致",
        ]

        sys_p, usr_p = compiler.compile_scene_prompt(
            scene,
            state,
            recent_chapter_texts=("第1章正文。",),
            prev_chapter_ending_constraint=prev_excerpt,
            next_chapter_opening_constraint=next_excerpt,
            repair_directives=directives,
        )
        self.assertIn("硬性前章末尾衔接约束", usr_p)
        self.assertIn(prev_excerpt, usr_p)
        self.assertIn("硬性后章开头衔接约束", usr_p)
        self.assertIn(next_excerpt, usr_p)
        self.assertIn("本次返修强制指令", usr_p)
        self.assertIn(directives[0], usr_p)
        self.assertIn(directives[1], usr_p)
        self.assertIn("返修双向衔接硬约束", usr_p)

        report = ScanReport(
            passed=False,
            char_count=1800,
            paragraph_count=10,
            violations=[
                Violation(
                    rule_id="HYG_ASCII_PUNCT",
                    category="TEXT_HYGIENE_VIOLATION",
                    severity="CRITICAL",
                    matched_text="?",
                    line_number=2,
                    context_snippet="真的假的?",
                    fix_hint="改为中文全角问号",
                )
            ],
        )
        rw_sys, rw_usr = compiler.compile_rewrite_prompt(
            scene,
            state,
            "草稿原文",
            report,
            recent_chapter_texts=("第1章正文。",),
            prev_chapter_ending_constraint=prev_excerpt,
            next_chapter_opening_constraint=next_excerpt,
            repair_directives=directives,
        )
        self.assertEqual(rw_sys, sys_p)
        self.assertIn(prev_excerpt, rw_usr)
        self.assertIn(next_excerpt, rw_usr)
        self.assertIn(directives[0], rw_usr)
        self.assertIn("HYG_ASCII_PUNCT", rw_usr)

        # Invalid constraint types must fail loudly without silent fallback
        with self.assertRaises(ValueError):
            compiler.compile_scene_prompt(
                scene, state, recent_chapter_texts=("第1章。",), repair_directives="不是列表"  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            compiler.compile_scene_prompt(
                scene, state, recent_chapter_texts=("第1章。",), prev_chapter_ending_constraint=123  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()
