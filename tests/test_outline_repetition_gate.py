"""Offline test suite for the Volume Outline Anti-Repetition Gate (outline_gate.py).

Covers:
- Vol 1 original outline negative fixtures (5-round stall-front arrest loop, duplicate counterfeit
  book dissection, micro-forensic debunking loop, Chen Aqiang instrumental partner loop)
- Compliant positive counterexamples (restructured Vol 1 aligned with vol1_arc_plan.md & fresh
  Vol 2 word-splitting arc + negative author-instruction immunity) -> ZERO false positives
- Cross-volume similarity, forbidden_from_prev_volume hits, and previous-volume map reuse
- Optional strong-model arc precheck (fake judge injection), cross-family isolation enforcement,
  and permanent wb/hy4std ban across policy, judge, gate, and CLI
- CLI `xiaoshuo-bot outline-check --volume N` exit codes (PASS=0, P2-only=0, P0/P1=2), JSON/table
  formatting, read-only safety when --output is omitted, and loopback HTTP fake judge
- Engine hard interception (0 writer LLM calls on failing outline or strong-judge BLOCKED lock,
  plus signature audit confirming NO disable switch)
- Blueprint planner generation & approval integration (retry feedback, rollback on failure,
  audit lock persistence on pass)
"""

from __future__ import annotations

import contextlib
import http.server
import inspect
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from typing import Any, Dict, List, Mapping, Optional, Sequence
import yaml

from xiaoshuo_bot.blueprint import load_blueprint
from xiaoshuo_bot.blueprint_planner import expand_blueprint_chapters
from xiaoshuo_bot.cli import execute_outline_check, main as cli_main
from xiaoshuo_bot.engine import NovelGenerationEngine
from xiaoshuo_bot.judge import PairwiseJudge, SameModelJudgeError
from xiaoshuo_bot.llm.base import LLMConfigurationError, LLMProvider, LLMRequest, LLMResponse
from xiaoshuo_bot.llm.workbuddy_policy import (
    WorkBuddyModelCatalog,
    find_forbidden_model_reason,
    validate_workbuddy_model_allowed,
)
from xiaoshuo_bot.loader import load_project
from xiaoshuo_bot.outline_gate import (
    OUTLINE_GATE_STATE_APPROVED,
    OUTLINE_GATE_STATE_BLOCKED,
    OutlineGateReport,
    OutlineRepetitionGateError,
    approve_volume_outline,
    assert_volume_outline_passed,
    compute_volume_outline_sha256,
    evaluate_volume_outline,
    find_forbidden_outline_judge_model_reason,
    load_outline_gate_locks,
    run_outline_gate,
    validate_outline_judge,
)


# ---------------------------------------------------------------------------
# Offline Fake LLM Providers & Loopback HTTP Fake Judge
# ---------------------------------------------------------------------------


class _QueuedProvider(LLMProvider):
    """Deterministic offline provider returning queued responses and recording all requests."""

    def __init__(self, responses: Sequence[str], *, model: str = "wb/mimo-v2.6-pro") -> None:
        self.responses = list(responses)
        self.model = model
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError(f"Unexpected extra LLM call #{len(self.requests)} (purpose={request.purpose})")
        content = self.responses.pop(0)
        return LLMResponse(
            request_id=request.request_id,
            provider="fake_offline",
            model=self.model,
            content=content,
            usage={"prompt_tokens": 120, "completion_tokens": 200},
        )


class _StrictFailIfCalledProvider(LLMProvider):
    """Provider that immediately fails the test if any LLM request is ever issued."""

    def __init__(self, *, model: str = "wb/deepseek-v4.1-flash") -> None:
        self.model = model
        self.calls: int = 0

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        raise AssertionError(f"LLM should NOT have been called! Got purpose={request.purpose}, ch={request.chapter}")


class _LoopbackJudgeServer:
    """In-process 127.0.0.1 OpenAI-compatible chat completions server for CLI judge tests."""

    def __init__(self, reply_text: str, *, model: str = "wb/mimo-v2.6-pro") -> None:
        self.reply_text = reply_text
        self.model = model
        self.received_bodies: List[Dict[str, Any]] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw)
                outer.received_bodies.append(body)
                if body.get("stream"):
                    chunk1 = json.dumps(
                        {
                            "id": "chatcmpl-outline-gate-test",
                            "object": "chat.completion.chunk",
                            "model": outer.model,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": outer.reply_text}, "finish_reason": None}],
                        },
                        ensure_ascii=False,
                    )
                    chunk2 = json.dumps(
                        {
                            "id": "chatcmpl-outline-gate-test",
                            "object": "chat.completion.chunk",
                            "model": outer.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
                        },
                        ensure_ascii=False,
                    )
                    encoded = f"data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                else:
                    payload = {
                        "id": "chatcmpl-outline-gate-test",
                        "object": "chat.completion",
                        "model": outer.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": outer.reply_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
                    }
                    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_LoopbackJudgeServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# Self-Contained Vol 1 Original (Bad) & Compliant (Good) Project Builders
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _base_characters() -> Dict[str, Any]:
    return {
        "characters": [
            {
                "id": "chen_mo",
                "name": "陈默",
                "role": "主角（城南夜市相面摊主）",
                "personality": "冷静克制、守规矩不贪财",
                "speech_style": "短句干练、市井白描",
                "initial_status": "alive",
                "faction": "夜市散户",
                "relations": {"chen_aqiang": "合租发小", "zhou_yan": "巡捕房刑警"},
            },
            {
                "id": "chen_aqiang",
                "name": "陈阿强",
                "role": "发小搭档（夜市跑腿拉货）",
                "personality": "热心要强、急躁好面子",
                "speech_style": "直爽带夜市口语",
                "initial_status": "alive",
                "faction": "夜市散户",
                "relations": {"chen_mo": "合租发小"},
            },
            {
                "id": "zhou_yan",
                "name": "周岩",
                "role": "城南巡捕房重案队副队长",
                "personality": "严谨守法、重证据链",
                "speech_style": "简短克制、公事口吻",
                "initial_status": "alive",
                "faction": "巡捕房",
                "relations": {"chen_mo": "线人"},
            },
            {
                "id": "lao_zheng",
                "name": "老郑",
                "role": "旧渡口老船工（炒粉摊主）",
                "personality": "沉稳热心、江湖阅历深",
                "speech_style": "厚重慢语、夹杂码头行话",
                "initial_status": "alive",
                "faction": "夜市老摊主",
                "relations": {"chen_mo": "老街坊"},
            },
            {
                "id": "he_xiaoman",
                "name": "何小满",
                "role": "临江铺学徒（前档案整理员）",
                "personality": "细心轴脾气、不服输",
                "speech_style": "条理清晰、数据说话",
                "initial_status": "alive",
                "faction": "临江小铺",
                "relations": {"chen_mo": "新搭档"},
            },
            {
                "id": "boss_hu",
                "name": "胡三爷",
                "role": "卷一反派（夜市暗庄幕后坐馆）",
                "personality": "老辣阴狠、记仇善反扑",
                "speech_style": "慢条斯理带威胁",
                "initial_status": "alive",
                "faction": "黑仓暗庄",
                "relations": {"chen_mo": "死敌"},
            },
            {
                "id": "boss_xu",
                "name": "徐半仙",
                "role": "卷二反派（临江假大师包装推手）",
                "personality": "浮夸精明、擅长营销话术",
                "speech_style": "满口包装术语",
                "initial_status": "alive",
                "faction": "网红包装会",
                "relations": {"chen_mo": "对头"},
            },
        ]
    }


def _base_assets() -> Dict[str, Any]:
    return {
        "assets": [
            {
                "id": "old_divination_book",
                "name": "青布线装残卷",
                "location": "陈默随身帆布包",
                "holder": "chen_mo",
                "condition": "泛黄残缺",
                "physical_details": "棉线手工装订，页边有墨渍与虫眼",
            },
            {
                "id": "faded_blue_cloth",
                "name": "褪色蓝布招幌",
                "location": "夜市摊位",
                "holder": "chen_mo",
                "condition": "洗得发白",
                "physical_details": "粗棉蓝布，边角手缝补丁",
            },
            {
                "id": "copper_tag_20y",
                "name": "二十年前旧铜牌",
                "location": "陈默贴身内袋",
                "holder": "chen_mo",
                "condition": "刻字磨损",
                "physical_details": "边缘带缺口的编号旧黄铜牌",
            },
            {
                "id": "zaomu_ruler",
                "name": "枣木镇纸尺",
                "location": "临江铺桌面",
                "holder": "chen_mo",
                "condition": "包浆完好",
                "physical_details": "长二十五厘米老枣木方尺",
            },
        ]
    }


def _base_style_profiles() -> Dict[str, Any]:
    return {
        "style_profiles": [
            {
                "id": "urban_mystery",
                "name": "市井悬疑爽文风",
                "granularity_notes": "短句快节奏、重具体物理动作与市井白描",
                "sample_text": "雨丝斜敲蓝布边，陈默把木尺压在旧本角，抬眼看向来人。",
            }
        ]
    }


def _base_project_meta(project_id: str = "yeshi_outline_test") -> Dict[str, Any]:
    return {
        "project_id": project_id,
        "title": "夜市算命：反重复测试",
        "genre": "都市悬疑民俗",
        "author_name": "测试作者",
        "pov_mode": "third_limited",
        "default_pov_character": "chen_mo",
        "default_style_profile": "urban_mystery",
        "contract_track": "serial_20k",
        "panel_policy": "forbid",
        "max_rewrite_retries": 1,
        "initial_balances": {"cash": 500, "followers": 0, "yin_debt": 5},
    }


def _make_scene(
    chapter: int,
    *,
    volume: int = 1,
    scene_id: Optional[str] = None,
    title: str,
    location_id: str,
    location_time: str,
    active_characters: Sequence[str],
    active_assets: Sequence[str] = ("old_divination_book", "faded_blue_cloth"),
    events: Sequence[str],
    stop_condition: str = "主角收起账本转身离开摊位。",
    cliffhanger_hook: str = "暗巷尽头亮起两道车灯，有人推门下车直奔摊前。",
    beat_type: str = "冲突推进",
    emotion_polarity: str = "mixed",
    min_chars: int = 1800,
    max_chars: int = 2400,
    scene_goal: str = "推进本章核心目标",
    scene_obstacle: str = "对手阻挠并设局施压",
    scene_outcome: str = "局势变化并引出下一线索",
    character_mutations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    sc: Dict[str, Any] = {
        "chapter": chapter,
        "volume": volume,
        "scene_id": scene_id or f"ch{chapter:04d}_v{volume}",
        "internal_title": title,
        "public_title": title,
        "beat_type": beat_type,
        "emotion_polarity": emotion_polarity,
        "pov_character": "chen_mo",
        "active_characters": list(active_characters),
        "active_assets": list(active_assets),
        "style_profile_ids": ["urban_mystery"],
        "location_time": location_time,
        "location_id": location_id,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "scene_goal": scene_goal,
        "scene_obstacle": scene_obstacle,
        "scene_outcome": scene_outcome,
        "events": list(events),
        "stop_condition": stop_condition,
        "cliffhanger_hook": cliffhanger_hook,
        "segment_comment_cue": "读者热议反转",
        "calendar_days_elapsed": 1,
    }
    if character_mutations:
        sc["character_mutations"] = character_mutations
    return sc


def _vol1_original_stall_arrest_scenes() -> List[Dict[str, Any]]:
    """Negative Fixture A: Faithful excerpt of Vol 1's 5-round stall-front arrest + Chen Aqiang tool loop."""
    return [
        _make_scene(
            1,
            title="冷摊开张遇血光",
            location_id="loc_stall_west",
            location_time="雨夜·城南旧夜市西口摊前",
            active_characters=["chen_mo", "zhou_yan"],
            events=[
                "陈默摆开蓝布小摊坚持看事五十、每晚三卦、不加价不插队，染血衣袖男子坐下装熟客。",
                "陈默以相面三步点破对方山根断煞与袖口内袋藏着的断线钳，直指其是涉命案通缉犯。",
                "男子暴起掀桌，陈默亮出证据引爆围观群众齐举手机拍下，巡捕房警笛呼啸逼近。",
            ],
            cliffhanger_hook="周岩带队冲进雨幕封死西口，通缉犯手摸后腰弹簧刀。",
        ),
        _make_scene(
            2,
            title="当众戴铐收五十",
            location_id="loc_stall_alley",
            location_time="雨夜·城南夜市巷口",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "土豪掏出五千元插队被陈默当场拒收五千推回，守住看事五十规矩。",
                "陈默相面观气三步锁死逃犯眉骨旧疤与鞋底红砂，扯开其袖口内袋抖出带生猪血和黑机油的麻绳。",
                "陈阿强急忙堵住巷口并举手机拍照留证，周岩赶到当场摁倒戴铐带走通缉犯，围观直播间刷屏。",
            ],
            cliffhanger_hook="通缉犯嘴里掉出一张旧码头货单。",
        ),
        _make_scene(
            3,
            title="又逢逃犯假车牌",
            location_id="loc_stall_north",
            location_time="次夜·城南夜市北口摊前",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "大金链子摔出一万元要求加急看事，陈默照旧拒收一万推回现金。",
                "陈默再启相面三步扫出对方迁移宫破绽与内袋副卡，点穿其为抢劫在逃犯且车挂假车牌。",
                "陈阿强在旁望风并拍视频传群，在逃犯慌乱弃车狼狈逃窜撞进巡捕合围被当场戴铐。",
            ],
            cliffhanger_hook="巷尾阴影里黑车闪了两次远光灯。",
        ),
        _make_scene(
            4,
            title="夜市摊主起风波",
            location_id="loc_food_row",
            location_time="第三夜·夜市小吃街",
            active_characters=["chen_mo", "chen_aqiang", "lao_zheng"],
            events=[
                "陈阿强替陈默收摊看铺并跑腿打听消息，顺手和菜贩讨价还价。",
                "陈默查看老郑摊位旁留下的可疑麻绳与手部老茧划痕，察觉胡三爷暗中派人盯梢。",
                "黑衣混混假装买炒粉试探被陈阿强堵住退路拍下正脸。",
            ],
            cliffhanger_hook="老郑在案板下摸出一封匿名字条。",
        ),
        _make_scene(
            5,
            title="托儿砸摊反被铐",
            location_id="loc_stall_west",
            location_time="第四夜·夜市西口摊前",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "假神医带托儿来踢摊搅局并反咬陈默行骗，陈阿强举手机录像叫喊引来街坊围观。",
                "陈默相面三步点出托儿印堂浮青与袖口内袋暗藏的香灰包假药粉，当众抖落证物。",
                "周岩闻讯赶到当场控制戴铐带走托儿，围观群众齐拍视频转发同城热榜。",
            ],
            cliffhanger_hook="托儿手机弹出胡三爷发来的催款语音。",
        ),
        _make_scene(
            6,
            title="假神医原形毕露",
            location_id="loc_square_corner",
            location_time="第五夜·城南广场拐角",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "女老板塞五千插队被陈默当众拒收五千推回，守住五十元规矩。",
                "陈默开瞳三秒相面三步锁定集资诈骗主犯，指出其虎口数钞老茧、袖口白粉与假香灰包。",
                "陈阿强提前堵死后门通道并录屏存证，周岩带队当场摁倒戴铐带离，全场欢呼。",
            ],
            cliffhanger_hook="主犯怀里掉出一枚刻着古玩仓编号的铜牌。",
        ),
        _make_scene(
            7,
            title="旧巷摸排收账本",
            location_id="loc_alley_back",
            location_time="第六夜·旧巷后街",
            active_characters=["chen_mo", "chen_aqiang"],
            events=[
                "陈阿强在巷口放风盯梢并用手机拍照记下货车车牌。",
                "陈默核对旧货单发现假药粉与古玩仓同批发货，决定次晚继续设摊诱敌。",
                "胡三爷手下在巷尾现身放狠话威胁。",
            ],
            cliffhanger_hook="铁门里传来铁链拖地声。",
        ),
        _make_scene(
            8,
            title="假大师当街碰瓷",
            location_id="loc_market_mid",
            location_time="第七夜·夜市中段",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "伪国学大师举着香灰包砸场挑衅，陈阿强忙着拦路堵口兼帮陈默递水。",
                "陈默相面三步揭穿伪大师眉骨微整形，掀开其袖口内袋搜出假药粉与空壳担保章。",
                "围观人群齐拍短视频喝倒彩，周岩赶到当场摁倒戴铐押上警车。",
            ],
            cliffhanger_hook="警车驶离时暗处有人撕碎一张照片。",
        ),
        _make_scene(
            9,
            title="第五轮摊前抓通缉",
            location_id="loc_stall_west",
            location_time="第八夜·夜市西口摊前",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "戴鸭舌帽的网恋女托儿陪男子来算财帛宫，陈阿强照旧在路口望风并举手机拍脸。",
                "陈默相面三步拆穿男子正是涉案通缉犯，点破其袖口内袋暗藏假身份证与折叠刀。",
                "陈阿强冲上前堵住逃跑通道，周岩赶到当场戴铐抓捕，围观手机齐拍疯传。",
            ],
            cliffhanger_hook="通缉犯手机收到一条古玩仓今夜转移货物的短信。",
        ),
        _make_scene(
            10,
            title="古玩仓外再盯梢",
            location_id="loc_warehouse_ext",
            location_time="第九夜·城南古玩仓外",
            active_characters=["chen_mo", "chen_aqiang"],
            events=[
                "陈阿强负责蹲在墙角放风并用手机拍下厢式货车装货清单。",
                "陈默听出古玩仓西墙空鼓声，记下过磅单号准备报给巡捕房。",
                "货车司机察觉动静猛踩油门冲出铁门。",
            ],
            cliffhanger_hook="铁门缝里滚出一本仿制蓝皮线装假卦簿。",
        ),
    ]


def _vol1_original_book_and_forensic_scenes() -> List[Dict[str, Any]]:
    """Negative Fixture B: Duplicate counterfeit book dissection (Ch 12 & 15) + micro-forensic loop."""
    return [
        _make_scene(
            12,
            title="公堂拆解假卦簿",
            location_id="loc_precinct_hall",
            location_time="白昼·巡捕房调解室",
            active_characters=["chen_mo", "zhou_yan"],
            events=[
                "对手拿仿制蓝皮线装假卦簿反咬陈默栽赃，要求巡捕房当场查封摊位。",
                "陈默当众拆假卦簿，翻出白色尼龙装订线、喷墨打印毛刺与无竹帘纹的机制纸。",
                "周岩比对装订线与技术室笔迹，伪造者脸色惨白狼狈逃离。",
            ],
            cliffhanger_hook="门外记者镜头正对准碎纸页。",
        ),
        _make_scene(
            15,
            title="摊前再拆线装假书",
            location_id="loc_stall_west",
            location_time="夜·夜市西口摊前",
            active_characters=["chen_mo", "chen_aqiang"],
            events=[
                "假传人捧着仿制蓝皮线装假卦簿来踢摊叫骂，围观手机齐拍。",
                "陈默再次当众拆假书，一针见血指出白色尼龙装订线与机打喷墨毛刺。",
                "陈阿强堵口录像，假传人推回红包后捂脸狼狈逃窜，围观群众拍手叫好。",
            ],
            cliffhanger_hook="假传人掉落的袖口飘出桐油灰。",
        ),
        _make_scene(
            22,
            title="袖口桐油灰破局一",
            location_id="loc_alley_east",
            location_time="夜·东巷口",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "混混假装问事想偷换账本，陈默一眼扫出其袖口桐油灰、鞋底红砂与虎口撬锁老茧。",
                "陈默扯出其内袋断线钳和带生猪血的黑机油麻绳，当众拆穿嫁祸阴谋。",
                "周岩赶到当场摁倒戴铐带走，围观齐拍视频。",
            ],
            cliffhanger_hook="混混交代桐油灰来自旧码头。",
        ),
        _make_scene(
            23,
            title="袖口桐油灰破局二",
            location_id="loc_dock_shed",
            location_time="夜·旧码头棚屋",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "仓管员矢口否认涉案，陈默点出其袖口桐油灰、鞋底红砂以及手腕表扣磨白与生猪血麻绳。",
                "陈默从其工服夹层抖出假身份证，围观工友举手机齐拍喝倒彩。",
                "巡捕赶到当场控制戴铐押走。",
            ],
            cliffhanger_hook="棚屋地砖下露出油纸包。",
        ),
        _make_scene(
            24,
            title="袖口桐油灰破局三",
            location_id="loc_market_south",
            location_time="夜·南街口",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "搬运工假托儿掀桌反咬，陈默扫视其袖口桐油灰、虎口老茧与沾着生猪血的黑机油麻绳。",
                "陈默顺手指出鞋底红砂和表盘背面划痕，当众拆穿其栽赃伎俩。",
                "托儿狼狈逃窜时被巡捕当场摁倒戴铐，围观群众拍视频刷屏。",
            ],
            cliffhanger_hook="托儿腰间掉出冷库钥匙。",
        ),
        _make_scene(
            25,
            title="袖口桐油灰破局四",
            location_id="loc_cold_storage",
            location_time="深夜·北郊冷库外",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
            events=[
                "冷库值班人强撑辩解，陈默再次靠袖口桐油灰、鞋底红砂与虎口刻刀老茧拆穿伪装。",
                "陈默踢开木箱露出沾生猪血麻绳与夹层假身份证，众人举手机齐拍。",
                "周岩当场戴铐带人收网。",
            ],
            cliffhanger_hook="冷库深处传来货梯启动声。",
        ),
    ]


def _vol1_compliant_diverse_scenes() -> List[Dict[str, Any]]:
    """Positive Fixture A: Restructured diverse Vol 1 (aligned with approved vol1_arc_plan.md)."""
    return [
        _make_scene(
            1,
            title="冷摊五十断血案",
            location_id="loc_stall_west",
            location_time="雨夜·城南旧夜市西口",
            active_characters=["chen_mo", "zhou_yan"],
            events=[
                "陈默摆开老摊只收五十立规矩，一眼看出问事男子正是涉命案通缉犯、山根血煞带杀心。",
                "陈默以相面三步点破其刚在旧巷行凶，稳住对方拖到周岩便衣到位。",
                "男子抽刀反扑被便衣合围摁倒，陈默腕间青纹灼痛渗血。",
            ],
            cliffhanger_hook="周岩捡起嫌犯掉在泥水里的刻字旧铜牌。",
        ),
        _make_scene(
            2,
            title="巡捕房程序交锋",
            location_id="loc_precinct_office",
            location_time="清晨·城南巡捕房询问室",
            active_characters=["chen_mo", "zhou_yan"],
            events=[
                "周岩把笔录本合上，强调断语一个字不进笔录，程序正义才是底线。",
                "两人就证据链补证清单展开硬碰硬拉扯，陈默只给物证方位不越红线。",
                "技术室传回声纹图谱与笔迹比对，指向城南黑仓账房。",
            ],
            cliffhanger_hook="窗外黑伞下有人拍下了陈默走出巡捕房的背影。",
        ),
        _make_scene(
            3,
            title="鱼丸老妇寻子记",
            location_id="loc_folk_alley",
            location_time="傍晚·老巷鱼丸摊",
            active_characters=["chen_mo", "lao_zheng"],
            events=[
                "卖鱼丸老妇捧着外债借条求助寻失踪三年的二儿子，老郑在旁端出热汤缓气氛。",
                "陈默不收一分诊金，只凭旧船票地址和老郑熟知的水路记忆帮老妇锁定码头工棚。",
                "母子在巷口重逢，街坊邻里主动替陈默看顾摊位。",
            ],
            cliffhanger_hook="老妇临走塞给陈默一张被压价贩子撕碎的码头租约。",
        ),
        _make_scene(
            4,
            title="黑仓设伏陈默挂彩",
            location_id="loc_warehouse_yard",
            location_time="深夜·城南古玩仓院外",
            active_characters=["chen_mo", "boss_hu"],
            events=[
                "胡三爷先一步反设埋伏故意放假账诱敌，带人封死仓门抢烧走半卷关键录音。",
                "陈默掩护老摊主突围时左臂挨暗棍挂彩，摊位煤炉被对方真砸毁被迫当晚歇业吃亏。",
                "陈默强忍剧痛越界强算胡三爷退路，腕印乌黑灼裂呕血反噬增债。",
            ],
            cliffhanger_hook="胡三爷冷笑留下七日封口令，夜市商户纷纷闭门。",
        ),
        _make_scene(
            5,
            title="阿强赌气单干翻车",
            location_id="loc_logistics_lot",
            location_time="白昼·城南货运停车场",
            active_characters=["chen_mo", "chen_aqiang", "boss_hu"],
            events=[
                "陈阿强因被骂跟班不服气，赌气单干私接高价黑单想证明自己。",
                "胡三爷暗中设局撬走阿强的合伙人，令其赔光二手车定金并被拉入货运黑名单。",
                "阿强红着眼拒绝陈默替自己垫钱，立誓自己查清黑仓货线赔回街坊损失。",
            ],
            character_mutations=[
                {"character_id": "chen_aqiang", "note": "赌气单干踩坑受挫，决意摆脱跟班定位自主成长"}
            ],
            cliffhanger_hook="阿强从被退回的运单背页发现了冷库暗门密码。",
        ),
        _make_scene(
            6,
            title="老郑听音辨旧仓",
            location_id="loc_old_ferry",
            location_time="黄昏·旧渡口铁皮房",
            active_characters=["chen_mo", "lao_zheng"],
            events=[
                "陈默养伤退居二线，主动让位老郑带路摸排旧渡口暗底。",
                "老郑凭三十年老船工眼力听音辨暗底，一眼叫破当年同伙码头诨名。",
                "老船工心理防线崩溃主动交出胡三爷洗货航线图。",
            ],
            cliffhanger_hook="航线图末尾赫然标着二十年前旧铜牌出厂船坞。",
        ),
        _make_scene(
            7,
            title="攻心策反两派互咬",
            location_id="loc_teahouse_room",
            location_time="夜·临河老茶楼包间",
            active_characters=["chen_mo", "boss_hu"],
            events=[
                "陈默单刀赴会不碰物证，直接当着胡三爷与账房的面挑动两派互咬。",
                "三句直戳心病逼其改口，震碎账房心理防线令其当场翻供交出真底册。",
                "胡三爷暴怒砸杯强令手下连夜转移全部古玩暗箱。",
            ],
            cliffhanger_hook="茶楼楼下传来陈阿强自营车队的鸣笛暗号。",
        ),
        _make_scene(
            8,
            title="阿强排班五车口袋阵",
            location_id="loc_dock_pier",
            location_time="子夜·旧码头栈桥",
            active_characters=["chen_mo", "chen_aqiang", "zhou_yan", "boss_hu"],
            events=[
                "陈阿强不等陈默吩咐，凭新建的自营跑单队和车队排班表独自统筹设五车口袋阵。",
                "胡三爷货车刚驶出栈桥便被车队死死截停，大锤砸开夹层露出尘封暗账。",
                "周岩凭搜查令水陆封锁端掉黑仓，陈阿强独立立功重定夜市货运规矩。",
            ],
            character_mutations=[
                {
                    "character_id": "chen_aqiang",
                    "role": "夜市自营跑单车队负责人",
                    "note": "自主调度五车口袋阵立大功，完成独立成长弧",
                }
            ],
            cliffhanger_hook="暗账夹页里掉出一张发往临江古玩街的新名片。",
        ),
    ]


def _vol2_compliant_scenes() -> List[Dict[str, Any]]:
    """Positive Fixture B: Compliant Vol 2 (new map, word-splitting craft, new partner, zero Vol 1 clone)."""
    return [
        _make_scene(
            9,
            volume=2,
            title="临江小铺立拆字匾",
            location_id="loc_v02_linjiang_shop",
            location_time="清晨·临江古玩街小铺",
            active_characters=["chen_mo", "he_xiaoman"],
            active_assets=["old_divination_book", "zaomu_ruler"],
            events=[
                "陈默搬入临江小铺挂起新匾，正式停用旧夜市流摊规矩转入拆字篇。",
                "学徒何小满独立整理临江商户历年诉讼档案，发现徐半仙专坑老人养老金。",
                "何小满提议用白板公开资金流向对照，两人签下师徒分成契约。",
            ],
            character_mutations=[
                {"character_id": "he_xiaoman", "note": "独立统筹档案与资金白板，承担小铺运营主力"}
            ],
            cliffhanger_hook="徐半仙的直播团队把公证台战书贴到了铺门口。",
        ),
        _make_scene(
            10,
            volume=2,
            title="公证台蘸墨拆善字",
            location_id="loc_v02_notary_stage",
            location_time="午后·临江广场公证台",
            active_characters=["chen_mo", "he_xiaoman", "boss_xu"],
            active_assets=["old_divination_book", "zaomu_ruler"],
            events=[
                "徐半仙架起公证台约战斗法，逼陈默当众对赌关门停业。",
                "陈默提笔蘸墨拆偏旁，手书善字拆出伪＝亻＋为，逐笔点穿徐半仙合同陷阱。",
                "何小满在公证录屏前拉开白板对照银行转账流水，令徐半仙心理击溃当场失声。",
            ],
            cliffhanger_hook="观众席后排有人拍下了陈默手腕暗青纹路。",
        ),
        _make_scene(
            11,
            volume=2,
            title="小满误信假契吃亏",
            location_id="loc_v02_archive_room",
            location_time="傍晚·临江老档案室",
            active_characters=["chen_mo", "he_xiaoman", "boss_xu"],
            active_assets=["old_divination_book", "zaomu_ruler"],
            events=[
                "徐半仙反击派人伪造公证补充条款，何小满因轻信旧同事签错托管单赔光押金。",
                "小铺被迫停业整顿三天，陈默替她顶住房东违约施压但也折损半数积蓄。",
                "何小满咬牙通宵核对原件骑缝章，独自找出徐半仙空壳公司注册漏洞。",
            ],
            character_mutations=[
                {"character_id": "he_xiaoman", "note": "受挫后独立反查出核心注册漏洞"}
            ],
            cliffhanger_hook="档案室门锁外忽然传来反锁的咔哒声。",
        ),
    ]


def _build_blueprint_yaml(*, v1_end: int = 8, v2_start: int = 9, v2_end: int = 11) -> Dict[str, Any]:
    return {
        "premise": {
            "logline": "相面少年在城南夜市破局立规与成长的民俗悬疑故事",
            "selling_points": ["夜市算卦破局", "一卷一副本反重复"],
            "selling_point_keywords": ["算卦", "相面", "拆字", "夜市"],
            "benchmark_refs": [{"title": "测试对标书", "why": "强节奏反差与悬疑闭环"}],
            "target_readers": "番茄都市悬疑读者",
        },
        "target_total_chars": 200000,
        "chapter_chars_range": [1800, 2400],
        "protagonist": {
            "character_id": "chen_mo",
            "desire": "守住老摊规矩并查清旧铜牌沉案",
            "flaw": "习惯独扛不轻信外人",
            "arc": "从冷摊独行者成长为联合街坊破局核心",
            "voice_card": {"speech_patterns": "短句冷幽默", "catchphrases": ["看事五十，每晚三卦。"]},
        },
        "golden_finger": {
            "rules": "青布残卷逐卷解锁传统占法，绝无系统面板",
            "cost": "越界强算触发腕印反噬增债",
            "limits": "不可凭空预知未来彩票号码",
            "upgrade_path": [
                {"volume": 1, "unlock": "相面篇"},
                {"volume": 2, "unlock": "拆字篇"},
            ],
        },
        "scale_rules": [
            {"ledger_key": "cash", "unit": "元", "policy": "bounded_realistic", "hard_max": 500000},
            {"ledger_key": "yin_debt", "unit": "点", "policy": "bounded_realistic", "hard_max": 100},
        ],
        "style": {
            "genre_id": "urban_brainhole",
            "allow_pov_inner_monologue": True,
            "humor": True,
            "narration_rules": "短段市井白描，禁系统面板",
            "sample_text": "雨丝斜敲蓝布边，陈默把木尺压在旧本角，抬眼看向来人。",
        },
        "ending": "二十年沉案水落石出，老街恢复烟火气。",
        "adaptation": {"visual_hook": "夜市暖灯青布残卷", "protagonist_look": "藏青外套青年"},
        "cast": [
            {
                "id": "chen_mo",
                "name": "陈默",
                "role": "主角",
                "first_volume": 1,
                "exit_volume": None,
                "appearance_card": "藏青帆布外套右腕暗青纹",
                "voice_card": {"speech_patterns": "简练克制", "catchphrases": []},
                "arc": "从夜市摊主成长为破局核心",
            },
            {
                "id": "chen_aqiang",
                "name": "陈阿强",
                "role": "发小搭档",
                "first_volume": 1,
                "exit_volume": None,
                "appearance_card": "寸头反光马甲旧电动车钥匙",
                "voice_card": {"speech_patterns": "直爽市井腔", "catchphrases": []},
                "arc": "从跟班成长为自营车队负责人",
                "independent_goal": "建立自营夜市跑单车队",
                "flaw_or_setback": "冲动赌气单干赔定金",
                "stage_arcs": ["受挫觉醒", "独立调度立功"],
            },
            {
                "id": "zhou_yan",
                "name": "周岩",
                "role": "巡捕房刑警",
                "first_volume": 1,
                "exit_volume": None,
                "appearance_card": "黑夹克眉骨旧疤斜挎证件包",
                "voice_card": {"speech_patterns": "公事简短", "catchphrases": []},
                "arc": "严守程序链与陈默磨合查案",
            },
            {
                "id": "lao_zheng",
                "name": "老郑",
                "role": "老船工",
                "first_volume": 1,
                "exit_volume": None,
                "appearance_card": "花白鬓角围裙老茧手",
                "voice_card": {"speech_patterns": "厚重码头腔", "catchphrases": []},
                "arc": "用老渡口阅历帮主角破暗仓",
            },
            {
                "id": "he_xiaoman",
                "name": "何小满",
                "role": "临江铺学徒",
                "first_volume": 2,
                "exit_volume": None,
                "appearance_card": "黑框眼镜档案袋帆布包",
                "voice_card": {"speech_patterns": "条理清晰", "catchphrases": []},
                "arc": "从受挫学徒成长为独立反诈搭档",
                "independent_goal": "追回街坊被骗养老金",
                "flaw_or_setback": "轻信旧同事签错托管单",
                "stage_arcs": ["档案核查", "独立反杀"],
            },
            {
                "id": "boss_hu",
                "name": "胡三爷",
                "role": "卷一反派",
                "first_volume": 1,
                "exit_volume": 1,
                "appearance_card": "深灰夹克金戒指茶饼袋",
                "voice_card": {"speech_patterns": "慢条斯理带压迫", "catchphrases": []},
                "arc": "设伏反扑终在旧码头落网",
            },
            {
                "id": "boss_xu",
                "name": "徐半仙",
                "role": "卷二反派",
                "first_volume": 2,
                "exit_volume": 2,
                "appearance_card": "山羊胡对襟衫玉扳指",
                "voice_card": {"speech_patterns": "浮夸营销腔", "catchphrases": []},
                "arc": "公证台被拆穿骗局伏法",
            },
        ],
        "foreshadow_plan": [
            {
                "id": "fs_copper_tag",
                "title": "二十年前旧铜牌",
                "plant_volume": 1,
                "payoff_volume": 2,
            }
        ],
        "volumes": [
            {
                "index": 1,
                "title": "城南夜市冷摊立规",
                "chapter_start": 1,
                "chapter_end": v1_end,
                "protagonist_goal": "守住老摊并端掉胡三爷黑仓",
                "antagonist_id": "boss_hu",
                "antagonist_motive": "垄断城南夜市摊位费与洗货通道",
                "cool_point_modes": ["相面破局", "攻心互咬", "车队合围"],
                "new_gameplay": "城南夜市摆摊相面与街坊联盟",
                "mainline_step": "追出旧铜牌幕后通道",
                "climax": "旧码头五车口袋阵端掉黑仓",
                "payoff": "站稳城南并拿到临江线索",
                "key_scenes": ["冷摊开张", "巡捕房程序交锋", "旧码头口袋阵"],
                "enters": ["chen_mo", "chen_aqiang", "zhou_yan", "lao_zheng", "boss_hu"],
                "exits": [{"id": "boss_hu", "how": "被巡捕房刑拘入狱"}],
                "map": {"location_id": "loc_stall_west", "name": "城南旧夜市西口"},
                "foreshadows_plant": ["fs_copper_tag"],
                "foreshadows_payoff": [],
                "forbidden_from_prev_volume": [],
            },
            {
                "index": 2,
                "title": "临江小铺拆字斗伪师",
                "chapter_start": v2_start,
                "chapter_end": v2_end,
                "protagonist_goal": "公证台拆字击溃徐半仙包装骗局",
                "antagonist_id": "boss_xu",
                "antagonist_motive": "借伪国学加盟包装收割老人养老金",
                "cool_point_modes": ["拆字斗法", "白板公证流水"],
                "new_gameplay": "临江小铺拆字篇与公开白板对账",
                "mainline_step": "顺铜牌摸清临江暗脉",
                "climax": "临江广场公证台拆善字破局",
                "payoff": "坐实临江声望并追回老人积蓄",
                "key_scenes": ["临江小铺挂匾", "公证台拆善字", "档案室反查"],
                "enters": ["he_xiaoman", "boss_xu"],
                "exits": [],
                "map": {"location_id": "loc_v02_linjiang_shop", "name": "临江古玩街小铺"},
                "foreshadows_plant": [],
                "foreshadows_payoff": ["fs_copper_tag"],
                "forbidden_from_prev_volume": [
                    "夜市流摊抓通缉犯",
                    "相面三步配袖口桐油灰",
                    "看事五十拒高价插队",
                ],
            },
        ],
    }


def _create_temp_project(
    root: Path,
    *,
    scenes: Sequence[Mapping[str, Any]],
    with_blueprint: bool = True,
    v1_end: Optional[int] = None,
    v2_start: Optional[int] = None,
    v2_end: Optional[int] = None,
) -> Path:
    proj = root / "proj"
    proj.mkdir(parents=True, exist_ok=True)
    _write_yaml(proj / "project.yaml", _base_project_meta())
    _write_yaml(proj / "characters.yaml", _base_characters())
    _write_yaml(proj / "assets.yaml", _base_assets())
    _write_yaml(proj / "style_profiles.yaml", _base_style_profiles())
    _write_yaml(proj / "foreshadows.yaml", {"foreshadows": []})
    _write_yaml(proj / "outline.yaml", {"scenes": list(scenes)})
    if with_blueprint:
        v1_chs = [int(s["chapter"]) for s in scenes if int(s.get("volume", 1)) == 1]
        v2_chs = [int(s["chapter"]) for s in scenes if int(s.get("volume", 1)) == 2]
        eff_v1_end = v1_end if v1_end is not None else (max(v1_chs) if v1_chs else 8)
        eff_v2_start = v2_start if v2_start is not None else (min(v2_chs) if v2_chs else eff_v1_end + 1)
        eff_v2_end = v2_end if v2_end is not None else (max(v2_chs) if v2_chs else eff_v2_start + 2)
        _write_yaml(
            proj / "blueprint.yaml",
            _build_blueprint_yaml(v1_end=eff_v1_end, v2_start=eff_v2_start, v2_end=eff_v2_end),
        )
    return proj


def _compliant_prose(chapter: int, min_chars: int = 1950) -> str:
    """Generate clean, multi-paragraph prose passing AITicChecker, compliance, and hygiene gates."""
    templates = [
        f"夜雨刚停，城南街口青石板发亮，陈默推着木桌拐过路灯杆，停在老位置支起蓝布棚，第{chapter}晚生意开张。",
        "对面茶馆门帘晃动两下，一名穿灰夹克的瘦高男子提着帆布袋走过来，脚底带出半截泥印。",
        "“看事五十，每晚三卦。”陈默把旧木尺压在桌角，抬眼扫了来人眉心。",
        "那人哼了一声，把皱巴巴的纸袋按在木板中央，手指关节敲出脆响，眼神往巷尾瞟了两回。",
        "街对面炸臭豆腐的油锅滋啦作响，白雾贴着砖墙飘过，引得两名夜归路人放慢脚步。",
        "陈默没急着翻账本，只端起保温杯喝了口温水，顺手把铜盘往灯下挪了半寸。",
        "“你这桩事不在屋里，在城南旧巷后墙。”他吐字不快，声音却压过街边电动车铃。",
        "灰夹克肩膀骤然僵住，嘴角扯出冷笑，反手就把桌面上的纸袋往怀里拢。",
        "“装什么糊涂，拿了钱办事就行，少管闲事。”对方嗓门拔高，惊飞檐下麻雀。",
        "巷口铁门吱呀推开半扇，周岩拎着黑色公文包缓步走进灯光范围，鞋跟敲击石板。",
        "陈默指尖轻点木尺边缘，把刚才记下的门牌号与时间段平摊在桌面，笔迹端正清晰。",
        "“周队，单据上写着昨晚十一点在西口交货，门牌号错不了。”陈默指着纸角淡淡开口。",
        "灰夹克脸色变暗，转身想往后巷小道钻，脚踝却被斜刺里伸出的一根竹扫帚绊个趔趄。",
        "围观的几名老摊主立刻让开主道，有人低声嘀咕：“早看着这小子鬼鬼祟祟不对劲。”",
        "周岩亮出工作证，动作利落地核对对方袋中单据，顺手把证物装进透明密封袋。",
        "“都别堵路，明天按规矩来局里做个旁证笔录。”周岩合上证物袋朝街坊点头示意。",
        "雨后夜风吹进衣领，带着潮湿砖灰味，远处的夜市主街依然灯火通明人声鼎沸。",
        "陈默收起桌角木尺，把五十元纸币夹进账本内页，又在背面划下一道细长墨痕。",
        "“最近黑仓那边动静不小，晚上收摊别走暗巷。”周岩回头压低嗓音提醒一句。",
        "陈默点头应下，拎起折凳沿青石街往回走，拐角阴影里忽然亮起两盏刺眼的白色车灯。",
    ]
    paras: List[str] = []
    idx = 0
    while sum(len(p) for p in paras) < min_chars or len(paras) < 28:
        base = templates[idx % len(templates)]
        if idx >= len(templates):
            suffixes = (
                f"“第{idx}趟风起得急，早些收摊。”老摊主在后面喊了一声。",
                f"砖缝积水映出第{idx}盏路灯牌，晃得人心头发沉。",
                f"“第{idx}页货单对不上数，明早再核。”陈默低声自语一句。",
                f"陈默数到第{idx}步，把蓝布折成方块塞回随身帆布包。",
            )
            base = base + suffixes[idx % len(suffixes)]
        paras.append(base)
        idx += 1
    return "\n\n".join(paras)


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestOutlineRepetitionGateDeterministic(unittest.TestCase):
    """Deterministic 5-dimension feature extraction & anti-repetition rules."""

    def test_catches_vol1_five_round_stall_arrest_and_partner_tool_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = _create_temp_project(Path(tmp), scenes=_vol1_original_stall_arrest_scenes())
            project = load_project(proj_dir)
            bp = load_blueprint(proj_dir / "blueprint.yaml")

            report = run_outline_gate(project, volume=1, blueprint=bp)
            self.assertFalse(report.passed)
            self.assertEqual(report.verdict, "FAIL")
            self.assertEqual(report.lock_state, OUTLINE_GATE_STATE_BLOCKED)
            self.assertGreaterEqual(report.p0_count, 1)
            self.assertGreaterEqual(report.p1_count, 1)

            rule_ids = {f.rule_id for f in report.findings}
            self.assertIn("OG_CONSECUTIVE_ISOMORPHIC", rule_ids)
            self.assertIn("OG_WINDOW_DENSE_ISOMORPHIC", rule_ids)
            self.assertIn("OG_INTRA_VOLUME_TEMPLATE_REPEAT", rule_ids)
            self.assertIn("OG_PARTNER_INSTRUMENTAL_LOOP", rule_ids)

            # Verify structured report carries non-empty evidence, chapters, and repair hints
            for finding in report.blocking_findings:
                self.assertIn(finding.severity, ("P0", "P1"))
                self.assertTrue(finding.chapters)
                self.assertTrue(finding.evidence.strip())
                self.assertTrue(finding.repair_hint.strip())

            # Chen Aqiang instrumental partner loop must specifically name chen_aqiang
            partner_findings = [f for f in report.findings if f.rule_id == "OG_PARTNER_INSTRUMENTAL_LOOP"]
            self.assertTrue(any(f.details.get("character_id") == "chen_aqiang" for f in partner_findings))

    def test_catches_duplicate_counterfeit_book_and_micro_forensic_prop_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = _create_temp_project(
                Path(tmp),
                scenes=_vol1_original_book_and_forensic_scenes(),
                with_blueprint=False,
            )
            project = load_project(proj_dir)

            report = run_outline_gate(project, volume=1)
            self.assertFalse(report.passed)
            self.assertEqual(report.verdict, "FAIL")

            rule_ids = {f.rule_id for f in report.findings}
            self.assertIn("OG_INTRA_VOLUME_TEMPLATE_REPEAT", rule_ids)
            self.assertIn("OG_INTRA_VOLUME_PROP_REUSE", rule_ids)

            book_hits = [
                f
                for f in report.findings
                if f.rule_id == "OG_INTRA_VOLUME_TEMPLATE_REPEAT"
                and f.details.get("bucket") == "counterfeit_book_dissect"
            ]
            self.assertEqual(len(book_hits), 1)
            self.assertEqual(list(book_hits[0].chapters), [12, 15])

            prop_names = {
                f.details.get("prop")
                for f in report.findings
                if f.rule_id == "OG_INTRA_VOLUME_PROP_REUSE" and f.details.get("prop")
            }
            self.assertIn("袖口桐油灰", prop_names)

    def test_catches_four_consecutive_cloned_chapters_as_p0(self) -> None:
        cloned = [
            _make_scene(
                ch,
                title=f"连续复刻抓捕{ch}",
                location_id=f"loc_clone_{ch}",
                location_time=f"第{ch}夜·夜市西口摊前",
                active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
                events=[
                    "陈默坚持看事五十拒收五千插队，以相面三步点破在逃通缉犯山根断煞。",
                    "陈默扯开其袖口内袋抖出带生猪血麻绳与鞋底红砂，陈阿强堵口举手机拍照。",
                    "周岩带队赶到当场摁倒戴铐带走，围观群众齐拍视频刷屏。",
                ],
            )
            for ch in (1, 2, 3, 4)
        ]
        report = evaluate_volume_outline(volume_index=1, scenes=cloned)
        self.assertFalse(report.passed)
        consec_p0 = [
            f
            for f in report.findings
            if f.rule_id == "OG_CONSECUTIVE_ISOMORPHIC" and f.severity == "P0"
        ]
        self.assertTrue(consec_p0, f"Expected P0 OG_CONSECUTIVE_ISOMORPHIC, got {report.findings}")
        self.assertEqual(list(consec_p0[0].chapters), [1, 2, 3, 4])
        self.assertIsNotNone(consec_p0[0].similarity)
        assert consec_p0[0].similarity is not None
        self.assertGreaterEqual(consec_p0[0].similarity, 0.78)

    def test_compliant_restructured_vol1_passes_with_zero_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = _create_temp_project(Path(tmp), scenes=_vol1_compliant_diverse_scenes())
            project = load_project(proj_dir)
            bp = load_blueprint(proj_dir / "blueprint.yaml")

            report = run_outline_gate(project, volume=1, blueprint=bp)
            self.assertTrue(report.passed, f"Unexpected blocking findings: {report.blocking_findings}")
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(report.lock_state, OUTLINE_GATE_STATE_APPROVED)
            self.assertEqual(report.p0_count, 0)
            self.assertEqual(report.p1_count, 0)

    def test_compliant_vol2_against_vol1_passes_with_zero_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scenes = _vol1_compliant_diverse_scenes() + _vol2_compliant_scenes()
            proj_dir = _create_temp_project(Path(tmp), scenes=scenes, v1_end=8, v2_start=9, v2_end=11)
            project = load_project(proj_dir)
            bp = load_blueprint(proj_dir / "blueprint.yaml")

            report = run_outline_gate(project, volume=2, blueprint=bp)
            self.assertTrue(report.passed, f"Unexpected blocking findings: {report.blocking_findings}")
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(report.p0_count, 0)
            self.assertEqual(report.p1_count, 0)

    def test_negative_author_instructions_do_not_trigger_false_positives(self) -> None:
        scenes = _vol1_compliant_diverse_scenes()
        for sc in scenes:
            sc["stop_condition"] = (
                "主角收尺离场（严禁出现万元加急、相面三步抓通缉犯、袖口桐油灰、当场摁倒戴铐）。"
            )
        report = evaluate_volume_outline(volume_index=1, scenes=scenes)
        self.assertTrue(report.passed, f"Negative author notes caused false positive: {report.findings}")
        self.assertEqual(report.p0_count, 0)
        self.assertEqual(report.p1_count, 0)

    def test_cross_volume_similarity_forbidden_routine_and_prev_map_reuse_caught(self) -> None:
        v1 = _vol1_compliant_diverse_scenes()
        v2_clone = [
            _make_scene(
                9,
                volume=2,
                title="第二卷复刻夜市西口相面抓捕",
                location_id="loc_stall_west",  # Reuses Vol 1 primary map (1/2)
                location_time="雨夜·城南旧夜市西口",
                active_characters=["chen_mo", "zhou_yan"],
                events=[
                    "陈默回到城南夜市流摊摆摊，坚持看事五十拒高价插队，一眼看出涉案通缉犯山根血煞。",
                    "陈默再以相面三步点破对方刚在旧巷行凶，拖住对方等周岩便衣到位。",
                    "男子抽刀反扑被便衣合围摁倒戴铐，陈默腕间青纹灼痛渗血。",
                ],
            ),
            _make_scene(
                10,
                volume=2,
                title="第二卷继续夜市流摊抓通缉犯",
                location_id="loc_stall_west",  # Reuses Vol 1 primary map (2/2)
                location_time="次夜·城南旧夜市西口",
                active_characters=["chen_mo", "zhou_yan"],
                events=[
                    "陈默继续在夜市流摊抓通缉犯，以相面三步点破在逃犯山根血煞与杀心。",
                    "周岩便衣到位合围摁倒戴铐，当场收缴物证。",
                    "陈默守住五十元规矩，腕印再度发烫。",
                ],
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = _create_temp_project(
                Path(tmp),
                scenes=v1 + v2_clone,
                v1_end=8,
                v2_start=9,
                v2_end=10,
            )
            project = load_project(proj_dir)
            bp = load_blueprint(proj_dir / "blueprint.yaml")

            report = run_outline_gate(project, volume=2, blueprint=bp)
            self.assertFalse(report.passed)
            rule_ids = {f.rule_id for f in report.findings}
            self.assertIn("OG_CROSS_VOLUME_FORBIDDEN_HIT", rule_ids)
            self.assertIn("OG_CROSS_VOLUME_SIMILARITY", rule_ids)

            forbidden_reasons = [
                f.details for f in report.findings if f.rule_id == "OG_CROSS_VOLUME_FORBIDDEN_HIT"
            ]
            self.assertTrue(any(d.get("prev_location_id") == "loc_stall_west" for d in forbidden_reasons))
            self.assertTrue(any(d.get("forbidden_rule") for d in forbidden_reasons))


class TestOutlineJudgeCrossFamilyAndModelPolicy(unittest.TestCase):
    """Optional strong-model arc precheck, cross-family isolation, and wb/hy4std ban."""

    def test_wb_hy4std_is_permanently_banned_everywhere(self) -> None:
        banned_variants = (
            "wb/hy4std",
            "hy4std",
            "WB/HY4STD",
            "wb/hy4-std",
            "wb/hy4_std",
            "wb/hy4std(high)",
        )
        for bad_model in banned_variants:
            with self.subTest(model=bad_model):
                reason = find_forbidden_outline_judge_model_reason(bad_model)
                self.assertIsNotNone(reason)
                assert reason is not None
                self.assertIn("hy4std", reason.lower())

                provider = _StrictFailIfCalledProvider(model=bad_model)
                with self.assertRaises(LLMConfigurationError):
                    PairwiseJudge(
                        provider,
                        judge_model=bad_model,
                        writer_model="wb/deepseek-v4.1-flash",
                    )
                self.assertEqual(provider.calls, 0)

                # Even if mutated after construction or placed into allowed_models, validate_outline_judge bans it!
                j_mut = PairwiseJudge(
                    provider,
                    judge_model="wb/mimo-v2.6-pro",
                    writer_model="wb/deepseek-v4.1-flash",
                )
                with self.assertRaises(LLMConfigurationError):
                    validate_outline_judge(j_mut, allowed_models=(bad_model, "wb/mimo-v2.6-pro"))
                j_mut.judge_model = bad_model
                with self.assertRaises(LLMConfigurationError):
                    validate_outline_judge(j_mut)
                self.assertEqual(provider.calls, 0)

        # Sanctioned WorkBuddy models MUST stay allowed
        for ok_model in ("wb/mimo-v2.6-pro", "wb/deepseek-v4.1-flash", "wb/hy4", "wb/hy4-flash"):
            self.assertIsNone(find_forbidden_outline_judge_model_reason(ok_model))

    def test_cross_family_judge_enforced_with_zero_llm_calls(self) -> None:
        same_family_pairs = (
            ("wb/deepseek-v4.1-flash", "deepseek-chat"),
            ("wb/mimo-v2.6-pro", "wb/mimo-v2.6-pro"),
            ("wb/hy4", "wb/hy4-flash"),
        )
        scenes = _vol1_compliant_diverse_scenes()
        for judge_m, writer_m in same_family_pairs:
            with self.subTest(judge=judge_m, writer=writer_m):
                provider = _StrictFailIfCalledProvider(model=judge_m)
                with self.assertRaises(SameModelJudgeError):
                    PairwiseJudge(provider, judge_model=judge_m, writer_model=writer_m)
                self.assertEqual(provider.calls, 0)

                # Even if mutated after construction, validate_outline_judge & evaluate_volume_outline block it!
                j = PairwiseJudge(provider, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
                j.judge_model = judge_m
                j.writer_model = writer_m
                with self.assertRaises(SameModelJudgeError):
                    validate_outline_judge(j)
                with self.assertRaises(SameModelJudgeError):
                    evaluate_volume_outline(volume_index=1, scenes=scenes, judge=j)
                self.assertEqual(provider.calls, 0)

    def test_fake_strong_judge_pass_p2_advisory_and_p1_fail(self) -> None:
        scenes = _vol1_compliant_diverse_scenes()

        # Case 1: Strong judge PASS with 0 findings
        p_pass = _QueuedProvider(
            [json.dumps({"verdict": "PASS", "findings": [], "summary": "卷一结构多元、节奏起伏合理。"}, ensure_ascii=False)],
            model="wb/mimo-v2.6-pro",
        )
        j_pass = PairwiseJudge(p_pass, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
        rep_pass = evaluate_volume_outline(volume_index=1, scenes=scenes, judge=j_pass)
        self.assertTrue(rep_pass.passed)
        self.assertTrue(rep_pass.judge_used)
        self.assertEqual(rep_pass.judge_model, "wb/mimo-v2.6-pro")
        self.assertEqual(rep_pass.writer_model, "wb/deepseek-v4.1-flash")
        self.assertEqual(len(p_pass.requests), 1)

        # Case 2: Strong judge PASS with P2-only advisory -> STILL PASS (0 blocking)
        p_p2 = _QueuedProvider(
            [
                json.dumps(
                    {
                        "verdict": "PASS",
                        "findings": [
                            {
                                "severity": "P2",
                                "type": "爽感疲劳",
                                "chapters": [6, 7],
                                "evidence": "连续两章以茶楼和渡口谈话为主，动作戏略少。",
                                "repair_hint": "可在第 7 章加一处小规模正面推搡。",
                            }
                        ],
                        "summary": "整体合格，仅一处轻微 P2 建议。",
                    },
                    ensure_ascii=False,
                )
            ],
            model="wb/mimo-v2.6-pro",
        )
        j_p2 = PairwiseJudge(p_p2, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
        rep_p2 = evaluate_volume_outline(volume_index=1, scenes=scenes, judge=j_p2)
        self.assertTrue(rep_p2.passed)
        self.assertEqual(rep_p2.verdict, "PASS")
        self.assertEqual(rep_p2.p0_count, 0)
        self.assertEqual(rep_p2.p1_count, 0)
        self.assertEqual(rep_p2.p2_count, 1)

        # Case 3: Strong judge FAIL with P1 -> BLOCKS deterministically passing outline!
        p_fail = _QueuedProvider(
            [
                json.dumps(
                    {
                        "verdict": "FAIL",
                        "findings": [
                            {
                                "severity": "P1",
                                "type": "同质化",
                                "chapters": [3, 6],
                                "evidence": "第3章与第6章均通过老街坊口述旧往事推进，信息获取机制雷同。",
                                "repair_hint": "第6章改为陈默主动查船务档案获取航线，避免二次口述递线索。",
                            }
                        ],
                        "summary": "发现 1 项 P1 隐性结构同质化，需改写第 6 章。",
                    },
                    ensure_ascii=False,
                )
            ],
            model="wb/mimo-v2.6-pro",
        )
        j_fail = PairwiseJudge(p_fail, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
        rep_fail = evaluate_volume_outline(volume_index=1, scenes=scenes, judge=j_fail)
        self.assertFalse(rep_fail.passed)
        self.assertEqual(rep_fail.verdict, "FAIL")
        self.assertEqual(rep_fail.p1_count, 1)
        self.assertTrue(any(f.rule_id == "OG_ARC_JUDGE_DEFECT" for f in rep_fail.findings))

        # Case 4: Custom whitelist check rejects non-whitelisted judge model
        p_wl = _StrictFailIfCalledProvider(model="wb/hy4")
        j_wl = PairwiseJudge(p_wl, judge_model="wb/hy4", writer_model="wb/deepseek-v4.1-flash")
        with self.assertRaises(LLMConfigurationError):
            evaluate_volume_outline(
                volume_index=1,
                scenes=scenes,
                judge=j_wl,
                allowed_judge_models=("wb/mimo-v2.6-pro",),
            )
        self.assertEqual(p_wl.calls, 0)


class TestOutlineGateCLIAndEngineAndPlanner(unittest.TestCase):
    """CLI exit codes, engine no-bypass interception, and blueprint_planner integration."""

    def test_cli_outline_check_exit_codes_json_and_readonly_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_proj = _create_temp_project(root / "bad", scenes=_vol1_original_stall_arrest_scenes())
            good_proj = _create_temp_project(root / "good", scenes=_vol1_compliant_diverse_scenes())
            out_bad = root / "out_bad"
            out_good = root / "out_good"

            # 1. Failing Vol 1 WITHOUT --output -> exit code 2, and NO files written inside project dir!
            before_files = sorted(p.relative_to(bad_proj) for p in bad_proj.rglob("*"))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_bad = cli_main(["outline-check", "--project", str(bad_proj), "--volume", "1"])
            self.assertEqual(rc_bad, 2)
            self.assertIn("FAIL", buf.getvalue())
            after_files = sorted(p.relative_to(bad_proj) for p in bad_proj.rglob("*"))
            self.assertEqual(before_files, after_files, "outline-check without --output must keep project dir read-only")

            # 2. Failing Vol 1 WITH --output and --json -> exit code 2 + persists audit report & lock
            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                rc_bad_out = cli_main(
                    [
                        "outline-check",
                        "--project",
                        str(bad_proj),
                        "--volume",
                        "1",
                        "--output",
                        str(out_bad),
                        "--json",
                    ]
                )
            self.assertEqual(rc_bad_out, 2)
            parsed_bad = json.loads(buf_json.getvalue())
            self.assertEqual(parsed_bad["verdict"], "FAIL")
            self.assertGreaterEqual(parsed_bad["p0_count"], 1)
            self.assertTrue((out_bad / "audit" / "outline_gate_v0001.json").is_file())
            locks_bad = load_outline_gate_locks(out_bad / "audit")
            self.assertEqual(locks_bad["volumes"]["1"]["lock_state"], OUTLINE_GATE_STATE_BLOCKED)

            # 3. Passing Vol 1 WITH --output -> exit code 0 + APPROVED lock
            buf_good = io.StringIO()
            with contextlib.redirect_stdout(buf_good):
                rc_good = cli_main(
                    [
                        "outline-check",
                        "--project",
                        str(good_proj),
                        "--volume",
                        "1",
                        "--output",
                        str(out_good),
                        "--json",
                    ]
                )
            self.assertEqual(rc_good, 0)
            parsed_good = json.loads(buf_good.getvalue())
            self.assertEqual(parsed_good["verdict"], "PASS")
            self.assertEqual(parsed_good["p0_count"], 0)
            self.assertEqual(parsed_good["p1_count"], 0)
            locks_good = load_outline_gate_locks(out_good / "audit")
            self.assertEqual(locks_good["volumes"]["1"]["lock_state"], OUTLINE_GATE_STATE_APPROVED)

            # 4. Default --project "." works when CWD is project directory
            prev_cwd = os.getcwd()
            try:
                os.chdir(good_proj)
                buf_cwd = io.StringIO()
                with contextlib.redirect_stdout(buf_cwd):
                    rc_cwd = cli_main(["outline-check", "--volume", "1"])
                self.assertEqual(rc_cwd, 0)
            finally:
                os.chdir(prev_cwd)

    def test_cli_outline_check_with_loopback_fake_judge_and_hy4std_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_proj = _create_temp_project(root / "good", scenes=_vol1_compliant_diverse_scenes())

            # 1. CLI MUST reject wb/hy4std immediately (0 network calls)
            with self.assertRaises(LLMConfigurationError):
                cli_main(
                    [
                        "outline-check",
                        "--project",
                        str(good_proj),
                        "--volume",
                        "1",
                        "--with-judge",
                        "--model",
                        "wb/hy4std",
                        "--writer-model",
                        "wb/deepseek-v4.1-flash",
                        "--base-url",
                        "http://127.0.0.1:1/v1",
                        "--api-key",
                        "dummy-local-key",
                    ]
                )

            # 2. Loopback fake judge returning P1 FAIL -> CLI exit code 2
            fail_payload = json.dumps(
                {
                    "verdict": "FAIL",
                    "findings": [
                        {
                            "severity": "P1",
                            "type": "原地踏步",
                            "chapters": [2, 3],
                            "evidence": "第2-3章主线未推进。",
                            "repair_hint": "第3章增加铜牌直接线索。",
                        }
                    ],
                    "summary": "强模型预审驳回。",
                },
                ensure_ascii=False,
            )
            with _LoopbackJudgeServer(fail_payload, model="wb/mimo-v2.6-pro") as srv:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "outline-check",
                            "--project",
                            str(good_proj),
                            "--volume",
                            "1",
                            "--output",
                            str(root / "out_jfail"),
                            "--with-judge",
                            "--model",
                            "wb/mimo-v2.6-pro",
                            "--writer-model",
                            "wb/deepseek-v4.1-flash",
                            "--base-url",
                            srv.base_url,
                            "--api-key",
                            "test-local-key",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 2)
                self.assertEqual(len(srv.received_bodies), 1)
                data = json.loads(buf.getvalue())
                self.assertTrue(data["judge_used"])
                self.assertEqual(data["verdict"], "FAIL")

            # 3. Loopback fake judge returning P2-only PASS -> CLI exit code 0
            p2_payload = json.dumps(
                {
                    "verdict": "PASS",
                    "findings": [
                        {
                            "severity": "P2",
                            "type": "爽感疲劳",
                            "chapters": [4],
                            "evidence": "压抑篇幅略长。",
                            "repair_hint": "可适当提早释放反击苗头。",
                        }
                    ],
                    "summary": "仅轻微建议，放行。",
                },
                ensure_ascii=False,
            )
            with _LoopbackJudgeServer(p2_payload, model="wb/mimo-v2.6-pro") as srv:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "outline-check",
                            "--project",
                            str(good_proj),
                            "--volume",
                            "1",
                            "--with-judge",
                            "--model",
                            "wb/mimo-v2.6-pro",
                            "--writer-model",
                            "wb/deepseek-v4.1-flash",
                            "--base-url",
                            srv.base_url,
                            "--api-key",
                            "test-local-key",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(len(srv.received_bodies), 1)

    def test_engine_blocks_unapproved_outline_with_zero_llm_calls_and_has_no_disable_switch(self) -> None:
        # 1. Static signature verification: NO disable switch on engine or blueprint planner
        forbidden_switch_tokens = ("outline_gate", "skip_outline", "disable_outline", "bypass_outline")
        for fn in (NovelGenerationEngine.__init__, NovelGenerationEngine.run, expand_blueprint_chapters):
            params = set(inspect.signature(fn).parameters.keys())
            for p_name in params:
                for tok in forbidden_switch_tokens:
                    self.assertNotIn(
                        tok,
                        p_name.lower(),
                        f"{fn.__qualname__} must NOT expose a disable switch ({p_name!r})",
                    )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 2. Bad Vol 1 outline -> NovelGenerationEngine.run() hard-blocks with 0 writer LLM calls!
            bad_proj_dir = _create_temp_project(root / "bad", scenes=_vol1_original_stall_arrest_scenes())
            bad_project = load_project(bad_proj_dir)
            bad_bp = load_blueprint(bad_proj_dir / "blueprint.yaml")
            writer_fail = _StrictFailIfCalledProvider(model="wb/deepseek-v4.1-flash")
            bad_out = root / "bad_out"
            engine_bad = NovelGenerationEngine(
                bad_project,
                writer_fail,
                output_dir=bad_out,
                blueprint=bad_bp,
            )
            with self.assertRaises(OutlineRepetitionGateError) as ctx:
                engine_bad.run(target_chapters=[1])
            self.assertEqual(writer_fail.calls, 0, "Engine MUST NOT spend any writer LLM call on failing outline")
            self.assertEqual(ctx.exception.volume_index, 1)
            self.assertFalse((bad_out / "chapters" / "chapter_0001.txt").exists())

            # 3. Deterministic-PASS outline locked BLOCKED by strong-judge outline-check -> Engine ALSO blocks!
            good_proj_dir = _create_temp_project(root / "good", scenes=_vol1_compliant_diverse_scenes())
            good_project = load_project(good_proj_dir)
            good_bp = load_blueprint(good_proj_dir / "blueprint.yaml")
            good_out = root / "good_out"

            p_jfail = _QueuedProvider(
                [
                    json.dumps(
                        {
                            "verdict": "FAIL",
                            "findings": [
                                {
                                    "severity": "P1",
                                    "type": "同质化",
                                    "chapters": [3, 6],
                                    "evidence": "强模型预审驳回",
                                    "repair_hint": "修改第6章破局路径",
                                }
                            ],
                            "summary": "强模型拦截",
                        },
                        ensure_ascii=False,
                    )
                ],
                model="wb/mimo-v2.6-pro",
            )
            j_fail = PairwiseJudge(p_jfail, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
            rep_locked = execute_outline_check(
                project_dir=good_proj_dir,
                volume=1,
                output_dir=good_out,
                judge=j_fail,
            )
            self.assertFalse(rep_locked.passed)

            writer_locked = _StrictFailIfCalledProvider(model="wb/deepseek-v4.1-flash")
            engine_locked = NovelGenerationEngine(
                good_project,
                writer_locked,
                output_dir=good_out,
                blueprint=good_bp,
            )
            with self.assertRaises(OutlineRepetitionGateError):
                engine_locked.run(target_chapters=[1], resume=True)
            self.assertEqual(writer_locked.calls, 0)

            # 4. Once re-approved via approve_volume_outline (PASS) -> Engine writes Chapter 1 cleanly!
            p_jpass = _QueuedProvider(
                [json.dumps({"verdict": "PASS", "findings": [], "summary": "复审通过"}, ensure_ascii=False)],
                model="wb/mimo-v2.6-pro",
            )
            j_pass = PairwiseJudge(p_jpass, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
            approved = approve_volume_outline(
                good_project,
                volume=1,
                audit_dir=good_out / "audit",
                blueprint=good_bp,
                judge=j_pass,
            )
            self.assertTrue(approved.passed)

            writer_ok = _QueuedProvider([_compliant_prose(1, min_chars=1950)], model="wb/deepseek-v4.1-flash")
            engine_ok = NovelGenerationEngine(
                good_project,
                writer_ok,
                output_dir=good_out,
                blueprint=good_bp,
            )
            manifest = engine_ok.run(target_chapters=[1])
            self.assertEqual(manifest["chapter_count"], 1)
            self.assertEqual(len(writer_ok.requests), 1)
            self.assertTrue((good_out / "chapters" / "chapter_0001.txt").is_file())

    def test_blueprint_planner_retries_and_blocks_isomorphic_volume_outline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Start with compliant Vol 1 ch 1..4 on disk; expand remaining Vol 1 ch 5..8
            seed_v1 = _vol1_compliant_diverse_scenes()[:4]
            proj_dir = _create_temp_project(root / "bp_retry", scenes=seed_v1, v1_end=8, v2_start=9, v2_end=11)
            audit_dir = root / "bp_retry_audit"
            orig_bytes = (proj_dir / "outline.yaml").read_bytes()

            bad_batch = [
                _make_scene(
                    ch,
                    title=f"连续克隆抓捕第{ch}回",
                    location_id=f"loc_bad_clone_{ch}",
                    location_time=f"第{ch}夜·夜市西口摊前",
                    active_characters=["chen_mo", "chen_aqiang", "zhou_yan"],
                    events=[
                        "陈默坚持看事五十拒收五千插队，以相面三步点破在逃通缉犯山根断煞。",
                        "陈默扯开其袖口内袋抖出带生猪血麻绳与鞋底红砂，陈阿强堵口举手机拍照。",
                        "周岩带队赶到当场摁倒戴铐带走，围观群众齐拍视频刷屏。",
                    ],
                )
                for ch in (5, 6, 7, 8)
            ]
            good_batch = _vol1_compliant_diverse_scenes()[4:8]

            # Case A: All attempts emit isomorphic scenes -> raises OutlineRepetitionGateError & outline untouched!
            p_all_bad = _QueuedProvider(
                [
                    json.dumps({"scenes": bad_batch}, ensure_ascii=False),
                    json.dumps({"scenes": bad_batch}, ensure_ascii=False),
                ],
                model="wb/mimo-v2.6-pro",
            )
            with self.assertRaises(OutlineRepetitionGateError):
                expand_blueprint_chapters(
                    project_dir=proj_dir,
                    start_chapter=5,
                    end_chapter=8,
                    provider=p_all_bad,
                    max_retries=2,
                    audit_dir=audit_dir,
                )
            self.assertEqual(len(p_all_bad.requests), 2)
            self.assertIn("OUTLINE_GATE", p_all_bad.requests[1].user_prompt)
            self.assertEqual((proj_dir / "outline.yaml").read_bytes(), orig_bytes)

            # Case B: Attempt 1 bad -> planner receives OUTLINE_GATE feedback -> Attempt 2 good -> succeeds & saves approval!
            p_recover = _QueuedProvider(
                [
                    json.dumps({"scenes": bad_batch}, ensure_ascii=False),
                    json.dumps({"scenes": good_batch}, ensure_ascii=False),
                ],
                model="wb/mimo-v2.6-pro",
            )
            res = expand_blueprint_chapters(
                project_dir=proj_dir,
                start_chapter=5,
                end_chapter=8,
                provider=p_recover,
                max_retries=2,
                audit_dir=audit_dir,
            )
            self.assertEqual(res.attempts_used, 2)
            self.assertEqual(res.outline_gate_verdict, "PASS")
            self.assertEqual(res.added_chapters, [5, 6, 7, 8])
            self.assertTrue((audit_dir / "outline_gate_v0001.json").is_file())
            locks = load_outline_gate_locks(audit_dir)
            self.assertEqual(locks["volumes"]["1"]["lock_state"], OUTLINE_GATE_STATE_APPROVED)

            # Assert fingerprint matches expanded outline
            reloaded = load_project(proj_dir)
            self.assertEqual(
                locks["volumes"]["1"]["outline_sha256"],
                compute_volume_outline_sha256([s for s in reloaded.scenes if s.volume == 1]),
            )
            assert_volume_outline_passed(reloaded, volume=1, blueprint=load_blueprint(proj_dir / "blueprint.yaml"), audit_dir=audit_dir)

    def test_blueprint_planner_with_optional_strong_judge_rejects_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_v1 = _vol1_compliant_diverse_scenes()[:4]
            proj_dir = _create_temp_project(root / "bp_judge", scenes=seed_v1, v1_end=8, v2_start=9, v2_end=11)
            good_batch = _vol1_compliant_diverse_scenes()[4:8]

            # 1. Invalid same-family judge fails at 0 planner calls
            p_never = _StrictFailIfCalledProvider(model="wb/mimo-v2.6-pro")
            j_bad = PairwiseJudge(
                _StrictFailIfCalledProvider(model="wb/mimo-v2.6-pro"),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            j_bad.judge_model = "wb/hy4std"
            with self.assertRaises(LLMConfigurationError):
                expand_blueprint_chapters(
                    project_dir=proj_dir,
                    start_chapter=5,
                    end_chapter=8,
                    provider=p_never,
                    outline_judge=j_bad,
                )
            self.assertEqual(p_never.calls, 0)

            # 2. Cross-family strong judge rejects Attempt 1 (P1) and approves Attempt 2 (PASS)
            p_plan = _QueuedProvider(
                [
                    json.dumps({"scenes": good_batch}, ensure_ascii=False),
                    json.dumps({"scenes": good_batch}, ensure_ascii=False),
                ],
                model="wb/deepseek-v4.1-flash",
            )
            p_judge = _QueuedProvider(
                [
                    json.dumps(
                        {
                            "verdict": "FAIL",
                            "findings": [
                                {
                                    "severity": "P1",
                                    "type": "同质化",
                                    "chapters": [5, 7],
                                    "evidence": "假强模型拦截第5、7章",
                                    "repair_hint": "重排第7章策略",
                                }
                            ],
                            "summary": "首轮驳回",
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps({"verdict": "PASS", "findings": [], "summary": "二轮通过"}, ensure_ascii=False),
                ],
                model="wb/mimo-v2.6-pro",
            )
            judge = PairwiseJudge(p_judge, judge_model="wb/mimo-v2.6-pro", writer_model="wb/deepseek-v4.1-flash")
            res = expand_blueprint_chapters(
                project_dir=proj_dir,
                start_chapter=5,
                end_chapter=8,
                provider=p_plan,
                max_retries=2,
                outline_judge=judge,
            )
            self.assertEqual(res.attempts_used, 2)
            self.assertEqual(res.outline_gate_verdict, "PASS")
            self.assertEqual(len(p_judge.requests), 2)
            self.assertIn("OG_ARC_JUDGE_DEFECT", p_plan.requests[1].user_prompt)


if __name__ == "__main__":
    unittest.main()
