"""Regression & concurrency tests for UsageBudgetLedger sharing and atomic read-modify-write.

Covers:
1. `cli._cmd_repair` sharing a single UsageBudgetLedger instance across writer and critic
   (so critic writes never overwrite writer call counts/tokens/cost/chapters).
2. `cli._resolve_cli_judge_provider`, `arc-check`, and `volume-check` reusing injected ledgers
   and preserving accumulated usage when sharing `--ledger-path`.
3. `UsageBudgetLedger` cross-instance, multi-threaded, and multi-process atomic read-modify-write
   locking on the same `state_path`, plus shared circuit-breaker visibility and strict error
   propagation on corrupted ledger JSON (no silent reset).
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fact_stub import seed_offline_fact_snapshots, with_offline_facts  # noqa: E402
from xiaoshuo_bot import cli
from xiaoshuo_bot.blueprint import load_blueprint
from xiaoshuo_bot.llm import (
    BudgetCircuitBreakerError,
    UsageBudgetLedger,
    WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH,
    WORKBUDDY_SLOT_HY4,
    WORKBUDDY_SLOT_HY4_FLASH,
    WORKBUDDY_SLOT_MIMO_V2_6_PRO,
)
from xiaoshuo_bot.loader import load_project
from xiaoshuo_bot.models import SHANGHAI_TZ
from xiaoshuo_bot.state import WorldStateManager
from xiaoshuo_bot.volume_health import VOLUME_HEALTH_CHECK_IDS

BLUEPRINT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "blueprint_valid.yaml"

CATALOG_MODELS: Dict[str, str] = {
    WORKBUDDY_SLOT_HY4_FLASH: "wb/ledger-hy4-flash",
    WORKBUDDY_SLOT_HY4: "wb/ledger-hy4-manual",
    WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH: "wb/ledger-deepseek-v41-flash",
    WORKBUDDY_SLOT_MIMO_V2_6_PRO: "wb/ledger-mimo-v26-pro",
}


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_loopback_cpa_server(
    handler_fn: Callable[[Dict[str, Any]], Tuple[str, str, int, int]],
) -> Tuple[_ThreadedHTTPServer, str, List[Dict[str, Any]]]:
    """Loopback OpenAI-compatible SSE/JSON server returning deterministic per-call token usage."""
    calls: List[Dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            calls.append(body)
            model_name, content, prompt_tok, comp_tok = handler_fn(body)
            usage_obj = {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
            }
            if body.get("stream"):
                chunk_1 = {
                    "id": f"chatcmpl-ledger-{len(calls)}",
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": content},
                            "finish_reason": None,
                        }
                    ],
                }
                chunk_2 = {
                    "id": f"chatcmpl-ledger-{len(calls)}",
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": usage_obj,
                }
                data = (
                    f"data: {json.dumps(chunk_1, ensure_ascii=False)}\n\n"
                    f"data: {json.dumps(chunk_2, ensure_ascii=False)}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            resp_obj = {
                "id": f"chatcmpl-ledger-{len(calls)}",
                "object": "chat.completion",
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_obj,
            }
            data = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = _ThreadedHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", calls


def _build_compliant_chapter(
    ch: int,
    *,
    time_opening: str,
    anchor_keywords: Tuple[str, ...],
) -> str:
    kw_line = "、".join(anchor_keywords)
    venues = ("南桥石阶旁", "古玩巷东口", "旧仓房青砖墙下")
    venue = venues[(ch - 1) % len(venues)]
    paras: List[str] = [
        f"{time_opening}，许青川在{venue}摆正折叠方桌，核对{kw_line}留下的物证。",
        f"第{ch}章摊前灯火亮起，三名街坊按次序扫码付清卦金，一共入账一百五十元。",
        f"“第{ch}号线索讲求物证闭环，谁想糊弄过去都行不通。”许青川神色沉静。",
        f"宋海潮翻开黑色硬壳记录本，沿{venue}核查第{ch}章卡口录像与涉案人足迹。",
    ]
    for step in range(1, 26):
        code = ch * 100 + step
        if step % 4 == 1:
            paras.append(
                f"核对到第{step}条记录时，许青川对照编号{code}的旧物纹路，指出对方三日前便暗中调换封条，"
                f"顺带把{anchor_keywords[0]}对应的货单批号逐行标注清楚。"
            )
        elif step % 4 == 2:
            paras.append(
                f"“编号{code}跟我有什么关系，你别乱扣帽子。”钱万顺眉头紧皱，脚步往后挪了半寸。"
            )
        elif step % 4 == 3:
            paras.append(
                f"围观人群纷纷议论，宋海潮当场调出编号{code}的过磅回执与出入库台账，"
                f"连同{kw_line}几项物证一一比对，彻底拆穿了对方编造的行踪。"
            )
        else:
            paras.append(
                f"沿着{venue}外侧石沟再查一步，办案人员起获第{code}号证物袋，"
                f"袋内残片与旧码头货单批次完全吻合，为本卷案情扣上最后一道实锤。"
            )
    paras.append(f"收尾时，第{ch}章全部证物封存归档，巷口微风里亮起通往下一站的路灯。")
    return "\n\n".join(paras)


def _create_minimal_repair_workspace(root: Path) -> Tuple[Path, Path, Dict[int, str]]:
    proj_dir = root / "proj"
    out_dir = root / "out"
    chapters_dir = out_dir / "chapters"
    snapshots_dir = out_dir / "snapshots"
    audit_dir = out_dir / "audit"
    for d in (proj_dir, chapters_dir, snapshots_dir, audit_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_bp = yaml.safe_load(BLUEPRINT_FIXTURE.read_text(encoding="utf-8"))
    spans = [(1, 3), (4, 6), (7, 9), (10, 12), (13, 15), (16, 18)]
    for vol, (start, end) in zip(raw_bp["volumes"], spans):
        vol["chapter_start"] = start
        vol["chapter_end"] = end
    raw_bp["target_total_chars"] = 18 * 2200
    bp_path = proj_dir / "blueprint.yaml"
    bp_path.write_text(yaml.safe_dump(raw_bp, allow_unicode=True, sort_keys=False), encoding="utf-8")
    bp = load_blueprint(bp_path)

    (proj_dir / "project.yaml").write_text(
        yaml.safe_dump(
            {
                "project_id": "ledger_test_book",
                "title": "南桥用量账本测试录",
                "genre": "都市脑洞",
                "synopsis": "离线验证用量账本共享与原子合并。",
                "default_pov_character": "mc",
                "contract_track": "serial_20k",
                "panel_policy": "forbid",
                "max_rewrite_retries": 0,
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (proj_dir / "characters.yaml").write_text(
        yaml.safe_dump(
            {
                "characters": [
                    {
                        "id": m.id,
                        "name": m.name,
                        "role": m.role,
                        "personality": "沉稳克制",
                        "speech_style": m.voice_card.speech_patterns,
                    }
                    for m in bp.cast
                ]
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (proj_dir / "assets.yaml").write_text(
        yaml.safe_dump(
            {
                "assets": [
                    {
                        "id": "scale",
                        "name": "因果秤",
                        "location": "南桥夜市摊位木盒",
                        "holder": "许青川",
                        "condition": "完好",
                        "physical_details": "旧铜小秤",
                    }
                ],
                "initial_balances": {"cash": 5000.0, "followers": 1000.0},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (proj_dir / "foreshadows.yaml").write_text(
        yaml.safe_dump(
            {
                "foreshadows": [
                    {
                        "id": "fs_scale_origin",
                        "title": "因果秤砝码缺口",
                        "plant_chapter": 1,
                        "due_chapter": 12,
                        "plant_instruction": "点出旧铜砝码",
                        "payoff_instruction": "省城旧宅揭示真相",
                        "plant_keywords": ["铜砝码"],
                        "payoff_keywords": ["公证封条"],
                        "cross_volume": True,
                    },
                    {
                        "id": "fs_fake_jade_seal",
                        "title": "假玉器行同模印章",
                        "plant_chapter": 2,
                        "due_chapter": 9,
                        "plant_instruction": "发现同模印章",
                        "payoff_instruction": "冷库航运账本核对",
                        "plant_keywords": ["同模印章"],
                        "payoff_keywords": ["航运登记簿"],
                        "cross_volume": True,
                    },
                ]
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (proj_dir / "style_profiles.yaml").write_text(
        yaml.safe_dump(
            {
                "style_profiles": [
                    {
                        "id": "default_style",
                        "name": "白描快节奏",
                        "granularity_notes": "短句推进",
                        "sample_text": "夜色刚沉，灯串亮起。",
                    }
                ]
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    loc_times = {
        1: "傍晚六点，南桥夜市东口",
        2: "次日傍晚，古玩巷旧货行",
        3: "当晚九点，旧仓房地下夹层",
    }
    scenes_payload = [
        {
            "chapter": ch,
            "scene_id": f"v1_ch{ch:04d}",
            "internal_title": f"第{ch}章夜市追查",
            "public_title": f"第{ch}章 夜市断案",
            "pov_character": "mc",
            "active_characters": ["mc", "detective_ally", "vol1_boss"],
            "active_assets": ["scale"],
            "style_profile_ids": ["default_style"],
            "location_time": loc_times[ch],
            "events": [f"第{ch}章推进核心断案线索"],
            "stop_condition": "止于钩子",
            "cliffhanger_hook": f"第{ch}章结尾抛出新物证线索",
            "segment_comment_cue": f"第{ch}章物证反杀",
            "location_id": f"loc_{ch}",
            "calendar_days_elapsed": 1,
            "volume": 1,
            "ledger_mutations": [{"ledger_key": "cash", "delta": 150, "reason": f"第{ch}章三卦卦金"}],
        }
        for ch in (1, 2, 3)
    ]
    (proj_dir / "outline.yaml").write_text(
        yaml.safe_dump({"scenes": scenes_payload}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    project = load_project(proj_dir)

    texts: Dict[int, str] = {
        1: _build_compliant_chapter(
            1,
            time_opening="傍晚六点，晚霞斜照南桥夜市",
            anchor_keywords=("铜砝码", "算卦", "因果秤", "观气", "夜市"),
        ),
        2: _build_compliant_chapter(
            2,
            time_opening="次日傍晚，暮色落满古玩巷口",
            anchor_keywords=("同模印章", "算卦", "观气", "夜市"),
        ),
        3: _build_compliant_chapter(
            3,
            time_opening="当晚九点，夜色笼罩旧仓房夹层",
            anchor_keywords=("算卦", "通缉", "直播", "因果秤"),
        ),
    }

    ws = WorldStateManager(project)
    ws.save_snapshot(snapshots_dir / "chapter_0000_initial.json")
    for sc in project.scenes:
        body = texts[sc.chapter]
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        (chapters_dir / f"chapter_{sc.chapter:04d}.txt").write_text(body, encoding="utf-8")
        meta = {
            "chapter": sc.chapter,
            "public_title": sc.public_title,
            "body": body,
            "sha256": digest,
            "model": CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH],
            "writer_model": CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH],
        }
        (chapters_dir / f"chapter_{sc.chapter:04d}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ws.advance_after_chapter(sc, body)
        ws.save_snapshot(snapshots_dir / f"chapter_{sc.chapter:04d}_after.json")
    seed_offline_fact_snapshots(project, snapshots_dir, {sc.chapter: texts[sc.chapter] for sc in project.scenes})

    return proj_dir, out_dir, texts


def _wb_flags(base_url: str, api_key: str = "sk-ledger-test") -> List[str]:
    return [
        "--base-url",
        base_url,
        "--api-key",
        api_key,
        "--workbuddy-hy4-flash",
        CATALOG_MODELS[WORKBUDDY_SLOT_HY4_FLASH],
        "--workbuddy-hy4",
        CATALOG_MODELS[WORKBUDDY_SLOT_HY4],
        "--workbuddy-deepseek-v4-1-flash",
        CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH],
        "--workbuddy-mimo-v2-6-pro",
        CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO],
    ]


class TestUsageLedgerSharingAndAtomicity(unittest.TestCase):
    @with_offline_facts
    def test_cmd_repair_shares_single_ledger_between_writer_and_critic_without_overwrite(self) -> None:
        """Reproduces the exact bug: writer and critic in `_cmd_repair` must both persist in
        `audit/repair_usage_ledger.json` without critic overwriting writer's usage."""
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, texts = _create_minimal_repair_workspace(Path(tmp))
            repaired_ch2 = texts[2] + "\n\n收尾补证：许青川把同模印章拓片夹进证物册。"
            call_counts = {"writer": 0, "critic": 0}

            def _handler(body: Dict[str, Any]) -> Tuple[str, str, int, int]:
                model = str(body.get("model") or "")
                messages = body.get("messages") or []
                sys_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
                if model == CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH]:
                    call_counts["writer"] += 1
                    return model, repaired_ch2, 310, 220

                self.assertEqual(model, CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO])
                call_counts["critic"] += 1
                if "VH_01_NO_ROUTINE_REPEAT" in sys_msg:
                    payload = {
                        "verdict": "PASS",
                        "checks": [
                            {
                                "id": cid,
                                "status": "PASS",
                                "chapters": [],
                                "evidence": f"{cid} 达标。",
                                "repair_hint": "",
                            }
                            for cid in VOLUME_HEALTH_CHECK_IDS
                        ],
                        "summary": "全卷达标。",
                    }
                    return model, json.dumps(payload, ensure_ascii=False), 170, 80
                if "逐章账本-正文一致性" in sys_msg:
                    return model, json.dumps(
                        {"verdict": "PASS", "issues": [], "summary": "账实一致。"},
                        ensure_ascii=False,
                    ), 170, 80
                return model, json.dumps(
                    {"verdict": "PASS", "issues": [], "problems": [], "summary": "通过。"},
                    ensure_ascii=False,
                ), 170, 80

            server, base_url, _calls = _start_loopback_cpa_server(_handler)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli.main(
                        [
                            "repair",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--chapters",
                            "2",
                            "--recheck-arc",
                            "2",
                            "--recheck-volume",
                            "--json",
                            *_wb_flags(base_url),
                        ]
                    )
                self.assertEqual(rc, 0, buf.getvalue())
                self.assertGreaterEqual(call_counts["writer"], 1)
                self.assertGreaterEqual(call_counts["critic"], 1)

                ledger_path = out_dir / "audit" / "repair_usage_ledger.json"
                self.assertTrue(ledger_path.is_file(), f"Missing {ledger_path}")
                data = json.loads(ledger_path.read_text(encoding="utf-8"))
                daily = data["daily"]
                self.assertEqual(len(daily), 1)
                bucket = next(iter(daily.values()))

                by_role = bucket["by_role"]
                self.assertIn("writer", by_role, f"writer usage was overwritten! bucket={bucket}")
                self.assertIn("critic", by_role, f"critic usage missing! bucket={bucket}")
                self.assertEqual(by_role["writer"]["request_count"], call_counts["writer"])
                self.assertEqual(by_role["critic"]["request_count"], call_counts["critic"])
                self.assertEqual(
                    bucket["request_count"],
                    call_counts["writer"] + call_counts["critic"],
                )
                self.assertEqual(
                    by_role["writer"]["input_tokens"],
                    call_counts["writer"] * 310,
                )
                self.assertEqual(
                    by_role["writer"]["output_tokens"],
                    call_counts["writer"] * 220,
                )
                self.assertEqual(
                    by_role["critic"]["input_tokens"],
                    call_counts["critic"] * 170,
                )
                self.assertEqual(
                    by_role["critic"]["output_tokens"],
                    call_counts["critic"] * 80,
                )
                self.assertEqual(
                    bucket["input_tokens"],
                    call_counts["writer"] * 310 + call_counts["critic"] * 170,
                )
                self.assertEqual(
                    bucket["output_tokens"],
                    call_counts["writer"] * 220 + call_counts["critic"] * 80,
                )
                self.assertIn(2, bucket["chapters"])
            finally:
                server.shutdown()
                server.server_close()

    def test_cmd_repair_passes_identical_ledger_instance_to_writer_and_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _texts = _create_minimal_repair_workspace(Path(tmp))
            captured: Dict[str, Any] = {}

            def _fake_repair_chapters(**kwargs: Any) -> Dict[str, Any]:
                captured["writer_provider"] = kwargs["writer_provider"]
                captured["judge"] = kwargs["judge"]
                return {
                    "mode": "rewrite",
                    "repaired_chapters": [2],
                    "cascaded_chapters": [],
                    "sync": {
                        "replayed_chapters": [2],
                        "terminal_balances": {},
                        "invalidated_volumes": [1],
                    },
                    "backup": {"archive_dir": str(out_dir / "_archive")},
                }

            with mock.patch.object(cli, "repair_chapters", side_effect=_fake_repair_chapters):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli.main(
                        [
                            "repair",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--chapters",
                            "2",
                            "--json",
                            *_wb_flags("http://127.0.0.1:9999/v1"),
                        ]
                    )
            self.assertEqual(rc, 0, buf.getvalue())
            writer_ledger = captured["writer_provider"]._router.ledger
            judge_ledger = captured["judge"].provider._router.ledger
            self.assertIs(
                writer_ledger,
                judge_ledger,
                "writer_provider and judge_provider must share the exact same UsageBudgetLedger instance",
            )
            self.assertEqual(
                writer_ledger.state_path,
                (out_dir / "audit" / "repair_usage_ledger.json").resolve(),
            )

    def test_resolve_cli_judge_provider_reuses_injected_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            shared_ledger = UsageBudgetLedger(state_path=out_dir / "audit" / "custom_shared.json")
            args = argparse.Namespace(
                base_url="http://127.0.0.1:8317/v1",
                cpa_url=None,
                api_key="sk-test",
                model=None,
                judge_slot=None,
                provider="openai",
                daily_budget_limit=None,
                daily_chapter_limit=None,
                ledger_path=None,
                workbuddy_hy4_flash=CATALOG_MODELS[WORKBUDDY_SLOT_HY4_FLASH],
                workbuddy_hy4=CATALOG_MODELS[WORKBUDDY_SLOT_HY4],
                workbuddy_deepseek_v4_1_flash=CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH],
                workbuddy_mimo_v2_6_pro=CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO],
                workbuddy_rate_limit_backoff=None,
                workbuddy_model_cooldown_sec=None,
            )
            provider, model = cli._resolve_cli_judge_provider(
                args,
                out_dir,
                ledger_filename="ignored_when_shared.json",
                ledger=shared_ledger,
            )
            self.assertEqual(model, CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO])
            self.assertIs(provider._router.ledger, shared_ledger)  # type: ignore[attr-defined]

    @with_offline_facts
    def test_arc_check_volume_check_and_repair_accumulate_on_shared_ledger_path(self) -> None:
        """Running repair, arc-check, and volume-check against a shared --ledger-path must
        accumulate every role's calls cleanly without clobbering prior records."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_dir, out_dir, texts = _create_minimal_repair_workspace(root)
            shared_ledger_path = out_dir / "audit" / "shared_cli_usage_ledger.json"
            repaired_ch2 = texts[2] + "\n\n复核补录：账册编号核验完毕。"
            counts = {"writer": 0, "critic": 0}

            def _handler(body: Dict[str, Any]) -> Tuple[str, str, int, int]:
                model = str(body.get("model") or "")
                messages = body.get("messages") or []
                sys_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
                if model == CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH]:
                    counts["writer"] += 1
                    return model, repaired_ch2, 200, 150
                counts["critic"] += 1
                if "VH_01_NO_ROUTINE_REPEAT" in sys_msg:
                    payload = {
                        "verdict": "PASS",
                        "checks": [
                            {
                                "id": cid,
                                "status": "PASS",
                                "chapters": [],
                                "evidence": "ok",
                                "repair_hint": "",
                            }
                            for cid in VOLUME_HEALTH_CHECK_IDS
                        ],
                        "summary": "ok",
                    }
                    return model, json.dumps(payload, ensure_ascii=False), 100, 50
                return model, json.dumps(
                    {"verdict": "PASS", "issues": [], "problems": [], "summary": "ok"},
                    ensure_ascii=False,
                ), 100, 50

            server, base_url, _calls = _start_loopback_cpa_server(_handler)
            try:
                common = [
                    "--project",
                    str(proj_dir),
                    "--output",
                    str(out_dir),
                    "--ledger-path",
                    str(shared_ledger_path),
                    "--json",
                    *_wb_flags(base_url),
                ]
                for cmd in (
                    ["repair", "--chapters", "2", *common],
                    ["arc-check", "--chapters", "1-2", *common],
                    ["volume-check", "--volume", "1", *common],
                ):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = cli.main(cmd)
                    self.assertEqual(rc, 0, f"cmd={cmd} failed: {buf.getvalue()}")

                data = json.loads(shared_ledger_path.read_text(encoding="utf-8"))
                bucket = next(iter(data["daily"].values()))
                self.assertEqual(bucket["by_role"]["writer"]["request_count"], counts["writer"])
                self.assertEqual(bucket["by_role"]["critic"]["request_count"], counts["critic"])
                self.assertEqual(bucket["request_count"], counts["writer"] + counts["critic"])
                self.assertEqual(
                    bucket["input_tokens"],
                    counts["writer"] * 200 + counts["critic"] * 100,
                )
                self.assertEqual(
                    bucket["output_tokens"],
                    counts["writer"] * 150 + counts["critic"] * 50,
                )
            finally:
                server.shutdown()
                server.server_close()

    def test_separate_ledger_instances_merge_and_share_circuit_breakers(self) -> None:
        fixed_now = datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI_TZ)
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "audit" / "repair_usage_ledger.json"
            writer_ledger = UsageBudgetLedger(
                daily_budget_limit=0.10,
                daily_chapter_limit=1,
                state_path=ledger_path,
                now_fn=lambda: fixed_now,
            )
            critic_ledger = UsageBudgetLedger(
                daily_budget_limit=0.10,
                daily_chapter_limit=1,
                state_path=ledger_path,
                now_fn=lambda: fixed_now,
            )

            writer_ledger.record_usage(
                role="writer",
                model="wb/deepseek-v4.1-flash",
                input_tokens=1000,
                output_tokens=500,
                cost_usd=0.04,
                chapter=2,
            )
            critic_ledger.record_usage(
                role="critic",
                model="wb/mimo-v2.6-pro",
                input_tokens=800,
                output_tokens=200,
                cost_usd=0.03,
                chapter=2,
            )
            writer_ledger.record_usage(
                role="writer",
                model="wb/deepseek-v4.1-flash",
                input_tokens=600,
                output_tokens=300,
                cost_usd=0.05,
                chapter=2,
            )

            # Disk file and BOTH instances must agree on the merged total.
            disk_bucket = json.loads(ledger_path.read_text(encoding="utf-8"))["daily"]["2026-11-26"]
            for view in (disk_bucket, writer_ledger.get_summary("2026-11-26"), critic_ledger.get_summary("2026-11-26")):
                self.assertEqual(view["request_count"], 3)
                self.assertEqual(view["input_tokens"], 2400)
                self.assertEqual(view["output_tokens"], 1000)
                self.assertAlmostEqual(view["estimated_cost_usd"], 0.12, places=6)
                self.assertEqual(view["chapters"], [2])
                self.assertEqual(view["by_role"]["writer"]["request_count"], 2)
                self.assertEqual(view["by_role"]["critic"]["request_count"], 1)

            # critic_ledger must immediately observe the budget trip written by writer_ledger!
            with self.assertRaises(BudgetCircuitBreakerError):
                critic_ledger.check_can_proceed(chapter=2)

            # Separate chapter circuit-breaker check across two instances
            chap_path = Path(tmp) / "audit" / "chap_ledger.json"
            l1 = UsageBudgetLedger(daily_chapter_limit=1, state_path=chap_path, now_fn=lambda: fixed_now)
            l2 = UsageBudgetLedger(daily_chapter_limit=1, state_path=chap_path, now_fn=lambda: fixed_now)
            l1.record_chapter(5)
            l2.check_can_proceed(chapter=5)
            with self.assertRaises(BudgetCircuitBreakerError):
                l2.check_can_proceed(chapter=6)

    def test_concurrent_threads_and_subprocesses_atomic_merge_without_loss(self) -> None:
        fixed_now = datetime(2026, 11, 26, 16, 30, tzinfo=SHANGHAI_TZ)
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Multi-thread test across 4 distinct UsageBudgetLedger instances sharing one path
            mt_path = Path(tmp) / "mt_ledger.json"
            roles = ("writer", "critic", "planner", "polisher")
            per_role = 15
            errors: List[BaseException] = []
            barrier = threading.Barrier(len(roles))

            def _worker(role_name: str, ch_no: int) -> None:
                try:
                    inst = UsageBudgetLedger(state_path=mt_path, now_fn=lambda: fixed_now)
                    barrier.wait()
                    for _ in range(per_role):
                        inst.record_usage(
                            role=role_name,
                            model=f"model-{role_name}",
                            input_tokens=10,
                            output_tokens=5,
                            cost_usd=0.001,
                            chapter=ch_no,
                        )
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [
                threading.Thread(target=_worker, args=(role, idx + 1))
                for idx, role in enumerate(roles)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            self.assertEqual(errors, [], f"Concurrent thread errors: {errors}")

            mt_data = json.loads(mt_path.read_text(encoding="utf-8"))
            mt_bucket = mt_data["daily"]["2026-11-26"]
            self.assertEqual(mt_bucket["request_count"], len(roles) * per_role)
            self.assertEqual(mt_bucket["input_tokens"], len(roles) * per_role * 10)
            self.assertEqual(mt_bucket["output_tokens"], len(roles) * per_role * 5)
            self.assertEqual(mt_bucket["chapters"], [1, 2, 3, 4])
            for role in roles:
                self.assertEqual(mt_bucket["by_role"][role]["request_count"], per_role)
            leftover_tmps = list(Path(tmp).glob("*.tmp"))
            self.assertEqual(leftover_tmps, [], f"Leftover temp files found: {leftover_tmps}")

            # 2. Multi-process test across 2 separate Python processes writing simultaneously
            mp_path = Path(tmp) / "mp_ledger.json"
            worker_code = "\n".join(
                [
                    "import sys",
                    "from datetime import datetime",
                    f"sys.path.insert(0, {str(SRC_DIR)!r})",
                    "from xiaoshuo_bot.llm import UsageBudgetLedger",
                    "from xiaoshuo_bot.models import SHANGHAI_TZ",
                    "role, path, count, ch = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])",
                    "fixed = datetime(2026, 11, 26, 17, 0, tzinfo=SHANGHAI_TZ)",
                    "ledger = UsageBudgetLedger(state_path=path, now_fn=lambda: fixed)",
                    "for _ in range(count):",
                    "    ledger.record_usage(role=role, model=f'm-{role}', input_tokens=20, output_tokens=7, cost_usd=0.002, chapter=ch)",
                ]
            )
            p1 = subprocess.Popen(
                [sys.executable, "-c", worker_code, "writer", str(mp_path), "12", "1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", worker_code, "critic", str(mp_path), "12", "2"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            out1, err1 = p1.communicate(timeout=30)
            out2, err2 = p2.communicate(timeout=30)
            self.assertEqual(p1.returncode, 0, f"p1 failed: stdout={out1} stderr={err1}")
            self.assertEqual(p2.returncode, 0, f"p2 failed: stdout={out2} stderr={err2}")

            mp_data = json.loads(mp_path.read_text(encoding="utf-8"))
            mp_bucket = mp_data["daily"]["2026-11-26"]
            self.assertEqual(mp_bucket["request_count"], 24)
            self.assertEqual(mp_bucket["input_tokens"], 480)
            self.assertEqual(mp_bucket["output_tokens"], 168)
            self.assertEqual(mp_bucket["chapters"], [1, 2])
            self.assertEqual(mp_bucket["by_role"]["writer"]["request_count"], 12)
            self.assertEqual(mp_bucket["by_role"]["critic"]["request_count"], 12)

    def test_arc_check_and_volume_check_default_ledger_paths_record_critic_usage(self) -> None:
        """Default ledger paths for arc-check and volume-check must persist accurate critic usage."""
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _texts = _create_minimal_repair_workspace(Path(tmp))
            call_count = {"n": 0}

            def _handler(body: Dict[str, Any]) -> Tuple[str, str, int, int]:
                call_count["n"] += 1
                model = str(body.get("model") or "")
                messages = body.get("messages") or []
                sys_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
                if "VH_01_NO_ROUTINE_REPEAT" in sys_msg:
                    payload = {
                        "verdict": "PASS",
                        "checks": [
                            {
                                "id": cid,
                                "status": "PASS",
                                "chapters": [],
                                "evidence": "ok",
                                "repair_hint": "",
                            }
                            for cid in VOLUME_HEALTH_CHECK_IDS
                        ],
                        "summary": "ok",
                    }
                    return model, json.dumps(payload, ensure_ascii=False), 130, 60
                return model, json.dumps(
                    {"verdict": "PASS", "issues": [], "problems": [], "summary": "ok"},
                    ensure_ascii=False,
                ), 130, 60

            server, base_url, _calls = _start_loopback_cpa_server(_handler)
            try:
                common = [
                    "--project",
                    str(proj_dir),
                    "--output",
                    str(out_dir),
                    "--json",
                    *_wb_flags(base_url),
                ]
                buf_arc = io.StringIO()
                with contextlib.redirect_stdout(buf_arc):
                    rc_arc = cli.main(["arc-check", "--chapters", "1-2", *common])
                self.assertEqual(rc_arc, 0, buf_arc.getvalue())
                arc_calls = call_count["n"]
                self.assertGreaterEqual(arc_calls, 1)

                arc_ledger_path = out_dir / "audit" / "arc_check_usage_ledger.json"
                self.assertTrue(arc_ledger_path.is_file())
                arc_bucket = next(iter(json.loads(arc_ledger_path.read_text(encoding="utf-8"))["daily"].values()))
                self.assertEqual(arc_bucket["request_count"], arc_calls)
                self.assertEqual(arc_bucket["by_role"]["critic"]["request_count"], arc_calls)
                self.assertEqual(arc_bucket["input_tokens"], arc_calls * 130)
                self.assertEqual(arc_bucket["output_tokens"], arc_calls * 60)

                buf_vc = io.StringIO()
                with contextlib.redirect_stdout(buf_vc):
                    rc_vc = cli.main(["volume-check", "--volume", "1", *common])
                self.assertEqual(rc_vc, 0, buf_vc.getvalue())
                vc_calls = call_count["n"] - arc_calls
                self.assertGreaterEqual(vc_calls, 1)

                vc_ledger_path = out_dir / "audit" / "volume_check_usage_ledger.json"
                self.assertTrue(vc_ledger_path.is_file())
                vc_bucket = next(iter(json.loads(vc_ledger_path.read_text(encoding="utf-8"))["daily"].values()))
                self.assertEqual(vc_bucket["request_count"], vc_calls)
                self.assertEqual(vc_bucket["by_role"]["critic"]["request_count"], vc_calls)
                self.assertEqual(vc_bucket["input_tokens"], vc_calls * 130)
                self.assertEqual(vc_bucket["output_tokens"], vc_calls * 60)
            finally:
                server.shutdown()
                server.server_close()

    def test_corrupted_ledger_file_raises_instead_of_silent_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "corrupted_ledger.json"
            ledger = UsageBudgetLedger(state_path=bad_path)
            bad_path.write_text("{corrupted-json", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                ledger.record_usage(role="writer", model="m1", input_tokens=10, output_tokens=5)


if __name__ == "__main__":
    unittest.main()
