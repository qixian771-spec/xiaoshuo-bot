"""Offline unit & CLI integration tests for R5:
full-volume per-chapter gate rescan (AITicChecker + compliance + text hygiene + disk/hash integrity),
ledger-vs-prose audit feeding VH_06, adjacent-chapter continuity audit,
chunked strong-judge semantic audits, --fail-fast 0-token lock-only short-circuit,
and anti-tamper lock enforcement.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
from pathlib import Path
import socketserver
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unittest

import yaml

from xiaoshuo_bot import cli
from xiaoshuo_bot.blueprint import BookBlueprint, load_blueprint
from xiaoshuo_bot.cli import execute_volume_check
from xiaoshuo_bot.judge import PairwiseJudge
from xiaoshuo_bot.llm.base import LLMProvider, LLMRequest, LLMResponse
from xiaoshuo_bot.loader import load_project
from xiaoshuo_bot.models import LedgerMutation, NovelProject
from xiaoshuo_bot.state import WorldStateManager
from xiaoshuo_bot.volume_health import (
    LOCK_STATE_LOCKED,
    LOCK_STATE_PASSED,
    VOLUME_HEALTH_CHECK_IDS,
    VolumeHealthLockError,
    assert_previous_volume_unlocked,
    load_volume_locks,
    run_volume_health_check,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BLUEPRINT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "blueprint_valid.yaml"


def _pass_vh_payload() -> Dict[str, Any]:
    return {
        "verdict": "PASS",
        "checks": [
            {
                "id": cid,
                "status": "PASS",
                "chapters": [],
                "evidence": f"{cid} 语义复核达标。",
                "repair_hint": "",
            }
            for cid in VOLUME_HEALTH_CHECK_IDS
        ],
        "summary": "强模型六项语义体检全部通过。",
    }


def _fail_vh_payload(fail_id: str = "VH_05_THREE_ACT_AND_HOOK") -> Dict[str, Any]:
    checks = []
    for cid in VOLUME_HEALTH_CHECK_IDS:
        if cid == fail_id:
            checks.append(
                {
                    "id": cid,
                    "status": "FAIL",
                    "chapters": [3],
                    "evidence": "卷末钩子收口乏力。",
                    "repair_hint": "重写第3章结尾补强下一卷钩子。",
                }
            )
        else:
            checks.append(
                {
                    "id": cid,
                    "status": "PASS",
                    "chapters": [],
                    "evidence": f"{cid} 达标。",
                    "repair_hint": "",
                }
            )
    return {"verdict": "FAIL", "checks": checks, "summary": f"{fail_id} 未通过。"}


class _RoutingJudgeProvider(LLMProvider):
    """Fake strong judge routing volume_health / ledger_alignment / continuity calls."""

    def __init__(
        self,
        *,
        vh_payload: Optional[Dict[str, Any]] = None,
        ledger_payload: Optional[Dict[str, Any]] = None,
        continuity_payload: Optional[Dict[str, Any]] = None,
        model: str = "wb/mimo-v2.6-pro",
    ) -> None:
        self.vh_payload = vh_payload or _pass_vh_payload()
        self.ledger_payload = ledger_payload or {
            "verdict": "PASS",
            "issues": [],
            "summary": "账实一致。",
        }
        self.continuity_payload = continuity_payload or {
            "verdict": "PASS",
            "issues": [],
            "summary": "相邻章衔接顺畅。",
        }
        self.model = model
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        task = str((request.metadata or {}).get("judge_task") or "")
        if task == "ledger_alignment_review":
            payload = self.ledger_payload
        elif task == "continuity_review":
            payload = self.continuity_payload
        else:
            payload = self.vh_payload
        return LLMResponse(
            request_id=request.request_id,
            content=json.dumps(payload, ensure_ascii=False),
            model=self.model,
            provider="fake_r5_judge",
        )


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_loopback_judge_server(
    handler_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Tuple[_ThreadedHTTPServer, str, List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            calls.append(body)
            reply = handler_fn(body)
            content = json.dumps(reply, ensure_ascii=False)
            model_name = body.get("model", "wb/mimo-v2.6-pro")
            if body.get("stream"):
                chunk_1 = {
                    "id": f"chatcmpl-r5-{len(calls)}",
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
                    "id": f"chatcmpl-r5-{len(calls)}",
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 90, "total_tokens": 210},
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
                "id": f"chatcmpl-r5-{len(calls)}",
                "object": "chat.completion",
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 90, "total_tokens": 210},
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
    extra_sentence: str = "",
) -> str:
    kw_line = "、".join(anchor_keywords)
    venues = ("南桥石阶旁", "古玩巷东口", "旧仓房青砖墙下")
    venue = venues[(ch - 1) % len(venues)]
    paras: List[str] = [
        f"{time_opening}，许青川在{venue}摆正折叠方桌，逐一核对{kw_line}留下的现场物证。",
        f"第{ch}章摊前灯火照亮泛黄账页，三名街坊按次序扫码付清卦金，一共入账一百五十元。",
        f"“第{ch}号线索讲求物证闭环，空口白话在这里站不住脚。”许青川神色沉静。",
        f"宋海潮翻开黑色硬壳记录本，沿{venue}核查第{ch}章卡口录像与涉案人足迹。",
    ]
    if extra_sentence:
        paras.append(extra_sentence)
    for step in range(1, 26):
        code = ch * 100 + step
        if step % 4 == 1:
            paras.append(
                f"核对到第{step}条记录时，许青川对照编号{code}的旧物纹路，指出对方三日前便在暗中调换封条，"
                f"顺带将{anchor_keywords[0]}对应的货单批号逐行标注清楚。"
            )
        elif step % 4 == 2:
            paras.append(
                f"“编号{code}跟我有什么关系，你别瞎扣帽子。”钱万顺眉头紧皱，脚步往后挪了半寸。"
            )
        elif step % 4 == 3:
            paras.append(
                f"围观人群纷纷议论，宋海潮当场调出编号{code}的过磅回执与转账清单，"
                f"连同{kw_line}几项物证一一比对，彻底拆穿了对方编造的不在场证明。"
            )
        else:
            paras.append(
                f"沿着{venue}外侧石沟再查一步，办案人员起获第{code}号证物袋，"
                f"袋内残片与旧码头货单批次完全吻合，为本卷案情扣上最后一道实锤。"
            )
    paras.append(f"收尾时，第{ch}章全部证物封存归档，巷口微风里亮起通往下一站的路灯。")
    return "\n\n".join(paras)


def _create_r5_fixture_workspace(
    root: Path,
    *,
    chapter_overrides: Optional[Dict[int, str]] = None,
    extra_ledger_mutations: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    location_time_overrides: Optional[Dict[int, str]] = None,
) -> Tuple[Path, Path, NovelProject, BookBlueprint, Dict[int, str]]:
    """Build a complete compliant 3-chapter Vol 1 workspace on disk with matching meta + snapshots."""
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
                "project_id": "r5_gate_book",
                "title": "南桥全门禁测试录",
                "genre": "都市脑洞",
                "synopsis": "测试卷末全量门禁加固。",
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

    default_loc_times = {
        1: "傍晚六点，南桥夜市东口",
        2: "次日傍晚，古玩巷旧货行",
        3: "当晚九点，旧仓房地下夹层",
    }
    if location_time_overrides:
        default_loc_times.update(location_time_overrides)

    default_muts: Dict[int, List[Dict[str, Any]]] = {
        1: [{"ledger_key": "cash", "delta": 150, "reason": "摊前收三卦"}],
        2: [{"ledger_key": "cash", "delta": 150, "reason": "摊前收三卦"}],
        3: [{"ledger_key": "cash", "delta": 150, "reason": "摊前收三卦"}],
    }
    if extra_ledger_mutations:
        default_muts.update(extra_ledger_mutations)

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
            "location_time": default_loc_times[ch],
            "events": [f"第{ch}章推进核心断案线索"],
            "stop_condition": "止于钩子",
            "location_id": f"loc_{ch}",
            "calendar_days_elapsed": 1,
            "volume": 1,
            "ledger_mutations": default_muts[ch],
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
            anchor_keywords=("同模印章", "直播", "观气", "夜市"),
        ),
        3: _build_compliant_chapter(
            3,
            time_opening="当晚九点，夜色笼罩旧仓房夹层",
            anchor_keywords=("算卦", "通缉", "直播", "因果秤"),
        ),
    }
    if chapter_overrides:
        texts.update(chapter_overrides)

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
            "model": "wb/deepseek-v4.1-flash",
            "writer_model": "wb/deepseek-v4.1-flash",
        }
        (chapters_dir / f"chapter_{sc.chapter:04d}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ws.advance_after_chapter(sc, body)
        ws.save_snapshot(snapshots_dir / f"chapter_{sc.chapter:04d}_after.json")

    return proj_dir, out_dir, project, bp, texts


def _sync_disk_meta_and_snapshot(out_dir: Path, chapter: int, new_text: str, *, end_chapter: int = 3) -> None:
    """Sync chapter txt, meta.json, and all snapshots >= chapter so only the intended prose defect fires."""
    digest = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
    (out_dir / "chapters" / f"chapter_{chapter:04d}.txt").write_text(new_text, encoding="utf-8")
    meta_path = out_dir / "chapters" / f"chapter_{chapter:04d}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["body"] = new_text
    meta["sha256"] = digest
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for ch in range(chapter, end_chapter + 1):
        snap_path = out_dir / "snapshots" / f"chapter_{ch:04d}_after.json"
        if snap_path.is_file():
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            snap["chapter_hashes"][str(chapter)] = digest
            snap_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")


class TestR5VolumeCheckFullGate(unittest.TestCase):
    def test_clean_volume_passes_full_gate_via_cli_and_unlocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(Path(tmp))
            server, base_url, calls = _start_loopback_judge_server(lambda _req: _pass_vh_payload())
            try:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    rc = cli.main(
                        [
                            "volume-check",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--volume",
                            "1",
                            "--base-url",
                            base_url,
                            "--api-key",
                            "sk-r5-test",
                            "--model",
                            "wb/mimo-v2.6-pro",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0, stdout.getvalue())
                self.assertEqual(len(calls), 1)
                rep = json.loads(stdout.getvalue())
                self.assertEqual(rep["verdict"], "PASS")
                self.assertEqual(rep["lock_state"], LOCK_STATE_PASSED)
                self.assertTrue(rep["chapter_gate_passed"])
                self.assertTrue(rep["continuity_passed"])
                self.assertEqual(len(rep["chapter_gate_audit"]), 3)
                self.assertTrue(all(a["passed"] for a in rep["chapter_gate_audit"]))
                assert_previous_volume_unlocked(out_dir / "audit", 2)
            finally:
                server.shutdown()
                server.server_close()

    def test_single_chapter_injections_all_block_and_lock_even_when_judge_passes(self) -> None:
        scenarios = [
            (
                "tic_001",
                "钱万顺听到这话顿时一愣，手里的纸袋险些滑落。",
                True,
                "CH_STATIC_GATE",
                "TIC_001",
            ),
            (
                "safe_police_officer",
                "门口走来两名值班警员核验通行证。",
                True,
                "CH_COMPLIANCE_GATE",
                "ORG_LAW_ENFORCEMENT",
            ),
            (
                "hyg_corner_quote",
                "桌角账册上留着「旧货封存」四个字。",
                True,
                "CH_HYGIENE_GATE",
                "HYG_CORNER_QUOTE",
            ),
            (
                "hyg_ascii_punct",
                "许青川反问一句，这笔旧账你认不认?",
                True,
                "CH_HYGIENE_GATE",
                "HYG_ASCII_PUNCT",
            ),
        ]

        for label, injected_line, sync_hash, expected_check_id, expected_rule_token in scenarios:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                proj_dir, out_dir, _proj, _bp, texts = _create_r5_fixture_workspace(Path(tmp))
                mutated = texts[2] + f"\n\n{injected_line}"
                if sync_hash:
                    _sync_disk_meta_and_snapshot(out_dir, 2, mutated)

                server, base_url, calls = _start_loopback_judge_server(lambda _req: _pass_vh_payload())
                try:
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout):
                        rc = cli.main(
                            [
                                "volume-check",
                                "--project",
                                str(proj_dir),
                                "--output",
                                str(out_dir),
                                "--volume",
                                "1",
                                "--base-url",
                                base_url,
                                "--api-key",
                                "sk-r5-test",
                                "--model",
                                "wb/mimo-v2.6-pro",
                                "--json",
                            ]
                        )
                    self.assertEqual(rc, 2, f"{label}: expected exit code 2")
                    self.assertEqual(len(calls), 1)
                    rep = json.loads(stdout.getvalue())
                    self.assertEqual(rep["verdict"], "FAIL")
                    self.assertEqual(rep["lock_state"], LOCK_STATE_LOCKED)
                    self.assertFalse(rep["chapter_gate_passed"])
                    action_ids = [a["check_id"] for a in rep["repair_actions"]]
                    self.assertIn(expected_check_id, action_ids)
                    matching_action = [a for a in rep["repair_actions"] if a["check_id"] == expected_check_id][0]
                    self.assertIn(2, matching_action["chapters"])
                    self.assertIn(expected_rule_token, matching_action["evidence"])
                    locks = load_volume_locks(out_dir / "audit")
                    self.assertEqual(locks["volumes"]["1"]["lock_state"], LOCK_STATE_LOCKED)
                    self.assertIn(expected_check_id, locks["volumes"]["1"]["failed_checks"])
                    with self.assertRaises(VolumeHealthLockError):
                        assert_previous_volume_unlocked(out_dir / "audit", 2)
                finally:
                    server.shutdown()
                    server.server_close()

    def test_meta_body_drift_and_snapshot_hash_drift_both_block_with_ch_hash_integrity(self) -> None:
        # Case A: disk chapter edited without updating meta.json (meta.body + meta.sha256 + snapshot drift)
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, texts = _create_r5_fixture_workspace(Path(tmp))
            (out_dir / "chapters" / "chapter_0002.txt").write_text(
                texts[2] + "\n\n巷尾微风吹过青石阶。", encoding="utf-8"
            )
            judge = PairwiseJudge(
                _RoutingJudgeProvider(),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(project_dir=proj_dir, output_dir=out_dir, volume=1, judge=judge)
            self.assertEqual(rep.verdict, "FAIL")
            self.assertEqual(rep.lock_state, LOCK_STATE_LOCKED)
            self.assertFalse(rep.chapter_gate_passed)
            hash_actions = [a for a in rep.repair_actions if a["check_id"] == "CH_HASH_INTEGRITY"]
            self.assertEqual(len(hash_actions), 1)
            self.assertIn(2, hash_actions[0]["chapters"])
            self.assertIn("chapter_0002.meta.json 的 body", hash_actions[0]["evidence"])

        # Case B: disk + meta.json synced, but end-of-volume snapshot chapter_hashes still stale
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, texts = _create_r5_fixture_workspace(Path(tmp))
            new_ch2 = texts[2] + "\n\n巷尾微风吹过青石阶，旧灯影微微晃动。"
            digest = hashlib.sha256(new_ch2.encode("utf-8")).hexdigest()
            (out_dir / "chapters" / "chapter_0002.txt").write_text(new_ch2, encoding="utf-8")
            meta_path = out_dir / "chapters" / "chapter_0002.meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["body"] = new_ch2
            meta["sha256"] = digest
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            judge = PairwiseJudge(
                _RoutingJudgeProvider(),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(project_dir=proj_dir, output_dir=out_dir, volume=1, judge=judge)
            self.assertEqual(rep.verdict, "FAIL")
            self.assertFalse(rep.chapter_gate_passed)
            hash_actions = [a for a in rep.repair_actions if a["check_id"] == "CH_HASH_INTEGRITY"]
            self.assertEqual(len(hash_actions), 1)
            self.assertIn("chapter_hashes[2]", hash_actions[0]["evidence"])

    def test_empty_follower_ledger_blocks_vh06_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Ch 1 has no broadcast/livestream words, yet declares followers +5000!
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(
                Path(tmp),
                extra_ledger_mutations={
                    1: [
                        {"ledger_key": "cash", "delta": 150, "reason": "三卦"},
                        {"ledger_key": "followers", "delta": 5000, "reason": "空账测试"},
                    ],
                },
            )
            judge = PairwiseJudge(
                _RoutingJudgeProvider(),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(project_dir=proj_dir, output_dir=out_dir, volume=1, judge=judge)
            self.assertEqual(rep.verdict, "FAIL")
            self.assertEqual(rep.lock_state, LOCK_STATE_LOCKED)
            vh6 = [c for c in rep.checks if c.id == "VH_06_LEDGER_AND_DEBT_MATH"][0]
            self.assertFalse(vh6.deterministic_passed)
            self.assertIn(1, vh6.chapters)
            self.assertIn("LEDGER_FOLLOWER_EVENT_ABSENT", vh6.evidence)
            self.assertFalse(rep.ledger_audit["deterministic_passed"])

    def test_deterministic_continuity_time_conflict_locks_volume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Ch 2 outline says morning ("次日清晨七点"), but prose opening says deep night ("子时后半夜").
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(
                Path(tmp),
                location_time_overrides={2: "次日清晨七点，古玩巷早市"},
                chapter_overrides={
                    2: _build_compliant_chapter(
                        2,
                        time_opening="子时后半夜，夜色正浓，路灯下古玩巷空无一人",
                        anchor_keywords=("同模印章", "直播", "观气", "夜市"),
                    )
                },
            )
            judge = PairwiseJudge(
                _RoutingJudgeProvider(),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(project_dir=proj_dir, output_dir=out_dir, volume=1, judge=judge)
            self.assertEqual(rep.verdict, "FAIL")
            self.assertEqual(rep.lock_state, LOCK_STATE_LOCKED)
            self.assertFalse(rep.continuity_passed)
            cont_actions = [a for a in rep.repair_actions if a["check_id"] == "CONT_ADJACENT_GAP"]
            self.assertEqual(len(cont_actions), 1)
            self.assertIn("CONT_DET_TIME_CONFLICT", cont_actions[0]["evidence"])
            with self.assertRaises(VolumeHealthLockError) as ctx:
                assert_previous_volume_unlocked(out_dir / "audit", 2)
            self.assertIn("CONT_ADJACENT_GAP", ctx.exception.failed_checks)

    def test_detailed_chunked_ledger_and_continuity_semantic_audits(self) -> None:
        # 1. Detailed ledger_alignment_review FAIL merges into VH_06 and locks volume
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(Path(tmp))
            prov = _RoutingJudgeProvider(
                ledger_payload={
                    "verdict": "FAIL",
                    "issues": [
                        {
                            "chapter": 2,
                            "ledger_key": "cash",
                            "evidence": "第2章正文实际为净支出，不应入账150元。",
                            "repair_hint": "校准第2章 cash ledger_mutations 为负值或重写收款桥段。",
                        }
                    ],
                    "summary": "第2章存在现金方向倒挂。",
                }
            )
            judge = PairwiseJudge(
                prov,
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(
                project_dir=proj_dir,
                output_dir=out_dir,
                volume=1,
                judge=judge,
                enable_detailed_ledger_audit=True,
                enable_detailed_continuity_audit=True,
            )
            self.assertEqual(len(prov.requests), 3)  # volume_health + ledger_alignment + continuity
            self.assertEqual(rep.verdict, "FAIL")
            self.assertEqual(rep.lock_state, LOCK_STATE_LOCKED)
            vh6 = [c for c in rep.checks if c.id == "VH_06_LEDGER_AND_DEBT_MATH"][0]
            self.assertFalse(vh6.semantic_passed)
            self.assertIn(2, vh6.chapters)
            self.assertIn("净支出", vh6.evidence + vh6.repair_hint)

        # 2. Detailed continuity_review P0 FAIL sets continuity_passed=False and locks volume
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(Path(tmp))
            prov = _RoutingJudgeProvider(
                continuity_payload={
                    "verdict": "FAIL",
                    "issues": [
                        {
                            "prev_chapter": 1,
                            "next_chapter": 2,
                            "dimension": "props",
                            "severity": "P0",
                            "evidence": "第1章尾关键铜牌已交出，第2章开头又凭空出现在桌面。",
                            "repair_hint": "返修第2章开头删去铜牌瞬移描写。",
                        }
                    ],
                    "summary": "第1->2章核心道具吃书。",
                }
            )
            judge = PairwiseJudge(
                prov,
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(
                project_dir=proj_dir,
                output_dir=out_dir,
                volume=1,
                judge=judge,
                enable_detailed_ledger_audit=True,
                enable_detailed_continuity_audit=True,
            )
            self.assertEqual(rep.verdict, "FAIL")
            self.assertEqual(rep.lock_state, LOCK_STATE_LOCKED)
            self.assertFalse(rep.continuity_passed)
            self.assertFalse(rep.continuity_audit["semantic_passed"])
            self.assertTrue(any(a["check_id"] == "CONT_ADJACENT_GAP" for a in rep.repair_actions))

    def test_fail_fast_zero_token_lock_on_det_fail_but_runs_judge_when_det_clean(self) -> None:
        # Case A: deterministic gate fails (injected 警员) -> --fail-fast locks with 0 LLM requests!
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, texts = _create_r5_fixture_workspace(Path(tmp))
            _sync_disk_meta_and_snapshot(out_dir, 1, texts[1] + "\n\n两名警员快步走进巷口。")
            server, base_url, calls = _start_loopback_judge_server(lambda _req: _pass_vh_payload())
            try:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    rc = cli.main(
                        [
                            "volume-check",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--volume",
                            "1",
                            "--base-url",
                            base_url,
                            "--api-key",
                            "sk-r5-ff",
                            "--model",
                            "wb/mimo-v2.6-pro",
                            "--fail-fast",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 2)
                self.assertEqual(len(calls), 0, "--fail-fast must spend 0 LLM calls when deterministic gates fail")
                rep = json.loads(stdout.getvalue())
                self.assertEqual(rep["verdict"], "FAIL")
                self.assertEqual(rep["lock_state"], LOCK_STATE_LOCKED)
                self.assertFalse(rep["chapter_gate_passed"])
                with self.assertRaises(VolumeHealthLockError):
                    assert_previous_volume_unlocked(out_dir / "audit", 2)
            finally:
                server.shutdown()
                server.server_close()

        # Case B: deterministic gates ALL pass -> --fail-fast MUST STILL run strong judge (never skip to pass!)
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(Path(tmp))
            server, base_url, calls = _start_loopback_judge_server(lambda _req: _fail_vh_payload())
            try:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    rc = cli.main(
                        [
                            "volume-check",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--volume",
                            "1",
                            "--base-url",
                            base_url,
                            "--api-key",
                            "sk-r5-ff",
                            "--model",
                            "wb/mimo-v2.6-pro",
                            "--fail-fast",
                        ]
                    )
                self.assertEqual(rc, 2)
                self.assertEqual(len(calls), 1, "--fail-fast must NEVER skip strong judge when deterministic gates pass")
                table_out = stdout.getvalue()
                self.assertIn("CH_GATE_FULL_SCAN", table_out)
                self.assertIn("LEDGER_AUDIT", table_out)
                self.assertIn("CONT_ADJACENT_GAP", table_out)
            finally:
                server.shutdown()
                server.server_close()

    def test_assert_previous_volume_unlocked_rejects_tampered_gate_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r5_fixture_workspace(Path(tmp))
            judge = PairwiseJudge(
                _RoutingJudgeProvider(),
                judge_model="wb/mimo-v2.6-pro",
                writer_model="wb/deepseek-v4.1-flash",
            )
            rep = execute_volume_check(project_dir=proj_dir, output_dir=out_dir, volume=1, judge=judge)
            self.assertEqual(rep.verdict, "PASS")
            assert_previous_volume_unlocked(out_dir / "audit", 2)

            report_path = Path(rep.report_file)
            orig = json.loads(report_path.read_text(encoding="utf-8"))

            # Tamper chapter_gate_passed -> False while leaving verdict=PASS
            tampered_ch = dict(orig, chapter_gate_passed=False)
            report_path.write_text(json.dumps(tampered_ch, ensure_ascii=False, indent=2), encoding="utf-8")
            with self.assertRaises(VolumeHealthLockError) as ctx_ch:
                assert_previous_volume_unlocked(out_dir / "audit", 2)
            self.assertIn("CH_GATE_FAILED", ctx_ch.exception.failed_checks)

            # Tamper continuity_passed -> False while leaving verdict=PASS
            tampered_cont = dict(orig, continuity_passed=False)
            report_path.write_text(json.dumps(tampered_cont, ensure_ascii=False, indent=2), encoding="utf-8")
            with self.assertRaises(VolumeHealthLockError) as ctx_cont:
                assert_previous_volume_unlocked(out_dir / "audit", 2)
            self.assertIn("CONT_ADJACENT_GAP", ctx_cont.exception.failed_checks)


if __name__ == "__main__":
    unittest.main()
