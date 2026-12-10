"""Full-stack offline E2E & unit tests for R7:
formal `xiaoshuo-bot repair`, `xiaoshuo-bot arc-check`, ledger-only calibration (--calibrate-ledger),
--sync-only rescan & full-chain snapshot replay with atomic memory-first protection,
default (N, N+1) continuity block (exit code 3) vs explicit --cascade-next (max depth 1..3),
pre-repair _archive backups, and loopback HTTP WorkBuddy CPA gateway full lifecycle.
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
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest

import yaml

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fact_stub import seed_offline_fact_snapshots, with_offline_facts  # noqa: E402
from xiaoshuo_bot import cli
from xiaoshuo_bot.blueprint import BookBlueprint, load_blueprint
from xiaoshuo_bot.engine import (
    ARC_REVIEW_PENDING_REPAIR_FILENAME,
    ArcReviewBrakeError,
    NovelGenerationEngine,
    assert_no_blocking_arc_review_pending_repair,
    load_arc_review_pending_repairs,
)
from xiaoshuo_bot.judge import PairwiseJudge
from xiaoshuo_bot.llm.base import LLMProvider, LLMRequest, LLMResponse
from xiaoshuo_bot.llm.workbuddy_policy import (
    WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH,
    WORKBUDDY_SLOT_HY4,
    WORKBUDDY_SLOT_HY4_FLASH,
    WORKBUDDY_SLOT_MIMO_V2_6_PRO,
)
from xiaoshuo_bot.loader import load_project
from xiaoshuo_bot.models import NovelProject, WorldStateSnapshot
from xiaoshuo_bot.repair import (
    HARD_MAX_CASCADE_DEPTH,
    REPAIR_EXIT_CONTINUITY_BLOCKED,
    RepairContinuityBlockedError,
    RepairGateError,
    RepairPatchValidationError,
    apply_outline_repair_patch,
    repair_chapters,
    sync_chapter_metadata_and_snapshots,
)
from xiaoshuo_bot.state import WorldStateManager
from xiaoshuo_bot.volume_health import (
    LOCK_STATE_LOCKED,
    LOCK_STATE_PASSED,
    VOLUME_HEALTH_CHECK_IDS,
    VolumeHealthLockError,
    assert_previous_volume_unlocked,
    load_volume_locks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BLUEPRINT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "blueprint_valid.yaml"

CATALOG_MODELS: Dict[str, str] = {
    WORKBUDDY_SLOT_HY4_FLASH: "wb/r7-hy4-flash",
    WORKBUDDY_SLOT_HY4: "wb/r7-hy4-manual",
    WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH: "wb/r7-deepseek-v41-flash",
    WORKBUDDY_SLOT_MIMO_V2_6_PRO: "wb/r7-mimo-v26-pro",
}


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_loopback_cpa_server(
    handler_fn: Callable[[Dict[str, Any]], Tuple[str, str]],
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
            model_name, content = handler_fn(body)
            if body.get("stream"):
                chunk_1 = {
                    "id": f"chatcmpl-r7-{len(calls)}",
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
                    "id": f"chatcmpl-r7-{len(calls)}",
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
                "id": f"chatcmpl-r7-{len(calls)}",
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
    lead_detail: str = "",
    tail_detail: str = "",
    include_cash: bool = True,
) -> str:
    kw_line = "、".join(anchor_keywords)
    venues = ("南桥石阶旁", "古玩巷东口", "旧仓房青砖墙下")
    venue = venues[(ch - 1) % len(venues)]
    cash_line = (
        f"第{ch}章摊前灯火亮起，三名街坊按次序扫码付清卦金，一共入账一百五十元。"
        if include_cash
        else f"第{ch}章摊前灯火亮起，许青川收拢折叠木凳，今夜未收任何卦金。"
    )
    paras: List[str] = [
        f"{time_opening}，许青川在{venue}摆正折叠方桌，核对{kw_line}留下的物证。{lead_detail}",
        cash_line,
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
    paras.append(
        tail_detail
        or f"收尾时，第{ch}章全部证物封存归档，巷口微风里亮起通往下一站的路灯。"
    )
    return "\n\n".join(paras)


def _create_r7_workspace(
    root: Path,
    *,
    ledger_mutations_by_ch: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    chapter_texts: Optional[Dict[int, str]] = None,
) -> Tuple[Path, Path, NovelProject, BookBlueprint, Dict[int, str]]:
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
                "project_id": "r7_repair_book",
                "title": "南桥返修闭环录",
                "genre": "都市脑洞",
                "synopsis": "全栈离线返修与门禁闭环测试书。",
                "default_pov_character": "mc",
                "contract_track": "serial_20k",
                "panel_policy": "forbid",
                "max_rewrite_retries": 1,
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

    default_muts: Dict[int, List[Dict[str, Any]]] = {
        1: [{"ledger_key": "cash", "delta": 150, "reason": "第1章三卦卦金"}],
        2: [{"ledger_key": "cash", "delta": 150, "reason": "第2章三卦卦金"}],
        3: [{"ledger_key": "cash", "delta": 150, "reason": "第3章三卦卦金"}],
    }
    if ledger_mutations_by_ch:
        default_muts.update(ledger_mutations_by_ch)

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
            tail_detail="第1章尾独特锚点：许青川把铜砝码压在账册右上角，抬头盯紧古玩巷铁门。",
        ),
        2: _build_compliant_chapter(
            2,
            time_opening="次日傍晚，暮色落满古玩巷口",
            anchor_keywords=("同模印章", "算卦", "观气", "夜市"),
            tail_detail="第2章旧稿尾：许青川记下暗格编号，转身赶往地下夹层。",
        ),
        3: _build_compliant_chapter(
            3,
            time_opening="当晚九点，夜色笼罩旧仓房夹层",
            anchor_keywords=("算卦", "通缉", "直播", "因果秤"),
            lead_detail="第3章旧稿头独特锚点：宋海潮举起手电照向夹层石砖，追问摊箱夹缝里的旧铜牌。",
        ),
    }
    if chapter_texts:
        texts.update(chapter_texts)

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

    return proj_dir, out_dir, project, bp, texts


class _StaticJudgeProvider(LLMProvider):
    def __init__(self, handler: Callable[[LLMRequest], Dict[str, Any]], *, model: str = "wb/r7-mimo-v26-pro") -> None:
        self._handler = handler
        self.model = model
        self.requests: List[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            request_id=request.request_id,
            content=json.dumps(self._handler(request), ensure_ascii=False),
            model=self.model,
            provider="fake_r7_judge",
        )


class TestR7RepairFlowAndFullStackE2E(unittest.TestCase):
    def test_apply_outline_repair_patch_rejects_missing_ledger_and_preserves_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r7_workspace(Path(tmp))
            outline_path = proj_dir / "outline.yaml"
            orig_bytes = outline_path.read_bytes()

            # 1. Changing events without declaring ledger_mutations/location_time/hooks MUST raise!
            with self.assertRaises(RepairPatchValidationError) as ctx1:
                apply_outline_repair_patch(
                    proj_dir,
                    {2: {"events": ["第2章改成查扣杂物筐假账"]}},
                    output_dir=out_dir,
                )
            self.assertIn("ledger_mutations", str(ctx1.exception))
            self.assertEqual(outline_path.read_bytes(), orig_bytes)

            # 2. Non-zero ledger_mutations missing reason MUST raise and leave outline untouched!
            with self.assertRaises(RepairPatchValidationError) as ctx2:
                apply_outline_repair_patch(
                    proj_dir,
                    {
                        2: {
                            "events": ["第2章改成查扣杂物筐假账"],
                            "ledger_mutations": [{"ledger_key": "cash", "delta": 300, "reason": ""}],
                            "location_time": "次日傍晚，古玩巷旧货行",
                            "cliffhanger_hook": "新钩子",
                            "segment_comment_cue": "新段评",
                            "stop_condition": "新停笔点",
                        }
                    },
                    output_dir=out_dir,
                )
            self.assertIn("reason", str(ctx2.exception))
            self.assertEqual(outline_path.read_bytes(), orig_bytes)

    def test_sync_metadata_and_snapshots_atomic_full_chain_and_rollback_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, project, bp, texts = _create_r7_workspace(Path(tmp))
            # Pre-populate volume_locks.json as UNLOCKED_PASSED to verify repair forces re-lock
            (out_dir / "audit" / "volume_locks.json").write_text(
                json.dumps(
                    {
                        "volumes": {
                            "1": {
                                "volume_index": 1,
                                "verdict": "PASS",
                                "lock_state": LOCK_STATE_PASSED,
                                "failed_checks": [],
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # A. Happy path: modify ch 1 on disk -> sync refreshes ch 1 meta + ch 1..3 snapshots + re-locks vol 1
            new_ch1 = texts[1] + "\n\n夜风穿过南桥石拱，账册边角微微卷起。"
            (out_dir / "chapters" / "chapter_0001.txt").write_text(new_ch1, encoding="utf-8")
            new_ch1_sha = hashlib.sha256(new_ch1.encode("utf-8")).hexdigest()

            info = sync_chapter_metadata_and_snapshots(
                project=project,
                output_dir=out_dir,
                repaired_chapters=[1],
                blueprint=bp,
            )
            self.assertTrue(info["hash_verified"])
            self.assertEqual(info["replayed_chapters"], [1, 2, 3])
            self.assertEqual(info["invalidated_volumes"], [1])

            meta1 = json.loads((out_dir / "chapters" / "chapter_0001.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta1["body"], new_ch1)
            self.assertEqual(meta1["sha256"], new_ch1_sha)
            for ch in (1, 2, 3):
                snap = json.loads((out_dir / "snapshots" / f"chapter_{ch:04d}_after.json").read_text(encoding="utf-8"))
                self.assertEqual(snap["chapter_hashes"]["1"], new_ch1_sha)
            locks = load_volume_locks(out_dir / "audit")
            self.assertEqual(locks["volumes"]["1"]["lock_state"], LOCK_STATE_LOCKED)
            self.assertIn("REPAIRED_RECHECK_REQUIRED", locks["volumes"]["1"]["failed_checks"])
            self.assertTrue(Path(info["archive_dir"]).is_dir())

            # B. Failure safety: break ch 2 required foreshadow keyword ("同模印章") so replay fails in memory!
            #    Verify disk snapshots 1..3 are 100% UNCHANGED byte-for-byte!
            snap_bytes_before = {
                ch: (out_dir / "snapshots" / f"chapter_{ch:04d}_after.json").read_bytes()
                for ch in (1, 2, 3)
            }
            broken_ch2 = texts[2].replace("同模印章", "普通旧木块")
            (out_dir / "chapters" / "chapter_0002.txt").write_text(broken_ch2, encoding="utf-8")
            with self.assertRaises(RepairGateError):
                sync_chapter_metadata_and_snapshots(
                    project=project,
                    output_dir=out_dir,
                    repaired_chapters=[1],
                    blueprint=bp,
                )
            for ch in (1, 2, 3):
                self.assertEqual(
                    (out_dir / "snapshots" / f"chapter_{ch:04d}_after.json").read_bytes(),
                    snap_bytes_before[ch],
                    f"Snapshot {ch} must NOT be overwritten when full-chain memory replay fails!",
                )

    def test_calibrate_ledger_only_mode_updates_outline_and_replays_without_rewriting_prose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Ch 2 has an empty follower account (+5000 followers with zero broadcast words in prose!)
            proj_dir, out_dir, _proj, _bp, texts = _create_r7_workspace(
                root,
                ledger_mutations_by_ch={
                    2: [
                        {"ledger_key": "cash", "delta": 150, "reason": "第2章三卦卦金"},
                        {"ledger_key": "followers", "delta": 5000, "reason": "虚挂涨粉"},
                    ]
                },
            )
            ch2_bytes_before = (out_dir / "chapters" / "chapter_0002.txt").read_bytes()
            patch_path = root / "calibrate_ch2.yaml"
            patch_path.write_text(
                yaml.safe_dump(
                    {
                        "chapters": {
                            2: {
                                "ledger_mutations": [
                                    {"ledger_key": "cash", "delta": 150, "reason": "第2章三卦卦金现结"}
                                ]
                            }
                        }
                    },
                    allow_unicode=True,
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

            def _cpa_handler(body: Dict[str, Any]) -> Tuple[str, str]:
                model = str(body.get("model") or "")
                self.assertEqual(model, CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO])
                return model, json.dumps(
                    {"verdict": "PASS", "issues": [], "summary": "第2章校准后账实一致。"},
                    ensure_ascii=False,
                )

            server, base_url, calls = _start_loopback_cpa_server(_cpa_handler)
            try:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    rc = cli.main(
                        [
                            "repair",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--patch-file",
                            str(patch_path),
                            "--calibrate-ledger",
                            "--base-url",
                            base_url,
                            "--api-key",
                            "sk-r7-cal",
                            "--workbuddy-hy4-flash",
                            CATALOG_MODELS[WORKBUDDY_SLOT_HY4_FLASH],
                            "--workbuddy-hy4",
                            CATALOG_MODELS[WORKBUDDY_SLOT_HY4],
                            "--workbuddy-deepseek-v4-1-flash",
                            CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH],
                            "--workbuddy-mimo-v2-6-pro",
                            CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO],
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 0, stdout.getvalue())
                res = json.loads(stdout.getvalue())
                self.assertEqual(res["mode"], "calibrate_ledger")
                # Prose file untouched byte-for-byte; 0 writer LLM calls!
                self.assertEqual((out_dir / "chapters" / "chapter_0002.txt").read_bytes(), ch2_bytes_before)
                self.assertEqual(len(calls), 1)  # Only 1 strong-judge ledger_alignment_review call!
                # Snapshots 2 and 3 replayed: followers back to initial 1000.0 (no phantom +5000)
                snap3 = json.loads((out_dir / "snapshots" / "chapter_0003_after.json").read_text(encoding="utf-8"))
                self.assertEqual(snap3["numeric_balances"]["followers"], 1000.0)
                self.assertEqual(snap3["numeric_balances"]["cash"], 5450.0)
                self.assertTrue(Path(res["backup"]["archive_dir"]).is_dir())
            finally:
                server.shutdown()
                server.server_close()

    def test_sync_only_rejects_dirty_prose_and_syncs_cleaned_prose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, texts = _create_r7_workspace(Path(tmp))
            # Dirty prose with corner quotes 「」 -> --sync-only MUST return exit code 2!
            (out_dir / "chapters" / "chapter_0002.txt").write_text(
                texts[2] + "\n\n桌角账本留着「脏标点」三字。", encoding="utf-8"
            )
            stdout_bad = io.StringIO()
            with contextlib.redirect_stdout(stdout_bad):
                rc_bad = cli.main(
                    [
                        "repair",
                        "--project",
                        str(proj_dir),
                        "--output",
                        str(out_dir),
                        "--chapters",
                        "2",
                        "--sync-only",
                        "--json",
                    ]
                )
            self.assertEqual(rc_bad, 2)
            self.assertTrue((out_dir / "audit" / "ch0002_repair_scan.json").is_file())

            # Clean the punctuation and re-run --sync-only -> exit 0, meta.body synced!
            cleaned = texts[2] + "\n\n桌角账本留着“干净标点”四字。"
            (out_dir / "chapters" / "chapter_0002.txt").write_text(cleaned, encoding="utf-8")
            stdout_ok = io.StringIO()
            with contextlib.redirect_stdout(stdout_ok):
                rc_ok = cli.main(
                    [
                        "repair",
                        "--project",
                        str(proj_dir),
                        "--output",
                        str(out_dir),
                        "--chapters",
                        "2",
                        "--sync-only",
                        "--json",
                    ]
                )
            self.assertEqual(rc_ok, 0, stdout_ok.getvalue())
            meta2 = json.loads((out_dir / "chapters" / "chapter_0002.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta2["body"], cleaned)
            self.assertEqual(meta2["sha256"], hashlib.sha256(cleaned.encode("utf-8")).hexdigest())

    def test_max_cascade_depth_hard_cap_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r7_workspace(Path(tmp))
            with self.assertRaises(ValueError):
                repair_chapters(
                    project_dir=proj_dir,
                    output_dir=out_dir,
                    chapters=[2],
                    sync_only=True,
                    max_cascade_depth=HARD_MAX_CASCADE_DEPTH + 1,
                )
            with self.assertRaises(ValueError):
                repair_chapters(
                    project_dir=proj_dir,
                    output_dir=out_dir,
                    chapters=[2],
                    sync_only=True,
                    max_cascade_depth=0,
                )

    def test_arc_check_cli_fail_locks_and_pass_clears_pending_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir, out_dir, _proj, _bp, _texts = _create_r7_workspace(Path(tmp))
            state = {"verdict": "FAIL"}

            def _handler(body: Dict[str, Any]) -> Tuple[str, str]:
                model = str(body.get("model") or "")
                if state["verdict"] == "FAIL":
                    payload = {
                        "verdict": "FAIL",
                        "problems": [
                            {"type": "同质化", "chapters": [1, 2], "evidence": "前两章结构接近。"}
                        ],
                        "summary": "第1-2章需返修。",
                    }
                else:
                    payload = {"verdict": "PASS", "problems": [], "summary": "第1-2章复检达标。"}
                return model, json.dumps(payload, ensure_ascii=False)

            server, base_url, _calls = _start_loopback_cpa_server(_handler)
            try:
                # 1. arc-check FAIL -> exit 2 + writes arc_review_pending_repair.json
                out_fail = io.StringIO()
                with contextlib.redirect_stdout(out_fail):
                    rc_fail = cli.main(
                        [
                            "arc-check",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--chapters",
                            "1-2",
                            "--base-url",
                            base_url,
                            "--api-key",
                            "sk-r7-arc",
                            "--model",
                            CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO],
                            "--json",
                        ]
                    )
                self.assertEqual(rc_fail, 2)
                pending = load_arc_review_pending_repairs(out_dir / "audit")
                self.assertIn("2", pending["pending"])
                with self.assertRaises(ArcReviewBrakeError):
                    assert_no_blocking_arc_review_pending_repair(out_dir / "audit", 3)

                # 2. arc-check PASS -> exit 0 + clears pending repair lock!
                state["verdict"] = "PASS"
                out_pass = io.StringIO()
                with contextlib.redirect_stdout(out_pass):
                    rc_pass = cli.main(
                        [
                            "arc-check",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--chapters",
                            "1-2",
                            "--base-url",
                            base_url,
                            "--api-key",
                            "sk-r7-arc",
                            "--model",
                            CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO],
                            "--json",
                        ]
                    )
                self.assertEqual(rc_pass, 0)
                self.assertEqual(load_arc_review_pending_repairs(out_dir / "audit")["pending"], {})
                assert_no_blocking_arc_review_pending_repair(out_dir / "audit", 3)
            finally:
                server.shutdown()
                server.server_close()

    @with_offline_facts
    def test_full_stack_offline_e2e_lock_repair_conflict_block_cascade_arc_unlock_volume_unlock(self) -> None:
        """Full loopback CPA gateway E2E:
        arc FAIL brake + lock -> resume blocked 0 tokens -> repair ch2 default blocks on (2,3) conflict (exit 3)
        -> repair ch2 with --cascade-next rewrites ch2+ch3 & syncs full hash chain -> arc-check PASS unlocks
        -> volume-check PASS unlocks Vol 1 for Vol 2!
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_dir, out_dir, project, bp, _texts = _create_r7_workspace(root)
            audit_dir = out_dir / "audit"

            repaired_ch2_text = _build_compliant_chapter(
                2,
                time_opening="次日傍晚，暮色落满古玩巷口",
                anchor_keywords=("同模印章", "算卦", "观气", "夜市"),
                lead_detail="承接第1章铜砝码与古玩巷铁门线索，许青川在杂物筐起获同模印章。",
                tail_detail="第2章新稿尾：杂物筐血衣假账已当场封存，宋海潮通知连夜前往地下夹层核验。",
            )
            repaired_ch3_text = _build_compliant_chapter(
                3,
                time_opening="当晚九点，夜色笼罩旧仓房夹层",
                anchor_keywords=("算卦", "通缉", "直播", "因果秤"),
                lead_detail="承接第2章杂物筐血衣假账封存线索，宋海潮举起手电照向夹层石砖核验同批账册。",
                tail_detail="第3章新稿尾：钱万顺落网归档，省城旧宅新线索拉开第二卷序幕。",
            )

            writer_prompts_seen: List[str] = []
            e2e_state = {"arc_pass": False}

            def _cpa_gateway(body: Dict[str, Any]) -> Tuple[str, str]:
                model = str(body.get("model") or "")
                # Strict invariant: manual-only Hy4 MUST NEVER be called automatically!
                self.assertNotEqual(model, CATALOG_MODELS[WORKBUDDY_SLOT_HY4])

                messages = body.get("messages") or []
                sys_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
                user_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")

                # 1. Writer calls (DeepSeek-V4.1-Flash)
                if model == CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH]:
                    writer_prompts_seen.append(user_msg)
                    if "下游联动消除 2->3" in user_msg:
                        return model, repaired_ch3_text
                    if "杂物筐起获同模印章" in user_msg or "v1_ch0002" in user_msg:
                        return model, repaired_ch2_text
                    return model, repaired_ch3_text

                # 2. All judge calls MUST route to strong cross-family MiMo!
                self.assertEqual(model, CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO])

                # 2a. Volume health review
                if "VH_01_NO_ROUTINE_REPEAT" in sys_msg:
                    payload = {
                        "verdict": "PASS",
                        "checks": [
                            {
                                "id": cid,
                                "status": "PASS",
                                "chapters": [],
                                "evidence": f"{cid} 返修后全卷达标。",
                                "repair_hint": "",
                            }
                            for cid in VOLUME_HEALTH_CHECK_IDS
                        ],
                        "summary": "返修并联动收口后，第 1 卷全量门禁与六项体检全部通过。",
                    }
                    return model, json.dumps(payload, ensure_ascii=False)

                # 2b. Ledger alignment review
                if "逐章账本-正文一致性" in sys_msg:
                    return model, json.dumps(
                        {"verdict": "PASS", "issues": [], "summary": "账实一致。"},
                        ensure_ascii=False,
                    )

                # 2c. Continuity review
                if "相邻章边界切片" in user_msg:
                    # Simulate realistic Ch23->Ch24 prop retcon: repaired ch2 ("杂物筐血衣假账")
                    # clashes with un-repaired ch3 ("摊箱夹缝里的旧铜牌")!
                    if "第 2 章 -> 第 3 章" in user_msg and "摊箱夹缝里的旧铜牌" in user_msg:
                        return model, json.dumps(
                            {
                                "verdict": "FAIL",
                                "issues": [
                                    {
                                        "prev_chapter": 2,
                                        "next_chapter": 3,
                                        "dimension": "props",
                                        "severity": "P0",
                                        "evidence": "第2章已改为杂物筐血衣假账，第3章开头仍追问摊箱夹缝旧铜牌导致道具吃书。",
                                        "repair_hint": "联动重写第3章开头承接杂物筐血衣假账线索。",
                                    }
                                ],
                                "summary": "第2->3章核心道具吃书。",
                            },
                            ensure_ascii=False,
                        )
                    return model, json.dumps(
                        {"verdict": "PASS", "issues": [], "summary": "相邻章衔接严密无断层。"},
                        ensure_ascii=False,
                    )

                # 2d. Stage arc review
                if e2e_state["arc_pass"]:
                    return model, json.dumps(
                        {"verdict": "PASS", "problems": [], "summary": "返修后阶段审通过。"},
                        ensure_ascii=False,
                    )
                return model, json.dumps(
                    {
                        "verdict": "FAIL",
                        "problems": [
                            {"type": "同质化", "chapters": [2], "evidence": "第2章冲突需要返修重构。"}
                        ],
                        "summary": "第2章未过阶段审，需返修。",
                    },
                    ensure_ascii=False,
                )

            server, base_url, calls = _start_loopback_cpa_server(_cpa_gateway)
            wb_flags = [
                "--base-url",
                base_url,
                "--api-key",
                "sk-r7-e2e-loopback",
                "--workbuddy-hy4-flash",
                CATALOG_MODELS[WORKBUDDY_SLOT_HY4_FLASH],
                "--workbuddy-hy4",
                CATALOG_MODELS[WORKBUDDY_SLOT_HY4],
                "--workbuddy-deepseek-v4-1-flash",
                CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH],
                "--workbuddy-mimo-v2-6-pro",
                CATALOG_MODELS[WORKBUDDY_SLOT_MIMO_V2_6_PRO],
            ]

            try:
                # Step 1: arc-check FAIL at ch 1-2 -> creates persistent pending repair lock!
                buf1 = io.StringIO()
                with contextlib.redirect_stdout(buf1):
                    rc_arc_fail = cli.main(
                        ["arc-check", "--project", str(proj_dir), "--output", str(out_dir), "--chapters", "1-2", *wb_flags]
                    )
                self.assertEqual(rc_arc_fail, 2)
                self.assertTrue((audit_dir / ARC_REVIEW_PENDING_REPAIR_FILENAME).is_file())

                # Step 2: Engine resume=True attempting to advance to ch 3 MUST be blocked with 0 LLM calls!
                calls_before_resume = len(calls)
                dummy_writer = _StaticJudgeProvider(lambda _r: {}, model=CATALOG_MODELS[WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH])
                engine_blocked = NovelGenerationEngine(project, dummy_writer, out_dir, blueprint=bp)
                with self.assertRaises(ArcReviewBrakeError):
                    engine_blocked.run(target_chapters=[3], resume=True)
                self.assertEqual(len(calls), calls_before_resume)
                self.assertEqual(len(dummy_writer.requests), 0)

                # Step 3: Repair ch 2 WITHOUT --cascade-next -> cleans outline, injects N-1 tail & N+1 head,
                # detects (2, 3) prop retcon conflict, writes conflict report, exits with code 3, preserves snapshots!
                patch_file = root / "patch_ch2.yaml"
                patch_file.write_text(
                    yaml.safe_dump(
                        {
                            "chapters": {
                                2: {
                                    "events": ["第2章改写为在杂物筐起获同模印章与血衣假账"],
                                    "ledger_mutations": [
                                        {"ledger_key": "cash", "delta": 150, "reason": "第2章三卦卦金现结"}
                                    ],
                                    "location_time": "次日傍晚，古玩巷旧货行",
                                    "cliffhanger_hook": "杂物筐血衣假账引向地下夹层",
                                    "segment_comment_cue": "杂物筐血衣反杀",
                                    "stop_condition": "止于宋海潮通知前往地下夹层",
                                }
                            }
                        },
                        allow_unicode=True,
                        sort_keys=False,
                    ),
                    encoding="utf-8",
                )
                snaps_before_block = {
                    ch: (out_dir / "snapshots" / f"chapter_{ch:04d}_after.json").read_bytes()
                    for ch in (1, 2, 3)
                }

                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    rc_blocked = cli.main(
                        [
                            "repair",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--chapters",
                            "2",
                            "--patch-file",
                            str(patch_file),
                            "--json",
                            *wb_flags,
                        ]
                    )
                self.assertEqual(rc_blocked, REPAIR_EXIT_CONTINUITY_BLOCKED, buf3.getvalue())
                blocked_json = json.loads(buf3.getvalue())
                self.assertEqual(blocked_json["status"], "CONTINUITY_BLOCKED")
                self.assertTrue(Path(blocked_json["conflict_report_file"]).is_file())
                # Verify bidirectional hard constraints (Ch 1 tail + Ch 3 head) reached writer prompt!
                self.assertTrue(writer_prompts_seen)
                self.assertIn("第1章尾独特锚点", writer_prompts_seen[0])
                self.assertIn("第3章旧稿头独特锚点", writer_prompts_seen[0])
                # Verify original snapshots were NOT overwritten on blocked conflict!
                for ch in (1, 2, 3):
                    self.assertEqual(
                        (out_dir / "snapshots" / f"chapter_{ch:04d}_after.json").read_bytes(),
                        snaps_before_block[ch],
                    )

                # Step 4: Re-run repair WITH --cascade-next --max-cascade-depth 1 -> rewrites ch2 + cascades ch3,
                # passes (1,2) & (2,3) continuity, syncs meta & ch1..3 snapshots, invalidates vol 1 lock!
                buf4 = io.StringIO()
                with contextlib.redirect_stdout(buf4):
                    rc_cascaded = cli.main(
                        [
                            "repair",
                            "--project",
                            str(proj_dir),
                            "--output",
                            str(out_dir),
                            "--chapters",
                            "2",
                            "--cascade-next",
                            "--max-cascade-depth",
                            "1",
                            "--json",
                            *wb_flags,
                        ]
                    )
                self.assertEqual(rc_cascaded, 0, buf4.getvalue())
                casc_json = json.loads(buf4.getvalue())
                self.assertEqual(casc_json["repaired_chapters"], [2, 3])
                self.assertEqual(casc_json["cascaded_chapters"], [3])
                self.assertTrue(casc_json["sync"]["hash_verified"])
                self.assertEqual(casc_json["sync"]["invalidated_volumes"], [1])
                self.assertTrue(Path(casc_json["backup"]["archive_dir"]).is_dir())
                # Volume 1 MUST remain locked until full volume-check passes!
                with self.assertRaises(VolumeHealthLockError):
                    assert_previous_volume_unlocked(audit_dir, 2)
                # Pending arc lock MUST still exist until arc-check PASS clears it!
                self.assertIn("2", load_arc_review_pending_repairs(audit_dir)["pending"])

                # Step 5: arc-check PASS clears stage pending repair lock!
                e2e_state["arc_pass"] = True
                buf5 = io.StringIO()
                with contextlib.redirect_stdout(buf5):
                    rc_arc_pass = cli.main(
                        ["arc-check", "--project", str(proj_dir), "--output", str(out_dir), "--chapters", "1-2", "--json", *wb_flags]
                    )
                self.assertEqual(rc_arc_pass, 0, buf5.getvalue())
                self.assertEqual(load_arc_review_pending_repairs(audit_dir)["pending"], {})

                # Step 6: Full volume-check PASS unlocks Volume 1 and allows entering Volume 2!
                buf6 = io.StringIO()
                with contextlib.redirect_stdout(buf6):
                    rc_vc = cli.main(
                        ["volume-check", "--project", str(proj_dir), "--output", str(out_dir), "--volume", "1", "--json", *wb_flags]
                    )
                self.assertEqual(rc_vc, 0, buf6.getvalue())
                vc_json = json.loads(buf6.getvalue())
                self.assertEqual(vc_json["verdict"], "PASS")
                self.assertEqual(vc_json["lock_state"], LOCK_STATE_PASSED)
                self.assertTrue(vc_json["chapter_gate_passed"])
                self.assertTrue(vc_json["continuity_passed"])
                assert_previous_volume_unlocked(audit_dir, 2)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
