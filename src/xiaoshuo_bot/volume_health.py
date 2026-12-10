"""End-of-volume 6-point hard health check and volume lock state machine.

Combines deterministic L1/state/blueprint hard checks with cross-model strong-judge semantic
review (``PairwiseJudge.volume_health_review``) and atomically persists both per-volume health
reports (``audit/volume_health_vXXXX.json``) and the lock registry (``audit/volume_locks.json``).
"""

from __future__ import annotations

from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .checker import AITicChecker
from .continuity import (
    AdjacentChapterSlice,
    extract_adjacent_slice,
    run_deterministic_continuity_check,
)
from .judge import PairwiseJudge, VALID_VOLUME_HEALTH_CHECK_IDS
from .ledger_audit import extract_chapter_ledger_manifest
from .models import SHANGHAI_TZ, WorldStateSnapshot, resolve_chapter_path
from .quality_rules import RuleHit, run_l1_checks
from .sanitizers import scan_compliance, scan_text_hygiene


VOLUME_HEALTH_CHECK_IDS: Tuple[str, ...] = VALID_VOLUME_HEALTH_CHECK_IDS

DETAILED_AUDIT_CHAPTER_THRESHOLD: int = 20
LEDGER_AUDIT_BATCH_SIZE: int = 10
CONTINUITY_AUDIT_BATCH_SIZE: int = 8

VOLUME_HEALTH_CHECK_TITLES: Dict[str, str] = {
    "VH_01_NO_ROUTINE_REPEAT": "无套路重复与同质化",
    "VH_02_FORESHADOW_AND_REWARD": "伏笔闭环与阶段回报",
    "VH_03_CHARACTER_AND_ARC": "人物弧光与退场边界",
    "VH_04_CORE_FLAVOR_QUOTA": "核心卖点风味与配额",
    "VH_05_THREE_ACT_AND_HOOK": "三幕结构与卷末钩子",
    "VH_06_LEDGER_AND_DEBT_MATH": "数值账本与代价逻辑",
}

LOCK_STATE_PASSED: str = "UNLOCKED_PASSED"
LOCK_STATE_LOCKED: str = "LOCKED_NEEDS_REPAIR"

_VALID_VERDICTS = frozenset({"PASS", "FAIL"})
_VALID_LOCK_STATES = frozenset({LOCK_STATE_PASSED, LOCK_STATE_LOCKED})
_VOLUME_LOCKS_FILENAME = "volume_locks.json"


class VolumeHealthLockError(RuntimeError):
    """Raised when advancing into a volume whose preceding volume is not unlocked and passed."""

    def __init__(
        self,
        message: str,
        *,
        volume_index: int,
        failed_checks: Optional[Sequence[str]] = None,
        lock_file: str | Path = "",
        report_file: str | Path = "",
        repair_actions: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        super().__init__(message)
        self.volume_index: int = int(volume_index)
        self.failed_checks: List[str] = [str(item) for item in (failed_checks or [])]
        self.lock_file: str = str(lock_file)
        self.report_file: str = str(report_file)
        self.repair_actions: List[Dict[str, Any]] = [
            dict(action) for action in (repair_actions or [])
        ]


@dataclass
class VolumeHealthCheckItem:
    """Single merged (deterministic + semantic) check result within a volume health report."""

    id: str
    title: str
    status: str  # "PASS" | "FAIL"
    deterministic_passed: bool
    semantic_passed: bool
    chapters: List[int]
    evidence: str
    repair_hint: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VolumeHealthReport:
    """Complete end-of-volume 6-point health report persisted to ``volume_health_vXXXX.json``."""

    volume_index: int
    volume_title: str
    chapter_start: int
    chapter_end: int
    verdict: str  # "PASS" | "FAIL"
    lock_state: str  # LOCK_STATE_PASSED | LOCK_STATE_LOCKED
    checks: List[VolumeHealthCheckItem]
    repair_actions: List[Dict[str, Any]]
    summary: str
    judge_model: str
    writer_model: str
    report_file: str
    lock_file: str
    recorded_at: str
    chapter_gate_passed: bool = True
    chapter_gate_audit: List[Dict[str, Any]] = field(default_factory=list)
    ledger_audit: Dict[str, Any] = field(default_factory=dict)
    continuity_passed: bool = True
    continuity_audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "volume_index": self.volume_index,
            "volume_title": self.volume_title,
            "chapter_start": self.chapter_start,
            "chapter_end": self.chapter_end,
            "verdict": self.verdict,
            "lock_state": self.lock_state,
            "checks": [item.to_dict() for item in self.checks],
            "repair_actions": [dict(a) for a in self.repair_actions],
            "summary": self.summary,
            "judge_model": self.judge_model,
            "writer_model": self.writer_model,
            "report_file": self.report_file,
            "lock_file": self.lock_file,
            "recorded_at": self.recorded_at,
            "chapter_gate_passed": bool(self.chapter_gate_passed),
            "chapter_gate_audit": [dict(a) for a in self.chapter_gate_audit],
            "ledger_audit": dict(self.ledger_audit),
            "continuity_passed": bool(self.continuity_passed),
            "continuity_audit": dict(self.continuity_audit),
        }


def _now_shanghai_iso() -> str:
    return datetime.now(SHANGHAI_TZ).isoformat()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _fmt_number(val: float) -> str:
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.4f}".rstrip("0").rstrip(".")


def _validate_audit_dir(audit_dir: str | Path) -> Path:
    if audit_dir is None:
        raise ValueError("audit_dir must not be None.")
    if isinstance(audit_dir, str) and not audit_dir.strip():
        raise ValueError("audit_dir must be a non-empty path.")
    return Path(audit_dir)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    # Round-trip sanity check before touching disk.
    json.loads(serialized)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
            tmp_path = fh.name
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _volume_report_filename(volume_index: int) -> str:
    if not _is_strict_int(volume_index) or volume_index < 1:
        raise ValueError(f"volume_index must be an int >= 1, got {volume_index!r}.")
    return f"volume_health_v{volume_index:04d}.json"


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, MappingABC):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_mapping(obj: Any, *, label: str) -> Dict[str, Any]:
    if isinstance(obj, MappingABC):
        return dict(obj)
    to_dict_fn = getattr(obj, "to_dict", None)
    if callable(to_dict_fn):
        res = to_dict_fn()
        if isinstance(res, MappingABC):
            return dict(res)
    raise ValueError(f"{label} must be a Mapping or expose to_dict(), got {type(obj).__name__}.")


def _validate_chapters_pairs(
    chapters: Sequence[Tuple[int, str]],
    *,
    param_name: str,
    allow_empty: bool = False,
) -> List[Tuple[int, str]]:
    if (
        chapters is None
        or isinstance(chapters, (str, bytes, bytearray))
        or not isinstance(chapters, SequenceABC)
    ):
        raise ValueError(f"{param_name} must be a sequence of (chapter_num, text) pairs.")
    if not allow_empty and len(chapters) == 0:
        raise ValueError(f"{param_name} must not be empty.")

    seen: set[int] = set()
    normalized: List[Tuple[int, str]] = []
    for idx, item in enumerate(chapters):
        if (
            isinstance(item, (str, bytes, bytearray))
            or not isinstance(item, SequenceABC)
            or len(item) != 2
        ):
            raise ValueError(
                f"{param_name}[{idx}] must be a (chapter_num, text) pair, got {item!r}."
            )
        ch_num, text = item[0], item[1]
        if not _is_strict_int(ch_num) or ch_num < 1:
            raise ValueError(
                f"{param_name}[{idx}] chapter_num must be an int >= 1, got {ch_num!r}."
            )
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"{param_name}[{idx}] text must be a non-empty string."
            )
        if ch_num in seen:
            raise ValueError(f"Duplicate chapter number {ch_num} in {param_name}.")
        seen.add(ch_num)
        normalized.append((int(ch_num), text))
    normalized.sort(key=lambda pair: pair[0])
    return normalized


def _normalize_world_state_snapshot(snapshot: Any) -> Dict[str, Any]:
    if isinstance(snapshot, WorldStateSnapshot):
        data = snapshot.to_dict()
    elif isinstance(snapshot, MappingABC):
        data = dict(snapshot)
    else:
        raise ValueError(
            "world_state_snapshot must be a Mapping or WorldStateSnapshot, "
            f"got {type(snapshot).__name__}."
        )
    if "foreshadows" not in data or not isinstance(data["foreshadows"], MappingABC):
        raise ValueError("world_state_snapshot must contain a 'foreshadows' mapping.")
    if "numeric_balances" not in data or not isinstance(data["numeric_balances"], MappingABC):
        raise ValueError("world_state_snapshot must contain a 'numeric_balances' mapping.")
    return data


def _extract_volume_card(volume_spec: Any, *, label: str) -> Dict[str, Any]:
    if volume_spec is None:
        raise ValueError(f"{label} must not be None.")
    card = _to_mapping(volume_spec, label=label)
    # Safely enrich with U1 optional fields if present on the object and not already serialized.
    for opt_str in ("antagonist_motive", "new_gameplay", "mainline_step"):
        if opt_str not in card:
            val = getattr(volume_spec, opt_str, None)
            if isinstance(val, str) and val.strip():
                card[opt_str] = val
    for opt_int in ("daily_case_quota", "fugitive_case_quota"):
        if opt_int not in card:
            val = getattr(volume_spec, opt_int, None)
            if val is not None:
                card[opt_int] = val
    if "forbidden_from_prev_volume" not in card:
        val = getattr(volume_spec, "forbidden_from_prev_volume", None)
        if val:
            card["forbidden_from_prev_volume"] = list(val)
    return card


def _extract_cast_card(member: Any) -> Dict[str, Any]:
    card = _to_mapping(member, label="cast_member")
    for opt_str in ("independent_goal", "flaw_or_setback"):
        if opt_str not in card:
            val = getattr(member, opt_str, None)
            if isinstance(val, str) and val.strip():
                card[opt_str] = val
    if "stage_arcs" not in card:
        val = getattr(member, "stage_arcs", None)
        if val:
            card["stage_arcs"] = list(val)
    return card


def _collect_volume_cap_locks(
    snap: Mapping[str, Any],
    project: Any,
    *,
    volume_index: int,
) -> List[Dict[str, Any]]:
    """Merge volume_cap_locks from world_state_snapshot (authoritative runtime) and project."""
    merged: Dict[Tuple[int, str], Dict[str, Any]] = {}

    def _ingest(source: Any, *, source_name: str) -> None:
        if source is None:
            return
        if isinstance(source, MappingABC):
            items = list(source.values())
        elif isinstance(source, SequenceABC) and not isinstance(source, (str, bytes, bytearray)):
            items = list(source)
        else:
            raise ValueError(
                f"{source_name} must be a mapping or sequence of volume cap locks, "
                f"got {type(source).__name__}."
            )
        for idx, item in enumerate(items):
            ledger_key = _field(item, "ledger_key")
            vol = _field(item, "volume")
            max_val = _field(item, "max_value")
            unlocked = _field(item, "unlocked", False)
            unit = _field(item, "unit", "")
            if not isinstance(ledger_key, str) or not ledger_key.strip():
                raise ValueError(
                    f"{source_name}[{idx}].ledger_key must be a non-empty string, got {ledger_key!r}."
                )
            if not _is_strict_int(vol) or vol < 1:
                raise ValueError(
                    f"{source_name}[{idx}].volume must be an int >= 1, got {vol!r}."
                )
            if not _is_finite_number(max_val):
                raise ValueError(
                    f"{source_name}[{idx}].max_value must be a finite number, got {max_val!r}."
                )
            if not isinstance(unlocked, bool):
                raise ValueError(
                    f"{source_name}[{idx}].unlocked must be a bool, got {unlocked!r}."
                )
            key_tuple = (int(vol), ledger_key.strip())
            if key_tuple not in merged:
                merged[key_tuple] = {
                    "ledger_key": ledger_key.strip(),
                    "volume": int(vol),
                    "max_value": float(max_val),
                    "unlocked": unlocked,
                    "unit": str(unit or ""),
                }

    _ingest(snap.get("volume_cap_locks"), source_name="world_state_snapshot.volume_cap_locks")
    _ingest(getattr(project, "volume_cap_locks", None), source_name="project.volume_cap_locks")
    return [entry for entry in merged.values() if entry["volume"] == volume_index]


def load_volume_locks(audit_dir: str | Path) -> Dict[str, Any]:
    """Load ``audit_dir/volume_locks.json`` strictly.

    Returns ``{"volumes": {}}`` when the file does not exist yet.
    Raises ``ValueError`` whenever the file exists but is unreadable, corrupted, invalid JSON,
    or violates the expected ``{"volumes": {...}}`` schema (NEVER silently falls back).
    """
    audit_path = _validate_audit_dir(audit_dir)
    lock_path = audit_path / _VOLUME_LOCKS_FILENAME
    if not lock_path.exists():
        return {"volumes": {}}
    if not lock_path.is_file():
        raise ValueError(f"Expected regular file for volume locks at '{lock_path}'.")
    try:
        raw_text = lock_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read volume_locks.json at '{lock_path}': {exc}") from exc
    if not raw_text.strip():
        raise ValueError(f"Corrupted volume_locks.json at '{lock_path}': file is empty.")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Corrupted volume_locks.json at '{lock_path}': invalid JSON ({exc})."
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid volume_locks.json at '{lock_path}': root must be a JSON object, "
            f"got {type(data).__name__}."
        )
    if "volumes" not in data or not isinstance(data["volumes"], dict):
        raise ValueError(
            f"Invalid volume_locks.json at '{lock_path}': missing or non-object 'volumes' field."
        )
    for vol_key, entry in data["volumes"].items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"Invalid volume_locks.json at '{lock_path}': volumes[{vol_key!r}] must be an object, "
                f"got {type(entry).__name__}."
            )
    return data


def save_volume_health_result(
    audit_dir: str | Path,
    report: VolumeHealthReport,
) -> Tuple[Path, Path]:
    """Atomically write ``volume_health_vXXXX.json`` and update ``volume_locks.json``."""
    audit_path = _validate_audit_dir(audit_dir)
    if not isinstance(report, VolumeHealthReport):
        raise TypeError(
            f"report must be a VolumeHealthReport instance, got {type(report).__name__}."
        )
    if not _is_strict_int(report.volume_index) or report.volume_index < 1:
        raise ValueError(
            f"report.volume_index must be an int >= 1, got {report.volume_index!r}."
        )
    if report.verdict not in _VALID_VERDICTS:
        raise ValueError(
            f"report.verdict must be one of {sorted(_VALID_VERDICTS)}, got {report.verdict!r}."
        )
    if report.lock_state not in _VALID_LOCK_STATES:
        raise ValueError(
            f"report.lock_state must be one of {sorted(_VALID_LOCK_STATES)}, "
            f"got {report.lock_state!r}."
        )
    if report.verdict == "PASS" and report.lock_state != LOCK_STATE_PASSED:
        raise ValueError(
            f"Inconsistent report state: verdict='PASS' requires lock_state={LOCK_STATE_PASSED!r}, "
            f"got {report.lock_state!r}."
        )
    if report.verdict == "PASS" and (
        report.chapter_gate_passed is not True or report.continuity_passed is not True
    ):
        raise ValueError(
            "Inconsistent report state: verdict='PASS' requires chapter_gate_passed=True "
            f"and continuity_passed=True, got chapter_gate_passed={report.chapter_gate_passed!r}, "
            f"continuity_passed={report.continuity_passed!r}."
        )
    if report.verdict == "FAIL" and report.lock_state != LOCK_STATE_LOCKED:
        raise ValueError(
            f"Inconsistent report state: verdict='FAIL' requires lock_state={LOCK_STATE_LOCKED!r}, "
            f"got {report.lock_state!r}."
        )

    # Validate existing lock registry strictly before modifying anything.
    locks = load_volume_locks(audit_path)

    audit_path.mkdir(parents=True, exist_ok=True)
    report_path = audit_path / _volume_report_filename(report.volume_index)
    lock_path = audit_path / _VOLUME_LOCKS_FILENAME

    if not report.recorded_at:
        report.recorded_at = _now_shanghai_iso()
    report.report_file = str(report_path)
    report.lock_file = str(lock_path)

    _write_json_atomic(report_path, report.to_dict())

    failed_check_ids: List[str] = [item.id for item in report.checks if item.status != "PASS"]
    for action in report.repair_actions:
        aid = str(action.get("check_id") or "").strip()
        if aid and aid not in failed_check_ids:
            failed_check_ids.append(aid)
    if report.chapter_gate_passed is not True and not any(
        fid.startswith("CH_") for fid in failed_check_ids
    ):
        failed_check_ids.append("CH_GATE_FAILED")
    if report.continuity_passed is not True and "CONT_ADJACENT_GAP" not in failed_check_ids:
        failed_check_ids.append("CONT_ADJACENT_GAP")

    locks["volumes"][str(report.volume_index)] = {
        "volume_index": report.volume_index,
        "volume_title": report.volume_title,
        "chapter_start": report.chapter_start,
        "chapter_end": report.chapter_end,
        "verdict": report.verdict,
        "lock_state": report.lock_state,
        "chapter_gate_passed": bool(report.chapter_gate_passed),
        "continuity_passed": bool(report.continuity_passed),
        "failed_checks": failed_check_ids,
        "repair_actions": [dict(a) for a in report.repair_actions],
        "summary": report.summary,
        "judge_model": report.judge_model,
        "writer_model": report.writer_model,
        "report_file": str(report_path),
        "recorded_at": report.recorded_at,
    }
    locks["updated_at"] = report.recorded_at
    _write_json_atomic(lock_path, locks)
    return report_path, lock_path


def assert_previous_volume_unlocked(audit_dir: str | Path, target_volume: int) -> None:
    """Assert that ``target_volume - 1`` passed end-of-volume health check and is unlocked.

    - ``target_volume <= 1`` returns immediately (Volume 1 has no preceding volume).
    - Corrupted ``volume_locks.json`` raises ``ValueError`` (via ``load_volume_locks``).
    - Missing prior lock record, non-PASS verdict, locked state, or missing/non-PASS report file
      immediately raises ``VolumeHealthLockError``.
    """
    if not _is_strict_int(target_volume):
        raise ValueError(f"target_volume must be an int, got {target_volume!r}.")
    if target_volume <= 1:
        return

    audit_path = _validate_audit_dir(audit_dir)
    lock_path = audit_path / _VOLUME_LOCKS_FILENAME
    prev_vol = target_volume - 1
    default_report_path = audit_path / _volume_report_filename(prev_vol)

    locks = load_volume_locks(audit_path)
    entry = locks["volumes"].get(str(prev_vol))
    if entry is None:
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷缺少卷末六项体检通过记录（'{lock_path}'）。",
            volume_index=prev_vol,
            failed_checks=["MISSING_VOLUME_HEALTH_RECORD"],
            lock_file=lock_path,
            report_file=default_report_path,
            repair_actions=[
                {
                    "check_id": "MISSING_VOLUME_HEALTH_RECORD",
                    "repair_hint": f"请先对第 {prev_vol} 卷执行卷末六项体检并通过解锁后，再进入第 {target_volume} 卷。",
                }
            ],
        )

    recorded_lock_state = entry.get("lock_state")
    recorded_verdict = entry.get("verdict")
    recorded_failed = list(entry.get("failed_checks") or [])
    recorded_repairs = list(entry.get("repair_actions") or [])
    report_file_str = entry.get("report_file")

    if recorded_lock_state != LOCK_STATE_PASSED or recorded_verdict != "PASS":
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷处于锁卷状态 "
            f"(lock_state={recorded_lock_state!r}, verdict={recorded_verdict!r}, "
            f"failed_checks={recorded_failed})。",
            volume_index=prev_vol,
            failed_checks=recorded_failed or ["VOLUME_LOCKED"],
            lock_file=lock_path,
            report_file=str(report_file_str or default_report_path),
            repair_actions=recorded_repairs,
        )

    if not isinstance(report_file_str, str) or not report_file_str.strip():
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷锁表记录缺少有效 report_file 路径。",
            volume_index=prev_vol,
            failed_checks=["MISSING_REPORT_FILE"],
            lock_file=lock_path,
            report_file=default_report_path,
            repair_actions=recorded_repairs,
        )

    report_path = Path(report_file_str)
    if not report_path.is_file() and not report_path.is_absolute():
        candidate = audit_path / report_path
        if candidate.is_file():
            report_path = candidate
    if not report_path.is_file():
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷体检报告文件不存在（'{report_path}'）。",
            volume_index=prev_vol,
            failed_checks=["MISSING_REPORT_FILE"],
            lock_file=lock_path,
            report_file=report_path,
            repair_actions=[
                {
                    "check_id": "MISSING_REPORT_FILE",
                    "repair_hint": f"第 {prev_vol} 卷体检报告缺失，请重新执行第 {prev_vol} 卷体检以生成有效 PASS 报告。",
                }
            ],
        )

    try:
        report_data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷体检报告损坏或无法解析（'{report_path}': {exc}）。",
            volume_index=prev_vol,
            failed_checks=["CORRUPTED_REPORT_FILE"],
            lock_file=lock_path,
            report_file=report_path,
            repair_actions=recorded_repairs,
        ) from exc

    if not isinstance(report_data, dict):
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷体检报告格式非法（非 JSON 对象）。",
            volume_index=prev_vol,
            failed_checks=["CORRUPTED_REPORT_FILE"],
            lock_file=lock_path,
            report_file=report_path,
            repair_actions=recorded_repairs,
        )

    rep_verdict = report_data.get("verdict")
    rep_lock_state = report_data.get("lock_state")
    rep_vol_idx = report_data.get("volume_index")
    rep_checks = report_data.get("checks")
    rep_chapter_gate_passed = report_data.get("chapter_gate_passed", True)
    rep_continuity_passed = report_data.get("continuity_passed", True)
    checks_valid = (
        isinstance(rep_checks, list)
        and {c.get("id") for c in rep_checks if isinstance(c, dict)} == set(VOLUME_HEALTH_CHECK_IDS)
        and all(isinstance(c, dict) and c.get("status") == "PASS" for c in rep_checks)
    )
    if (
        rep_verdict != "PASS"
        or rep_lock_state != LOCK_STATE_PASSED
        or rep_vol_idx != prev_vol
        or not checks_valid
        or rep_chapter_gate_passed is not True
        or rep_continuity_passed is not True
    ):
        rep_failed = (
            [
                str(c.get("id"))
                for c in rep_checks
                if isinstance(c, dict) and c.get("status") != "PASS"
            ]
            if isinstance(rep_checks, list)
            else []
        )
        if rep_chapter_gate_passed is not True and "CH_GATE_FAILED" not in rep_failed:
            rep_failed.append("CH_GATE_FAILED")
        if rep_continuity_passed is not True and "CONT_ADJACENT_GAP" not in rep_failed:
            rep_failed.append("CONT_ADJACENT_GAP")
        raise VolumeHealthLockError(
            f"禁止进入第 {target_volume} 卷：第 {prev_vol} 卷体检报告未通过校验 "
            f"(report_verdict={rep_verdict!r}, report_lock_state={rep_lock_state!r}, "
            f"report_volume={rep_vol_idx!r}, checks_valid={checks_valid}, "
            f"chapter_gate_passed={rep_chapter_gate_passed!r}, "
            f"continuity_passed={rep_continuity_passed!r})。",
            volume_index=prev_vol,
            failed_checks=rep_failed or ["REPORT_VERDICT_NOT_PASS"],
            lock_file=lock_path,
            report_file=report_path,
            repair_actions=list(report_data.get("repair_actions") or recorded_repairs),
        )


def _load_pre_chapter_snapshot(
    snapshots_dir: Optional[Path],
    chapter: int,
) -> Optional[WorldStateSnapshot]:
    """Load the WorldStateSnapshot immediately preceding ``chapter``, if present on disk."""
    if snapshots_dir is None:
        return None
    candidates: List[Path] = []
    if chapter <= 1:
        candidates.append(snapshots_dir / "chapter_0000_initial.json")
        candidates.append(snapshots_dir / "chapter_00_initial.json")
    else:
        prev_ch = chapter - 1
        candidates.append(snapshots_dir / f"chapter_{prev_ch:04d}_after.json")
        if prev_ch < 100:
            candidates.append(snapshots_dir / f"chapter_{prev_ch:02d}_after.json")
    for path in candidates:
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Pre-chapter snapshot '{path}' for chapter {chapter} is corrupted: {exc}"
                ) from exc
            if not isinstance(raw, MappingABC):
                raise ValueError(
                    f"Pre-chapter snapshot '{path}' must be a JSON object, got {type(raw).__name__}."
                )
            return WorldStateSnapshot.from_dict(dict(raw))
    return None


def _verify_chapter_disk_integrity(
    chapters_dir: Path,
    chapter: int,
    world_state_snapshot: Mapping[str, Any],
) -> List[str]:
    """Verify disk chapter text == meta.body, meta.sha256 == disk sha256, and snapshot chapter_hashes match."""
    issues: List[str] = []
    ch_path = resolve_chapter_path(chapters_dir, chapter)
    if ch_path is None or not ch_path.is_file():
        return [f"第 {chapter} 章缺少磁盘正文文件 chapter_{chapter:04d}.txt"]

    disk_text = ch_path.read_text(encoding="utf-8")
    disk_sha = hashlib.sha256(disk_text.encode("utf-8")).hexdigest()

    meta_path = chapters_dir / f"chapter_{chapter:04d}.meta.json"
    if not meta_path.is_file():
        issues.append(f"第 {chapter} 章缺少元数据文件 {meta_path.name}")
    else:
        try:
            meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            issues.append(f"第 {chapter} 章元数据 {meta_path.name} 解析失败: {exc}")
        else:
            if not isinstance(meta_data, MappingABC):
                issues.append(f"第 {chapter} 章元数据 {meta_path.name} 非法（非 JSON 对象）")
            else:
                meta_body = meta_data.get("body")
                if not isinstance(meta_body, str) or meta_body != disk_text:
                    issues.append(
                        f"第 {chapter} 章 {meta_path.name} 的 body 与磁盘正文 {ch_path.name} 不一致"
                    )
                meta_sha = meta_data.get("sha256")
                if not isinstance(meta_sha, str) or meta_sha != disk_sha:
                    issues.append(
                        f"第 {chapter} 章 {meta_path.name} 的 sha256 ({meta_sha!r}) "
                        f"与磁盘正文哈希 ({disk_sha}) 不一致"
                    )

    snap_hashes = world_state_snapshot.get("chapter_hashes")
    if not isinstance(snap_hashes, MappingABC):
        issues.append(f"第 {chapter} 章：终态快照缺少 chapter_hashes 映射，无法校验哈希一致性")
    else:
        expected_snap_sha = (
            snap_hashes.get(chapter) if chapter in snap_hashes else snap_hashes.get(str(chapter))
        )
        if not isinstance(expected_snap_sha, str) or expected_snap_sha != disk_sha:
            issues.append(
                f"第 {chapter} 章：终态快照 chapter_hashes[{chapter}] ({expected_snap_sha!r}) "
                f"与磁盘正文哈希 ({disk_sha}) 不一致"
            )

    return issues


def run_volume_health_check(
    *,
    volume_spec: Any,
    chapters: Sequence[Tuple[int, str]],
    world_state_snapshot: Mapping[str, Any],
    project: Any,
    blueprint: Any,
    judge: PairwiseJudge,
    audit_dir: str | Path,
    prev_volume_spec: Any = None,
    core_selling_point_keywords: Optional[Sequence[str]] = None,
    prior_volume_chapters: Optional[Sequence[Tuple[int, str]]] = None,
    checker: Optional[Any] = None,
    chapters_dir: Optional[str | Path] = None,
    snapshots_dir: Optional[str | Path] = None,
    enable_detailed_ledger_audit: Optional[bool] = None,
    enable_detailed_continuity_audit: Optional[bool] = None,
    fail_fast: bool = False,
) -> VolumeHealthReport:
    """Execute deterministic + cross-model semantic 6-point volume health audit and persist lock state."""
    if volume_spec is None:
        raise ValueError("volume_spec must not be None.")
    if project is None:
        raise ValueError("project must not be None.")
    if blueprint is None:
        raise ValueError("blueprint must not be None.")
    if not isinstance(judge, PairwiseJudge):
        raise TypeError(
            f"judge must be a PairwiseJudge instance (enforcing cross-family isolation), "
            f"got {type(judge).__name__}."
        )
    if not isinstance(fail_fast, bool):
        raise ValueError(f"fail_fast must be a bool, got {fail_fast!r}.")
    if enable_detailed_ledger_audit is not None and not isinstance(
        enable_detailed_ledger_audit, bool
    ):
        raise ValueError(
            f"enable_detailed_ledger_audit must be a bool or None, got {enable_detailed_ledger_audit!r}."
        )
    if enable_detailed_continuity_audit is not None and not isinstance(
        enable_detailed_continuity_audit, bool
    ):
        raise ValueError(
            "enable_detailed_continuity_audit must be a bool or None, "
            f"got {enable_detailed_continuity_audit!r}."
        )
    if checker is not None and not callable(getattr(checker, "scan", None)):
        raise TypeError(
            f"checker must expose a callable .scan(...) method, got {type(checker).__name__}."
        )

    chapters_dir_path: Optional[Path] = None
    if chapters_dir is not None:
        if not isinstance(chapters_dir, (str, Path)) or not str(chapters_dir).strip():
            raise ValueError(f"chapters_dir must be a non-empty path or None, got {chapters_dir!r}.")
        chapters_dir_path = Path(chapters_dir).resolve()
        if not chapters_dir_path.is_dir():
            raise FileNotFoundError(f"chapters_dir does not exist: '{chapters_dir_path}'.")

    snapshots_dir_path: Optional[Path] = None
    if snapshots_dir is not None:
        if not isinstance(snapshots_dir, (str, Path)) or not str(snapshots_dir).strip():
            raise ValueError(f"snapshots_dir must be a non-empty path or None, got {snapshots_dir!r}.")
        snapshots_dir_path = Path(snapshots_dir).resolve()
        if not snapshots_dir_path.is_dir():
            raise FileNotFoundError(f"snapshots_dir does not exist: '{snapshots_dir_path}'.")

    audit_path = _validate_audit_dir(audit_dir)

    vol_index = _field(volume_spec, "index")
    vol_title = _field(volume_spec, "title")
    ch_start = _field(volume_spec, "chapter_start")
    ch_end = _field(volume_spec, "chapter_end")
    if not _is_strict_int(vol_index) or vol_index < 1:
        raise ValueError(f"volume_spec.index must be an int >= 1, got {vol_index!r}.")
    if not isinstance(vol_title, str) or not vol_title.strip():
        raise ValueError(f"volume_spec.title must be a non-empty string, got {vol_title!r}.")
    if not _is_strict_int(ch_start) or ch_start < 1:
        raise ValueError(f"volume_spec.chapter_start must be an int >= 1, got {ch_start!r}.")
    if not _is_strict_int(ch_end) or ch_end < ch_start:
        raise ValueError(
            f"volume_spec.chapter_end ({ch_end!r}) must be an int >= chapter_start ({ch_start!r})."
        )

    sorted_chapters = _validate_chapters_pairs(chapters, param_name="chapters", allow_empty=False)
    sorted_prior: List[Tuple[int, str]] = (
        _validate_chapters_pairs(
            prior_volume_chapters, param_name="prior_volume_chapters", allow_empty=True
        )
        if prior_volume_chapters is not None
        else []
    )
    overlap_chs = sorted({c for c, _ in sorted_prior} & {c for c, _ in sorted_chapters})
    if overlap_chs:
        raise ValueError(
            f"prior_volume_chapters and chapters contain overlapping chapter numbers: {overlap_chs}."
        )

    snap = _normalize_world_state_snapshot(world_state_snapshot)
    project_characters = getattr(project, "characters", None)
    if not isinstance(project_characters, MappingABC):
        raise ValueError("project.characters must be a mapping of CharacterAnchor.")
    project_scenes = getattr(project, "scenes", None)
    if (
        project_scenes is None
        or isinstance(project_scenes, (str, bytes, bytearray))
        or not isinstance(project_scenes, SequenceABC)
    ):
        raise ValueError("project.scenes must be a sequence of SceneOutline.")

    bp_premise = getattr(blueprint, "premise", None)
    if bp_premise is None:
        raise ValueError("blueprint.premise is required.")
    selling_point_keywords = getattr(bp_premise, "selling_point_keywords", None)
    bp_scale_rules_raw = getattr(blueprint, "scale_rules", None)
    bp_volumes = getattr(blueprint, "volumes", None)
    bp_cast = getattr(blueprint, "cast", None)
    if bp_scale_rules_raw is None or bp_volumes is None or bp_cast is None:
        raise ValueError("blueprint must provide scale_rules, volumes, and cast.")

    scale_rules_dicts = [
        _to_mapping(r, label=f"blueprint.scale_rules[{idx}]")
        for idx, r in enumerate(bp_scale_rules_raw)
    ]

    # Validate numeric_balances strictly before passing anywhere.
    numeric_balances: Dict[str, float] = {}
    for k, v in snap["numeric_balances"].items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"numeric_balances key must be non-empty str, got {k!r}.")
        if not _is_finite_number(v):
            raise ValueError(f"numeric_balances[{k!r}] must be a finite number, got {v!r}.")
        numeric_balances[k] = float(v)

    # ------------------------------------------------------------------
    # Stage 1: Deterministic Hard Checks (VH_01, VH_02, VH_03, VH_04, VH_06)
    # ------------------------------------------------------------------
    det_issues: Dict[str, List[str]] = {cid: [] for cid in VOLUME_HEALTH_CHECK_IDS}
    det_chapters: Dict[str, set[int]] = {cid: set() for cid in VOLUME_HEALTH_CHECK_IDS}
    det_hints: Dict[str, List[str]] = {cid: [] for cid in VOLUME_HEALTH_CHECK_IDS}
    fallback_chapter = sorted_chapters[-1][0]

    # 1A. L1 cross-chapter checks across merged (prior_volume_chapters + chapters) window.
    merged_window = sorted(sorted_prior + sorted_chapters, key=lambda pair: pair[0])
    l1_hits: List[RuleHit] = run_l1_checks(
        merged_window,
        characters=project_characters,
        blueprint_scale_rules=scale_rules_dicts,
        selling_point_keywords=selling_point_keywords,
        ledger_balances=numeric_balances,
        core_selling_point_keywords=core_selling_point_keywords,
    )

    for hit in l1_hits:
        rid = hit.rule_id
        hit_chs = [c for c in hit.chapters if _is_strict_int(c) and c >= 1] or [fallback_chapter]
        if rid in ("QR_ANCHOR_REPEAT", "QR_VERBATIM_REPEAT"):
            det_issues["VH_01_NO_ROUTINE_REPEAT"].append(f"[{rid}] {hit.evidence}")
            det_chapters["VH_01_NO_ROUTINE_REPEAT"].update(hit_chs)
            det_hints["VH_01_NO_ROUTINE_REPEAT"].append(
                f"返修第 {sorted(set(hit_chs))} 章，删除或改写触发 {rid} 的复读段落与高频口癖/动作锚点。"
            )
        elif rid in (
            "QR_SELLING_POINT_DRIFT",
            "QR_CORE_SELLING_POINT_DRIFT",
            "QR_SELLING_POINT_MONOPOLY",
        ):
            det_issues["VH_04_CORE_FLAVOR_QUOTA"].append(f"[{rid}] {hit.evidence}")
            det_chapters["VH_04_CORE_FLAVOR_QUOTA"].update(hit_chs)
            det_hints["VH_04_CORE_FLAVOR_QUOTA"].append(
                f"返修第 {sorted(set(hit_chs))} 章，补强核心卖点关键词覆盖并消除单一词垄断（{rid}）。"
            )
        elif rid == "QR_SCALE":
            # Ledger exceedances are also verified directly below in VH_06 with full unit/cap info;
            # only add prose_scale_yi here so evidence is never duplicated.
            kind = hit.value.get("kind") if isinstance(hit.value, MappingABC) else None
            if kind != "ledger_exceeded":
                det_issues["VH_06_LEDGER_AND_DEBT_MATH"].append(f"[{rid}] {hit.evidence}")
                det_chapters["VH_06_LEDGER_AND_DEBT_MATH"].update(hit_chs)
                det_hints["VH_06_LEDGER_AND_DEBT_MATH"].append(
                    f"返修第 {sorted(set(hit_chs))} 章，修正违背现实量级的夸张数值描写（{rid}）。"
                )
        elif str(hit.severity).upper() == "CRITICAL":
            det_issues["VH_01_NO_ROUTINE_REPEAT"].append(f"[{rid}] {hit.evidence}")
            det_chapters["VH_01_NO_ROUTINE_REPEAT"].update(hit_chs)
            det_hints["VH_01_NO_ROUTINE_REPEAT"].append(
                f"返修第 {sorted(set(hit_chs))} 章，修复 L1 硬规违规项 {rid}。"
            )

    # 1B. VH_02: Foreshadow plant & payoff closure verification.
    snap_foreshadows = snap["foreshadows"]
    project_foreshadows = getattr(project, "foreshadows", {}) or {}
    fs_payoff_ids = list(_field(volume_spec, "foreshadows_payoff", []) or [])
    fs_plant_ids = list(_field(volume_spec, "foreshadows_plant", []) or [])

    def _fs_chapter_hint(fs_id: str, attr_name: str) -> int:
        raw_snap = snap_foreshadows.get(fs_id)
        ch_val = _field(raw_snap, attr_name) if raw_snap is not None else None
        if not _is_strict_int(ch_val) or not (ch_start <= ch_val <= ch_end):
            raw_proj = project_foreshadows.get(fs_id) if isinstance(project_foreshadows, MappingABC) else None
            ch_val = _field(raw_proj, attr_name) if raw_proj is not None else None
        if _is_strict_int(ch_val) and ch_start <= ch_val <= ch_end:
            return int(ch_val)
        return fallback_chapter

    for fs_id in fs_payoff_ids:
        if fs_id not in snap_foreshadows:
            ch_hint = _fs_chapter_hint(fs_id, "due_chapter")
            det_issues["VH_02_FORESHADOW_AND_REWARD"].append(
                f"本卷应回收伏笔 {fs_id!r} 在 world_state_snapshot['foreshadows'] 中缺失"
            )
            det_chapters["VH_02_FORESHADOW_AND_REWARD"].add(ch_hint)
            det_hints["VH_02_FORESHADOW_AND_REWARD"].append(
                f"补全并兑现伏笔 {fs_id!r}，确保世界状态快照中 status=='resolved'。"
            )
        else:
            status = _field(snap_foreshadows[fs_id], "status")
            if status != "resolved":
                ch_hint = _fs_chapter_hint(fs_id, "due_chapter")
                det_issues["VH_02_FORESHADOW_AND_REWARD"].append(
                    f"本卷应回收伏笔 {fs_id!r} 当前状态为 {status!r}（必须为 'resolved'）"
                )
                det_chapters["VH_02_FORESHADOW_AND_REWARD"].add(ch_hint)
                det_hints["VH_02_FORESHADOW_AND_REWARD"].append(
                    f"在第 {ch_hint} 章或卷尾前完成伏笔 {fs_id!r} 的物理证据兑现，使 status 推进为 'resolved'。"
                )

    for fs_id in fs_plant_ids:
        if fs_id not in snap_foreshadows:
            ch_hint = _fs_chapter_hint(fs_id, "plant_chapter")
            det_issues["VH_02_FORESHADOW_AND_REWARD"].append(
                f"本卷应埋设伏笔 {fs_id!r} 在 world_state_snapshot['foreshadows'] 中缺失"
            )
            det_chapters["VH_02_FORESHADOW_AND_REWARD"].add(ch_hint)
            det_hints["VH_02_FORESHADOW_AND_REWARD"].append(
                f"补全并埋设伏笔 {fs_id!r}，确保世界状态快照中 status 为 'planted' 或 'resolved'。"
            )
        else:
            status = _field(snap_foreshadows[fs_id], "status")
            if status not in ("planted", "resolved"):
                ch_hint = _fs_chapter_hint(fs_id, "plant_chapter")
                det_issues["VH_02_FORESHADOW_AND_REWARD"].append(
                    f"本卷应埋设伏笔 {fs_id!r} 当前状态为 {status!r}（必须为 'planted' 或 'resolved'）"
                )
                det_chapters["VH_02_FORESHADOW_AND_REWARD"].add(ch_hint)
                det_hints["VH_02_FORESHADOW_AND_REWARD"].append(
                    f"在第 {ch_hint} 章补写伏笔 {fs_id!r} 的物理埋设证据，使 status 不再停留于 {status!r}。"
                )

    # 1C. VH_03: Exited prior-volume characters must have 0 appearances in current volume scenes.
    cast_name_by_id: Dict[str, str] = {}
    for member in bp_cast:
        mid = _field(member, "id")
        mname = _field(member, "name", "")
        if isinstance(mid, str) and mid.strip():
            cast_name_by_id[mid] = str(mname or mid)
    for cid, char in project_characters.items():
        if cid not in cast_name_by_id:
            cast_name_by_id[cid] = str(getattr(char, "name", cid) or cid)

    exited_before_vol: Dict[str, int] = {}
    for vol in bp_volumes:
        v_idx = _field(vol, "index")
        if _is_strict_int(v_idx) and v_idx < vol_index:
            for ex in (_field(vol, "exits", []) or []):
                ex_id = _field(ex, "id")
                if isinstance(ex_id, str) and ex_id.strip():
                    prev_recorded = exited_before_vol.get(ex_id)
                    if prev_recorded is None or v_idx < prev_recorded:
                        exited_before_vol[ex_id] = int(v_idx)
    for member in bp_cast:
        mid = _field(member, "id")
        ev = _field(member, "exit_volume")
        if isinstance(mid, str) and mid.strip() and _is_strict_int(ev) and ev < vol_index:
            prev_recorded = exited_before_vol.get(mid)
            if prev_recorded is None or ev < prev_recorded:
                exited_before_vol[mid] = int(ev)

    volume_scene_char_ids: set[str] = set()
    exited_violations: Dict[str, List[int]] = {}
    for scene in project_scenes:
        sc_ch = _field(scene, "chapter")
        if not _is_strict_int(sc_ch) or not (ch_start <= sc_ch <= ch_end):
            continue
        active_list = list(_field(scene, "active_characters", []) or [])
        pov_cid = _field(scene, "pov_character", "")
        scene_cids: List[str] = []
        for cid in active_list:
            if isinstance(cid, str) and cid and cid not in scene_cids:
                scene_cids.append(cid)
        if isinstance(pov_cid, str) and pov_cid and pov_cid not in scene_cids:
            scene_cids.append(pov_cid)
        volume_scene_char_ids.update(scene_cids)
        for cid in scene_cids:
            if cid in exited_before_vol:
                exited_violations.setdefault(cid, []).append(int(sc_ch))

    for cid, viol_chs in sorted(exited_violations.items()):
        sorted_vchs = sorted(set(viol_chs))
        cname = cast_name_by_id.get(cid, cid)
        exit_v = exited_before_vol[cid]
        det_issues["VH_03_CHARACTER_AND_ARC"].append(
            f"前卷已退场角色「{cname}」({cid}，第 {exit_v} 卷已退场) 越界出现在本卷章纲 active_characters 中（章号 {sorted_vchs}）"
        )
        det_chapters["VH_03_CHARACTER_AND_ARC"].update(sorted_vchs)
        det_hints["VH_03_CHARACTER_AND_ARC"].append(
            f"从第 {sorted_vchs} 章的 active_characters 与正文中移除已退场角色「{cname}」({cid})，改由本卷在场角色承接戏份。"
        )

    # 1D. VH_06: Numeric ledger balances (no negatives, <= scale_rules hard_max, <= volume_cap_locks).
    for ledger_key, bal in sorted(numeric_balances.items()):
        if bal < 0.0:
            det_issues["VH_06_LEDGER_AND_DEBT_MATH"].append(
                f"数值台账 {ledger_key!r} 余额为负值 {_fmt_number(bal)}（严禁小于 0）"
            )
            det_chapters["VH_06_LEDGER_AND_DEBT_MATH"].add(fallback_chapter)
            det_hints["VH_06_LEDGER_AND_DEBT_MATH"].append(
                f"核对并修正台账 {ledger_key!r} 的收支扣减（当前 {_fmt_number(bal)}），确保全卷余额非负。"
            )

    for rule in scale_rules_dicts:
        key = str(rule.get("ledger_key") or "").strip()
        policy = str(rule.get("policy") or "")
        hard_max = rule.get("hard_max")
        unit = str(rule.get("unit") or "")
        if not key or hard_max is None:
            continue
        if not _is_finite_number(hard_max):
            raise ValueError(
                f"blueprint.scale_rules[{key!r}].hard_max must be finite numeric or None, got {hard_max!r}."
            )
        bal = numeric_balances.get(key, 0.0)
        if bal > float(hard_max):
            det_issues["VH_06_LEDGER_AND_DEBT_MATH"].append(
                f"数值台账 {key!r} 当前值 {_fmt_number(bal)}{unit} 超过全书 scale_rules({policy}) "
                f"硬上限 {_fmt_number(float(hard_max))}{unit}"
            )
            det_chapters["VH_06_LEDGER_AND_DEBT_MATH"].add(fallback_chapter)
            det_hints["VH_06_LEDGER_AND_DEBT_MATH"].append(
                f"回调本卷台账 {key!r} 增量，使当前值 {_fmt_number(bal)}{unit} 不超过硬上限 "
                f"{_fmt_number(float(hard_max))}{unit}。"
            )

    vol_locks = _collect_volume_cap_locks(snap, project, volume_index=vol_index)
    for lock in vol_locks:
        if lock["unlocked"]:
            continue
        key = lock["ledger_key"]
        cap = lock["max_value"]
        unit = lock["unit"]
        bal = numeric_balances.get(key, 0.0)
        if bal > cap:
            det_issues["VH_06_LEDGER_AND_DEBT_MATH"].append(
                f"数值台账 {key!r} 当前值 {_fmt_number(bal)}{unit} 超过第 {vol_index} 卷 "
                f"volume_cap_locks 上限 {_fmt_number(cap)}{unit}（未触发突破解锁）"
            )
            det_chapters["VH_06_LEDGER_AND_DEBT_MATH"].add(fallback_chapter)
            det_hints["VH_06_LEDGER_AND_DEBT_MATH"].append(
                f"下调第 {vol_index} 卷台账 {key!r} 数值至 <= {_fmt_number(cap)}{unit}，或按设定补齐突破解锁节点。"
            )

    # ------------------------------------------------------------------
    # Stage 2: Build Context & Invoke Cross-Model Strong Judge
    # ------------------------------------------------------------------
    volume_card = _extract_volume_card(volume_spec, label="volume_spec")
    prev_volume_card = (
        _extract_volume_card(prev_volume_spec, label="prev_volume_spec")
        if prev_volume_spec is not None
        else None
    )

    vol_enters = set(_field(volume_spec, "enters", []) or [])
    vol_exits = {
        _field(ex, "id")
        for ex in (_field(volume_spec, "exits", []) or [])
        if _field(ex, "id")
    }
    vol_antagonist = _field(volume_spec, "antagonist_id", "")
    relevant_cast_cards: List[Dict[str, Any]] = []
    for member in bp_cast:
        mid = _field(member, "id", "")
        first_v = _field(member, "first_volume", 1)
        exit_v = _field(member, "exit_volume", None)
        in_span = (
            _is_strict_int(first_v)
            and first_v <= vol_index
            and (exit_v is None or (_is_strict_int(exit_v) and exit_v >= vol_index))
        )
        referenced = (
            mid in vol_enters
            or mid in vol_exits
            or mid == vol_antagonist
            or mid in volume_scene_char_ids
        )
        if in_span or referenced:
            relevant_cast_cards.append(_extract_cast_card(member))

    # ------------------------------------------------------------------
    # Stage 1E: Per-Chapter Full Gate Rescan (AITic + Compliance + Hygiene + Disk/Hash Integrity)
    # Always enabled by default with zero opt-out path.
    # ------------------------------------------------------------------
    project_meta = getattr(project, "meta", None)
    eff_pov_mode = str(getattr(project_meta, "pov_mode", "third_limited") or "third_limited")
    eff_panel_policy = str(getattr(project_meta, "panel_policy", "forbid") or "forbid")
    eff_contract_track = str(getattr(project_meta, "contract_track", "legacy") or "legacy")

    eff_checker = (
        checker
        if checker is not None
        else AITicChecker(
            pov_mode=eff_pov_mode,
            panel_policy=eff_panel_policy,
            contract_track=eff_contract_track,
            check_text_hygiene=(eff_contract_track != "legacy"),
        )
    )
    eff_check_modern = bool(getattr(eff_checker, "check_modern_identifiers", True))

    scene_by_ch: Dict[int, Any] = {}
    for sc in project_scenes:
        sc_ch = getattr(sc, "chapter", None)
        if _is_strict_int(sc_ch):
            scene_by_ch[int(sc_ch)] = sc
    chapter_texts_map: Dict[int, str] = {ch: txt for ch, txt in sorted_chapters}

    chapter_gate_passed: bool = True
    chapter_gate_audit: List[Dict[str, Any]] = []
    ch_static_fail_chs: List[int] = []
    ch_static_evidences: List[str] = []
    ch_comp_fail_chs: List[int] = []
    ch_comp_evidences: List[str] = []
    ch_hyg_fail_chs: List[int] = []
    ch_hyg_evidences: List[str] = []
    ch_hash_fail_chs: List[int] = []
    ch_hash_evidences: List[str] = []

    for ch_no, ch_text in sorted_chapters:
        sc = scene_by_ch.get(ch_no)
        pre_ws = _load_pre_chapter_snapshot(snapshots_dir_path, ch_no)
        if pre_ws is not None:
            due_fs = [
                fs
                for fs in pre_ws.foreshadows.values()
                if fs.due_chapter <= ch_no and fs.status != "resolved"
            ]
            plant_fs = [
                fs
                for fs in pre_ws.foreshadows.values()
                if fs.plant_chapter == ch_no and fs.due_chapter >= ch_no and fs.status == "pending"
            ]
        else:
            due_fs = [
                fs
                for fs in project_foreshadows.values()
                if getattr(fs, "due_chapter", None) == ch_no
            ]
            plant_fs = [
                fs
                for fs in project_foreshadows.values()
                if getattr(fs, "plant_chapter", None) == ch_no
                and getattr(fs, "due_chapter", ch_no) >= ch_no
            ]

        scan_rep = eff_checker.scan(
            text=ch_text,
            scene=sc,
            characters=project_characters,
            due_foreshadows=due_fs,
            plant_foreshadows=plant_fs,
            project_meta=project_meta,
            world_state=pre_ws,
            chapter=ch_no,
        )
        raw_static_crits = [
            v
            for v in getattr(scan_rep, "violations", [])
            if str(getattr(v, "severity", "")).upper() == "CRITICAL"
            and str(getattr(v, "category", ""))
            not in ("COMPLIANCE_VIOLATION", "TEXT_HYGIENE_VIOLATION")
        ]
        # Also catch any checker returning passed=False without non-compliance/non-hygiene violations
        other_scan_crits = [
            v
            for v in getattr(scan_rep, "violations", [])
            if str(getattr(v, "severity", "")).upper() == "CRITICAL"
        ]
        static_passed = len(raw_static_crits) == 0 and (
            bool(getattr(scan_rep, "passed", True)) or len(other_scan_crits) > 0
        )

        comp_crits = [
            v
            for v in scan_compliance(ch_text, check_modern_identifiers=eff_check_modern)
            if str(getattr(v, "severity", "")).upper() == "CRITICAL"
        ]
        hyg_crits = [
            v
            for v in scan_text_hygiene(ch_text, panel_policy=eff_panel_policy)
            if str(getattr(v, "severity", "")).upper() == "CRITICAL"
        ]
        hash_issues = (
            _verify_chapter_disk_integrity(chapters_dir_path, ch_no, world_state_snapshot)
            if chapters_dir_path is not None
            else []
        )

        ch_ok = (
            static_passed
            and len(comp_crits) == 0
            and len(hyg_crits) == 0
            and len(hash_issues) == 0
        )
        if not ch_ok:
            chapter_gate_passed = False

        static_entries = [
            {
                "rule_id": str(v.rule_id),
                "category": str(v.category),
                "matched_text": str(v.matched_text)[:120],
                "fix_hint": str(v.fix_hint)[:200],
            }
            for v in raw_static_crits
        ]
        if not static_passed and not static_entries:
            static_entries.append(
                {
                    "rule_id": "CH_STATIC_FAILED",
                    "category": "STATIC_GATE",
                    "matched_text": "",
                    "fix_hint": "AITicChecker.scan 返回未通过",
                }
            )
        comp_entries = [
            {
                "rule_id": str(v.rule_id),
                "category": str(v.category),
                "matched_text": str(v.matched_text)[:120],
                "suggestion": str(v.suggestion)[:200],
            }
            for v in comp_crits
        ]
        hyg_entries = [
            {
                "rule_id": str(v.rule_id),
                "category": str(v.category),
                "matched_text": str(v.matched_text)[:120],
                "suggestion": str(v.suggestion)[:200],
            }
            for v in hyg_crits
        ]

        if not static_passed:
            ch_static_fail_chs.append(ch_no)
            rids = sorted({e["rule_id"] for e in static_entries})
            ch_static_evidences.append(f"第{ch_no}章命中 {', '.join(rids)}")
        if comp_entries:
            ch_comp_fail_chs.append(ch_no)
            rids = sorted({f"{e['rule_id']}({e['matched_text']})" for e in comp_entries})
            ch_comp_evidences.append(f"第{ch_no}章命中 {', '.join(rids)}")
        if hyg_entries:
            ch_hyg_fail_chs.append(ch_no)
            rids = sorted({f"{e['rule_id']}({e['matched_text']})" for e in hyg_entries})
            ch_hyg_evidences.append(f"第{ch_no}章命中 {', '.join(rids)}")
        if hash_issues:
            ch_hash_fail_chs.append(ch_no)
            ch_hash_evidences.extend(hash_issues)

        chapter_gate_audit.append(
            {
                "chapter": ch_no,
                "passed": ch_ok,
                "static_passed": static_passed,
                "compliance_passed": len(comp_entries) == 0,
                "hygiene_passed": len(hyg_entries) == 0,
                "hash_integrity_passed": len(hash_issues) == 0,
                "static_violations": static_entries,
                "compliance_violations": comp_entries,
                "hygiene_violations": hyg_entries,
                "hash_issues": list(hash_issues),
            }
        )

    # ------------------------------------------------------------------
    # Stage 1F: Deterministic Ledger-vs-Prose Audit (feeds VH_06)
    # ------------------------------------------------------------------
    vol_scenes_with_text = [
        scene_by_ch[ch_no] for ch_no, _ in sorted_chapters if ch_no in scene_by_ch
    ]
    ledger_manifest = extract_chapter_ledger_manifest(
        vol_scenes_with_text,
        chapter_texts_map,
        character_names=project_characters,
    )
    for flag in ledger_manifest["critical_flags"]:
        flag_ch = int(flag["chapter"])
        det_issues["VH_06_LEDGER_AND_DEBT_MATH"].append(
            f"[{flag['rule_id']}] {flag['message']}"
        )
        det_chapters["VH_06_LEDGER_AND_DEBT_MATH"].add(flag_ch)
        det_hints["VH_06_LEDGER_AND_DEBT_MATH"].append(
            f"返修第 {flag_ch} 章并同步核校 outline.yaml 的 ledger_mutations（{flag['rule_id']}: {flag['ledger_key']} {flag['delta']:+g}），消除无正文事件的空账。"
        )

    ledger_audit_summary: Dict[str, Any] = {
        "deterministic_passed": bool(ledger_manifest["passed"]),
        "chapter_count": int(ledger_manifest["chapter_count"]),
        "chapters_with_mutations": int(ledger_manifest["chapters_with_mutations"]),
        "critical_count": int(ledger_manifest["critical_count"]),
        "warning_count": int(ledger_manifest["warning_count"]),
        "critical_flags": list(ledger_manifest["critical_flags"]),
        "warning_flags": list(ledger_manifest["warning_flags"]),
        "chapters": [
            {
                "chapter": entry["chapter"],
                "title": entry.get("title", ""),
                "ledger_mutations": entry["ledger_mutations"],
                "deterministic_flags": entry["deterministic_flags"],
                "evidence_sentences": entry["evidence_sentences"],
            }
            for entry in ledger_manifest["chapters"]
            if entry["ledger_mutations"] or entry["deterministic_flags"]
        ],
        "semantic_reviews": [],
    }

    # ------------------------------------------------------------------
    # Stage 1G: Adjacent-Chapter Continuity Slices & Deterministic Audit
    # ------------------------------------------------------------------
    adjacent_slices: List[AdjacentChapterSlice] = []
    continuity_det_issues: List[Dict[str, Any]] = []
    continuity_det_criticals: List[Dict[str, Any]] = []
    continuity_slices_summary: List[Dict[str, Any]] = []

    for (prev_ch, prev_txt), (next_ch, next_txt) in zip(sorted_chapters, sorted_chapters[1:]):
        slc = extract_adjacent_slice(
            prev_chapter=prev_ch,
            prev_text=prev_txt,
            next_chapter=next_ch,
            next_text=next_txt,
            prev_scene=scene_by_ch.get(prev_ch),
            next_scene=scene_by_ch.get(next_ch),
        )
        adjacent_slices.append(slc)
        cont_res = run_deterministic_continuity_check(slc)
        pair_issues = [i.to_dict() for i in cont_res.issues]
        for pi in pair_issues:
            continuity_det_issues.append(pi)
            if str(pi.get("severity", "")).upper() == "CRITICAL":
                continuity_det_criticals.append(pi)
        continuity_slices_summary.append(
            {
                "prev_chapter": prev_ch,
                "next_chapter": next_ch,
                "passed": cont_res.passed,
                "needs_judge_review": cont_res.needs_judge_review,
                "issue_count": len(pair_issues),
                "slice_summary": dict(cont_res.slice_summary),
            }
        )

    continuity_passed: bool = len(continuity_det_criticals) == 0
    continuity_audit_summary: Dict[str, Any] = {
        "deterministic_passed": continuity_passed,
        "semantic_passed": True,
        "pair_count": len(adjacent_slices),
        "deterministic_issues": list(continuity_det_issues),
        "semantic_issues": [],
        "slices_summary": list(continuity_slices_summary),
    }

    # Helper to construct extra hard-gate repair actions (Stage 1E + Stage 1G/2 continuity)
    def _build_extra_repair_actions(
        sem_blocking_continuity: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        extras: List[Dict[str, Any]] = []
        if ch_static_fail_chs:
            chs = sorted(set(ch_static_fail_chs))
            extras.append(
                {
                    "check_id": "CH_STATIC_GATE",
                    "title": "全卷单章静态红线复扫（AITicChecker）",
                    "source": "deterministic",
                    "chapters": chs,
                    "evidence": "；".join(ch_static_evidences),
                    "repair_hint": f"返修第 {chs} 章，逐一消除 AITicChecker CRITICAL 违规后重跑 volume-check。",
                }
            )
        if ch_comp_fail_chs:
            chs = sorted(set(ch_comp_fail_chs))
            extras.append(
                {
                    "check_id": "CH_COMPLIANCE_GATE",
                    "title": "全卷单章合规红线复扫（scan_compliance）",
                    "source": "deterministic",
                    "chapters": chs,
                    "evidence": "；".join(ch_comp_evidences),
                    "repair_hint": f"返修第 {chs} 章，替换所有涉敏/现实机构称谓等合规违规词并同步元数据与快照。",
                }
            )
        if ch_hyg_fail_chs:
            chs = sorted(set(ch_hyg_fail_chs))
            extras.append(
                {
                    "check_id": "CH_HYGIENE_GATE",
                    "title": "全卷单章标点与文本卫生复扫（scan_text_hygiene）",
                    "source": "deterministic",
                    "chapters": chs,
                    "evidence": "；".join(ch_hyg_evidences),
                    "repair_hint": f"返修第 {chs} 章，清除半角标点、直角引号、非法括号、元小说词或不配对弯引号。",
                }
            )
        if ch_hash_fail_chs:
            chs = sorted(set(ch_hash_fail_chs))
            extras.append(
                {
                    "check_id": "CH_HASH_INTEGRITY",
                    "title": "章节正文与元数据/快照哈希一致性核验",
                    "source": "deterministic",
                    "chapters": chs,
                    "evidence": "；".join(ch_hash_evidences),
                    "repair_hint": f"核对第 {chs} 章磁盘正文、chapter_XXXX.meta.json 与终态快照 chapter_hashes，通过正式返修流程同步刷新。",
                }
            )
        if continuity_det_criticals or sem_blocking_continuity:
            cont_chs_set: set[int] = set()
            cont_ev_parts: List[str] = []
            cont_hint_parts: List[str] = []
            for ci in continuity_det_criticals:
                cont_chs_set.add(int(ci["prev_chapter"]))
                cont_chs_set.add(int(ci["next_chapter"]))
                cont_ev_parts.append(
                    f"[确定性 {ci['rule_id']} Ch{ci['prev_chapter']}->Ch{ci['next_chapter']}] {ci['evidence']}"
                )
                hint = str(ci.get("repair_hint") or "").strip()
                if hint and hint not in cont_hint_parts:
                    cont_hint_parts.append(hint)
            for si in sem_blocking_continuity:
                cont_chs_set.add(int(si["prev_chapter"]))
                cont_chs_set.add(int(si["next_chapter"]))
                cont_ev_parts.append(
                    f"[语义 {si['severity']}/{si['dimension']} Ch{si['prev_chapter']}->Ch{si['next_chapter']}] {si['evidence']}"
                )
                hint = str(si.get("repair_hint") or "").strip()
                if hint and hint not in cont_hint_parts:
                    cont_hint_parts.append(hint)
            cont_source = (
                "both"
                if (continuity_det_criticals and sem_blocking_continuity)
                else ("deterministic" if continuity_det_criticals else "semantic")
            )
            extras.append(
                {
                    "check_id": "CONT_ADJACENT_GAP",
                    "title": "相邻章衔接一致性检查（人物/时间/道具/钩子）",
                    "source": cont_source,
                    "chapters": sorted(cont_chs_set),
                    "evidence": "；".join(cont_ev_parts),
                    "repair_hint": "；".join(cont_hint_parts)
                    or f"返修第 {sorted(cont_chs_set)} 章接缝段落，消除跨章时间/地点/道具/钩子断层。",
                }
            )
        return extras

    # ------------------------------------------------------------------
    # Optional fail-fast: ONLY short-circuits to FAIL+LOCK (0 tokens) when
    # deterministic gates ALREADY failed. Never skips checks to pass!
    # ------------------------------------------------------------------
    has_det_vh_failure = any(det_issues[cid] for cid in VOLUME_HEALTH_CHECK_IDS)
    if fail_fast and (has_det_vh_failure or (not chapter_gate_passed) or (not continuity_passed)):
        ff_checks: List[VolumeHealthCheckItem] = []
        ff_repairs: List[Dict[str, Any]] = []
        ff_failed_labels: List[str] = []
        for cid in VOLUME_HEALTH_CHECK_IDS:
            det_ok = len(det_issues[cid]) == 0
            if det_ok:
                ff_checks.append(
                    VolumeHealthCheckItem(
                        id=cid,
                        title=VOLUME_HEALTH_CHECK_TITLES[cid],
                        status="PASS",
                        deterministic_passed=True,
                        semantic_passed=True,
                        chapters=[],
                        evidence="[fail-fast] 确定性核验通过（因其他硬门禁失败提前锁卷，未调用强模型语义复核）。",
                        repair_hint="",
                    )
                )
            else:
                ff_failed_labels.append(cid)
                chs = sorted(det_chapters[cid]) or [fallback_chapter]
                ev = f"[确定性失败] {'；'.join(det_issues[cid])}"
                hint = "；".join(dict.fromkeys(h for h in det_hints[cid] if h))
                ff_checks.append(
                    VolumeHealthCheckItem(
                        id=cid,
                        title=VOLUME_HEALTH_CHECK_TITLES[cid],
                        status="FAIL",
                        deterministic_passed=False,
                        semantic_passed=False,
                        chapters=chs,
                        evidence=ev,
                        repair_hint=hint,
                    )
                )
                ff_repairs.append(
                    {
                        "check_id": cid,
                        "title": VOLUME_HEALTH_CHECK_TITLES[cid],
                        "source": "deterministic",
                        "chapters": chs,
                        "evidence": ev,
                        "repair_hint": hint,
                    }
                )
        extra_repairs = _build_extra_repair_actions([])
        ff_repairs.extend(extra_repairs)
        for ex in extra_repairs:
            ff_failed_labels.append(str(ex["check_id"]))
        ff_summary = (
            f"[fail-fast 0-token 提前锁卷] 确定性硬门禁未通过（{', '.join(ff_failed_labels)}），"
            "已跳过强模型语义复核并保持锁卷。"
        )
        ff_report = VolumeHealthReport(
            volume_index=vol_index,
            volume_title=vol_title,
            chapter_start=ch_start,
            chapter_end=ch_end,
            verdict="FAIL",
            lock_state=LOCK_STATE_LOCKED,
            checks=ff_checks,
            repair_actions=ff_repairs,
            summary=ff_summary,
            judge_model=judge.judge_model,
            writer_model=judge.writer_model,
            report_file="",
            lock_file="",
            recorded_at=_now_shanghai_iso(),
            chapter_gate_passed=chapter_gate_passed,
            chapter_gate_audit=chapter_gate_audit,
            ledger_audit=ledger_audit_summary,
            continuity_passed=continuity_passed,
            continuity_audit=continuity_audit_summary,
        )
        save_volume_health_result(audit_path, ff_report)
        return ff_report

    deterministic_summary: Dict[str, Any] = {
        "volume_index": vol_index,
        "chapter_start": ch_start,
        "chapter_end": ch_end,
        "evaluated_chapters": [ch for ch, _ in sorted_chapters],
        "prior_window_chapters": [ch for ch, _ in sorted_prior],
        "u1_volume_hints": {
            "antagonist_motive": str(getattr(volume_spec, "antagonist_motive", "") or ""),
            "new_gameplay": str(getattr(volume_spec, "new_gameplay", "") or ""),
            "mainline_step": str(getattr(volume_spec, "mainline_step", "") or ""),
            "daily_case_quota": getattr(volume_spec, "daily_case_quota", None),
            "fugitive_case_quota": getattr(volume_spec, "fugitive_case_quota", None),
            "forbidden_from_prev_volume": list(
                getattr(volume_spec, "forbidden_from_prev_volume", []) or []
            ),
        },
        "checks": {
            cid: {
                "passed": len(det_issues[cid]) == 0,
                "issues": list(det_issues[cid]),
                "chapters": sorted(det_chapters[cid]),
            }
            for cid in VOLUME_HEALTH_CHECK_IDS
        },
        "l1_hits": [h.to_dict() for h in l1_hits],
        "numeric_balances": dict(numeric_balances),
        "chapter_gate_passed": chapter_gate_passed,
        "chapter_gate_failed_chapters": sorted(
            set(ch_static_fail_chs + ch_comp_fail_chs + ch_hyg_fail_chs + ch_hash_fail_chs)
        ),
        "ledger_audit": ledger_audit_summary,
        "continuity_audit": continuity_audit_summary,
    }

    judge_result = judge.volume_health_review(
        [text for _, text in sorted_chapters],
        volume_card,
        prev_volume_card=prev_volume_card,
        cast_cards=relevant_cast_cards,
        deterministic_summary=deterministic_summary,
    )

    # ------------------------------------------------------------------
    # Stage 2B: Chunked Strong-Judge Ledger Alignment Audit (> threshold or explicit)
    # ------------------------------------------------------------------
    run_detailed_ledger = (
        enable_detailed_ledger_audit
        if enable_detailed_ledger_audit is not None
        else (len(sorted_chapters) > DETAILED_AUDIT_CHAPTER_THRESHOLD)
    )
    vh6_detailed_ledger_issues: List[Dict[str, Any]] = []
    if run_detailed_ledger:
        ledger_judge_entries: List[Dict[str, Any]] = []
        for entry in ledger_manifest["chapters"]:
            ch_no = int(entry["chapter"])
            has_nonzero_mut = any(
                float(m.get("delta", 0.0)) != 0.0 for m in entry.get("ledger_mutations", [])
            )
            if has_nonzero_mut or entry.get("deterministic_flags"):
                ledger_judge_entries.append(
                    {
                        "chapter": ch_no,
                        "title": entry.get("title", ""),
                        "text": chapter_texts_map[ch_no],
                        "ledger_mutations": entry["ledger_mutations"],
                        "deterministic_flags": entry["deterministic_flags"],
                        "evidence_sentences": entry["evidence_sentences"],
                    }
                )
        for start_idx in range(0, len(ledger_judge_entries), LEDGER_AUDIT_BATCH_SIZE):
            batch = ledger_judge_entries[start_idx : start_idx + LEDGER_AUDIT_BATCH_SIZE]
            la_res = judge.ledger_alignment_review(batch)
            ledger_audit_summary["semantic_reviews"].append(
                {
                    "chapters": [int(e["chapter"]) for e in batch],
                    "verdict": la_res.verdict,
                    "issues": list(la_res.issues),
                    "summary": la_res.summary,
                }
            )
            if la_res.verdict == "FAIL":
                vh6_detailed_ledger_issues.extend(la_res.issues)

    # ------------------------------------------------------------------
    # Stage 2C: Chunked Strong-Judge Adjacent Continuity Audit (> threshold or explicit)
    # ------------------------------------------------------------------
    run_detailed_continuity = (
        enable_detailed_continuity_audit
        if enable_detailed_continuity_audit is not None
        else (len(sorted_chapters) > DETAILED_AUDIT_CHAPTER_THRESHOLD)
    )
    sem_blocking_continuity: List[Dict[str, Any]] = []
    if run_detailed_continuity and adjacent_slices:
        for start_idx in range(0, len(adjacent_slices), CONTINUITY_AUDIT_BATCH_SIZE):
            batch_slices = adjacent_slices[start_idx : start_idx + CONTINUITY_AUDIT_BATCH_SIZE]
            cr_res = judge.continuity_review(batch_slices)
            for issue in cr_res.issues:
                continuity_audit_summary["semantic_issues"].append(dict(issue))
                if str(issue.get("severity", "")).upper() in ("P0", "P1"):
                    sem_blocking_continuity.append(dict(issue))
            if cr_res.verdict == "FAIL":
                continuity_audit_summary["semantic_passed"] = False
                continuity_passed = False

    # ------------------------------------------------------------------
    # Stage 3: Merge Deterministic & Semantic Verdicts + Atomic Persist
    # ------------------------------------------------------------------
    sem_by_id: Dict[str, Dict[str, Any]] = {
        str(item["id"]): item for item in judge_result.checks
    }

    merged_checks: List[VolumeHealthCheckItem] = []
    repair_actions: List[Dict[str, Any]] = []
    det_failed_ids: List[str] = []

    for cid in VOLUME_HEALTH_CHECK_IDS:
        sem_item = sem_by_id[cid]
        det_passed = len(det_issues[cid]) == 0
        sem_passed = sem_item["status"] == "PASS"
        extra_sem_evs: List[str] = []
        extra_sem_hints: List[str] = []
        extra_sem_chs: set[int] = set()

        if cid == "VH_06_LEDGER_AND_DEBT_MATH" and vh6_detailed_ledger_issues:
            sem_passed = False
            for li in vh6_detailed_ledger_issues:
                extra_sem_chs.add(int(li["chapter"]))
                extra_sem_evs.append(
                    f"[分片账实审计 Ch{li['chapter']}/{li['ledger_key']}] {li['evidence']}"
                )
                hint = str(li.get("repair_hint") or "").strip()
                if hint and hint not in extra_sem_hints:
                    extra_sem_hints.append(hint)

        if not det_passed:
            det_failed_ids.append(cid)

        final_status = "PASS" if (det_passed and sem_passed) else "FAIL"
        sem_chs = [c for c in sem_item["chapters"] if _is_strict_int(c) and c >= 1]
        combined_chs = sorted(det_chapters[cid] | set(sem_chs) | extra_sem_chs)
        if final_status == "FAIL" and not combined_chs:
            combined_chs = [fallback_chapter]

        sem_ev = str(sem_item["evidence"]).strip()
        if extra_sem_evs:
            sem_ev = f"{sem_ev} | {'；'.join(extra_sem_evs)}" if sem_ev else "；".join(extra_sem_evs)

        if not det_passed and not sem_passed:
            evidence = f"[确定性失败] {'；'.join(det_issues[cid])} | [语义复核失败] {sem_ev}"
        elif not det_passed:
            evidence = f"[确定性失败] {'；'.join(det_issues[cid])} | [语义复核] {sem_ev}"
        elif not sem_passed:
            evidence = f"[语义复核失败] {sem_ev}"
        else:
            evidence = sem_ev

        if final_status == "PASS":
            repair_hint = ""
        else:
            hint_parts: List[str] = []
            if not det_passed:
                for h in det_hints[cid]:
                    if h and h not in hint_parts:
                        hint_parts.append(h)
            if not sem_passed:
                sem_hint = str(sem_item.get("repair_hint") or "").strip()
                if sem_hint and sem_hint not in hint_parts:
                    hint_parts.append(sem_hint)
                for eh in extra_sem_hints:
                    if eh and eh not in hint_parts:
                        hint_parts.append(eh)
            repair_hint = "；".join(hint_parts)

        check_item = VolumeHealthCheckItem(
            id=cid,
            title=VOLUME_HEALTH_CHECK_TITLES[cid],
            status=final_status,
            deterministic_passed=det_passed,
            semantic_passed=sem_passed,
            chapters=combined_chs,
            evidence=evidence,
            repair_hint=repair_hint,
        )
        merged_checks.append(check_item)

        if final_status == "FAIL":
            source = (
                "both"
                if (not det_passed and not sem_passed)
                else ("deterministic" if not det_passed else "semantic")
            )
            repair_actions.append(
                {
                    "check_id": cid,
                    "title": check_item.title,
                    "source": source,
                    "chapters": list(combined_chs),
                    "evidence": evidence,
                    "repair_hint": repair_hint,
                }
            )

    extra_gate_repairs = _build_extra_repair_actions(sem_blocking_continuity)
    repair_actions.extend(extra_gate_repairs)

    all_passed = (
        len(repair_actions) == 0
        and chapter_gate_passed
        and continuity_passed
        and all(c.status == "PASS" for c in merged_checks)
    )
    if all_passed:
        verdict = "PASS"
        lock_state = LOCK_STATE_PASSED
        summary = judge_result.summary
    else:
        verdict = "FAIL"
        lock_state = LOCK_STATE_LOCKED
        hard_fail_labels = list(det_failed_ids) + [
            str(a["check_id"]) for a in extra_gate_repairs
        ]
        if hard_fail_labels and judge_result.verdict == "PASS":
            summary = f"[硬门禁未通过: {', '.join(hard_fail_labels)}] {judge_result.summary}"
        elif extra_gate_repairs:
            extra_labels = ", ".join(str(a["check_id"]) for a in extra_gate_repairs)
            summary = f"[附加门禁未通过: {extra_labels}] {judge_result.summary}"
        else:
            summary = judge_result.summary

    report = VolumeHealthReport(
        volume_index=vol_index,
        volume_title=vol_title,
        chapter_start=ch_start,
        chapter_end=ch_end,
        verdict=verdict,
        lock_state=lock_state,
        checks=merged_checks,
        repair_actions=repair_actions,
        summary=summary,
        judge_model=judge.judge_model,
        writer_model=judge.writer_model,
        report_file="",
        lock_file="",
        recorded_at=_now_shanghai_iso(),
        chapter_gate_passed=chapter_gate_passed,
        chapter_gate_audit=chapter_gate_audit,
        ledger_audit=ledger_audit_summary,
        continuity_passed=continuity_passed,
        continuity_audit=continuity_audit_summary,
    )
    save_volume_health_result(audit_path, report)
    return report


__all__ = [
    "CONTINUITY_AUDIT_BATCH_SIZE",
    "DETAILED_AUDIT_CHAPTER_THRESHOLD",
    "LEDGER_AUDIT_BATCH_SIZE",
    "LOCK_STATE_LOCKED",
    "LOCK_STATE_PASSED",
    "VOLUME_HEALTH_CHECK_IDS",
    "VOLUME_HEALTH_CHECK_TITLES",
    "VolumeHealthCheckItem",
    "VolumeHealthLockError",
    "VolumeHealthReport",
    "assert_previous_volume_unlocked",
    "load_volume_locks",
    "run_volume_health_check",
    "save_volume_health_result",
]
