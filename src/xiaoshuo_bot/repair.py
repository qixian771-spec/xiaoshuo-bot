"""Formal chapter repair orchestrator, ledger-only calibration, and full-chain snapshot sync.

Implements the closed-loop repair workflow:
1. Outline patch application with zero-residue validation (cleaning stale events/ledger_mutations/
   location_time/cliffhanger_hook/stop_condition/segment_comment_cue/character_mutations) + archive backup.
2. Bidirectional continuity hard constraints (N-1 tail + N+1 head) injected into PromptCompiler via engine.
3. Full single-chapter rewrite via NovelGenerationEngine, OR --sync-only rescan, OR --calibrate-ledger
   (update ledger_mutations + reason to match actual prose without rewriting text).
4. Cross-family strong-judge ledger alignment review + (N-1, N) and (N, N+1) continuity review.
   On (N, N+1) conflict: write conflict report and block by default (CLI exit code 3); only cascade
   to rewrite N+1 when ``cascade_next=True`` and depth < ``max_cascade_depth`` (default 1, hard cap 3).
5. Memory-first full-chain WorldState & MemoryPyramid replay + SHA256 verification before any atomic
   disk replacement (if validation fails, original snapshots on disk remain untouched), manuscript
   rebuild, and forced volume lock invalidation (``REPAIRED_RECHECK_REQUIRED``).
"""

from __future__ import annotations

from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from .blueprint import BookBlueprint, load_blueprint
from .checker import AITicChecker
from .continuity import (
    AdjacentChapterSlice,
    extract_adjacent_slice,
    format_boundary_excerpt,
    run_deterministic_continuity_check,
)
from .engine import (
    ARC_REVIEW_PENDING_REPAIR_FILENAME,
    NovelGenerationEngine,
    ProductionGateFailure,
    _archive_file,
    _chapter_meta_path,
    _compute_sha256,
    _now_shanghai_iso,
    _now_shanghai_stamp,
    _resolve_memory_path,
    _resolve_snapshot_path,
    _scan_completed_chapters,
    _write_json_atomic,
    _write_text_atomic,
    rebuild_manuscript_artifacts,
)
from .production import build_production_engine
from .story_facts import invalidate_fact_snapshots_after
from .judge import PairwiseJudge
from .ledger_audit import run_deterministic_ledger_check
from .llm.base import LLMProvider
from .llm.router import RoleModelRouter
from .loader import ProjectValidationError, load_project
from .memory import MemoryPyramid
from .models import (
    NovelProject,
    SHANGHAI_TZ,
    SceneOutline,
    WorldStateSnapshot,
    resolve_chapter_path,
)
from .sanitizers import scan_compliance, scan_text_hygiene
from .state import WorldStateError, WorldStateManager
from .volume_health import (
    LOCK_STATE_LOCKED,
    VolumeHealthReport,
    load_volume_locks,
)

DEFAULT_MAX_CASCADE_DEPTH: int = 1
HARD_MAX_CASCADE_DEPTH: int = 3

REPAIR_EXIT_OK: int = 0
REPAIR_EXIT_GATE_FAILED: int = 2
REPAIR_EXIT_CONTINUITY_BLOCKED: int = 3

_REQUIRED_FIELDS_WHEN_EVENTS_CHANGED: Tuple[str, ...] = (
    "ledger_mutations",
    "location_time",
    "cliffhanger_hook",
    "segment_comment_cue",
    "stop_condition",
)

_LEDGER_ONLY_ALLOWED_KEYS = frozenset(
    {"ledger_mutations", "keep_fields", "repair_note", "mode", "chapter"}
)

_NON_OUTLINE_PATCH_KEYS = frozenset(
    {"chapter", "keep_fields", "repair_directives", "repair_note", "mode"}
)


class RepairPatchValidationError(ValueError):
    """Raised when an outline repair patch leaves stale fields or violates ledger reason contracts."""


class RepairGateError(RuntimeError):
    """Raised when a repair step fails static/compliance/hygiene/ledger/upstream-continuity/replay gates."""


class RepairContinuityBlockedError(RuntimeError):
    """Raised when repairing chapter N causes an (N, N+1) continuity conflict and cascade is blocked."""

    def __init__(
        self,
        message: str,
        *,
        chapter: int,
        next_chapter: int,
        conflict_report_file: str | Path,
        issues: Sequence[Mapping[str, Any]],
        repaired_chapters: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(message)
        self.chapter: int = int(chapter)
        self.next_chapter: int = int(next_chapter)
        self.conflict_report_file: str = str(conflict_report_file)
        self.issues: List[Dict[str, Any]] = [dict(i) for i in issues]
        self.repaired_chapters: List[int] = [int(c) for c in (repaired_chapters or [])]


@dataclass(frozen=True)
class RepairPatchSpec:
    """Validated per-chapter outline repair patch."""

    chapter: int
    fields: Dict[str, Any]
    keep_fields: Tuple[str, ...] = ()
    repair_directives: Tuple[str, ...] = ()
    repair_note: str = ""
    mode: str = "rewrite"  # "rewrite" | "calibrate_ledger"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _write_bytes_atomic(path: Path, data: bytes, *, require_nonempty: bool = True) -> None:
    """Atomically write exact raw bytes without OS newline translation (prevents CRLF -> CRCRLF on Windows)."""
    if require_nonempty and not data:
        raise ValueError(f"Refusing to write empty bytes to '{path}'.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _load_world_state_snapshot(path: Path) -> WorldStateSnapshot:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RepairGateError(f"Failed to load snapshot '{path}': {exc}") from exc
    if not isinstance(raw, MappingABC):
        raise RepairGateError(f"Snapshot '{path}' must be a JSON object, got {type(raw).__name__}.")
    return WorldStateSnapshot.from_dict(dict(raw))


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_max_cascade_depth(max_cascade_depth: int) -> int:
    if not _is_strict_int(max_cascade_depth):
        raise ValueError(
            f"max_cascade_depth must be an int in [1, {HARD_MAX_CASCADE_DEPTH}], "
            f"got {max_cascade_depth!r}."
        )
    if max_cascade_depth < 1 or max_cascade_depth > HARD_MAX_CASCADE_DEPTH:
        raise ValueError(
            f"max_cascade_depth must be between 1 and {HARD_MAX_CASCADE_DEPTH} (hard cap), "
            f"got {max_cascade_depth}."
        )
    return int(max_cascade_depth)


def _validate_ledger_mutations_list(raw_muts: Any, *, chapter: int) -> List[Dict[str, Any]]:
    if raw_muts is None or isinstance(raw_muts, (str, bytes)) or not isinstance(raw_muts, SequenceABC):
        raise RepairPatchValidationError(
            f"Chapter {chapter}: 'ledger_mutations' must be a list (pass [] explicitly to clear)."
        )
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_muts):
        if not isinstance(item, MappingABC):
            raise RepairPatchValidationError(
                f"Chapter {chapter}: ledger_mutations[{idx}] must be a mapping, got {type(item).__name__}."
            )
        key = str(item.get("ledger_key") or "").strip()
        if not key:
            raise RepairPatchValidationError(
                f"Chapter {chapter}: ledger_mutations[{idx}] missing non-empty 'ledger_key'."
            )
        delta = item.get("delta")
        if not _is_finite_number(delta):
            raise RepairPatchValidationError(
                f"Chapter {chapter}: ledger_mutations[{idx}].delta must be a finite number, got {delta!r}."
            )
        delta_f = float(delta)
        reason = str(item.get("reason") or "").strip()
        if delta_f != 0.0 and not reason:
            raise RepairPatchValidationError(
                f"Chapter {chapter}: non-zero ledger_mutations[{idx}] ({key} {delta_f:+g}) "
                "MUST specify a non-empty 'reason' explaining the concrete in-prose event."
            )
        entry: Dict[str, Any] = {
            "ledger_key": key,
            "delta": delta_f,
            "reason": reason,
        }
        if "breakthrough" in item:
            if not isinstance(item["breakthrough"], bool):
                raise RepairPatchValidationError(
                    f"Chapter {chapter}: ledger_mutations[{idx}].breakthrough must be a bool."
                )
            entry["breakthrough"] = item["breakthrough"]
        normalized.append(entry)
    return normalized


def _volume_sort_key(path: Path) -> Tuple[int, str]:
    m = re.search(r"vol_(\d+)", path.stem)
    return (int(m.group(1)) if m else 999999, path.name)


def _discover_outline_files(project_dir: Path) -> List[Path]:
    outline_file = project_dir / "outline.yaml"
    outline_dir = project_dir / "outline"
    vol_files = (
        sorted(outline_dir.glob("vol_*.yaml"), key=_volume_sort_key)
        if outline_dir.is_dir()
        else []
    )
    if outline_file.exists() and vol_files:
        raise RepairPatchValidationError(
            f"Ambiguous outline layout in '{project_dir}': both 'outline.yaml' and 'outline/vol_*.yaml' exist."
        )
    if outline_file.exists():
        return [outline_file]
    if vol_files:
        return vol_files
    raise RepairPatchValidationError(
        f"Missing required outline.yaml or outline/vol_*.yaml in '{project_dir}'."
    )


def load_repair_patch_file(patch_path: str | Path) -> Dict[int, Dict[str, Any]]:
    """Load a YAML or JSON chapter repair patch file into ``{chapter_no: patch_dict}``."""
    p = Path(patch_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Repair patch file does not exist: '{p}'.")
    try:
        raw_text = p.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise RepairPatchValidationError(
            f"Failed to parse repair patch file '{p}': {exc}"
        ) from exc
    if not isinstance(data, MappingABC):
        raise RepairPatchValidationError(
            f"Repair patch file '{p}' must parse to a YAML/JSON object, got {type(data).__name__}."
        )

    parsed: Dict[int, Dict[str, Any]] = {}
    if "chapters" in data and isinstance(data["chapters"], MappingABC):
        for raw_k, raw_v in data["chapters"].items():
            try:
                ch_no = int(raw_k)
            except (TypeError, ValueError) as exc:
                raise RepairPatchValidationError(
                    f"Invalid chapter key {raw_k!r} in '{p}'."
                ) from exc
            if ch_no < 1:
                raise RepairPatchValidationError(f"Chapter number must be >= 1, got {ch_no}.")
            if not isinstance(raw_v, MappingABC):
                raise RepairPatchValidationError(
                    f"Chapter {ch_no} patch in '{p}' must be a mapping."
                )
            if ch_no in parsed:
                raise RepairPatchValidationError(f"Duplicate chapter {ch_no} in '{p}'.")
            parsed[ch_no] = dict(raw_v)
    elif "patches" in data and isinstance(data["patches"], SequenceABC) and not isinstance(
        data["patches"], (str, bytes)
    ):
        for idx, item in enumerate(data["patches"]):
            if not isinstance(item, MappingABC):
                raise RepairPatchValidationError(
                    f"patches[{idx}] in '{p}' must be a mapping."
                )
            raw_ch = item.get("chapter")
            if not _is_strict_int(raw_ch) or raw_ch < 1:
                raise RepairPatchValidationError(
                    f"patches[{idx}] in '{p}' missing integer 'chapter' >= 1, got {raw_ch!r}."
                )
            if raw_ch in parsed:
                raise RepairPatchValidationError(f"Duplicate chapter {raw_ch} in '{p}'.")
            parsed[int(raw_ch)] = dict(item)
    else:
        raise RepairPatchValidationError(
            f"Repair patch file '{p}' must contain either 'chapters: {{...}}' mapping or 'patches: [...]' list."
        )

    if not parsed:
        raise RepairPatchValidationError(f"Repair patch file '{p}' contains no chapter patches.")
    return parsed


def _backup_file_to_archive(src: Path, output_dir: Path, run_stamp: str, *, rel_subdir: str = "") -> Optional[Path]:
    if not src.exists() or not src.is_file():
        return None
    if rel_subdir:
        target_dir = output_dir / "_archive" / run_stamp / rel_subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / src.name
        shutil.copy2(src, dest)
        return dest
    return _archive_file(src, output_dir, run_stamp)


def apply_outline_repair_patch(
    project_dir: str | Path,
    patches: Mapping[int, Mapping[str, Any]],
    *,
    output_dir: str | Path,
    run_stamp: Optional[str] = None,
    ledger_only: bool = False,
) -> Dict[str, Any]:
    """Validate and atomically apply zero-residue outline patches; rolls back cleanly on any error."""
    proj_path = Path(project_dir).resolve()
    out_path = Path(output_dir).resolve()
    if not proj_path.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: '{proj_path}'.")
    if not isinstance(patches, MappingABC) or not patches:
        raise RepairPatchValidationError("patches must be a non-empty Mapping[int, Mapping[str, Any]].")

    stamp = run_stamp or _now_shanghai_stamp()
    outline_files = _discover_outline_files(proj_path)

    # 1. Load all outline YAML files into memory and index chapter -> (file_path, scene_index)
    file_raw_bytes: Dict[Path, bytes] = {}
    file_docs: Dict[Path, Dict[str, Any]] = {}
    chapter_loc: Dict[int, Tuple[Path, int]] = {}
    for ofile in outline_files:
        raw_bytes = ofile.read_bytes()
        file_raw_bytes[ofile] = raw_bytes
        try:
            doc = yaml.safe_load(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise RepairPatchValidationError(
                f"Failed to parse outline file '{ofile}': {exc}"
            ) from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("scenes"), list):
            raise RepairPatchValidationError(
                f"Invalid outline structure in '{ofile}': expected mapping with 'scenes' list."
            )
        file_docs[ofile] = doc
        for idx, sc in enumerate(doc["scenes"]):
            if isinstance(sc, dict) and _is_strict_int(sc.get("chapter")):
                chapter_loc[int(sc["chapter"])] = (ofile, idx)

    # 2. Strictly validate EVERY chapter patch in memory before touching disk
    directives_by_chapter: Dict[int, List[str]] = {}
    modified_files: set[Path] = set()
    updated_chapters: List[int] = []

    for raw_ch, raw_patch in sorted(patches.items(), key=lambda kv: int(kv[0])):
        if not _is_strict_int(raw_ch) or raw_ch < 1:
            raise RepairPatchValidationError(f"Patch chapter must be int >= 1, got {raw_ch!r}.")
        ch = int(raw_ch)
        if not isinstance(raw_patch, MappingABC):
            raise RepairPatchValidationError(f"Chapter {ch} patch must be a mapping.")
        if ch not in chapter_loc:
            raise RepairPatchValidationError(
                f"Chapter {ch} does not exist in project outline files {[f.name for f in outline_files]}."
            )

        ofile, sc_idx = chapter_loc[ch]
        orig_scene: Dict[str, Any] = file_docs[ofile]["scenes"][sc_idx]
        patch_dict = dict(raw_patch)

        raw_keep = patch_dict.get("keep_fields") or ()
        if isinstance(raw_keep, (str, bytes)) or not isinstance(raw_keep, SequenceABC):
            raise RepairPatchValidationError(
                f"Chapter {ch}: 'keep_fields' must be a list of field names."
            )
        keep_fields = {str(f).strip() for f in raw_keep if str(f).strip()}

        raw_dirs = patch_dict.get("repair_directives") or ()
        if isinstance(raw_dirs, (str, bytes)) or not isinstance(raw_dirs, SequenceABC):
            raise RepairPatchValidationError(
                f"Chapter {ch}: 'repair_directives' must be a list of strings."
            )
        ch_dirs = [str(d).strip() for d in raw_dirs if str(d).strip()]
        if ch_dirs:
            directives_by_chapter[ch] = ch_dirs

        if ledger_only:
            disallowed = set(patch_dict.keys()) - _LEDGER_ONLY_ALLOWED_KEYS
            if disallowed:
                raise RepairPatchValidationError(
                    f"Chapter {ch}: ledger-only calibration patch forbids non-ledger field(s) "
                    f"{sorted(disallowed)}; only 'ledger_mutations' may be updated."
                )
            if "ledger_mutations" not in patch_dict:
                raise RepairPatchValidationError(
                    f"Chapter {ch}: ledger-only calibration patch MUST explicitly provide 'ledger_mutations'."
                )

        if "events" in patch_dict:
            raw_events = patch_dict["events"]
            if (
                raw_events is None
                or isinstance(raw_events, (str, bytes))
                or not isinstance(raw_events, SequenceABC)
                or len(raw_events) == 0
                or not all(isinstance(e, str) and e.strip() for e in raw_events)
            ):
                raise RepairPatchValidationError(
                    f"Chapter {ch}: 'events' must be a non-empty list of non-empty strings."
                )

            missing_required: List[str] = []
            for req_field in _REQUIRED_FIELDS_WHEN_EVENTS_CHANGED:
                if req_field not in patch_dict and req_field not in keep_fields:
                    missing_required.append(req_field)
            orig_char_muts = orig_scene.get("character_mutations")
            if (
                orig_char_muts
                and "character_mutations" not in patch_dict
                and "character_mutations" not in keep_fields
            ):
                missing_required.append("character_mutations")
            if missing_required:
                raise RepairPatchValidationError(
                    f"Chapter {ch}: modifying 'events' requires explicit cleanup/update of stale outline "
                    f"fields {missing_required} (or explicit declaration in 'keep_fields' whitelist); "
                    "refusing to leave stale ledger_mutations/location_time/hooks behind."
                )

        if "ledger_mutations" in patch_dict:
            patch_dict["ledger_mutations"] = _validate_ledger_mutations_list(
                patch_dict["ledger_mutations"], chapter=ch
            )

        # Apply validated fields onto in-memory scene copy
        for k, v in patch_dict.items():
            if k in _NON_OUTLINE_PATCH_KEYS:
                continue
            orig_scene[k] = v
        modified_files.add(ofile)
        updated_chapters.append(ch)

    # 3. Backup original outline files to _archive/<stamp>/project_outline/
    archived_outlines: List[str] = []
    for ofile in sorted(modified_files):
        arch = _backup_file_to_archive(ofile, out_path, stamp, rel_subdir="project_outline")
        if arch is not None:
            archived_outlines.append(str(arch))

    # 4. Atomically write updated outline files and verify via load_project; roll back on error
    try:
        for ofile in sorted(modified_files):
            serialized = yaml.safe_dump(
                file_docs[ofile],
                allow_unicode=True,
                sort_keys=False,
            )
            _write_text_atomic(ofile, serialized, require_nonempty=True)
        # Re-validate entire project against loader schema
        load_project(proj_path)
    except Exception as exc:
        # Strict rollback so failed patches NEVER leave corrupted outline files on disk
        for ofile in sorted(modified_files):
            _write_bytes_atomic(ofile, file_raw_bytes[ofile], require_nonempty=True)
        raise RepairPatchValidationError(
            f"Outline patch failed post-write project validation and was rolled back: {exc}"
        ) from exc

    return {
        "updated_chapters": sorted(updated_chapters),
        "modified_files": [str(f) for f in sorted(modified_files)],
        "archived_files": archived_outlines,
        "directives_by_chapter": directives_by_chapter,
        "archive_stamp": stamp,
    }


def invalidate_volume_lock_after_repair(
    audit_dir: str | Path,
    volume_index: int,
    *,
    repaired_chapters: Sequence[int],
    reason_code: str = "REPAIRED_RECHECK_REQUIRED",
    volume_title: str = "",
    chapter_start: int = 0,
    chapter_end: int = 0,
) -> Path:
    """Force volume lock into LOCKED_NEEDS_REPAIR so no repaired volume bypasses full volume-check."""
    if not _is_strict_int(volume_index) or volume_index < 1:
        raise ValueError(f"volume_index must be int >= 1, got {volume_index!r}.")
    audit_path = Path(audit_dir).resolve()
    audit_path.mkdir(parents=True, exist_ok=True)
    locks = load_volume_locks(audit_path)
    existing = locks["volumes"].get(str(volume_index), {})
    now_iso = _now_shanghai_iso()
    ch_list = sorted({int(c) for c in repaired_chapters})

    locks["volumes"][str(volume_index)] = {
        "volume_index": int(volume_index),
        "volume_title": str(volume_title or existing.get("volume_title") or f"第{volume_index}卷"),
        "chapter_start": int(chapter_start or existing.get("chapter_start") or (min(ch_list) if ch_list else 1)),
        "chapter_end": int(chapter_end or existing.get("chapter_end") or (max(ch_list) if ch_list else 1)),
        "verdict": "FAIL",
        "lock_state": LOCK_STATE_LOCKED,
        "chapter_gate_passed": False,
        "continuity_passed": False,
        "failed_checks": [reason_code],
        "repair_actions": [
            {
                "check_id": reason_code,
                "title": "返修后强制重检锁卷",
                "source": "repair",
                "chapters": ch_list,
                "evidence": f"第 {volume_index} 卷章节 {ch_list} 已发生返修/账本校准，原体检结论自动失效。",
                "repair_hint": f"请执行 xiaoshuo-bot volume-check --volume {volume_index} 完成全量门禁复核以解锁。",
            }
        ],
        "summary": f"第 {volume_index} 卷章节 {ch_list} 返修完成，已强制重置为锁卷状态（{reason_code}），须重跑全量 volume-check 解锁。",
        "judge_model": str(existing.get("judge_model") or ""),
        "writer_model": str(existing.get("writer_model") or ""),
        "report_file": str(existing.get("report_file") or ""),
        "recorded_at": now_iso,
    }
    locks["updated_at"] = now_iso
    lock_path = audit_path / "volume_locks.json"
    _write_json_atomic(lock_path, locks)
    return lock_path


def _resolve_volumes_for_chapters(
    project: NovelProject,
    chapters: Sequence[int],
    blueprint: Optional[BookBlueprint] = None,
) -> Dict[int, Dict[str, Any]]:
    """Map affected volume_index -> {title, chapter_start, chapter_end, chapters}."""
    by_vol: Dict[int, Dict[str, Any]] = {}
    scene_map = {s.chapter: s for s in project.scenes}
    for ch in sorted({int(c) for c in chapters}):
        v_idx: Optional[int] = None
        v_title = ""
        v_start = ch
        v_end = ch
        if blueprint is not None:
            for vs in blueprint.volumes:
                if vs.chapter_start <= ch <= vs.chapter_end:
                    v_idx = vs.index
                    v_title = vs.title
                    v_start = vs.chapter_start
                    v_end = vs.chapter_end
                    break
        if v_idx is None:
            sc = scene_map.get(ch)
            v_idx = int(sc.volume) if sc is not None else int(project.meta.volume_index)
            v_title = f"第{v_idx}卷"
        bucket = by_vol.setdefault(
            v_idx,
            {
                "volume_index": v_idx,
                "volume_title": v_title,
                "chapter_start": v_start,
                "chapter_end": v_end,
                "chapters": [],
            },
        )
        bucket["chapters"].append(ch)
    return by_vol


def sync_chapter_metadata_and_snapshots(
    *,
    project: NovelProject,
    output_dir: str | Path,
    repaired_chapters: Sequence[int],
    blueprint: Optional[BookBlueprint] = None,
    run_stamp: Optional[str] = None,
    invalidate_locks: bool = True,
) -> Dict[str, Any]:
    """Memory-first full-chain WorldState/MemoryPyramid replay + SHA256 verification -> atomic commit.

    Strict atomicity invariant:
    - All chapters ``min(repaired_chapters)..max_completed_on_disk`` are validated and replayed in
      memory FIRST, followed by ``verify_chapter_hashes(locked_only=False)``.
    - If ANY chapter fails 5D validation (underflow, cap lock, missing foreshadow evidence, missing
      chapter file, etc.), an exception is raised BEFORE touching any existing snapshot or meta file
      on disk.
    - Only after memory validation succeeds 100% are old artifacts archived into ``_archive/<stamp>/``
      and replaced atomically.
    """
    if not repaired_chapters:
        raise ValueError("repaired_chapters must be a non-empty sequence of positive integers.")
    target_set = sorted({int(c) for c in repaired_chapters})
    if any(c < 1 for c in target_set):
        raise ValueError(f"All repaired_chapters must be >= 1, got {target_set!r}.")

    out_path = Path(output_dir).resolve()
    chapters_dir = out_path / "chapters"
    snapshots_dir = out_path / "snapshots"
    audit_dir = out_path / "audit"
    if not chapters_dir.is_dir():
        raise FileNotFoundError(f"Chapters directory does not exist: '{chapters_dir}'.")
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(f"Snapshots directory does not exist: '{snapshots_dir}'.")

    stamp = run_stamp or _now_shanghai_stamp()
    all_on_disk = _scan_completed_chapters(chapters_dir)
    if not all_on_disk:
        raise FileNotFoundError(f"No chapter files found in '{chapters_dir}'.")

    disk_by_ch: Dict[int, Path] = {ch: p for ch, p in all_on_disk}
    max_ch = max(disk_by_ch.keys())
    from_ch = min(target_set)
    for ch in target_set:
        if ch not in disk_by_ch:
            raise FileNotFoundError(
                f"Repaired chapter {ch:04d} text file missing from '{chapters_dir}'."
            )

    scene_map = {s.chapter: s for s in project.scenes}
    replay_range = [ch for ch in range(from_ch, max_ch + 1) if ch in disk_by_ch]
    missing_in_range = [ch for ch in range(from_ch, max_ch + 1) if ch not in disk_by_ch]
    if missing_in_range:
        raise RepairGateError(
            f"Cannot replay snapshot chain {from_ch}..{max_ch}: missing chapter file(s) {missing_in_range}."
        )

    # 1. Stage updated chapter metadata dicts in memory (do NOT write yet)
    now_iso = _now_shanghai_iso()
    staged_metas: Dict[int, Tuple[Path, Dict[str, Any]]] = {}
    disk_texts: Dict[int, str] = {}
    disk_hashes: Dict[int, str] = {}
    for ch in replay_range:
        raw_text = disk_by_ch[ch].read_text(encoding="utf-8")
        if not raw_text.strip():
            raise RepairGateError(f"Chapter {ch:04d} file '{disk_by_ch[ch]}' is empty.")
        digest = _compute_sha256(raw_text)
        disk_texts[ch] = raw_text
        disk_hashes[ch] = digest

    for ch in target_set:
        raw_text = disk_texts[ch]
        digest = disk_hashes[ch]
        meta_path = _chapter_meta_path(chapters_dir, ch)
        if meta_path.is_file():
            try:
                meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RepairGateError(
                    f"Existing chapter metadata '{meta_path}' is corrupted: {exc}"
                ) from exc
            if not isinstance(meta_obj, dict):
                raise RepairGateError(f"Existing chapter metadata '{meta_path}' is not a JSON object.")
        else:
            sc = scene_map.get(ch)
            meta_obj = {
                "chapter": ch,
                "public_title": str((sc.public_title or sc.internal_title) if sc else f"第{ch}章"),
                "author_note": "",
                "locked": bool(sc.locked) if sc else True,
                "scene_id": sc.scene_id if sc else f"ch{ch:04d}",
            }
        meta_obj["body"] = raw_text
        meta_obj["sha256"] = digest
        meta_obj["updated_at"] = now_iso
        # Self-consistency assertion in memory
        if _compute_sha256(meta_obj["body"]) != meta_obj["sha256"] or meta_obj["sha256"] != digest:
            raise AssertionError(f"Chapter {ch:04d} staged meta hash invariant failed.")
        staged_metas[ch] = (meta_path, meta_obj)

    # 2. Load baseline WorldState & MemoryPyramid from chapter (from_ch - 1) in memory
    ws = WorldStateManager(project)
    mem = MemoryPyramid()
    entity_names: Dict[str, str] = {cid: c.name for cid, c in project.characters.items()}
    for aid, a in project.assets.items():
        entity_names[aid] = a.name
        mem.register_entity_name(aid, a.name, "asset")
    for cid, c in project.characters.items():
        mem.register_entity_name(cid, c.name, "character")

    if from_ch > 1:
        base_snap_path = _resolve_snapshot_path(snapshots_dir, from_ch - 1)
        if base_snap_path is None or not base_snap_path.is_file():
            raise FileNotFoundError(
                f"Cannot replay from chapter {from_ch:04d}: missing predecessor snapshot "
                f"chapter_{from_ch - 1:04d}_after.json in '{snapshots_dir}'."
            )
        base_snap = _load_world_state_snapshot(base_snap_path)
        ws.apply_snapshot(base_snap, chapters_dir=chapters_dir, verify_locked=True)
        base_mem_path = _resolve_memory_path(snapshots_dir, from_ch - 1)
        if base_mem_path.is_file():
            mem = MemoryPyramid.load(base_mem_path)
            for cid, c in project.characters.items():
                mem.register_entity_name(cid, c.name, "character")
            for aid, a in project.assets.items():
                mem.register_entity_name(aid, a.name, "asset")
    else:
        init_snap_path = _resolve_snapshot_path(snapshots_dir, 0)
        if init_snap_path is not None and init_snap_path.is_file():
            init_snap = _load_world_state_snapshot(init_snap_path)
            ws.apply_snapshot(init_snap, verify_locked=False)

    # 3. Replay EVERY chapter from_ch..max_ch strictly in memory first!
    staged_snapshots: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    for ch in replay_range:
        sc = scene_map.get(ch)
        if sc is None:
            raise RepairGateError(
                f"Cannot replay chapter {ch:04d}: no matching SceneOutline found in project."
            )
        # Clear any old lock/hash entry for ch so advance_after_chapter validates fresh text cleanly
        if ch in ws.locked_chapters:
            ws.locked_chapters = [c for c in ws.locked_chapters if c != ch]
        ws.chapter_hashes.pop(ch, None)

        try:
            ws.advance_after_chapter(sc, disk_texts[ch])
        except WorldStateError as exc:
            raise RepairGateError(
                f"Full-chain snapshot replay aborted at chapter {ch:04d} before overwriting any disk snapshot: {exc}"
            ) from exc

        mem.record_chapter(
            ch,
            disk_texts[ch],
            virtual_day=ws.virtual_day,
            scene=sc,
            entity_names=entity_names,
        )
        staged_snapshots.append((ch, ws.snapshot_dict(), mem.to_dict()))

    # 4. Verify terminal snapshot hash integrity against ALL chapters on disk BEFORE touching disk!
    try:
        ws.verify_chapter_hashes(chapters_dir=chapters_dir, locked_only=False)
    except WorldStateError as exc:
        raise RepairGateError(
            f"Terminal snapshot verify_chapter_hashes failed in memory; aborting without modifying snapshots: {exc}"
        ) from exc

    # 5. All memory validations passed -> archive originals and commit atomically!
    archived_files: List[str] = []
    for ch, (meta_path, _) in staged_metas.items():
        if meta_path.is_file():
            arch = _backup_file_to_archive(meta_path, out_path, stamp, rel_subdir="chapters")
            if arch is not None:
                archived_files.append(str(arch))
    for ch, _, _ in staged_snapshots:
        snap_p = snapshots_dir / f"chapter_{ch:04d}_after.json"
        if snap_p.is_file():
            arch = _backup_file_to_archive(snap_p, out_path, stamp, rel_subdir="snapshots")
            if arch is not None:
                archived_files.append(str(arch))
        mem_p = _resolve_memory_path(snapshots_dir, ch)
        if mem_p.is_file():
            arch = _backup_file_to_archive(mem_p, out_path, stamp, rel_subdir="snapshots")
            if arch is not None:
                archived_files.append(str(arch))

    for ch, (meta_path, meta_obj) in staged_metas.items():
        _write_json_atomic(meta_path, meta_obj)

    for ch, snap_dict, mem_dict in staged_snapshots:
        _write_json_atomic(snapshots_dir / f"chapter_{ch:04d}_after.json", snap_dict)
        _write_json_atomic(_resolve_memory_path(snapshots_dir, ch), mem_dict)

    # 6. Rebuild manuscript_pure.txt & manuscript_reader.md
    rebuilt = rebuild_manuscript_artifacts(project, out_path, chapters_dir=chapters_dir)

    # 7. Force-invalidate affected volume lock(s) so volume-check MUST re-run before next volume
    invalidated_volumes: List[int] = []
    if invalidate_locks:
        vol_buckets = _resolve_volumes_for_chapters(project, target_set, blueprint=blueprint)
        for v_idx, info in sorted(vol_buckets.items()):
            invalidate_volume_lock_after_repair(
                audit_dir,
                v_idx,
                repaired_chapters=info["chapters"],
                volume_title=info["volume_title"],
                chapter_start=info["chapter_start"],
                chapter_end=info["chapter_end"],
            )
            invalidated_volumes.append(v_idx)

    # Final post-commit disk verification
    final_snap = _load_world_state_snapshot(snapshots_dir / f"chapter_{max_ch:04d}_after.json")
    verify_ws = WorldStateManager(project)
    verify_ws.apply_snapshot(final_snap, chapters_dir=chapters_dir, verify_locked=False)
    verify_ws.verify_chapter_hashes(chapters_dir=chapters_dir, locked_only=False)

    return {
        "repaired_chapters": target_set,
        "replayed_chapters": replay_range,
        "terminal_chapter": max_ch,
        "terminal_balances": dict(ws.numeric_balances),
        "updated_meta_chapters": sorted(staged_metas.keys()),
        "archived_count": len(archived_files),
        "archive_dir": str(out_path / "_archive" / stamp),
        "invalidated_volumes": invalidated_volumes,
        "manuscript_pure": rebuilt["manuscript_pure"],
        "manuscript_reader": rebuilt["manuscript_reader"],
        "hash_verified": True,
    }


def _build_bidirectional_repair_context(
    *,
    chapter: int,
    chapters_dir: Path,
    scene_map: Mapping[int, SceneOutline],
    queued_chapters: Sequence[int],
    extra_directives: Sequence[str],
) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {}
    queued_set = set(queued_chapters)

    if chapter > 1:
        prev_path = resolve_chapter_path(chapters_dir, chapter - 1)
        if prev_path is not None and prev_path.is_file():
            prev_text = prev_path.read_text(encoding="utf-8").strip()
            if prev_text:
                prev_excerpt = format_boundary_excerpt(
                    prev_text, side="tail", max_paragraphs=4, min_chars=400
                )
                prev_sc = scene_map.get(chapter - 1)
                header_bits: List[str] = [f"第 {chapter - 1} 章末尾锚点："]
                if prev_sc is not None:
                    if prev_sc.location_time:
                        header_bits.append(f"时间地点：{prev_sc.location_time}")
                    if prev_sc.cliffhanger_hook:
                        header_bits.append(f"章尾钩子：{prev_sc.cliffhanger_hook}")
                    if prev_sc.stop_condition:
                        header_bits.append(f"停笔点：{prev_sc.stop_condition}")
                ctx["prev_chapter_ending_constraint"] = (
                    "\n".join(header_bits) + "\n\n【第 " + str(chapter - 1) + " 章末尾原文】\n" + prev_excerpt
                )

    next_ch = chapter + 1
    next_path = resolve_chapter_path(chapters_dir, next_ch)
    next_sc = scene_map.get(next_ch)
    if next_path is not None and next_path.is_file() and next_ch not in queued_set:
        next_text = next_path.read_text(encoding="utf-8").strip()
        if next_text:
            next_excerpt = format_boundary_excerpt(
                next_text, side="head", max_paragraphs=4, min_chars=400
            )
            header_bits = [f"第 {next_ch} 章开头已定稿，本章收尾必须无缝对接："]
            if next_sc is not None:
                if next_sc.location_time:
                    header_bits.append(f"下章时间地点：{next_sc.location_time}")
                if next_sc.events:
                    header_bits.append(f"下章首事件：{next_sc.events[0]}")
            ctx["next_chapter_opening_constraint"] = (
                "\n".join(header_bits) + "\n\n【第 " + str(next_ch) + " 章开头原文】\n" + next_excerpt
            )
    elif next_sc is not None and next_ch in queued_set:
        bits = [f"第 {next_ch} 章将紧随本章返修，请为下章预留自然承接口："]
        if next_sc.location_time:
            bits.append(f"下章规划时间地点：{next_sc.location_time}")
        if next_sc.events:
            bits.append(f"下章首事件：{next_sc.events[0]}")
        ctx["next_chapter_opening_constraint"] = "\n".join(bits)

    directives = [str(d).strip() for d in extra_directives if str(d).strip()]
    if directives:
        ctx["repair_directives"] = directives
    return ctx


def _scan_single_chapter_strict(
    *,
    project: NovelProject,
    chapter: int,
    text: str,
    snapshots_dir: Path,
    checker: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run full AITicChecker + scan_compliance + scan_text_hygiene + deterministic ledger check."""
    scene_map = {s.chapter: s for s in project.scenes}
    sc = scene_map.get(chapter)
    eff_checker = checker or AITicChecker(
        pov_mode=project.meta.pov_mode,
        panel_policy=project.meta.panel_policy,
        contract_track=project.meta.contract_track,
        check_text_hygiene=(project.meta.contract_track != "legacy"),
    )

    pre_ws: Optional[WorldStateSnapshot] = None
    pre_snap_path = _resolve_snapshot_path(snapshots_dir, chapter - 1)
    if pre_snap_path is not None and pre_snap_path.is_file():
        pre_ws = _load_world_state_snapshot(pre_snap_path)

    if pre_ws is not None:
        due_fs = [
            fs
            for fs in pre_ws.foreshadows.values()
            if fs.due_chapter <= chapter and fs.status != "resolved"
        ]
        plant_fs = [
            fs
            for fs in pre_ws.foreshadows.values()
            if fs.plant_chapter == chapter and fs.due_chapter >= chapter and fs.status == "pending"
        ]
    else:
        due_fs = [fs for fs in project.foreshadows.values() if fs.due_chapter == chapter]
        plant_fs = [
            fs
            for fs in project.foreshadows.values()
            if fs.plant_chapter == chapter and fs.due_chapter >= chapter
        ]

    scan_rep = eff_checker.scan(
        text=text,
        scene=sc,
        characters=project.characters,
        due_foreshadows=due_fs,
        plant_foreshadows=plant_fs,
        project_meta=project.meta,
        world_state=pre_ws,
        chapter=chapter,
    )
    comp_hits = [
        v
        for v in scan_compliance(
            text,
            check_modern_identifiers=bool(getattr(eff_checker, "check_modern_identifiers", True)),
        )
        if str(v.severity).upper() == "CRITICAL"
    ]
    hyg_hits = [
        v
        for v in scan_text_hygiene(text, panel_policy=project.meta.panel_policy)
        if str(v.severity).upper() == "CRITICAL"
    ]

    ledger_crits: List[Dict[str, Any]] = []
    if sc is not None and sc.ledger_mutations:
        lres = run_deterministic_ledger_check(sc, text, character_names=project.characters)
        ledger_crits = [f.to_dict() for f in lres.critical_flags]

    static_crits = [
        v.to_dict() for v in scan_rep.violations if str(v.severity).upper() == "CRITICAL"
    ]
    passed = (
        bool(scan_rep.passed)
        and len(static_crits) == 0
        and len(comp_hits) == 0
        and len(hyg_hits) == 0
        and len(ledger_crits) == 0
    )
    return {
        "chapter": chapter,
        "passed": passed,
        "char_count": int(scan_rep.char_count),
        "static_violations": static_crits,
        "compliance_violations": [v.to_dict() for v in comp_hits],
        "hygiene_violations": [v.to_dict() for v in hyg_hits],
        "ledger_critical_flags": ledger_crits,
        "recorded_at": _now_shanghai_iso(),
    }


def _backup_output_baseline(
    *,
    output_dir: Path,
    chapters_dir: Path,
    snapshots_dir: Path,
    audit_dir: Path,
    target_chapters: Sequence[int],
    run_stamp: str,
) -> Dict[str, Any]:
    """Archive pre-repair chapters, meta, snapshots, volume locks, and manuscripts into _archive/<stamp>/."""
    archived: List[str] = []
    min_ch = min(target_chapters)
    all_chs = _scan_completed_chapters(chapters_dir)
    max_ch = max((c for c, _ in all_chs), default=max(target_chapters))

    for ch in sorted(set(target_chapters)):
        cp = resolve_chapter_path(chapters_dir, ch)
        if cp is not None and cp.is_file():
            a = _backup_file_to_archive(cp, output_dir, run_stamp, rel_subdir="pre_repair/chapters")
            if a:
                archived.append(str(a))
        mp = _chapter_meta_path(chapters_dir, ch)
        if mp.is_file():
            a = _backup_file_to_archive(mp, output_dir, run_stamp, rel_subdir="pre_repair/chapters")
            if a:
                archived.append(str(a))

    for ch in range(min_ch, max_ch + 1):
        sp = snapshots_dir / f"chapter_{ch:04d}_after.json"
        if sp.is_file():
            a = _backup_file_to_archive(sp, output_dir, run_stamp, rel_subdir="pre_repair/snapshots")
            if a:
                archived.append(str(a))
        memp = _resolve_memory_path(snapshots_dir, ch)
        if memp.is_file():
            a = _backup_file_to_archive(memp, output_dir, run_stamp, rel_subdir="pre_repair/snapshots")
            if a:
                archived.append(str(a))

    for extra_src, sub in (
        (audit_dir / "volume_locks.json", "pre_repair/audit"),
        (output_dir / "manuscript_pure.txt", "pre_repair"),
        (output_dir / "manuscript_reader.md", "pre_repair"),
    ):
        if extra_src.is_file():
            a = _backup_file_to_archive(extra_src, output_dir, run_stamp, rel_subdir=sub)
            if a:
                archived.append(str(a))

    return {
        "archive_stamp": run_stamp,
        "archive_dir": str(output_dir / "_archive" / run_stamp),
        "archived_file_count": len(archived),
    }


def _make_ledger_judge_entry(
    scene: SceneOutline,
    text: str,
    character_names: Mapping[str, Any],
) -> Dict[str, Any]:
    det = run_deterministic_ledger_check(scene, text, character_names=character_names)
    d = det.to_dict()
    return {
        "chapter": scene.chapter,
        "title": scene.public_title or scene.internal_title,
        "text": text,
        "ledger_mutations": d["ledger_mutations"],
        "deterministic_flags": d["deterministic_flags"],
        "evidence_sentences": d["evidence_sentences"],
    }


def repair_chapters(
    *,
    project_dir: str | Path,
    output_dir: str | Path,
    chapters: Sequence[int],
    outline_patches: Optional[Mapping[int, Mapping[str, Any]]] = None,
    writer_provider: Optional[LLMProvider | RoleModelRouter] = None,
    judge: Optional[PairwiseJudge] = None,
    blueprint_path: Optional[str | Path] = None,
    checker: Optional[Any] = None,
    sync_only: bool = False,
    calibrate_ledger_only: bool = False,
    cascade_next: bool = False,
    max_cascade_depth: int = DEFAULT_MAX_CASCADE_DEPTH,
    repair_directives: Optional[Sequence[str]] = None,
    max_semantic_retries: int = 2,
    core_selling_point_keywords: Optional[Sequence[str]] = None,
    recheck_volume: bool = False,
    recheck_arc_chapter: Optional[int] = None,
    recheck_volume_fn: Optional[Callable[..., VolumeHealthReport]] = None,
    recheck_arc_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Orchestrate full closed-loop chapter repair, ledger calibration, or sync-only verification."""
    if sync_only and calibrate_ledger_only:
        raise ValueError("Cannot combine sync_only=True with calibrate_ledger_only=True.")
    validated_depth = _validate_max_cascade_depth(max_cascade_depth)
    if not _is_strict_int(max_semantic_retries) or max_semantic_retries < 0:
        raise ValueError(f"max_semantic_retries must be int >= 0, got {max_semantic_retries!r}.")

    if not chapters:
        raise ValueError("chapters must be a non-empty sequence of positive integers.")
    target_chapters = sorted({int(c) for c in chapters})
    if any(c < 1 for c in target_chapters):
        raise ValueError(f"All chapters must be >= 1, got {target_chapters!r}.")

    if judge is not None and not isinstance(judge, PairwiseJudge):
        raise TypeError(f"judge must be a PairwiseJudge instance or None, got {type(judge).__name__}.")

    proj_path = Path(project_dir).resolve()
    out_path = Path(output_dir).resolve()
    chapters_dir = out_path / "chapters"
    snapshots_dir = out_path / "snapshots"
    audit_dir = out_path / "audit"
    if not proj_path.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: '{proj_path}'.")
    if not chapters_dir.is_dir():
        raise FileNotFoundError(f"Chapters directory does not exist: '{chapters_dir}'.")
    if not snapshots_dir.is_dir():
        raise FileNotFoundError(f"Snapshots directory does not exist: '{snapshots_dir}'.")
    audit_dir.mkdir(parents=True, exist_ok=True)

    blueprint: Optional[BookBlueprint] = None
    bp_candidate = (
        Path(blueprint_path).resolve()
        if blueprint_path is not None and str(blueprint_path).strip()
        else (proj_path / "blueprint.yaml")
    )
    if bp_candidate.is_file():
        blueprint = load_blueprint(bp_candidate)
    elif blueprint_path is not None:
        raise FileNotFoundError(f"Blueprint file does not exist: '{bp_candidate}'.")

    run_stamp = _now_shanghai_stamp()
    backup_info = _backup_output_baseline(
        output_dir=out_path,
        chapters_dir=chapters_dir,
        snapshots_dir=snapshots_dir,
        audit_dir=audit_dir,
        target_chapters=target_chapters,
        run_stamp=run_stamp,
    )

    # 1. Apply outline patch if provided (mandatory for calibrate_ledger_only)
    patch_result: Optional[Dict[str, Any]] = None
    patch_directives_by_ch: Dict[int, List[str]] = {}
    if calibrate_ledger_only and not outline_patches:
        raise RepairPatchValidationError(
            "calibrate_ledger_only=True requires outline_patches (--patch-file) specifying updated ledger_mutations."
        )

    # Capture original outline bytes so calibrate_ledger_only can roll back cleanly if judge rejects
    outline_files_pre = _discover_outline_files(proj_path)
    outline_backups_mem: Dict[Path, bytes] = {f: f.read_bytes() for f in outline_files_pre}

    if outline_patches:
        patch_result = apply_outline_repair_patch(
            proj_path,
            outline_patches,
            output_dir=out_path,
            run_stamp=run_stamp,
            ledger_only=calibrate_ledger_only,
        )
        patch_directives_by_ch = patch_result.get("directives_by_chapter", {})

    def _rollback_outline() -> None:
        for f, raw in outline_backups_mem.items():
            _write_bytes_atomic(f, raw, require_nonempty=True)

    project = load_project(proj_path)
    scene_map = {s.chapter: s for s in project.scenes}

    # ------------------------------------------------------------------
    # Mode A: Calibrate ledger ONLY (zero prose rewrite, zero writer tokens)
    # ------------------------------------------------------------------
    if calibrate_ledger_only:
        ledger_entries_for_judge: List[Dict[str, Any]] = []
        det_failures: List[Dict[str, Any]] = []
        for ch in target_chapters:
            sc = scene_map.get(ch)
            if sc is None:
                _rollback_outline()
                raise RepairGateError(f"Chapter {ch:04d} not found in outline.")
            cp = resolve_chapter_path(chapters_dir, ch)
            if cp is None or not cp.is_file():
                _rollback_outline()
                raise FileNotFoundError(f"Chapter {ch:04d} file missing from '{chapters_dir}'.")
            txt = cp.read_text(encoding="utf-8").strip()
            lres = run_deterministic_ledger_check(sc, txt, character_names=project.characters)
            if not lres.passed:
                det_failures.extend(f.to_dict() for f in lres.critical_flags)
            if sc.ledger_mutations or lres.flags:
                ledger_entries_for_judge.append(
                    _make_ledger_judge_entry(sc, txt, project.characters)
                )

        if det_failures:
            _rollback_outline()
            raise RepairGateError(
                f"Calibrated ledger_mutations still fail deterministic ledger check (outline rolled back): "
                f"{det_failures}"
            )

        judge_ledger_reports: List[Dict[str, Any]] = []
        if judge is not None and ledger_entries_for_judge:
            for idx in range(0, len(ledger_entries_for_judge), 10):
                batch = ledger_entries_for_judge[idx : idx + 10]
                jres = judge.ledger_alignment_review(batch)
                judge_ledger_reports.append(
                    {
                        "chapters": [int(e["chapter"]) for e in batch],
                        "verdict": jres.verdict,
                        "issues": list(jres.issues),
                        "summary": jres.summary,
                    }
                )
                if jres.verdict == "FAIL":
                    _rollback_outline()
                    raise RepairGateError(
                        f"Cross-family judge rejected calibrated ledger_mutations (outline rolled back): "
                        f"{jres.issues}"
                    )

        try:
            sync_info = sync_chapter_metadata_and_snapshots(
                project=project,
                output_dir=out_path,
                repaired_chapters=target_chapters,
                blueprint=blueprint,
                run_stamp=run_stamp,
                invalidate_locks=True,
            )
        except Exception:
            _rollback_outline()
            raise

        result: Dict[str, Any] = {
            "mode": "calibrate_ledger",
            "repaired_chapters": target_chapters,
            "cascaded_chapters": [],
            "backup": backup_info,
            "outline_patch": patch_result,
            "ledger_reviews": judge_ledger_reports,
            "sync": sync_info,
        }
        return _run_optional_post_repair_rechecks(
            result=result,
            project_dir=proj_path,
            output_dir=out_path,
            project=project,
            blueprint=blueprint,
            blueprint_path=bp_candidate if bp_candidate.is_file() else None,
            repaired_chapters=target_chapters,
            judge=judge,
            core_selling_point_keywords=core_selling_point_keywords,
            recheck_volume=recheck_volume,
            recheck_arc_chapter=recheck_arc_chapter,
            recheck_volume_fn=recheck_volume_fn,
            recheck_arc_fn=recheck_arc_fn,
        )

    # ------------------------------------------------------------------
    # Mode B: Sync-only (no LLM rewrite; strict single-chapter rescan + sync)
    # ------------------------------------------------------------------
    if sync_only:
        scan_reports: List[Dict[str, Any]] = []
        failed_scans: List[int] = []
        for ch in target_chapters:
            cp = resolve_chapter_path(chapters_dir, ch)
            if cp is None or not cp.is_file():
                raise FileNotFoundError(f"Chapter {ch:04d} file missing from '{chapters_dir}'.")
            txt = cp.read_text(encoding="utf-8").strip()
            srep = _scan_single_chapter_strict(
                project=project,
                chapter=ch,
                text=txt,
                snapshots_dir=snapshots_dir,
                checker=checker,
            )
            _write_json_atomic(audit_dir / f"ch{ch:04d}_repair_scan.json", srep)
            scan_reports.append(srep)
            if not srep["passed"]:
                failed_scans.append(ch)
        if failed_scans:
            raise RepairGateError(
                f"--sync-only blocked: chapter(s) {failed_scans} failed single-chapter gate rescan "
                f"(see audit/chXXXX_repair_scan.json)."
            )

        sync_info = sync_chapter_metadata_and_snapshots(
            project=project,
            output_dir=out_path,
            repaired_chapters=target_chapters,
            blueprint=blueprint,
            run_stamp=run_stamp,
            invalidate_locks=True,
        )
        result = {
            "mode": "sync_only",
            "repaired_chapters": target_chapters,
            "cascaded_chapters": [],
            "backup": backup_info,
            "outline_patch": patch_result,
            "scan_reports": scan_reports,
            "sync": sync_info,
        }
        return _run_optional_post_repair_rechecks(
            result=result,
            project_dir=proj_path,
            output_dir=out_path,
            project=project,
            blueprint=blueprint,
            blueprint_path=bp_candidate if bp_candidate.is_file() else None,
            repaired_chapters=target_chapters,
            judge=judge,
            core_selling_point_keywords=core_selling_point_keywords,
            recheck_volume=recheck_volume,
            recheck_arc_chapter=recheck_arc_chapter,
            recheck_volume_fn=recheck_volume_fn,
            recheck_arc_fn=recheck_arc_fn,
        )

    # ------------------------------------------------------------------
    # Mode C: Full Rewrite Repair (writer + cross-family judge + continuity + optional cascade)
    # ------------------------------------------------------------------
    if writer_provider is None:
        raise ValueError("writer_provider is required for full chapter repair rewrite.")
    if judge is None:
        raise ValueError(
            "Cross-family judge (PairwiseJudge) is required for chapter repair audit and continuity verification."
        )

    # Preserve original chapters/meta/snapshots bytes in memory so if a non-recoverable gate fails
    # mid-flight, original snapshots on disk are NEVER corrupted!
    all_existing_snap_files = list(snapshots_dir.glob("*.json"))
    orig_snapshot_bytes: Dict[Path, bytes] = {p: p.read_bytes() for p in all_existing_snap_files}

    def _restore_original_snapshots() -> None:
        for p in list(snapshots_dir.glob("*.json")):
            if p not in orig_snapshot_bytes:
                p.unlink()
        for p, raw in orig_snapshot_bytes.items():
            _write_bytes_atomic(p, raw, require_nonempty=True)

    queue: List[int] = list(target_chapters)
    cascade_depth_by_ch: Dict[int, int] = {ch: 0 for ch in target_chapters}
    cascaded_chapters: List[int] = []
    repaired_done: List[int] = []
    dynamic_directives: Dict[int, List[str]] = {
        ch: list(repair_directives or []) + list(patch_directives_by_ch.get(ch, []))
        for ch in target_chapters
    }
    ledger_reviews: List[Dict[str, Any]] = []
    continuity_reviews: List[Dict[str, Any]] = []

    try:
        while queue:
            ch = queue.pop(0)
            sc = scene_map.get(ch)
            if sc is None:
                raise RepairGateError(f"Chapter {ch:04d} has no SceneOutline in project.")

            ch_directives = list(dynamic_directives.get(ch, list(repair_directives or [])))
            ch_passed_all_reviews = False
            max_rounds = max_semantic_retries + 1

            for sem_round in range(1, max_rounds + 1):
                bidir_ctx = _build_bidirectional_repair_context(
                    chapter=ch,
                    chapters_dir=chapters_dir,
                    scene_map=scene_map,
                    queued_chapters=queue,
                    extra_directives=ch_directives,
                )

                # Run single-chapter generation with full gates + bidirectional constraints.
                # If an unresolved arc-review pending lock sits at checkpoint < ch while we are
                # repairing an ALREADY-EXISTING downstream chapter (e.g. --cascade-next on N+1),
                # temporarily shelter the lock file strictly during this single-chapter rewrite
                # and restore it unconditionally in `finally:` (only `arc-check PASS` may clear it).
                pending_lock_path = audit_dir / ARC_REVIEW_PENDING_REPAIR_FILENAME
                sheltered_lock_bytes: Optional[bytes] = None
                if pending_lock_path.is_file():
                    sheltered_lock_bytes = pending_lock_path.read_bytes()
                    pending_lock_path.unlink()
                try:
                    engine = build_production_engine(
                        project,
                        writer_provider,
                        out_path,
                        checker=checker,
                        blueprint=blueprint,
                        core_selling_point_keywords=core_selling_point_keywords,
                        enforce_volume_health_gate=False,
                        enable_critic_polish=False,
                    )
                    engine.run(
                        target_chapters=[ch],
                        resume=False,
                        unlock=True,
                        repair_context_by_chapter={ch: bidir_ctx},
                    )
                finally:
                    if sheltered_lock_bytes is not None:
                        _write_bytes_atomic(
                            pending_lock_path,
                            sheltered_lock_bytes,
                            require_nonempty=True,
                        )

                # Later story-fact ledgers were derived from the old prose: retire them so the
                # next production run demands a facts backfill instead of trusting stale facts.
                stale = invalidate_fact_snapshots_after(
                    snapshots_dir,
                    ch,
                    out_path / "_archive" / f"stale_story_facts_after_ch{ch:04d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                )
                if stale:
                    print(
                        f"[Repair] Chapter {ch:04d} rewritten: retired {len(stale)} later story-fact "
                        "snapshot(s); run `xiaoshuo-bot facts-backfill` before producing new chapters.",
                        flush=True,
                    )

                ch_path = resolve_chapter_path(chapters_dir, ch)
                if ch_path is None or not ch_path.is_file():
                    raise RepairGateError(f"Chapter {ch:04d} file missing immediately after rewrite.")
                new_text = ch_path.read_text(encoding="utf-8").strip()

                # Post-rewrite strict static + compliance + hygiene + deterministic ledger scan
                srep = _scan_single_chapter_strict(
                    project=project,
                    chapter=ch,
                    text=new_text,
                    snapshots_dir=snapshots_dir,
                    checker=checker,
                )
                _write_json_atomic(audit_dir / f"ch{ch:04d}_repair_scan.json", srep)
                if not srep["passed"]:
                    raise RepairGateError(
                        f"Repaired chapter {ch:04d} failed post-rewrite static/compliance/hygiene gate: {srep}"
                    )

                retry_feedback: List[str] = []

                # 4A. Cross-family strong-judge ledger alignment review (when chapter has mutations or flags)
                if sc.ledger_mutations:
                    entry = _make_ledger_judge_entry(sc, new_text, project.characters)
                    la = judge.ledger_alignment_review([entry])
                    ledger_reviews.append(
                        {
                            "chapter": ch,
                            "round": sem_round,
                            "verdict": la.verdict,
                            "issues": list(la.issues),
                            "summary": la.summary,
                        }
                    )
                    if la.verdict == "FAIL":
                        for iss in la.issues:
                            retry_feedback.append(
                                f"【账实对账失败 {iss['ledger_key']}】{iss['evidence']} -> {iss['repair_hint']}"
                            )

                # 4B. Upstream (N-1, N) continuity review (deterministic + strong judge)
                if ch > 1:
                    prev_path = resolve_chapter_path(chapters_dir, ch - 1)
                    if prev_path is not None and prev_path.is_file():
                        prev_text = prev_path.read_text(encoding="utf-8").strip()
                        if prev_text:
                            up_slice = extract_adjacent_slice(
                                prev_chapter=ch - 1,
                                prev_text=prev_text,
                                next_chapter=ch,
                                next_text=new_text,
                                prev_scene=scene_map.get(ch - 1),
                                next_scene=sc,
                            )
                            det_up = run_deterministic_continuity_check(up_slice)
                            for ci in det_up.issues:
                                if str(ci.severity).upper() == "CRITICAL":
                                    retry_feedback.append(
                                        f"【上游衔接确定性冲突 {ch - 1}->{ch}】{ci.evidence} -> {ci.repair_hint}"
                                    )
                            if not retry_feedback:
                                cr_up = judge.continuity_review([up_slice])
                                continuity_reviews.append(
                                    {
                                        "pair": [ch - 1, ch],
                                        "round": sem_round,
                                        "verdict": cr_up.verdict,
                                        "issues": list(cr_up.issues),
                                        "summary": cr_up.summary,
                                    }
                                )
                                if cr_up.verdict == "FAIL":
                                    for iss in cr_up.issues:
                                        if str(iss.get("severity", "")).upper() in ("P0", "P1"):
                                            retry_feedback.append(
                                                f"【上游衔接失败 {ch - 1}->{ch} ({iss['dimension']})】"
                                                f"{iss['evidence']} -> {iss['repair_hint']}"
                                            )

                if not retry_feedback:
                    ch_passed_all_reviews = True
                    break

                ch_directives.extend(retry_feedback)
                if sem_round >= max_rounds:
                    raise RepairGateError(
                        f"Chapter {ch:04d} failed ledger/upstream-continuity review after {max_rounds} round(s): "
                        + "；".join(retry_feedback)
                    )

            if not ch_passed_all_reviews:
                raise RepairGateError(f"Chapter {ch:04d} failed repair verification.")

            if ch not in repaired_done:
                repaired_done.append(ch)

            # 4C. Downstream (N, N+1) continuity check if N+1 exists on disk and is not already queued
            next_ch = ch + 1
            next_path = resolve_chapter_path(chapters_dir, next_ch)
            if next_path is not None and next_path.is_file() and next_ch not in queue:
                next_text = next_path.read_text(encoding="utf-8").strip()
                curr_text = resolve_chapter_path(chapters_dir, ch).read_text(encoding="utf-8").strip()  # type: ignore[union-attr]
                if next_text and curr_text:
                    down_slice = extract_adjacent_slice(
                        prev_chapter=ch,
                        prev_text=curr_text,
                        next_chapter=next_ch,
                        next_text=next_text,
                        prev_scene=sc,
                        next_scene=scene_map.get(next_ch),
                    )
                    det_down = run_deterministic_continuity_check(down_slice)
                    down_issues: List[Dict[str, Any]] = [
                        {
                            "prev_chapter": ci.prev_chapter,
                            "next_chapter": ci.next_chapter,
                            "dimension": ci.dimension,
                            "severity": "P0",
                            "evidence": ci.evidence,
                            "repair_hint": ci.repair_hint,
                        }
                        for ci in det_down.issues
                        if str(ci.severity).upper() == "CRITICAL"
                    ]
                    cr_down = judge.continuity_review([down_slice])
                    continuity_reviews.append(
                        {
                            "pair": [ch, next_ch],
                            "round": 1,
                            "verdict": cr_down.verdict,
                            "issues": list(cr_down.issues),
                            "summary": cr_down.summary,
                        }
                    )
                    if cr_down.verdict == "FAIL":
                        for iss in cr_down.issues:
                            if str(iss.get("severity", "")).upper() in ("P0", "P1"):
                                down_issues.append(dict(iss))

                    if down_issues:
                        curr_depth = cascade_depth_by_ch.get(ch, 0)
                        conflict_report_path = (
                            audit_dir / f"repair_continuity_ch{ch:04d}_to_ch{next_ch:04d}.json"
                        )
                        conflict_payload = {
                            "prev_chapter": ch,
                            "next_chapter": next_ch,
                            "cascade_next_enabled": bool(cascade_next),
                            "current_cascade_depth": curr_depth,
                            "max_cascade_depth": validated_depth,
                            "issues": down_issues,
                            "summary": cr_down.summary,
                            "recommended_command": (
                                f"xiaoshuo-bot repair --project {proj_path} --output {out_path} "
                                f"--chapters {ch} --cascade-next --max-cascade-depth {min(validated_depth, HARD_MAX_CASCADE_DEPTH)}"
                            ),
                            "recorded_at": _now_shanghai_iso(),
                        }
                        _write_json_atomic(conflict_report_path, conflict_payload)

                        if cascade_next and curr_depth < validated_depth:
                            next_depth = curr_depth + 1
                            cascade_depth_by_ch[next_ch] = next_depth
                            if next_ch not in cascaded_chapters:
                                cascaded_chapters.append(next_ch)
                            cascade_dirs = list(repair_directives or []) + list(
                                patch_directives_by_ch.get(next_ch, [])
                            )
                            for iss in down_issues:
                                cascade_dirs.append(
                                    f"【下游联动消除 {ch}->{next_ch} ({iss.get('dimension', 'continuity')})】"
                                    f"{iss.get('evidence', '')} -> {iss.get('repair_hint', '')}"
                                )
                            dynamic_directives[next_ch] = cascade_dirs
                            queue.insert(0, next_ch)
                        else:
                            # Restore pre-repair snapshots so blocked conflict NEVER leaves half-updated snapshots!
                            _restore_original_snapshots()
                            reason = (
                                "未开启 --cascade-next（默认安全阻断）"
                                if not cascade_next
                                else f"已达到最大级联深度上限 max_cascade_depth={validated_depth}"
                            )
                            raise RepairContinuityBlockedError(
                                f"返修第 {ch:04d} 章导致与第 {next_ch:04d} 章衔接冲突（{reason}），"
                                f"已落盘冲突报告 '{conflict_report_path}' 并阻断退出（原始快照未被覆盖）。",
                                chapter=ch,
                                next_chapter=next_ch,
                                conflict_report_file=conflict_report_path,
                                issues=down_issues,
                                repaired_chapters=repaired_done,
                            )

        # 5. Restore original snapshots first, then run atomic memory-first full-chain sync!
        #    (This guarantees engine's single-chapter snapshot writes never bypass full-chain validation.)
        _restore_original_snapshots()
        sync_info = sync_chapter_metadata_and_snapshots(
            project=project,
            output_dir=out_path,
            repaired_chapters=sorted(set(repaired_done)),
            blueprint=blueprint,
            run_stamp=run_stamp,
            invalidate_locks=True,
        )
    except RepairContinuityBlockedError:
        raise
    except Exception:
        _restore_original_snapshots()
        raise

    result = {
        "mode": "rewrite",
        "repaired_chapters": sorted(set(repaired_done)),
        "cascaded_chapters": sorted(set(cascaded_chapters)),
        "backup": backup_info,
        "outline_patch": patch_result,
        "ledger_reviews": ledger_reviews,
        "continuity_reviews": continuity_reviews,
        "sync": sync_info,
    }
    return _run_optional_post_repair_rechecks(
        result=result,
        project_dir=proj_path,
        output_dir=out_path,
        project=project,
        blueprint=blueprint,
        blueprint_path=bp_candidate if bp_candidate.is_file() else None,
        repaired_chapters=sorted(set(repaired_done)),
        judge=judge,
        core_selling_point_keywords=core_selling_point_keywords,
        recheck_volume=recheck_volume,
        recheck_arc_chapter=recheck_arc_chapter,
        recheck_volume_fn=recheck_volume_fn,
        recheck_arc_fn=recheck_arc_fn,
    )


def _run_optional_post_repair_rechecks(
    *,
    result: Dict[str, Any],
    project_dir: Path,
    output_dir: Path,
    project: NovelProject,
    blueprint: Optional[BookBlueprint],
    blueprint_path: Optional[Path],
    repaired_chapters: Sequence[int],
    judge: Optional[PairwiseJudge],
    core_selling_point_keywords: Optional[Sequence[str]],
    recheck_volume: bool,
    recheck_arc_chapter: Optional[int],
    recheck_volume_fn: Optional[Callable[..., VolumeHealthReport]],
    recheck_arc_fn: Optional[Callable[..., Dict[str, Any]]],
) -> Dict[str, Any]:
    if recheck_arc_chapter is not None:
        if recheck_arc_fn is None:
            from .cli import execute_arc_check

            recheck_arc_fn = execute_arc_check
        arc_res = recheck_arc_fn(
            project_dir=project_dir,
            output_dir=output_dir,
            chapter=recheck_arc_chapter,
            blueprint_path=blueprint_path,
            judge=judge,
        )
        result["arc_recheck"] = arc_res

    if recheck_volume:
        if recheck_volume_fn is None:
            from .cli import execute_volume_check

            recheck_volume_fn = execute_volume_check
        vol_buckets = _resolve_volumes_for_chapters(project, repaired_chapters, blueprint=blueprint)
        vol_reports: List[Dict[str, Any]] = []
        for v_idx in sorted(vol_buckets.keys()):
            vrep = recheck_volume_fn(
                project_dir=project_dir,
                output_dir=output_dir,
                volume=v_idx,
                blueprint_path=blueprint_path,
                judge=judge,
                core_selling_point_keywords=core_selling_point_keywords,
            )
            vol_reports.append(vrep.to_dict())
        result["volume_rechecks"] = vol_reports

    return result


__all__ = [
    "DEFAULT_MAX_CASCADE_DEPTH",
    "HARD_MAX_CASCADE_DEPTH",
    "REPAIR_EXIT_CONTINUITY_BLOCKED",
    "REPAIR_EXIT_GATE_FAILED",
    "REPAIR_EXIT_OK",
    "RepairContinuityBlockedError",
    "RepairGateError",
    "RepairPatchSpec",
    "RepairPatchValidationError",
    "apply_outline_repair_patch",
    "invalidate_volume_lock_after_repair",
    "load_repair_patch_file",
    "repair_chapters",
    "sync_chapter_metadata_and_snapshots",
]
