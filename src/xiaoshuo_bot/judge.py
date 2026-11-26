"""Cross-model blind pairwise judge and volume-arc reviewer (L2/L3).

Model equivalence / same-family blocking rules enforced in ``PairwiseJudge``:
1. Reuse ``xiaoshuo_bot.llm.workbuddy_policy._strip_site_prefix`` (which strips reasoning-effort
   suffixes like ``(high)`` and site prefixes such as ``wb/``, ``wb-ai/``, ``workbuddy/``,
   ``cn/``, ``intl/``) and ``_ALNUM_ONLY_RE`` to canonicalize bare model IDs (e.g.
   ``wb/deepseek-v4.1-flash`` <-> ``deepseek_v4_1_flash``, ``wb/mimo-v2.6-pro`` <->
   ``mimo_v2_6_pro``, ``wb/hy4`` <-> ``hy4``), plus stripping trailing tier/release tags such as
   ``-free`` / ``-latest``.
2. Map WorkBuddy aliases onto the 4 whitelisted slots (``hy4_flash``, ``hy4``,
   ``deepseek_v4_1_flash``, ``mimo_v2_6_pro``) so e.g. ``wb/hy4flash-free`` and ``hy4_flash``
   resolve to the same slot ``hy4_flash``.
3. Enforce cross-family isolation: models sharing a model family prefix (``hunyuan`` covering
   both ``hy4`` and ``hy4_flash`` / ``wb/hy4flash-free``, ``deepseek``, ``mimo``, ``gemini``,
   ``claude``, ``qwen``, ``glm``, ``gpt``, ``doubao``, ``kimi``, ``ernie``, ``llama``,
   ``mistral``) are blocked together with ``SameModelJudgeError`` so e.g. ``hy4`` cannot judge
   ``hy4_flash`` prose and ``deepseek-*`` cannot judge another ``deepseek-*`` model.
"""

from __future__ import annotations

from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import asdict, dataclass, field
import json
import logging
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .continuity import AdjacentChapterSlice
from .llm.base import LLMConfigurationError, LLMProvider, LLMRequest, LLMResponse
from .llm.workbuddy_policy import (
    WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH,
    WORKBUDDY_SLOT_HY4,
    WORKBUDDY_SLOT_HY4_FLASH,
    WORKBUDDY_SLOT_MIMO_V2_6_PRO,
    WORKBUDDY_WHITELIST_SLOTS,
    _ALNUM_ONLY_RE,
    _match_model_id_in_whitelist,
    _strip_site_prefix,
    find_forbidden_model_reason,
)

logger = logging.getLogger(__name__)

MAX_EMPTY_RESPONSE_RETRIES: int = 1
VALID_PAIRWISE_RAW_WINNERS = frozenset({"A", "B", "TIE"})
VALID_ARC_VERDICTS = frozenset({"PASS", "FAIL"})
VALID_ARC_PROBLEM_TYPES = frozenset({"同质化", "原地踏步", "爽感疲劳", "工具人", "跑偏"})
VALID_VOLUME_HEALTH_CHECK_IDS: Tuple[str, ...] = (
    "VH_01_NO_ROUTINE_REPEAT",
    "VH_02_FORESHADOW_AND_REWARD",
    "VH_03_CHARACTER_AND_ARC",
    "VH_04_CORE_FLAVOR_QUOTA",
    "VH_05_THREE_ACT_AND_HOOK",
    "VH_06_LEDGER_AND_DEBT_MATH",
)
VALID_VOLUME_HEALTH_STATUSES = frozenset({"PASS", "FAIL"})
VALID_CONTINUITY_DIMENSIONS = frozenset(
    {"location", "timeline", "props", "urgent_hook", "hook_collision"}
)
VALID_CONTINUITY_SEVERITIES = frozenset({"P0", "P1", "P2"})
BLOCKING_CONTINUITY_SEVERITIES = frozenset({"P0", "P1"})
VALID_OUTLINE_ARC_PROBLEM_TYPES = frozenset(
    {"同质化", "原地踏步", "爽感疲劳", "工具人", "跑偏", "跨卷复刻"}
)
VALID_OUTLINE_ARC_SEVERITIES = frozenset({"P0", "P1", "P2"})
BLOCKING_OUTLINE_ARC_SEVERITIES = frozenset({"P0", "P1"})

_TIER_SUFFIX_RE = re.compile(r"(?:[-_./]?(?:free|latest))$", re.IGNORECASE)

_EXPLICIT_SLOT_ALIASES: Dict[str, str] = {
    "hy4flash": WORKBUDDY_SLOT_HY4_FLASH,
    "hy4flashfree": WORKBUDDY_SLOT_HY4_FLASH,
    "hy4": WORKBUDDY_SLOT_HY4,
    "hy4free": WORKBUDDY_SLOT_HY4,
    "deepseekv41flash": WORKBUDDY_SLOT_DEEPSEEK_V4_1_FLASH,
    "mimov26pro": WORKBUDDY_SLOT_MIMO_V2_6_PRO,
    "xiaomimimov26pro": WORKBUDDY_SLOT_MIMO_V2_6_PRO,
}

# Known cross-vendor / cross-architecture model families.
# Note: hy4 and hy4_flash (including wb/hy4flash-free) are intentionally grouped into the
# same "hunyuan" family so cross-family judging requires an independent family (e.g. deepseek/mimo).
_FAMILY_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:hy\d+(?:flash|pro|lite|mini|free)?|hy(?=$|[-_./])|hunyuan)", re.IGNORECASE), "hunyuan"),
    (re.compile(r"^deepseek", re.IGNORECASE), "deepseek"),
    (re.compile(r"^(?:xiaomi[-_./]*)?mimo", re.IGNORECASE), "mimo"),
    (re.compile(r"^gemini", re.IGNORECASE), "gemini"),
    (re.compile(r"^claude", re.IGNORECASE), "claude"),
    (re.compile(r"^qwen", re.IGNORECASE), "qwen"),
    (re.compile(r"^(?:chat)?glm", re.IGNORECASE), "glm"),
    (re.compile(r"^gpt", re.IGNORECASE), "gpt"),
    (re.compile(r"^doubao", re.IGNORECASE), "doubao"),
    (re.compile(r"^(?:kimi|moonshot)", re.IGNORECASE), "kimi"),
    (re.compile(r"^ernie", re.IGNORECASE), "ernie"),
    (re.compile(r"^llama", re.IGNORECASE), "llama"),
    (re.compile(r"^(?:mistral|mixtral)", re.IGNORECASE), "mistral"),
)


class SameModelJudgeError(RuntimeError):
    """Raised when ``judge_model`` is identical to, in the same slot as, or same family as ``writer_model``."""


class JudgeResponseError(RuntimeError):
    """Raised when judge LLM output is empty, non-JSON, missing fields, or violates enum constraints."""


@dataclass
class PairwiseResult:
    """Result of a 2-round order-swapped blind pairwise comparison."""

    winner: str  # "candidate" | "reference" | "tie"
    reason: str
    drop_risk_point: str
    round_1_winner: str  # "candidate" | "reference" | "tie"
    round_2_winner: str  # "candidate" | "reference" | "tie"
    raw_responses: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ArcVerdict:
    """Volume/arc-level diagnostic verdict from ``PairwiseJudge.arc_review``."""

    verdict: str  # "PASS" | "FAIL"
    problems: List[Dict[str, Any]]
    summary: str
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VolumeHealthJudgeResult:
    """End-of-volume 6-point semantic health verdict from ``PairwiseJudge.volume_health_review``."""

    verdict: str  # "PASS" | "FAIL"
    checks: List[Dict[str, Any]]
    summary: str
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LedgerAlignmentResult:
    """Cross-family ledger-vs-prose semantic audit verdict from ``PairwiseJudge.ledger_alignment_review``."""

    verdict: str  # "PASS" | "FAIL"
    issues: List[Dict[str, Any]]
    summary: str
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ContinuityJudgeResult:
    """Cross-family adjacent-chapter continuity verdict from ``PairwiseJudge.continuity_review``."""

    verdict: str  # "PASS" | "FAIL" (FAIL iff at least one P0 or P1 issue exists)
    issues: List[Dict[str, Any]]
    summary: str
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OutlineArcJudgeResult:
    """Cross-family pre-writing volume outline arc precheck verdict from ``PairwiseJudge.outline_arc_review``."""

    verdict: str  # "PASS" | "FAIL" (FAIL iff at least one P0 or P1 finding exists)
    findings: List[Dict[str, Any]]
    summary: str
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _canonicalize_model_identity(model_id: str) -> Tuple[str, str, Optional[str], Optional[str]]:
    """Return ``(bare_lower, alnum_norm, slot_or_none, family_or_none)`` for a model ID."""
    bare = _strip_site_prefix(model_id).strip().lower()
    bare_no_tier = _TIER_SUFFIX_RE.sub("", bare).strip()
    alnum_full = _ALNUM_ONLY_RE.sub("", bare)
    alnum_core = _ALNUM_ONLY_RE.sub("", bare_no_tier) or alnum_full

    slot: Optional[str] = _EXPLICIT_SLOT_ALIASES.get(alnum_full) or _EXPLICIT_SLOT_ALIASES.get(alnum_core)
    if slot is None:
        matched_slot = _match_model_id_in_whitelist(bare_no_tier or bare, WORKBUDDY_WHITELIST_SLOTS)
        if matched_slot is not None:
            slot = matched_slot

    family: Optional[str] = None
    for pat, fam in _FAMILY_PATTERNS:
        if pat.search(bare_no_tier) or pat.search(bare):
            family = fam
            break

    return bare_no_tier or bare, alnum_core, slot, family


def _check_same_or_same_family_models(judge_model: str, writer_model: str) -> None:
    j_bare, j_norm, j_slot, j_family = _canonicalize_model_identity(judge_model)
    w_bare, w_norm, w_slot, w_family = _canonicalize_model_identity(writer_model)

    if j_bare == w_bare or (j_norm and j_norm == w_norm):
        raise SameModelJudgeError(
            f"禁止同模型自审：judge_model={judge_model!r} 与 writer_model={writer_model!r} "
            f"规范化后相同 ({j_norm!r})。"
        )

    if j_slot is not None and w_slot is not None and j_slot == w_slot:
        raise SameModelJudgeError(
            f"禁止同槽位模型自审：judge_model={judge_model!r} 与 writer_model={writer_model!r} "
            f"同属 WorkBuddy 槽位 {j_slot!r}。"
        )

    if j_family is not None and w_family is not None and j_family == w_family:
        raise SameModelJudgeError(
            f"禁止同族模型自审：judge_model={judge_model!r} 与 writer_model={writer_model!r} "
            f"同属 {j_family!r} 模型族。"
        )

    if (
        len(j_norm) >= 4
        and len(w_norm) >= 4
        and (j_norm.startswith(w_norm) or w_norm.startswith(j_norm))
    ):
        raise SameModelJudgeError(
            f"禁止同源前缀模型自审：judge_model={judge_model!r} ({j_norm!r}) 与 "
            f"writer_model={writer_model!r} ({w_norm!r}) 存在同源前缀包含关系。"
        )


def _strip_json_code_fence(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
    return text


def _parse_strict_json_object(raw: Any, *, context: str) -> Dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        raise JudgeResponseError(f"{context}: 裁判响应为空。")
    cleaned = _strip_json_code_fence(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JudgeResponseError(
            f"{context}: 裁判响应不是合法 JSON ({exc}): {cleaned[:200]!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise JudgeResponseError(
            f"{context}: 期望 JSON 对象，实际得到 {type(parsed).__name__}。"
        )
    return parsed


def _require_non_empty_str(payload: Mapping[str, Any], key: str, *, context: str) -> str:
    if key not in payload:
        raise JudgeResponseError(f"{context}: 缺少必填字段 {key!r}。")
    val = payload[key]
    if not isinstance(val, str) or not val.strip():
        raise JudgeResponseError(
            f"{context}: 字段 {key!r} 必须为非空字符串，实际得到 {val!r}。"
        )
    return val.strip()


def _format_context(context: Mapping[str, Any] | str) -> str:
    if isinstance(context, str):
        return context.strip()
    if isinstance(context, MappingABC):
        return json.dumps(dict(context), ensure_ascii=False, indent=2)
    raise ValueError(
        f"context must be a str or Mapping, got {type(context).__name__}."
    )


def _map_ab_winner(raw_winner: str, *, a_is_candidate: bool) -> str:
    if raw_winner == "TIE":
        return "tie"
    if raw_winner == "A":
        return "candidate" if a_is_candidate else "reference"
    if raw_winner == "B":
        return "reference" if a_is_candidate else "candidate"
    raise JudgeResponseError(f"非法的 winner 值 {raw_winner!r}。")


def _validate_volume_health_payload(
    parsed: Mapping[str, Any],
    *,
    context: str,
) -> Tuple[str, List[Dict[str, Any]], str]:
    verdict = _require_non_empty_str(parsed, "verdict", context=context)
    if verdict not in VALID_ARC_VERDICTS:
        raise JudgeResponseError(
            f"{context}: verdict 必须为 {sorted(VALID_ARC_VERDICTS)} 之一，实际得到 {verdict!r}。"
        )
    summary = _require_non_empty_str(parsed, "summary", context=context)

    if "checks" not in parsed:
        raise JudgeResponseError(f"{context}: 缺少必填字段 'checks'。")
    raw_checks = parsed["checks"]
    if not isinstance(raw_checks, list):
        raise JudgeResponseError(
            f"{context}: 'checks' 必须为列表，实际得到 {type(raw_checks).__name__}。"
        )

    valid_id_set = set(VALID_VOLUME_HEALTH_CHECK_IDS)
    validated_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(raw_checks):
        item_ctx = f"{context} checks[{idx}]"
        if not isinstance(item, MappingABC):
            raise JudgeResponseError(
                f"{item_ctx}: 每条体检项必须为 JSON 对象，实际得到 {type(item).__name__}。"
            )
        check_id = _require_non_empty_str(item, "id", context=item_ctx)
        if check_id not in valid_id_set:
            raise JudgeResponseError(
                f"{item_ctx}: id 必须为 {list(VALID_VOLUME_HEALTH_CHECK_IDS)} 之一，实际得到 {check_id!r}。"
            )
        if check_id in validated_by_id:
            raise JudgeResponseError(f"{item_ctx}: 体检项 id {check_id!r} 重复出现。")

        status = _require_non_empty_str(item, "status", context=item_ctx)
        if status not in VALID_VOLUME_HEALTH_STATUSES:
            raise JudgeResponseError(
                f"{item_ctx}: status 必须为 {sorted(VALID_VOLUME_HEALTH_STATUSES)} 之一，实际得到 {status!r}。"
            )

        if "chapters" not in item:
            raise JudgeResponseError(f"{item_ctx}: 缺少必填字段 'chapters'。")
        raw_chs = item["chapters"]
        if not isinstance(raw_chs, list):
            raise JudgeResponseError(
                f"{item_ctx}: 'chapters' 必须为整数列表，实际得到 {type(raw_chs).__name__}。"
            )
        norm_chs: List[int] = []
        for c_idx, ch in enumerate(raw_chs):
            if isinstance(ch, bool) or not isinstance(ch, int) or ch < 1:
                raise JudgeResponseError(
                    f"{item_ctx}.chapters[{c_idx}] 必须为正整数，实际得到 {ch!r}。"
                )
            norm_chs.append(ch)
        if status == "FAIL" and len(norm_chs) == 0:
            raise JudgeResponseError(
                f"{item_ctx}: status='FAIL' 时 'chapters' 必须为非空正整数列表。"
            )

        evidence = _require_non_empty_str(item, "evidence", context=item_ctx)

        if status == "FAIL":
            repair_hint = _require_non_empty_str(item, "repair_hint", context=item_ctx)
        else:
            if "repair_hint" in item:
                raw_hint = item["repair_hint"]
                if not isinstance(raw_hint, str):
                    raise JudgeResponseError(
                        f"{item_ctx}: 字段 'repair_hint' 必须为字符串，实际得到 {raw_hint!r}。"
                    )
                repair_hint = raw_hint.strip()
            else:
                repair_hint = ""

        validated_by_id[check_id] = {
            "id": check_id,
            "status": status,
            "chapters": norm_chs,
            "evidence": evidence,
            "repair_hint": repair_hint,
        }

    missing_ids = [cid for cid in VALID_VOLUME_HEALTH_CHECK_IDS if cid not in validated_by_id]
    if missing_ids:
        raise JudgeResponseError(
            f"{context}: checks 缺少必填体检项 {missing_ids}（必须完整覆盖全部 6 项）。"
        )

    ordered_checks = [validated_by_id[cid] for cid in VALID_VOLUME_HEALTH_CHECK_IDS]
    failed_ids = [c["id"] for c in ordered_checks if c["status"] == "FAIL"]
    if failed_ids and verdict != "FAIL":
        raise JudgeResponseError(
            f"{context}: 存在 FAIL 项 {failed_ids}，但顶层 verdict={verdict!r}（必须为 'FAIL'）。"
        )
    if not failed_ids and verdict != "PASS":
        raise JudgeResponseError(
            f"{context}: 全部 6 项均为 PASS，但顶层 verdict={verdict!r}（必须为 'PASS'）。"
        )

    return verdict, ordered_checks, summary


def _validate_ledger_alignment_payload(
    parsed: Mapping[str, Any],
    *,
    valid_chapters: set[int],
    context: str,
) -> Tuple[str, List[Dict[str, Any]], str]:
    verdict = _require_non_empty_str(parsed, "verdict", context=context)
    if verdict not in VALID_ARC_VERDICTS:
        raise JudgeResponseError(
            f"{context}: verdict 必须为 {sorted(VALID_ARC_VERDICTS)} 之一，实际得到 {verdict!r}。"
        )
    summary = _require_non_empty_str(parsed, "summary", context=context)

    if "issues" not in parsed:
        raise JudgeResponseError(f"{context}: 缺少必填字段 'issues'。")
    raw_issues = parsed["issues"]
    if not isinstance(raw_issues, list):
        raise JudgeResponseError(
            f"{context}: 'issues' 必须为列表，实际得到 {type(raw_issues).__name__}。"
        )

    validated_issues: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_issues):
        item_ctx = f"{context} issues[{idx}]"
        if not isinstance(item, MappingABC):
            raise JudgeResponseError(
                f"{item_ctx}: 每条账实问题必须为 JSON 对象，实际得到 {type(item).__name__}。"
            )
        raw_ch = item.get("chapter")
        if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or raw_ch < 1:
            raise JudgeResponseError(
                f"{item_ctx}: 'chapter' 必须为正整数，实际得到 {raw_ch!r}。"
            )
        if raw_ch not in valid_chapters:
            raise JudgeResponseError(
                f"{item_ctx}: chapter={raw_ch} 不在待审真实章号集合 {sorted(valid_chapters)} 内。"
            )
        ledger_key = _require_non_empty_str(item, "ledger_key", context=item_ctx)
        evidence = _require_non_empty_str(item, "evidence", context=item_ctx)
        repair_hint = _require_non_empty_str(item, "repair_hint", context=item_ctx)
        validated_issues.append(
            {
                "chapter": raw_ch,
                "ledger_key": ledger_key,
                "evidence": evidence,
                "repair_hint": repair_hint,
            }
        )

    if verdict == "FAIL" and len(validated_issues) == 0:
        raise JudgeResponseError(f"{context}: verdict='FAIL' 时 'issues' 不能为空。")
    if verdict == "PASS" and len(validated_issues) > 0:
        raise JudgeResponseError(
            f"{context}: verdict='PASS' 时 'issues' 必须为空列表，实际有 {len(validated_issues)} 项。"
        )

    return verdict, validated_issues, summary


def _validate_continuity_payload(
    parsed: Mapping[str, Any],
    *,
    valid_pairs: set[Tuple[int, int]],
    context: str,
) -> Tuple[str, List[Dict[str, Any]], str]:
    verdict = _require_non_empty_str(parsed, "verdict", context=context)
    if verdict not in VALID_ARC_VERDICTS:
        raise JudgeResponseError(
            f"{context}: verdict 必须为 {sorted(VALID_ARC_VERDICTS)} 之一，实际得到 {verdict!r}。"
        )
    summary = _require_non_empty_str(parsed, "summary", context=context)

    if "issues" not in parsed:
        raise JudgeResponseError(f"{context}: 缺少必填字段 'issues'。")
    raw_issues = parsed["issues"]
    if not isinstance(raw_issues, list):
        raise JudgeResponseError(
            f"{context}: 'issues' 必须为列表，实际得到 {type(raw_issues).__name__}。"
        )

    validated_issues: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_issues):
        item_ctx = f"{context} issues[{idx}]"
        if not isinstance(item, MappingABC):
            raise JudgeResponseError(
                f"{item_ctx}: 每条衔接问题必须为 JSON 对象，实际得到 {type(item).__name__}。"
            )
        prev_ch = item.get("prev_chapter")
        next_ch = item.get("next_chapter")
        if isinstance(prev_ch, bool) or not isinstance(prev_ch, int) or prev_ch < 1:
            raise JudgeResponseError(
                f"{item_ctx}: 'prev_chapter' 必须为正整数，实际得到 {prev_ch!r}。"
            )
        if isinstance(next_ch, bool) or not isinstance(next_ch, int) or next_ch <= prev_ch:
            raise JudgeResponseError(
                f"{item_ctx}: 'next_chapter' 必须为大于 prev_chapter({prev_ch}) 的正整数，实际得到 {next_ch!r}。"
            )
        if (prev_ch, next_ch) not in valid_pairs:
            raise JudgeResponseError(
                f"{item_ctx}: 相邻章对 ({prev_ch}, {next_ch}) 不在待审边界集合 {sorted(valid_pairs)} 内。"
            )
        dimension = _require_non_empty_str(item, "dimension", context=item_ctx)
        if dimension not in VALID_CONTINUITY_DIMENSIONS:
            raise JudgeResponseError(
                f"{item_ctx}: dimension 必须为 {sorted(VALID_CONTINUITY_DIMENSIONS)} 之一，实际得到 {dimension!r}。"
            )
        severity = _require_non_empty_str(item, "severity", context=item_ctx)
        if severity not in VALID_CONTINUITY_SEVERITIES:
            raise JudgeResponseError(
                f"{item_ctx}: severity 必须为 {sorted(VALID_CONTINUITY_SEVERITIES)} 之一，实际得到 {severity!r}。"
            )
        evidence = _require_non_empty_str(item, "evidence", context=item_ctx)
        if severity in BLOCKING_CONTINUITY_SEVERITIES:
            repair_hint = _require_non_empty_str(item, "repair_hint", context=item_ctx)
        else:
            raw_hint = item.get("repair_hint", "")
            if not isinstance(raw_hint, str):
                raise JudgeResponseError(
                    f"{item_ctx}: 字段 'repair_hint' 必须为字符串，实际得到 {raw_hint!r}。"
                )
            repair_hint = raw_hint.strip()

        validated_issues.append(
            {
                "prev_chapter": prev_ch,
                "next_chapter": next_ch,
                "dimension": dimension,
                "severity": severity,
                "evidence": evidence,
                "repair_hint": repair_hint,
            }
        )

    has_blocking = any(i["severity"] in BLOCKING_CONTINUITY_SEVERITIES for i in validated_issues)
    if has_blocking and verdict != "FAIL":
        raise JudgeResponseError(
            f"{context}: 存在 P0/P1 阻断级衔接冲突，但顶层 verdict={verdict!r}（必须为 'FAIL'）。"
        )
    if not has_blocking and verdict != "PASS":
        raise JudgeResponseError(
            f"{context}: 不存在 P0/P1 阻断级衔接冲突，但顶层 verdict={verdict!r}（仅 P0/P1 可判 'FAIL'，其余必须为 'PASS'）。"
        )

    return verdict, validated_issues, summary


def _validate_outline_arc_payload(
    parsed: Mapping[str, Any],
    *,
    valid_chapters: set[int],
    context: str,
) -> Tuple[str, List[Dict[str, Any]], str]:
    verdict = _require_non_empty_str(parsed, "verdict", context=context)
    if verdict not in VALID_ARC_VERDICTS:
        raise JudgeResponseError(
            f"{context}: verdict 必须为 {sorted(VALID_ARC_VERDICTS)} 之一，实际得到 {verdict!r}。"
        )
    summary = _require_non_empty_str(parsed, "summary", context=context)

    if "findings" not in parsed:
        raise JudgeResponseError(f"{context}: 缺少必填字段 'findings'。")
    raw_findings = parsed["findings"]
    if not isinstance(raw_findings, list):
        raise JudgeResponseError(
            f"{context}: 'findings' 必须为列表，实际得到 {type(raw_findings).__name__}。"
        )

    validated_findings: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_findings):
        item_ctx = f"{context} findings[{idx}]"
        if not isinstance(item, MappingABC):
            raise JudgeResponseError(
                f"{item_ctx}: 每条大纲预审问题必须为 JSON 对象，实际得到 {type(item).__name__}。"
            )
        prob_type = _require_non_empty_str(item, "type", context=item_ctx)
        if prob_type not in VALID_OUTLINE_ARC_PROBLEM_TYPES:
            raise JudgeResponseError(
                f"{item_ctx}: type 必须为 {sorted(VALID_OUTLINE_ARC_PROBLEM_TYPES)} 之一，实际得到 {prob_type!r}。"
            )
        severity = _require_non_empty_str(item, "severity", context=item_ctx)
        if severity not in VALID_OUTLINE_ARC_SEVERITIES:
            raise JudgeResponseError(
                f"{item_ctx}: severity 必须为 {sorted(VALID_OUTLINE_ARC_SEVERITIES)} 之一，实际得到 {severity!r}。"
            )
        if "chapters" not in item:
            raise JudgeResponseError(f"{item_ctx}: 缺少必填字段 'chapters'。")
        raw_chs = item["chapters"]
        if not isinstance(raw_chs, list) or len(raw_chs) == 0:
            raise JudgeResponseError(
                f"{item_ctx}: 'chapters' 必须为非空正整数列表，实际得到 {raw_chs!r}。"
            )
        norm_chs: List[int] = []
        for c_idx, ch in enumerate(raw_chs):
            if isinstance(ch, bool) or not isinstance(ch, int) or ch < 1:
                raise JudgeResponseError(
                    f"{item_ctx}.chapters[{c_idx}] 必须为正整数，实际得到 {ch!r}。"
                )
            if ch not in valid_chapters:
                raise JudgeResponseError(
                    f"{item_ctx}.chapters[{c_idx}]={ch} 不在待审真实章号集合 {sorted(valid_chapters)} 内。"
                )
            if ch not in norm_chs:
                norm_chs.append(ch)
        evidence = _require_non_empty_str(item, "evidence", context=item_ctx)
        if severity in BLOCKING_OUTLINE_ARC_SEVERITIES:
            repair_hint = _require_non_empty_str(item, "repair_hint", context=item_ctx)
        else:
            raw_hint = item.get("repair_hint", "")
            if not isinstance(raw_hint, str):
                raise JudgeResponseError(
                    f"{item_ctx}: 字段 'repair_hint' 必须为字符串，实际得到 {raw_hint!r}。"
                )
            repair_hint = raw_hint.strip()

        validated_findings.append(
            {
                "type": prob_type,
                "severity": severity,
                "chapters": sorted(norm_chs),
                "evidence": evidence,
                "repair_hint": repair_hint,
            }
        )

    has_blocking = any(
        f["severity"] in BLOCKING_OUTLINE_ARC_SEVERITIES for f in validated_findings
    )
    if has_blocking and verdict != "FAIL":
        raise JudgeResponseError(
            f"{context}: 存在 P0/P1 阻断级大纲重复/结构病灶，但顶层 verdict={verdict!r}（必须为 'FAIL'）。"
        )
    if not has_blocking and verdict != "PASS":
        raise JudgeResponseError(
            f"{context}: 不存在 P0/P1 阻断级问题，但顶层 verdict={verdict!r}（仅 P0/P1 可判 'FAIL'，其余必须为 'PASS'）。"
        )

    return verdict, validated_findings, summary


_FORBIDDEN_JUDGE_HY4STD_RE = re.compile(
    r"(?:^|[/:_\-])hy4[-_.]?std(?:$|[/:_\-(])",
    re.IGNORECASE,
)


def _check_forbidden_judge_model(judge_model: str) -> None:
    cleaned = str(judge_model or "").strip()
    if cleaned and _FORBIDDEN_JUDGE_HY4STD_RE.search(cleaned):
        raise LLMConfigurationError(
            f"judge_model 不允许使用禁用模型：禁止使用 wb/hy4std（收到 {cleaned!r}）。"
        )
    forbidden = find_forbidden_model_reason(cleaned)
    if forbidden:
        raise LLMConfigurationError(f"judge_model 不允许使用禁用模型：{forbidden}。")


class PairwiseJudge:
    """Cross-family blind pairwise judge and multi-chapter volume-arc reviewer."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        judge_model: str,
        writer_model: str,
        rng: Optional[random.Random] = None,
    ) -> None:
        if provider is None or not callable(getattr(provider, "generate", None)):
            raise LLMConfigurationError("provider must implement generate(LLMRequest) -> LLMResponse.")
        if not isinstance(judge_model, str) or not judge_model.strip():
            raise LLMConfigurationError("judge_model must be a non-empty string.")
        if not isinstance(writer_model, str) or not writer_model.strip():
            raise LLMConfigurationError("writer_model must be a non-empty string.")

        self.provider = provider
        self.judge_model = judge_model.strip()
        self.writer_model = writer_model.strip()
        self._rng = rng if rng is not None else random

        _check_forbidden_judge_model(self.judge_model)
        _check_same_or_same_family_models(self.judge_model, self.writer_model)

    def _invoke_judge(
        self,
        *,
        request_id: str,
        system_prompt: str,
        user_prompt: str,
        chapter: int = 0,
        attempt: int = 1,
        max_tokens: int = 2048,
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> str:
        total_attempts = 1 + MAX_EMPTY_RESPONSE_RETRIES
        for retry_idx in range(total_attempts):
            meta: Dict[str, Any] = {"model": self.judge_model}
            if extra_meta:
                meta.update(extra_meta)
            if retry_idx > 0:
                meta["empty_response_retry"] = retry_idx
            req = LLMRequest(
                request_id=request_id,
                chapter=chapter,
                attempt=attempt + retry_idx,
                purpose="critic",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.2,
                max_tokens=max_tokens,
                metadata=meta,
            )
            resp = self.provider.generate(req)
            if not isinstance(resp, LLMResponse) or not isinstance(resp.content, str):
                raise JudgeResponseError(
                    f"{request_id}: provider.generate 必须返回含字符串 content 的 LLMResponse。"
                )
            if resp.content.strip():
                return resp.content
            if retry_idx < MAX_EMPTY_RESPONSE_RETRIES:
                logger.warning(
                    "%s: provider returned empty content on attempt %d/%d (model=%s); retrying once.",
                    request_id,
                    retry_idx + 1,
                    total_attempts,
                    self.judge_model,
                )
        raise JudgeResponseError(
            f"{request_id}: provider 返回空文本响应（已重试 {MAX_EMPTY_RESPONSE_RETRIES} 次仍为空）。"
        )

    def _run_pairwise_round(
        self,
        *,
        round_num: int,
        sample_a: str,
        sample_b: str,
        a_is_candidate: bool,
        context_str: str,
    ) -> Tuple[str, str, str, str]:
        system_prompt = (
            "你是资深网文主编，正在执行盲评两两对比（样本 A 与样本 B 顺序已随机打乱，请勿受位置影响）。\n"
            "请从开篇钩子、叙事节奏、人物区分度、画面感与读者追读动力出发，判断哪个样本更优。\n"
            "只允许输出合法 JSON 对象，严禁输出额外说明或 Markdown 以外的文字：\n"
            '{"winner": "A"|"B"|"TIE", "reason": "具体对比理由（非空）", '
            '"drop_risk_point": "最可能让读者弃书的位置或片段说明（非空，若无明显弃书点也须明确写出判断依据）"}'
        )
        ctx_block = f"【背景/大纲约束】\n{context_str}\n\n" if context_str else ""
        user_prompt = (
            f"{ctx_block}"
            f"=== 样本 A ===\n{sample_a.strip()}\n\n"
            f"=== 样本 B ===\n{sample_b.strip()}\n\n"
            "请严格输出 JSON。"
        )
        raw_content = self._invoke_judge(
            request_id=f"pairwise-r{round_num}",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            attempt=round_num,
            extra_meta={"judge_task": "pairwise_compare", "round": round_num},
        )
        ctx_label = f"compare round {round_num}"
        parsed = _parse_strict_json_object(raw_content, context=ctx_label)
        raw_winner = _require_non_empty_str(parsed, "winner", context=ctx_label)
        if raw_winner not in VALID_PAIRWISE_RAW_WINNERS:
            raise JudgeResponseError(
                f"{ctx_label}: winner 必须为 {sorted(VALID_PAIRWISE_RAW_WINNERS)} 之一，实际得到 {raw_winner!r}。"
            )
        reason = _require_non_empty_str(parsed, "reason", context=ctx_label)
        drop_risk_point = _require_non_empty_str(parsed, "drop_risk_point", context=ctx_label)
        mapped_winner = _map_ab_winner(raw_winner, a_is_candidate=a_is_candidate)
        return mapped_winner, reason, drop_risk_point, raw_content

    def compare(
        self,
        candidate: str,
        reference: str,
        *,
        context: Mapping[str, Any] | str = "",
    ) -> PairwiseResult:
        """Run a 2-round order-swapped blind comparison between ``candidate`` and ``reference``."""
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("candidate must be a non-empty string.")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("reference must be a non-empty string.")
        context_str = _format_context(context)

        r1_a_is_cand = bool(self._rng.choice((True, False)))
        if r1_a_is_cand:
            r1_a, r1_b = candidate, reference
            r2_a, r2_b = reference, candidate
        else:
            r1_a, r1_b = reference, candidate
            r2_a, r2_b = candidate, reference

        r1_winner, r1_reason, r1_drop, r1_raw = self._run_pairwise_round(
            round_num=1,
            sample_a=r1_a,
            sample_b=r1_b,
            a_is_candidate=r1_a_is_cand,
            context_str=context_str,
        )
        r2_winner, r2_reason, r2_drop, r2_raw = self._run_pairwise_round(
            round_num=2,
            sample_a=r2_a,
            sample_b=r2_b,
            a_is_candidate=not r1_a_is_cand,
            context_str=context_str,
        )

        if r1_winner == r2_winner:
            final_winner = r1_winner
            combined_reason = (
                r1_reason
                if r1_reason == r2_reason
                else f"[轮1一致:{r1_winner}] {r1_reason} | [轮2一致:{r2_winner}] {r2_reason}"
            )
        else:
            final_winner = "tie"
            combined_reason = (
                f"[交换顺序结果不一致判平] 轮1={r1_winner} ({r1_reason}) | "
                f"轮2={r2_winner} ({r2_reason})"
            )

        combined_drop = (
            r1_drop
            if r1_drop == r2_drop
            else f"[轮1] {r1_drop} | [轮2] {r2_drop}"
        )

        return PairwiseResult(
            winner=final_winner,
            reason=combined_reason,
            drop_risk_point=combined_drop,
            round_1_winner=r1_winner,
            round_2_winner=r2_winner,
            raw_responses=[r1_raw, r2_raw],
        )

    def arc_review(
        self,
        chapters: Sequence[str],
        volume_card: Mapping[str, Any],
        *,
        chapter_numbers: Optional[Sequence[int]] = None,
    ) -> ArcVerdict:
        """Review a batch of consecutive chapters against ``volume_card`` for arc-level defects."""
        _check_same_or_same_family_models(self.judge_model, self.writer_model)
        if (
            chapters is None
            or isinstance(chapters, (str, bytes, bytearray))
            or not isinstance(chapters, SequenceABC)
            or len(chapters) == 0
        ):
            raise ValueError("chapters must be a non-empty sequence of chapter texts.")
        cleaned_chapters: List[str] = []
        for idx, ch_text in enumerate(chapters):
            if not isinstance(ch_text, str) or not ch_text.strip():
                raise ValueError(f"chapters[{idx}] must be a non-empty string.")
            cleaned_chapters.append(ch_text.strip())

        if volume_card is None or not isinstance(volume_card, MappingABC) or len(volume_card) == 0:
            raise ValueError("volume_card must be a non-empty Mapping.")

        explicit_chapter_numbers = chapter_numbers is not None
        resolved_chapter_numbers: List[int]
        if explicit_chapter_numbers:
            if (
                isinstance(chapter_numbers, (str, bytes, bytearray))
                or not isinstance(chapter_numbers, SequenceABC)
            ):
                raise ValueError("chapter_numbers must be a Sequence[int] or None.")
            if len(chapter_numbers) != len(cleaned_chapters):
                raise ValueError(
                    f"chapter_numbers length ({len(chapter_numbers)}) must match chapters length ({len(cleaned_chapters)})."
                )
            resolved_chapter_numbers = []
            for idx, ch_no in enumerate(chapter_numbers):
                if isinstance(ch_no, bool) or not isinstance(ch_no, int) or ch_no < 1:
                    raise ValueError(
                        f"chapter_numbers[{idx}] must be a positive integer, got {ch_no!r}."
                    )
                resolved_chapter_numbers.append(int(ch_no))
            if len(set(resolved_chapter_numbers)) != len(resolved_chapter_numbers):
                raise ValueError(
                    f"chapter_numbers must not contain duplicates: {resolved_chapter_numbers}."
                )
        else:
            resolved_chapter_numbers = list(range(1, len(cleaned_chapters) + 1))

        valid_chapter_set = set(resolved_chapter_numbers)
        chapter_range_hint = (
            f"problems[*].chapters 必须全部使用本次标注的真实全书章号（允许集合：{resolved_chapter_numbers}），"
            "严禁填写从 1 开始的窗口相对序号。"
            if explicit_chapter_numbers
            else "problems[*].chapters 请准确填写真实章号。"
        )

        system_prompt = (
            "你是资深网文连载总编，负责卷级弧线会诊。\n"
            "请对照本卷卷卡（volume_card），审视连续多章是否存在以下 5 类结构性病灶：\n"
            '- "同质化"：连续多章桥段/冲突/套路高度重复\n'
            '- "原地踏步"：主线与人物关系缺乏实质推进\n'
            '- "爽感疲劳"：打脸或爽点模式单一、边际递减\n'
            '- "工具人"：配角沦为单一触发器或毫无自主性\n'
            '- "跑偏"：偏离本卷目标、核心卖点或设定边界\n'
            "硬性一致约束：\n"
            '- 若判定 "verdict": "PASS"，则 "problems" 必须严格为空数组 []（轻微改进建议只能写在 "summary" 中）；\n'
            '- 只要 "problems" 列出任意 1 条结构性病灶，"verdict" 必须为 "FAIL"；\n'
            '- 若判定 "verdict": "FAIL"，则 "problems" 必须至少列出 1 条具体病灶；\n'
            f"- {chapter_range_hint}\n"
            "只允许输出严格 JSON 对象（每条 evidence 控制在 120 字以内、summary 控制在 150 字以内，JSON 字符串值内部严禁使用英文双引号 \"，引用字词一律用中文单引号 ‘’，保证 JSON 完整闭合）：\n"
            '{"verdict": "PASS"|"FAIL", '
            '"problems": [{"type": "同质化"|"原地踏步"|"爽感疲劳"|"工具人"|"跑偏", '
            '"chapters": [int, ...], "evidence": "具体依据（非空）"}], '
            '"summary": "整段评估总结（非空）"}'
        )
        card_json = json.dumps(dict(volume_card), ensure_ascii=False, indent=2)
        chapters_block = "\n\n".join(
            f"--- 第 {ch_no} 章 ---\n{txt}"
            for ch_no, txt in zip(resolved_chapter_numbers, cleaned_chapters)
        )
        base_user_prompt = (
            f"【本卷卷卡】\n{card_json}\n\n"
            f"【待审连续章节（真实章号：{resolved_chapter_numbers[0]}～{resolved_chapter_numbers[-1]}，共 {len(cleaned_chapters)} 章）】\n{chapters_block}\n\n"
            "请严格输出 JSON（PASS 时 problems 必须为 []；FAIL 时 problems 必须非空，且 chapters 必须使用真实章号）。"
        )

        ctx_label = "arc_review"
        max_contract_attempts = 2
        retry_hint = ""
        for contract_attempt in range(1, max_contract_attempts + 1):
            user_prompt = base_user_prompt if not retry_hint else f"{base_user_prompt}\n\n{retry_hint}"
            raw_content = self._invoke_judge(
                request_id="arc-review" if contract_attempt == 1 else f"arc-review-fix{contract_attempt - 1}",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                chapter=resolved_chapter_numbers[-1],
                attempt=contract_attempt,
                max_tokens=8192,
                extra_meta={
                    "judge_task": "arc_review",
                    "chapter_count": len(cleaned_chapters),
                    "chapter_numbers": list(resolved_chapter_numbers),
                    "contract_attempt": contract_attempt,
                },
            )

            try:
                parsed = _parse_strict_json_object(raw_content, context=ctx_label)
            except JudgeResponseError as parse_exc:
                if contract_attempt < max_contract_attempts:
                    logger.warning(
                        "%s malformed JSON on attempt %d/%d (%s); retrying once with explicit JSON syntax correction.",
                        ctx_label,
                        contract_attempt,
                        max_contract_attempts,
                        parse_exc,
                    )
                    retry_hint = (
                        f"【JSON语法纠偏重审】你上一次输出不是合法 JSON：{parse_exc}\n"
                        '请重新输出严格合法的 JSON 对象，字符串值内部严禁包含未转义英文双引号 "（引用字词请改用中文单引号 ‘’）。'
                    )
                    continue
                raise
            verdict = _require_non_empty_str(parsed, "verdict", context=ctx_label)
            if verdict not in VALID_ARC_VERDICTS:
                raise JudgeResponseError(
                    f"{ctx_label}: verdict 必须为 {sorted(VALID_ARC_VERDICTS)} 之一，实际得到 {verdict!r}。"
                )
            summary = _require_non_empty_str(parsed, "summary", context=ctx_label)

            if "problems" not in parsed:
                raise JudgeResponseError(f"{ctx_label}: 缺少必填字段 'problems'。")
            raw_problems = parsed["problems"]
            if not isinstance(raw_problems, list):
                raise JudgeResponseError(
                    f"{ctx_label}: 'problems' 必须为列表，实际得到 {type(raw_problems).__name__}。"
                )

            validated_problems: List[Dict[str, Any]] = []
            out_of_range_chs: List[int] = []
            for idx, item in enumerate(raw_problems):
                item_ctx = f"{ctx_label} problems[{idx}]"
                if not isinstance(item, MappingABC):
                    raise JudgeResponseError(
                        f"{item_ctx}: 每条问题必须为 JSON 对象，实际得到 {type(item).__name__}。"
                    )
                prob_type = _require_non_empty_str(item, "type", context=item_ctx)
                if prob_type not in VALID_ARC_PROBLEM_TYPES:
                    raise JudgeResponseError(
                        f"{item_ctx}: type 必须为 {sorted(VALID_ARC_PROBLEM_TYPES)} 之一，实际得到 {prob_type!r}。"
                    )
                if "chapters" not in item:
                    raise JudgeResponseError(f"{item_ctx}: 缺少必填字段 'chapters'。")
                prob_chs = item["chapters"]
                if not isinstance(prob_chs, list) or len(prob_chs) == 0:
                    raise JudgeResponseError(
                        f"{item_ctx}: 'chapters' 必须为非空整数列表，实际得到 {prob_chs!r}。"
                    )
                norm_chs: List[int] = []
                for c_idx, ch in enumerate(prob_chs):
                    if isinstance(ch, bool) or not isinstance(ch, int) or ch < 1:
                        raise JudgeResponseError(
                            f"{item_ctx}.chapters[{c_idx}] 必须为正整数，实际得到 {ch!r}。"
                        )
                    if explicit_chapter_numbers and ch not in valid_chapter_set:
                        out_of_range_chs.append(ch)
                    norm_chs.append(ch)
                evidence = _require_non_empty_str(item, "evidence", context=item_ctx)
                validated_problems.append(
                    {
                        "type": prob_type,
                        "chapters": norm_chs,
                        "evidence": evidence,
                    }
                )

            mismatch_err: Optional[str] = None
            if out_of_range_chs:
                mismatch_err = (
                    f"{ctx_label}: problems[*].chapters 包含窗口外非法章号 {sorted(set(out_of_range_chs))}，"
                    f"必须全部落在真实章号集合 {resolved_chapter_numbers} 内（禁止使用相对序号）。"
                )
            elif verdict == "FAIL" and len(validated_problems) == 0:
                mismatch_err = f"{ctx_label}: verdict='FAIL' 时 'problems' 不能为空。"
            elif verdict == "PASS" and len(validated_problems) > 0:
                mismatch_err = (
                    f"{ctx_label}: verdict='PASS' 时 'problems' 必须为空列表，实际有 {len(validated_problems)} 项。"
                )

            if mismatch_err is None:
                return ArcVerdict(
                    verdict=verdict,
                    problems=validated_problems,
                    summary=summary,
                    raw_response=raw_content,
                )

            if contract_attempt < max_contract_attempts:
                logger.warning(
                    "%s contract mismatch on attempt %d/%d (%s); retrying once with explicit schema correction.",
                    ctx_label,
                    contract_attempt,
                    max_contract_attempts,
                    mismatch_err,
                )
                retry_hint = (
                    f"【格式纠偏重审】你上一次输出触发契约冲突：{mismatch_err}\n"
                    f"请严格使用本次真实章号集合 {resolved_chapter_numbers}（严禁填 1..{len(cleaned_chapters)} 相对序号）；"
                    '若整体达标通过，请输出 "verdict": "PASS" 且 "problems": []（微瑕写进 summary）；'
                    '若存在必须整改的结构性病灶，请输出 "verdict": "FAIL" 且在 "problems" 中列出。只输出严格 JSON。'
                )
                continue
            raise JudgeResponseError(mismatch_err)

        raise JudgeResponseError(f"{ctx_label}: exhausted contract retries.")

    def volume_health_review(
        self,
        chapters: Sequence[str],
        volume_card: Mapping[str, Any],
        *,
        prev_volume_card: Optional[Mapping[str, Any]] = None,
        cast_cards: Optional[Sequence[Mapping[str, Any]]] = None,
        deterministic_summary: Optional[Mapping[str, Any]] = None,
    ) -> VolumeHealthJudgeResult:
        """Run end-of-volume 6-point semantic health review against ``volume_card``."""
        _check_same_or_same_family_models(self.judge_model, self.writer_model)
        if (
            chapters is None
            or isinstance(chapters, (str, bytes, bytearray))
            or not isinstance(chapters, SequenceABC)
            or len(chapters) == 0
        ):
            raise ValueError("chapters must be a non-empty sequence of chapter texts.")
        cleaned_chapters: List[str] = []
        for idx, ch_text in enumerate(chapters):
            if not isinstance(ch_text, str) or not ch_text.strip():
                raise ValueError(f"chapters[{idx}] must be a non-empty string.")
            cleaned_chapters.append(ch_text.strip())

        if volume_card is None or not isinstance(volume_card, MappingABC) or len(volume_card) == 0:
            raise ValueError("volume_card must be a non-empty Mapping.")
        if prev_volume_card is not None and not isinstance(prev_volume_card, MappingABC):
            raise ValueError(
                f"prev_volume_card must be a Mapping or None, got {type(prev_volume_card).__name__}."
            )
        cleaned_cast_cards: Optional[List[Dict[str, Any]]] = None
        if cast_cards is not None:
            if isinstance(cast_cards, (str, bytes, bytearray)) or not isinstance(
                cast_cards, SequenceABC
            ):
                raise ValueError("cast_cards must be a sequence of Mapping objects or None.")
            cleaned_cast_cards = []
            for idx, card in enumerate(cast_cards):
                if not isinstance(card, MappingABC):
                    raise ValueError(
                        f"cast_cards[{idx}] must be a Mapping, got {type(card).__name__}."
                    )
                cleaned_cast_cards.append(dict(card))
        if deterministic_summary is not None and not isinstance(deterministic_summary, MappingABC):
            raise ValueError(
                "deterministic_summary must be a Mapping or None, "
                f"got {type(deterministic_summary).__name__}."
            )

        system_prompt = (
            "你是资深网文连载总编，正在执行【卷末六项硬体检】终审。本卷体检不通过将直接锁卷、禁止开下一卷。\n"
            "请对照本卷卷卡（volume_card）、上一卷卷卡（如有）、本卷角色卡与确定性核验摘要，逐一审查以下全部 6 项（严禁遗漏、严禁重复）：\n"
            '- "VH_01_NO_ROUTINE_REPEAT"：无套路重复与同质化（严查与上一卷及本卷前文桥段/爽点/冲突结构复读、换皮重复或触犯上一卷禁用套路）\n'
            '- "VH_02_FORESHADOW_AND_REWARD"：伏笔闭环与阶段回报（检查本卷应埋/应回收伏笔是否自然落地，高潮与阶段回报是否真正兑现）\n'
            '- "VH_03_CHARACTER_AND_ARC"：人物弧光与退场边界（主角与核心配角是否具备独立目标/缺陷/成长弧光，避免工具人化，且前卷退场角色不越界）\n'
            '- "VH_04_CORE_FLAVOR_QUOTA"：核心卖点风味与配额（是否紧扣主线核心卖点与本卷风味/案件配额，无跑偏、无单一词垄断、无注水）\n'
            '- "VH_05_THREE_ACT_AND_HOOK"：三幕结构与卷末钩子（本卷是否起承转合完整、高潮发力，相邻章时间/地点/道具/钩子衔接无断层吃书——若确定性摘要含 continuity_audit 须逐条核验，并在卷尾留足进入下一卷的强钩子与主线推进）\n'
            '- "VH_06_LEDGER_AND_DEBT_MATH"：数值账本与账实一致性（必须逐章核对确定性摘要中的 ledger_audit 逐笔 ledger_mutations 与正文证据句，严格审查现金/粉丝/阴债/战力变动是否事件真实存在、收支方向一致、量级合理、到账时机不穿帮且不破人设铁律；严禁放过空账、方向倒挂或延后到账提前入账）\n'
            "硬性一致约束：\n"
            '- "checks" 必须恰好包含上述全部 6 个 id，无遗漏、无重复；\n'
            '- 每项必须含 "id", "status" ("PASS"|"FAIL"), "chapters" (正整数列表：FAIL 时必填非空，PASS 时允许 []), '
            '"evidence" (非空，控制在 120 字以内), "repair_hint" (FAIL 时必填具体可执行返修指引，PASS 时可为空字符串 "")；\n'
            '- 只要任意 1 项 status=="FAIL"，顶层 "verdict" 必须为 "FAIL"；全部 6 项均为 "PASS" 时，顶层 "verdict" 必须为 "PASS"。\n'
            "只允许输出严格 JSON 对象（summary 控制在 180 字以内，JSON 字符串值内部严禁使用英文双引号 \"，引用字词一律用中文单引号 ‘’，保证 JSON 完整闭合）：\n"
            '{"verdict": "PASS"|"FAIL", '
            '"checks": [{"id": "VH_01_NO_ROUTINE_REPEAT", "status": "PASS"|"FAIL", '
            '"chapters": [int, ...], "evidence": "具体依据（非空）", "repair_hint": "返修指引（FAIL时非空）"}], '
            '"summary": "整卷终审总结（非空）"}'
        )

        card_json = json.dumps(dict(volume_card), ensure_ascii=False, indent=2)
        sections: List[str] = [f"【本卷卷卡】\n{card_json}"]
        if prev_volume_card is not None:
            prev_json = json.dumps(dict(prev_volume_card), ensure_ascii=False, indent=2)
            sections.append(f"【上一卷卷卡（用于对照去重与承接）】\n{prev_json}")
        if cleaned_cast_cards is not None:
            cast_json = json.dumps(cleaned_cast_cards, ensure_ascii=False, indent=2)
            sections.append(f"【本卷相关角色卡】\n{cast_json}")
        if deterministic_summary is not None:
            det_json = json.dumps(dict(deterministic_summary), ensure_ascii=False, indent=2)
            sections.append(f"【确定性硬核验摘要】\n{det_json}")

        raw_start = volume_card.get("chapter_start")
        start_ch = (
            int(raw_start)
            if isinstance(raw_start, int) and not isinstance(raw_start, bool) and raw_start >= 1
            else 1
        )
        chapters_block = "\n\n".join(
            f"--- 第 {start_ch + idx} 章（本卷第 {idx + 1} 章样本）---\n{txt}"
            for idx, txt in enumerate(cleaned_chapters)
        )
        sections.append(f"【待审本卷章节（共 {len(cleaned_chapters)} 章）】\n{chapters_block}")
        sections.append(
            "请严格输出包含全部 6 项体检结果的 JSON（任一项 FAIL 则顶层 verdict 必须为 FAIL，全 PASS 则必须为 PASS）。"
        )
        base_user_prompt = "\n\n".join(sections)

        raw_vol_index = volume_card.get("index")
        vol_meta: Dict[str, Any] = {}
        if isinstance(raw_vol_index, int) and not isinstance(raw_vol_index, bool) and raw_vol_index >= 1:
            vol_meta["volume_index"] = raw_vol_index

        raw_end = volume_card.get("chapter_end")
        acct_chapter = (
            int(raw_end)
            if isinstance(raw_end, int) and not isinstance(raw_end, bool) and raw_end >= 1
            else (start_ch + len(cleaned_chapters) - 1)
        )

        ctx_label = "volume_health_review"
        max_contract_attempts = 2
        retry_hint = ""
        for contract_attempt in range(1, max_contract_attempts + 1):
            user_prompt = (
                base_user_prompt if not retry_hint else f"{base_user_prompt}\n\n{retry_hint}"
            )
            raw_content = self._invoke_judge(
                request_id=(
                    "volume-health-review"
                    if contract_attempt == 1
                    else f"volume-health-review-fix{contract_attempt - 1}"
                ),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                chapter=acct_chapter,
                attempt=contract_attempt,
                max_tokens=8192,
                extra_meta={
                    "judge_task": "volume_health_review",
                    "chapter_count": len(cleaned_chapters),
                    "contract_attempt": contract_attempt,
                    **vol_meta,
                },
            )

            try:
                parsed = _parse_strict_json_object(raw_content, context=ctx_label)
            except JudgeResponseError as parse_exc:
                if contract_attempt < max_contract_attempts:
                    logger.warning(
                        "%s malformed JSON on attempt %d/%d (%s); retrying once with explicit JSON syntax correction.",
                        ctx_label,
                        contract_attempt,
                        max_contract_attempts,
                        parse_exc,
                    )
                    retry_hint = (
                        f"【JSON语法纠偏重审】你上一次输出不是合法 JSON：{parse_exc}\n"
                        '请重新输出严格合法的 JSON 对象，字符串值内部严禁包含未转义英文双引号 "（引用字词请改用中文单引号 ‘’）。'
                    )
                    continue
                raise

            try:
                verdict, ordered_checks, summary = _validate_volume_health_payload(
                    parsed, context=ctx_label
                )
            except JudgeResponseError as contract_exc:
                if contract_attempt < max_contract_attempts:
                    logger.warning(
                        "%s contract violation on attempt %d/%d (%s); retrying once with explicit schema correction.",
                        ctx_label,
                        contract_attempt,
                        max_contract_attempts,
                        contract_exc,
                    )
                    retry_hint = (
                        f"【格式纠偏重审】你上一次输出触发契约违规：{contract_exc}\n"
                        f"必须完整返回全部 6 项体检 id（{list(VALID_VOLUME_HEALTH_CHECK_IDS)}）且无重复；"
                        '任意一项 status=="FAIL" 时必须填写非空正整数 chapters 与非空 repair_hint，且顶层 verdict 必须为 "FAIL"；'
                        '全部 6 项为 "PASS" 时顶层 verdict 必须为 "PASS"。只输出严格 JSON。'
                    )
                    continue
                raise

            return VolumeHealthJudgeResult(
                verdict=verdict,
                checks=ordered_checks,
                summary=summary,
                raw_response=raw_content,
            )

        raise JudgeResponseError(f"{ctx_label}: exhausted contract retries.")

    def ledger_alignment_review(
        self,
        chapter_entries: Sequence[Mapping[str, Any]],
    ) -> LedgerAlignmentResult:
        """Cross-family strong-model semantic audit of per-chapter ledger_mutations against chapter prose."""
        _check_same_or_same_family_models(self.judge_model, self.writer_model)
        if (
            chapter_entries is None
            or isinstance(chapter_entries, (str, bytes, bytearray))
            or not isinstance(chapter_entries, SequenceABC)
            or len(chapter_entries) == 0
        ):
            raise ValueError("chapter_entries must be a non-empty sequence of Mapping objects.")

        normalized_blocks: List[str] = []
        valid_chapters: set[int] = set()
        for idx, entry in enumerate(chapter_entries):
            if not isinstance(entry, MappingABC):
                raise ValueError(
                    f"chapter_entries[{idx}] must be a Mapping, got {type(entry).__name__}."
                )
            raw_ch = entry.get("chapter")
            if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or raw_ch < 1:
                raise ValueError(
                    f"chapter_entries[{idx}]['chapter'] must be a positive int, got {raw_ch!r}."
                )
            if raw_ch in valid_chapters:
                raise ValueError(f"Duplicate chapter {raw_ch} in chapter_entries.")
            raw_text = entry.get("text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(
                    f"chapter_entries[{idx}]['text'] (Chapter {raw_ch}) must be a non-empty string."
                )
            raw_muts = entry.get("ledger_mutations")
            if raw_muts is None or isinstance(raw_muts, (str, bytes, bytearray)) or not isinstance(raw_muts, SequenceABC):
                raise ValueError(
                    f"chapter_entries[{idx}]['ledger_mutations'] (Chapter {raw_ch}) must be a list/sequence."
                )
            valid_chapters.add(int(raw_ch))

            mut_json = json.dumps(list(raw_muts), ensure_ascii=False)
            det_flags = entry.get("deterministic_flags") or []
            ev_sents = entry.get("evidence_sentences") or {}
            title = str(entry.get("title") or "").strip()
            header = f"--- 第 {raw_ch} 章{('《' + title + '》') if title else ''} ---"
            block_parts = [
                header,
                f"[账本变动明细 ledger_mutations]: {mut_json}",
            ]
            if det_flags:
                block_parts.append(
                    f"[确定性预检标红预警]: {json.dumps(list(det_flags), ensure_ascii=False)}"
                )
            if ev_sents:
                block_parts.append(
                    f"[证据句索引]: {json.dumps(dict(ev_sents) if isinstance(ev_sents, MappingABC) else ev_sents, ensure_ascii=False)}"
                )
            block_parts.append(f"[章节正文]\n{raw_text.strip()}")
            normalized_blocks.append("\n".join(block_parts))

        sorted_chs = sorted(valid_chapters)
        system_prompt = (
            "你是资深网文账实审计总编，正在执行【逐章账本-正文一致性强审查】。\n"
            "请逐章、逐笔核对 ledger_mutations 中的每项现金（cash）、粉丝（followers）、阴债（yin_debt）或其他数值变动，"
            "严格对照章节正文验证 4 项硬标准：\n"
            "1. 事件存在：正文中确实发生了该收款/支出/网络传播/阴债核销事件（严禁把人名如‘钱万顺/钱老板’或旁人兜里的钱误算作主角收入，严禁正文零传播却挂涨粉）；\n"
            "2. 方向一致：主角实际净支出严禁记为正向入账（方向倒挂必判 FAIL）；\n"
            "3. 量级合理：变动数值与正文收支金额/传播规模逻辑一致，不违背核心摊规或人设铁律；\n"
            "4. 到账时机不穿帮：正文写明‘明儿转/次日打款/三个工作日到账’或‘当场退回/拒收’的金额，严禁计入本章现金入账。\n"
            "硬性一致约束：\n"
            f"- issues[*].chapter 必须全部落在真实章号集合 {sorted_chs} 内；\n"
            '- 若全部章节账实一致，输出 "verdict": "PASS" 且 "issues": []；\n'
            '- 只要存在任意 1 笔账实不符，输出 "verdict": "FAIL" 且在 "issues" 逐条列明 chapter、ledger_key、evidence、repair_hint（均非空）。\n'
            "只允许输出严格 JSON 对象（JSON 字符串值内部严禁使用英文双引号 \"，引用字词用中文单引号 ‘’）：\n"
            '{"verdict": "PASS"|"FAIL", '
            '"issues": [{"chapter": int, "ledger_key": "cash"|"followers"|"yin_debt"|str, '
            '"evidence": "具体账实矛盾依据（非空）", "repair_hint": "可执行校准或重写建议（非空）"}], '
            '"summary": "本批账实对账总结（非空）"}'
        )
        base_user_prompt = (
            f"【待审章节账实明细（真实章号：{sorted_chs}，共 {len(sorted_chs)} 章）】\n\n"
            + "\n\n".join(normalized_blocks)
            + "\n\n请严格输出 JSON 审查结论。"
        )

        ctx_label = "ledger_alignment_review"
        max_contract_attempts = 2
        retry_hint = ""
        for contract_attempt in range(1, max_contract_attempts + 1):
            user_prompt = base_user_prompt if not retry_hint else f"{base_user_prompt}\n\n{retry_hint}"
            raw_content = self._invoke_judge(
                request_id=(
                    f"ledger-audit-ch{sorted_chs[0]}-{sorted_chs[-1]}"
                    if contract_attempt == 1
                    else f"ledger-audit-ch{sorted_chs[0]}-{sorted_chs[-1]}-fix{contract_attempt - 1}"
                ),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                chapter=sorted_chs[-1],
                attempt=contract_attempt,
                max_tokens=8192,
                extra_meta={
                    "judge_task": "ledger_alignment_review",
                    "chapters": sorted_chs,
                    "chapter_count": len(sorted_chs),
                    "contract_attempt": contract_attempt,
                },
            )
            try:
                parsed = _parse_strict_json_object(raw_content, context=ctx_label)
            except JudgeResponseError as parse_exc:
                if contract_attempt < max_contract_attempts:
                    retry_hint = (
                        f"【JSON语法纠偏重审】你上一次输出不是合法 JSON：{parse_exc}\n"
                        '请重新输出严格合法的 JSON 对象，字符串值内部严禁包含未转义英文双引号 "（请改用中文单引号 ‘’）。'
                    )
                    continue
                raise

            try:
                verdict, validated_issues, summary = _validate_ledger_alignment_payload(
                    parsed, valid_chapters=valid_chapters, context=ctx_label
                )
            except JudgeResponseError as contract_exc:
                if contract_attempt < max_contract_attempts:
                    retry_hint = (
                        f"【格式纠偏重审】你上一次输出触发契约违规：{contract_exc}\n"
                        f"issues[*].chapter 必须全部属于 {sorted_chs}；"
                        'PASS 时 issues 必须为 []；FAIL 时 issues 必须非空且含非空 ledger_key/evidence/repair_hint。只输出严格 JSON。'
                    )
                    continue
                raise

            return LedgerAlignmentResult(
                verdict=verdict,
                issues=validated_issues,
                summary=summary,
                raw_response=raw_content,
            )

        raise JudgeResponseError(f"{ctx_label}: exhausted contract retries.")

    def continuity_review(
        self,
        slices: Sequence[AdjacentChapterSlice | Mapping[str, Any]],
    ) -> ContinuityJudgeResult:
        """Cross-family strong-model 5-dimension adjacent-chapter continuity review."""
        _check_same_or_same_family_models(self.judge_model, self.writer_model)
        if (
            slices is None
            or isinstance(slices, (str, bytes, bytearray))
            or not isinstance(slices, SequenceABC)
            or len(slices) == 0
        ):
            raise ValueError("slices must be a non-empty sequence of AdjacentChapterSlice or Mapping objects.")

        rendered_slices: List[str] = []
        valid_pairs: set[Tuple[int, int]] = set()
        for idx, item in enumerate(slices):
            if isinstance(item, AdjacentChapterSlice):
                pair = (item.prev_chapter, item.next_chapter)
                if pair in valid_pairs:
                    raise ValueError(f"Duplicate adjacent pair {pair} in slices.")
                valid_pairs.add(pair)
                rendered_slices.append(item.format_for_judge())
            elif isinstance(item, MappingABC):
                prev_ch = item.get("prev_chapter")
                next_ch = item.get("next_chapter")
                if isinstance(prev_ch, bool) or not isinstance(prev_ch, int) or prev_ch < 1:
                    raise ValueError(f"slices[{idx}]['prev_chapter'] must be int >= 1, got {prev_ch!r}.")
                if isinstance(next_ch, bool) or not isinstance(next_ch, int) or next_ch <= prev_ch:
                    raise ValueError(
                        f"slices[{idx}]['next_chapter'] must be int > prev_chapter({prev_ch}), got {next_ch!r}."
                    )
                prev_tail = item.get("prev_tail")
                curr_head = item.get("curr_head")
                if not isinstance(prev_tail, str) or not prev_tail.strip():
                    raise ValueError(f"slices[{idx}]['prev_tail'] must be a non-empty string.")
                if not isinstance(curr_head, str) or not curr_head.strip():
                    raise ValueError(f"slices[{idx}]['curr_head'] must be a non-empty string.")
                pair = (int(prev_ch), int(next_ch))
                if pair in valid_pairs:
                    raise ValueError(f"Duplicate adjacent pair {pair} in slices.")
                valid_pairs.add(pair)
                curr_tail = str(item.get("curr_tail") or "").strip()
                det_issues = item.get("deterministic_issues") or []
                parts = [
                    f"=== 相邻章边界切片：第 {prev_ch} 章 -> 第 {next_ch} 章 ===",
                    f"[第 {prev_ch} 章末尾原文]\n{prev_tail.strip()}",
                    f"[第 {next_ch} 章开头原文]\n{curr_head.strip()}",
                ]
                if curr_tail:
                    parts.append(f"[第 {next_ch} 章末尾原文]\n{curr_tail}")
                if det_issues:
                    parts.append(
                        f"[确定性预检预警]: {json.dumps(list(det_issues), ensure_ascii=False)}"
                    )
                rendered_slices.append("\n".join(parts))
            else:
                raise TypeError(
                    f"slices[{idx}] must be AdjacentChapterSlice or Mapping, got {type(item).__name__}."
                )

        sorted_pairs = sorted(valid_pairs)
        pairs_desc = [f"({a}->{b})" for a, b in sorted_pairs]
        system_prompt = (
            "你是资深网文连载总编，正在执行【相邻章五维衔接硬审查】。\n"
            "请逐对严格检查以下 5 个维度，杜绝时空断层、吃书与吞钩：\n"
            '- "location"（人物位置）：前章尾人物空间/动向与后章开头落点是否连续，严禁无过渡瞬移；\n'
            '- "timeline"（时间线与时段）：时段、光源、calendar_days_elapsed 与章内大纲时段是否自洽；\n'
            '- "props"（核心道具与物证）：关键器物、物证、身体/手机状态是否前后一致，严禁吃书或凭空瞬移；\n'
            '- "urgent_hook"（章尾紧迫钩子回收）：前章尾即时危机/倒计时钩子在后章开头是否正面承接或明确交代结果，严禁无视吞钩；\n'
            '- "hook_collision"（相邻章尾钩子撞车）：前后两章末尾是否以首次发现口吻重复揭晓同一物证或写出方向相反的同事件。\n'
            "严重度分级与裁决硬约束：\n"
            '- severity 只能取 "P0"（致命吃书/断层/吞强钩）、"P1"（明显矛盾/撞车）、"P2"（轻微过渡瑕疵，不阻断）；\n'
            '- 只要存在任意 1 条 P0 或 P1 问题，顶层 "verdict" 必须为 "FAIL" 且该条 repair_hint 必须非空；\n'
            '- 若无 P0/P1 问题（issues 为 [] 或仅有 P2），顶层 "verdict" 必须为 "PASS"；\n'
            f"- 每条 issues 的 (prev_chapter, next_chapter) 必须落在待审集合 {pairs_desc} 内。\n"
            "只允许输出严格 JSON 对象（JSON 字符串值内部严禁使用英文双引号 \"，引用字词用中文单引号 ‘’）：\n"
            '{"verdict": "PASS"|"FAIL", '
            '"issues": [{"prev_chapter": int, "next_chapter": int, '
            '"dimension": "location"|"timeline"|"props"|"urgent_hook"|"hook_collision", '
            '"severity": "P0"|"P1"|"P2", "evidence": "具体衔接矛盾依据（非空）", '
            '"repair_hint": "具体返修指引（P0/P1必填非空）"}], '
            '"summary": "本批相邻章衔接审查总结（非空）"}'
        )
        base_user_prompt = (
            f"【待审相邻章边界切片（共 {len(sorted_pairs)} 对：{', '.join(pairs_desc)}）】\n\n"
            + "\n\n".join(rendered_slices)
            + "\n\n请严格输出 JSON 审查结论。"
        )

        ctx_label = "continuity_review"
        max_contract_attempts = 2
        retry_hint = ""
        acct_chapter = max(b for _, b in sorted_pairs)
        for contract_attempt in range(1, max_contract_attempts + 1):
            user_prompt = base_user_prompt if not retry_hint else f"{base_user_prompt}\n\n{retry_hint}"
            raw_content = self._invoke_judge(
                request_id=(
                    f"continuity-ch{sorted_pairs[0][0]}-{acct_chapter}"
                    if contract_attempt == 1
                    else f"continuity-ch{sorted_pairs[0][0]}-{acct_chapter}-fix{contract_attempt - 1}"
                ),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                chapter=acct_chapter,
                attempt=contract_attempt,
                max_tokens=8192,
                extra_meta={
                    "judge_task": "continuity_review",
                    "pairs": [[a, b] for a, b in sorted_pairs],
                    "pair_count": len(sorted_pairs),
                    "contract_attempt": contract_attempt,
                },
            )
            try:
                parsed = _parse_strict_json_object(raw_content, context=ctx_label)
            except JudgeResponseError as parse_exc:
                if contract_attempt < max_contract_attempts:
                    retry_hint = (
                        f"【JSON语法纠偏重审】你上一次输出不是合法 JSON：{parse_exc}\n"
                        '请重新输出严格合法的 JSON 对象，字符串值内部严禁包含未转义英文双引号 "（请改用中文单引号 ‘’）。'
                    )
                    continue
                raise

            try:
                verdict, validated_issues, summary = _validate_continuity_payload(
                    parsed, valid_pairs=valid_pairs, context=ctx_label
                )
            except JudgeResponseError as contract_exc:
                if contract_attempt < max_contract_attempts:
                    retry_hint = (
                        f"【格式纠偏重审】你上一次输出触发契约违规：{contract_exc}\n"
                        f"每条 (prev_chapter, next_chapter) 必须属于 {pairs_desc}；"
                        f"dimension 必须属于 {sorted(VALID_CONTINUITY_DIMENSIONS)}；"
                        '存在 P0/P1 时 verdict 必须为 "FAIL" 且 repair_hint 非空；无 P0/P1 时 verdict 必须为 "PASS"。只输出严格 JSON。'
                    )
                    continue
                raise

            return ContinuityJudgeResult(
                verdict=verdict,
                issues=validated_issues,
                summary=summary,
                raw_response=raw_content,
            )

        raise JudgeResponseError(f"{ctx_label}: exhausted contract retries.")

    def outline_arc_review(
        self,
        outline_chapters: Sequence[Mapping[str, Any] | str],
        volume_card: Optional[Mapping[str, Any]] = None,
        *,
        chapter_numbers: Optional[Sequence[int]] = None,
        prev_volume_summary: Optional[Mapping[str, Any] | str] = None,
        deterministic_report: Optional[Mapping[str, Any]] = None,
    ) -> OutlineArcJudgeResult:
        """Cross-family strong-model pre-writing review of a volume's chapter outlines."""
        _check_forbidden_judge_model(self.judge_model)
        _check_same_or_same_family_models(self.judge_model, self.writer_model)

        if (
            outline_chapters is None
            or isinstance(outline_chapters, (str, bytes, bytearray))
            or not isinstance(outline_chapters, SequenceABC)
            or len(outline_chapters) == 0
        ):
            raise ValueError("outline_chapters must be a non-empty sequence of chapter outlines.")
        if volume_card is not None and not isinstance(volume_card, MappingABC):
            raise ValueError(
                f"volume_card must be a Mapping or None, got {type(volume_card).__name__}."
            )
        if deterministic_report is not None and not isinstance(deterministic_report, MappingABC):
            raise ValueError(
                "deterministic_report must be a Mapping or None, "
                f"got {type(deterministic_report).__name__}."
            )

        inferred_chs: List[int] = []
        rendered_chapters: List[str] = []
        for idx, item in enumerate(outline_chapters):
            if isinstance(item, MappingABC):
                raw_ch = item.get("chapter")
                if chapter_numbers is None:
                    if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or raw_ch < 1:
                        raise ValueError(
                            f"outline_chapters[{idx}]['chapter'] must be a positive int, got {raw_ch!r}."
                        )
                    ch_no = int(raw_ch)
                else:
                    ch_no = int(chapter_numbers[idx])
                inferred_chs.append(ch_no)
                rendered_chapters.append(
                    f"--- 第 {ch_no} 章大纲 ---\n"
                    + json.dumps(dict(item), ensure_ascii=False, indent=2)
                )
            elif isinstance(item, str) and item.strip():
                ch_no = int(chapter_numbers[idx]) if chapter_numbers is not None else (idx + 1)
                inferred_chs.append(ch_no)
                rendered_chapters.append(f"--- 第 {ch_no} 章大纲 ---\n{item.strip()}")
            else:
                raise ValueError(
                    f"outline_chapters[{idx}] must be a non-empty str or Mapping, got {type(item).__name__}."
                )

        if chapter_numbers is not None:
            if isinstance(chapter_numbers, (str, bytes, bytearray)) or not isinstance(
                chapter_numbers, SequenceABC
            ):
                raise ValueError("chapter_numbers must be a Sequence[int] or None.")
            if len(chapter_numbers) != len(outline_chapters):
                raise ValueError(
                    f"chapter_numbers length ({len(chapter_numbers)}) must match "
                    f"outline_chapters length ({len(outline_chapters)})."
                )
            resolved_chs: List[int] = []
            for idx, ch_no in enumerate(chapter_numbers):
                if isinstance(ch_no, bool) or not isinstance(ch_no, int) or ch_no < 1:
                    raise ValueError(
                        f"chapter_numbers[{idx}] must be a positive int, got {ch_no!r}."
                    )
                resolved_chs.append(int(ch_no))
        else:
            resolved_chs = inferred_chs

        if len(set(resolved_chs)) != len(resolved_chs):
            raise ValueError(f"Duplicate chapter numbers in outline_arc_review: {resolved_chs}.")
        valid_chapter_set = set(resolved_chs)
        sorted_chs = sorted(resolved_chs)

        system_prompt = (
            "你是资深网文总编，正在执行【开写前卷大纲反重复与弧光预审】。\n"
            "你的目标是把「连续多章同构套路」「卷内同格复读」「搭档纯工具人化」「与前卷高相似复刻」拦截在写正文之前。\n"
            "请重点审查以下 6 类结构性病灶：\n"
            '- "同质化"：连续多章或卷内反复复用同一案件类型/破局手段/微物证套路\n'
            '- "爽感疲劳"：打脸方式、拒加价反差或围观反馈单一，边际递减明显\n'
            '- "工具人"：核心配角长期仅承担带路/望风/堵口/拍照等功能，缺乏独立动机、受挫与主导高光\n'
            '- "原地踏步"：主线推进迟滞，多章反复堆叠同类小事件却无阶段突破\n'
            '- "跑偏"：偏离本卷卷卡目标、核心卖点或设定边界\n'
            '- "跨卷复刻"：重复上一卷的舞台、核心玩法、反派动机或触犯 forbidden_from_prev_volume 禁令\n'
            "严重度分级与裁决硬约束：\n"
            '- severity 只能取 "P0"（严重同构/跨卷复刻，必须拦下改纲）、"P1"（明显同格重复/工具人化，必须拦下改纲）、"P2"（轻微变奏建议，不阻断）；\n'
            '- 只要存在任意 1 条 P0 或 P1，顶层 "verdict" 必须为 "FAIL" 且该条 repair_hint 非空；\n'
            '- 若无 P0/P1（findings 为 [] 或仅有 P2），顶层 "verdict" 必须为 "PASS"；\n'
            f"- findings[*].chapters 必须全部使用本次真实章号集合 {sorted_chs}。\n"
            "只允许输出严格 JSON 对象（JSON 字符串值内部严禁使用英文双引号 \"，引用字词一律用中文单引号 ‘’）：\n"
            '{"verdict": "PASS"|"FAIL", '
            '"findings": [{"type": "同质化"|"原地踏步"|"爽感疲劳"|"工具人"|"跑偏"|"跨卷复刻", '
            '"severity": "P0"|"P1"|"P2", "chapters": [int, ...], '
            '"evidence": "具体依据（非空）", "repair_hint": "可执行改纲建议（P0/P1必填非空）"}], '
            '"summary": "整卷大纲预审总结（非空）"}'
        )

        sections: List[str] = []
        if volume_card is not None:
            sections.append(
                f"【本卷卷卡】\n{json.dumps(dict(volume_card), ensure_ascii=False, indent=2)}"
            )
        if prev_volume_summary is not None:
            prev_text = (
                prev_volume_summary.strip()
                if isinstance(prev_volume_summary, str)
                else json.dumps(dict(prev_volume_summary), ensure_ascii=False, indent=2)
            )
            if prev_text:
                sections.append(f"【前卷大纲/套路对照（严禁复刻）】\n{prev_text}")
        if deterministic_report is not None:
            sections.append(
                "【确定性大纲反重复检测摘要】\n"
                + json.dumps(dict(deterministic_report), ensure_ascii=False, indent=2)
            )
        sections.append(
            f"【待审本卷大纲章节（真实章号：{sorted_chs[0]}～{sorted_chs[-1]}，共 {len(sorted_chs)} 章）】\n\n"
            + "\n\n".join(rendered_chapters)
        )
        sections.append(
            "请严格输出 JSON 预审结论（有 P0/P1 必为 FAIL，无 P0/P1 必为 PASS，chapters 必须用真实章号）。"
        )
        base_user_prompt = "\n\n".join(sections)

        ctx_label = "outline_arc_review"
        max_contract_attempts = 2
        retry_hint = ""
        for contract_attempt in range(1, max_contract_attempts + 1):
            user_prompt = (
                base_user_prompt if not retry_hint else f"{base_user_prompt}\n\n{retry_hint}"
            )
            raw_content = self._invoke_judge(
                request_id=(
                    f"outline-arc-review-ch{sorted_chs[0]}-{sorted_chs[-1]}"
                    if contract_attempt == 1
                    else f"outline-arc-review-ch{sorted_chs[0]}-{sorted_chs[-1]}-fix{contract_attempt - 1}"
                ),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                chapter=sorted_chs[-1],
                attempt=contract_attempt,
                max_tokens=8192,
                extra_meta={
                    "judge_task": "outline_arc_review",
                    "chapters": sorted_chs,
                    "chapter_count": len(sorted_chs),
                    "contract_attempt": contract_attempt,
                },
            )
            try:
                parsed = _parse_strict_json_object(raw_content, context=ctx_label)
            except JudgeResponseError as parse_exc:
                if contract_attempt < max_contract_attempts:
                    retry_hint = (
                        f"【JSON语法纠偏重审】你上一次输出不是合法 JSON：{parse_exc}\n"
                        '请重新输出严格合法的 JSON 对象，字符串值内部严禁包含未转义英文双引号 "（请改用中文单引号 ‘’）。'
                    )
                    continue
                raise

            try:
                verdict, validated_findings, summary = _validate_outline_arc_payload(
                    parsed, valid_chapters=valid_chapter_set, context=ctx_label
                )
            except JudgeResponseError as contract_exc:
                if contract_attempt < max_contract_attempts:
                    retry_hint = (
                        f"【格式纠偏重审】你上一次输出触发契约违规：{contract_exc}\n"
                        f"findings[*].chapters 必须全部属于 {sorted_chs}；"
                        f"type 必须属于 {sorted(VALID_OUTLINE_ARC_PROBLEM_TYPES)}；"
                        '存在 P0/P1 时 verdict 必须为 "FAIL" 且 repair_hint 非空；无 P0/P1 时 verdict 必须为 "PASS"。只输出严格 JSON。'
                    )
                    continue
                raise

            return OutlineArcJudgeResult(
                verdict=verdict,
                findings=validated_findings,
                summary=summary,
                raw_response=raw_content,
            )

        raise JudgeResponseError(f"{ctx_label}: exhausted contract retries.")


__all__ = [
    "ArcVerdict",
    "BLOCKING_CONTINUITY_SEVERITIES",
    "BLOCKING_OUTLINE_ARC_SEVERITIES",
    "ContinuityJudgeResult",
    "JudgeResponseError",
    "LedgerAlignmentResult",
    "OutlineArcJudgeResult",
    "PairwiseJudge",
    "PairwiseResult",
    "SameModelJudgeError",
    "VALID_ARC_PROBLEM_TYPES",
    "VALID_ARC_VERDICTS",
    "VALID_CONTINUITY_DIMENSIONS",
    "VALID_CONTINUITY_SEVERITIES",
    "VALID_OUTLINE_ARC_PROBLEM_TYPES",
    "VALID_OUTLINE_ARC_SEVERITIES",
    "VALID_PAIRWISE_RAW_WINNERS",
    "VALID_VOLUME_HEALTH_CHECK_IDS",
    "VALID_VOLUME_HEALTH_STATUSES",
    "VolumeHealthJudgeResult",
]
