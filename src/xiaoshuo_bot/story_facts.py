"""Chapter fact extraction and the cumulative story-fact ledger.

Every locked chapter is read back by an LLM fact extractor, which records what the prose
actually established: the story clock, where people are and whether they are free, who holds
which item, money changing hands, secrets revealed and hooks left open. The facts are
checked against the chapter outline and accumulated into a ``StoryFactLedger`` that later
chapters, the planner and the gates read from.

There is no fallback anywhere in this module: an extractor response that breaks the JSON
contract gets one corrective retry, after which ``FactExtractionError`` is raised.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .llm.base import LLMProvider, LLMRequest, LLMResponse
from .models import NovelProject, SceneOutline, Violation, resolve_chapter_path


FACT_CHAR_STATUSES: Tuple[str, ...] = ("free", "detained", "injured", "dead", "missing")
FACT_CONFLICT_SEVERITIES: Tuple[str, ...] = ("P0", "P1", "P2")
FACT_LEDGER_SCHEMA_VERSION = 2
MAX_CONTRACT_RETRIES = 1
_CLOCK_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

_PLAN_STATUS_TO_FACT: Dict[str, Tuple[str, ...]] = {
    "deceased": ("dead",),
    "missing": ("missing",),
}


class FactExtractionError(RuntimeError):
    """Raised when the fact extractor cannot produce a contract-valid ChapterFacts."""


class FactLedgerError(RuntimeError):
    """Raised when the story-fact ledger is missing, malformed or out of sequence."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoryClock:
    day: int
    time: str = ""  # "HH:MM", or "" when the prose does not pin a time

    def sort_key(self) -> Tuple[int, int]:
        if not self.time:
            return (self.day, -1)
        hh, mm = self.time.split(":")
        return (self.day, int(hh) * 60 + int(mm))

    def label(self) -> str:
        return f"第{self.day}天" + (f" {self.time}" if self.time else "")

    def to_dict(self) -> Dict[str, Any]:
        return {"day": self.day, "time": self.time}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StoryClock":
        return cls(day=int(data["day"]), time=str(data.get("time", "")))


def clock_is_before(a: StoryClock, b: StoryClock) -> bool:
    """True when ``a`` is definitely earlier than ``b`` (times compared only when both are set)."""
    if a.day != b.day:
        return a.day < b.day
    if a.time and b.time:
        return a.sort_key() < b.sort_key()
    return False


@dataclass
class CharacterFact:
    name: str
    status: str
    location: str
    acted: bool
    status_change: str = ""  # what in this chapter changed the status (arrest, release, death...)
    aliases: List[str] = field(default_factory=list)  # other names the prose/ledger used for this person

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ItemFact:
    name: str
    holder: str
    transferred: bool
    transfer_detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MoneyEvent:
    payer: str
    payee: str
    amount: float  # yuan
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RevealedSecret:
    key: str
    content: str
    first_time: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OpenHook:
    key: str
    content: str
    urgent: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClosedHook:
    key: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FactConflict:
    severity: str
    established: str
    chapter_text: str
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChapterFacts:
    chapter: int
    start_clock: StoryClock
    end_clock: StoryClock
    is_flashback: bool
    end_location: str
    characters: List[CharacterFact]
    items: List[ItemFact]
    money_events: List[MoneyEvent]
    revealed_secrets: List[RevealedSecret]
    addressed_hooks: List[str]
    closed_hooks: List[ClosedHook]
    open_hooks: List[OpenHook]
    conflicts: List[FactConflict]
    summary: str
    missed_events: List[str] = field(default_factory=list)  # outline events the prose did not show
    model: str = ""

    def character(self, name: str) -> Optional[CharacterFact]:
        for c in self.characters:
            if c.name == name or name in c.aliases:
                return c
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter,
            "start_clock": self.start_clock.to_dict(),
            "end_clock": self.end_clock.to_dict(),
            "is_flashback": self.is_flashback,
            "end_location": self.end_location,
            "characters": [c.to_dict() for c in self.characters],
            "items": [i.to_dict() for i in self.items],
            "money_events": [m.to_dict() for m in self.money_events],
            "revealed_secrets": [s.to_dict() for s in self.revealed_secrets],
            "addressed_hooks": list(self.addressed_hooks),
            "closed_hooks": [h.to_dict() for h in self.closed_hooks],
            "open_hooks": [h.to_dict() for h in self.open_hooks],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "summary": self.summary,
            "missed_events": list(self.missed_events),
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChapterFacts":
        facts = parse_chapter_facts_payload(data, chapter=int(data["chapter"]), context="ChapterFacts.from_dict")
        facts.model = str(data.get("model", ""))
        return facts


@dataclass
class LedgerCharacter:
    status: str
    location: str
    since_chapter: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StoryFactLedger:
    """Cumulative facts established by the prose of chapters 1..last_chapter."""

    last_chapter: int = 0
    clock: Optional[StoryClock] = None
    location: str = ""
    characters: Dict[str, LedgerCharacter] = field(default_factory=dict)
    items: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    revealed_secrets: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    open_hooks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    summaries: Dict[int, str] = field(default_factory=dict)
    aliases: Dict[str, str] = field(default_factory=dict)  # alias -> canonical character name

    def canonical(self, name: str) -> str:
        return self.aliases.get(name, name)

    def _merge_alias(self, alias: str, canonical: str, chapter: int) -> None:
        if not alias or alias == canonical:
            return
        self.aliases[alias] = canonical
        for k, v in list(self.aliases.items()):
            if v == alias:
                self.aliases[k] = canonical
        self.characters.pop(alias, None)
        for name, it in self.items.items():
            if it.get("holder") == alias:
                self.items[name] = {**it, "holder": canonical}

    def apply(self, facts: ChapterFacts) -> "StoryFactLedger":
        if facts.chapter != self.last_chapter + 1:
            raise FactLedgerError(
                f"Fact ledger is at chapter {self.last_chapter}; cannot apply facts of chapter "
                f"{facts.chapter} (must be {self.last_chapter + 1})."
            )
        nxt = StoryFactLedger.from_dict(self.to_dict())
        nxt.last_chapter = facts.chapter
        if not facts.is_flashback:
            nxt.clock = facts.end_clock
            if facts.end_location:
                nxt.location = facts.end_location
        for c in facts.characters:
            name = nxt.canonical(c.name)
            if name != c.name:
                nxt._merge_alias(c.name, name, facts.chapter)
            for alias in c.aliases:
                if nxt.canonical(alias) != name:
                    nxt._merge_alias(alias, name, facts.chapter)
            prev = nxt.characters.get(name)
            since = facts.chapter if prev is None or prev.status != c.status else prev.since_chapter
            nxt.characters[name] = LedgerCharacter(
                status=c.status, location=c.location, since_chapter=since
            )
        for it in facts.items:
            holder = nxt.canonical(it.holder)
            prev_item = nxt.items.get(it.name)
            if prev_item is None or prev_item.get("holder") != holder:
                nxt.items[it.name] = {"holder": holder, "since_chapter": facts.chapter}
        for s in facts.revealed_secrets:
            if s.key not in nxt.revealed_secrets:
                nxt.revealed_secrets[s.key] = {"content": s.content, "chapter": facts.chapter}
        for key in facts.addressed_hooks:
            nxt.open_hooks.pop(key, None)
        for ch in facts.closed_hooks:
            nxt.open_hooks.pop(ch.key, None)
        for h in facts.open_hooks:
            nxt.open_hooks[h.key] = {
                "content": h.content,
                "urgent": h.urgent,
                "chapter": facts.chapter,
            }
        nxt.summaries[facts.chapter] = facts.summary
        return nxt

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": FACT_LEDGER_SCHEMA_VERSION,
            "last_chapter": self.last_chapter,
            "clock": self.clock.to_dict() if self.clock is not None else None,
            "location": self.location,
            "characters": {k: v.to_dict() for k, v in self.characters.items()},
            "items": {k: dict(v) for k, v in self.items.items()},
            "revealed_secrets": {k: dict(v) for k, v in self.revealed_secrets.items()},
            "open_hooks": {k: dict(v) for k, v in self.open_hooks.items()},
            "summaries": {str(k): v for k, v in sorted(self.summaries.items())},
            "aliases": dict(sorted(self.aliases.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StoryFactLedger":
        version = int(data.get("schema_version", 0))
        if version != FACT_LEDGER_SCHEMA_VERSION:
            raise FactLedgerError(
                f"Unsupported story-fact ledger schema_version {version!r} "
                f"(expected {FACT_LEDGER_SCHEMA_VERSION})."
            )
        clock_raw = data.get("clock")
        return cls(
            last_chapter=int(data["last_chapter"]),
            clock=StoryClock.from_dict(clock_raw) if clock_raw else None,
            location=str(data.get("location", "")),
            characters={
                str(k): LedgerCharacter(
                    status=str(v["status"]),
                    location=str(v.get("location", "")),
                    since_chapter=int(v["since_chapter"]),
                )
                for k, v in dict(data.get("characters", {})).items()
            },
            items={str(k): dict(v) for k, v in dict(data.get("items", {})).items()},
            revealed_secrets={
                str(k): dict(v) for k, v in dict(data.get("revealed_secrets", {})).items()
            },
            open_hooks={str(k): dict(v) for k, v in dict(data.get("open_hooks", {})).items()},
            summaries={int(k): str(v) for k, v in dict(data.get("summaries", {})).items()},
            aliases={str(k): str(v) for k, v in dict(data["aliases"]).items()},
        )

    def format_for_prompt(self, *, max_summaries: int = 5) -> str:
        """Human-readable established-facts block for prompts (writer, extractor, planner)."""
        if self.last_chapter == 0:
            return "（尚无已写章节，以下无已确立事实。）"
        lines: List[str] = [f"已写到第{self.last_chapter}章。"]
        if self.clock is not None:
            lines.append(f"- 故事时钟：上章结束于{self.clock.label()}" + (f"，地点：{self.location}" if self.location else ""))
        if self.characters:
            lines.append("- 人物当前状态（以正文为准）：")
            for name, c in sorted(self.characters.items(), key=lambda kv: -kv[1].since_chapter):
                other_names = sorted(a for a, canon in self.aliases.items() if canon == name)
                lines.append(
                    f"  · {name}" + (f"（又称：{'、'.join(other_names)}）" if other_names else "")
                    + f"：{_STATUS_LABELS[c.status]}"
                    + (f"，在{c.location}" if c.location else "")
                    + f"（自第{c.since_chapter}章）"
                )
        if self.items:
            lines.append("- 物件归属：")
            for name, it in sorted(self.items.items()):
                lines.append(f"  · {name}：在{it.get('holder', '')}手里（自第{it.get('since_chapter')}章）")
        if self.revealed_secrets:
            lines.append("- 已揭晓的秘密（读者和相关人物已知，严禁当成新发现再揭一次）：")
            for key, s in sorted(self.revealed_secrets.items(), key=lambda kv: kv[1].get("chapter", 0)):
                lines.append(f"  · [{key}] {s.get('content', '')}（第{s.get('chapter')}章已揭）")
        if self.open_hooks:
            lines.append("- 尚未回应的钩子：")
            for key, h in sorted(self.open_hooks.items(), key=lambda kv: kv[1].get("chapter", 0)):
                flag = "【紧迫】" if h.get("urgent") else ""
                age = self.last_chapter - int(h.get("chapter", self.last_chapter))
                lines.append(
                    f"  · {flag}[{key}] {h.get('content', '')}（第{h.get('chapter')}章留下"
                    + (f"，已挂{age}章" if age >= 3 else "") + "）"
                )
        recent = sorted(self.summaries.items())[-max_summaries:]
        if recent:
            lines.append("- 最近章节事实摘要（来自正文）：")
            for ch, summ in recent:
                lines.append(f"  · 第{ch}章：{summ}")
        return "\n".join(lines)


_STATUS_LABELS: Dict[str, str] = {
    "free": "自由",
    "detained": "在押/被控制",
    "injured": "受伤",
    "dead": "已死亡",
    "missing": "失踪",
}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def fact_snapshot_path(snapshots_dir: Path, chapter: int) -> Path:
    return Path(snapshots_dir) / f"story_facts_{chapter:04d}.json"


def save_fact_snapshot(
    snapshots_dir: Path,
    ledger: StoryFactLedger,
    chapter_facts: Optional[ChapterFacts],
) -> Path:
    path = fact_snapshot_path(snapshots_dir, ledger.last_chapter)
    payload = {
        "chapter": ledger.last_chapter,
        "chapter_facts": chapter_facts.to_dict() if chapter_facts is not None else None,
        "ledger": ledger.to_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def invalidate_fact_snapshots_after(snapshots_dir: Path, chapter: int, archive_dir: Path) -> List[Path]:
    """Move story-fact snapshots of chapters after ``chapter`` into ``archive_dir``.

    Used after a chapter is rewritten: later ledgers were derived from the old prose and are
    no longer true. The next production run then stops with a clear backfill error instead
    of continuing from stale facts.
    """
    moved: List[Path] = []
    for p in sorted(Path(snapshots_dir).glob("story_facts_*.json")):
        m = re.match(r"^story_facts_(\d{4,})\.json$", p.name)
        if m is None or int(m.group(1)) <= chapter:
            continue
        archive_dir.mkdir(parents=True, exist_ok=True)
        dest = archive_dir / p.name
        p.replace(dest)
        moved.append(dest)
    return moved


def load_fact_snapshot(snapshots_dir: Path, chapter: int) -> Tuple[StoryFactLedger, Optional[ChapterFacts]]:
    path = fact_snapshot_path(snapshots_dir, chapter)
    if not path.is_file():
        raise FactLedgerError(
            f"Missing story-fact snapshot for chapter {chapter}: '{path}'. "
            "已写章节缺少事实账本，请先运行 `xiaoshuo-bot facts-backfill` 从正文补抽事实。"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FactLedgerError(f"Story-fact snapshot '{path}' is not valid JSON: {exc}") from exc
    ledger = StoryFactLedger.from_dict(raw["ledger"])
    if ledger.last_chapter != chapter:
        raise FactLedgerError(
            f"Story-fact snapshot '{path}' records last_chapter={ledger.last_chapter}, expected {chapter}."
        )
    cf_raw = raw.get("chapter_facts")
    chapter_facts = ChapterFacts.from_dict(cf_raw) if cf_raw else None
    return ledger, chapter_facts


# ---------------------------------------------------------------------------
# JSON contract parsing
# ---------------------------------------------------------------------------


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def _req(d: Mapping[str, Any], key: str, typ: type, ctx: str) -> Any:
    if key not in d:
        raise FactExtractionError(f"{ctx}: 缺少字段 {key!r}。")
    val = d[key]
    if typ is int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise FactExtractionError(f"{ctx}: 字段 {key!r} 必须是整数，实际 {val!r}。")
    elif typ is bool:
        if not isinstance(val, bool):
            raise FactExtractionError(f"{ctx}: 字段 {key!r} 必须是 true/false，实际 {val!r}。")
    elif not isinstance(val, typ):
        raise FactExtractionError(
            f"{ctx}: 字段 {key!r} 类型应为 {typ.__name__}，实际 {type(val).__name__}。"
        )
    return val


def _req_str(d: Mapping[str, Any], key: str, ctx: str, *, allow_empty: bool = False) -> str:
    val = _req(d, key, str, ctx).strip()
    if not allow_empty and not val:
        raise FactExtractionError(f"{ctx}: 字段 {key!r} 不能为空。")
    return val


def _parse_clock(raw: Any, ctx: str) -> StoryClock:
    if not isinstance(raw, Mapping):
        raise FactExtractionError(f"{ctx}: 时钟必须是对象 {{day, time}}。")
    day = _req(raw, "day", int, ctx)
    if day < 1:
        raise FactExtractionError(f"{ctx}: day 必须 >= 1，实际 {day}。")
    time_val = _req_str(raw, "time", ctx, allow_empty=True)
    if time_val and not _CLOCK_TIME_RE.match(time_val):
        raise FactExtractionError(f"{ctx}: time 必须是 HH:MM 或空串，实际 {time_val!r}。")
    return StoryClock(day=day, time=time_val)


_AMOUNT_STR_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _parse_amount(raw: Any, ctx: str) -> float:
    """Amounts are positive numbers in yuan (a plain decimal string is the same number)."""
    if isinstance(raw, bool):
        raise FactExtractionError(f"{ctx}: 金额必须是数字（元），实际 {raw!r}。")
    if isinstance(raw, (int, float)):
        value = float(raw)
    elif isinstance(raw, str) and _AMOUNT_STR_RE.match(raw.strip()):
        value = float(raw.strip())
    else:
        raise FactExtractionError(f"{ctx}: 金额必须是阿拉伯数字（元），例如 21000，实际 {raw!r}。")
    if value <= 0:
        raise FactExtractionError(f"{ctx}: 金额必须大于 0，实际 {raw!r}。")
    return value


def _req_list(d: Mapping[str, Any], key: str, ctx: str) -> List[Any]:
    return list(_req(d, key, list, ctx))


def _parse_aliases(c: Mapping[str, Any], name: str, ctx: str) -> List[str]:
    out: List[str] = []
    for j, a in enumerate(_req_list(c, "aliases", ctx)):
        if not isinstance(a, str) or not a.strip():
            raise FactExtractionError(f"{ctx}.aliases[{j}]: 必须是非空字符串。")
        a = a.strip()
        if a != name and a not in out:
            out.append(a)
    return out


def _bigrams(text: str) -> set[str]:
    chars = [ch for ch in text if not ch.isspace() and ch not in "，。、；：！？“”‘’（）()[]【】,.;:!?\"'"]
    return {chars[i] + chars[i + 1] for i in range(len(chars) - 1)} or set(chars)


def secret_content_repeats(new: str, old: str, *, threshold: float = 0.6) -> bool:
    """True when ``new`` says mostly what ``old`` already said (no new detail)."""
    nb = _bigrams(new)
    if not nb:
        return True
    return len(nb & _bigrams(old)) / len(nb) >= threshold


def check_facts_keys_against_ledger(facts: ChapterFacts, ledger: StoryFactLedger, ctx: str) -> None:
    """Hook keys the extractor answers or closes must be ones the ledger actually holds."""
    known = set(ledger.open_hooks)
    for key in facts.addressed_hooks:
        if key not in known:
            raise FactExtractionError(
                f"{ctx}: addressed_hooks 里的 {key!r} 不是尚未回应的钩子；只能填账本里列出的 key：{sorted(known)}。"
            )
    for ch in facts.closed_hooks:
        if ch.key not in known:
            raise FactExtractionError(
                f"{ctx}: closed_hooks 里的 {ch.key!r} 不是尚未回应的钩子；只能填账本里列出的 key：{sorted(known)}。"
            )


def parse_chapter_facts_payload(data: Any, *, chapter: int, context: str) -> ChapterFacts:
    if not isinstance(data, Mapping):
        raise FactExtractionError(f"{context}: 期望 JSON 对象。")
    start = _parse_clock(data.get("start_clock"), f"{context}.start_clock")
    end = _parse_clock(data.get("end_clock"), f"{context}.end_clock")
    if clock_is_before(end, start):
        raise FactExtractionError(f"{context}: end_clock 早于 start_clock。")
    characters: List[CharacterFact] = []
    seen_chars: set[str] = set()
    for i, c in enumerate(_req_list(data, "characters", context)):
        cctx = f"{context}.characters[{i}]"
        if not isinstance(c, Mapping):
            raise FactExtractionError(f"{cctx}: 必须是对象。")
        name = _req_str(c, "name", cctx)
        if name in seen_chars:
            raise FactExtractionError(f"{cctx}: 人物 {name!r} 重复出现。")
        seen_chars.add(name)
        status = _req_str(c, "status", cctx)
        if status not in FACT_CHAR_STATUSES:
            raise FactExtractionError(f"{cctx}: status 必须是 {FACT_CHAR_STATUSES} 之一，实际 {status!r}。")
        characters.append(
            CharacterFact(
                name=name,
                status=status,
                location=_req_str(c, "location", cctx, allow_empty=True),
                acted=_req(c, "acted", bool, cctx),
                status_change=_req_str(c, "status_change", cctx, allow_empty=True),
                aliases=_parse_aliases(c, name, cctx),
            )
        )
    all_names = [n for c in characters for n in (c.name, *c.aliases)]
    dup = sorted({n for n in all_names if all_names.count(n) > 1})
    if dup:
        raise FactExtractionError(f"{context}.characters: 名字/别名 {dup} 被记到了不止一个人物上。")
    items: List[ItemFact] = []
    for i, it in enumerate(_req_list(data, "items", context)):
        ictx = f"{context}.items[{i}]"
        if not isinstance(it, Mapping):
            raise FactExtractionError(f"{ictx}: 必须是对象。")
        items.append(
            ItemFact(
                name=_req_str(it, "name", ictx),
                holder=_req_str(it, "holder", ictx),
                transferred=_req(it, "transferred", bool, ictx),
                transfer_detail=_req_str(it, "transfer_detail", ictx, allow_empty=True),
            )
        )
    money: List[MoneyEvent] = []
    for i, m in enumerate(_req_list(data, "money_events", context)):
        mctx = f"{context}.money_events[{i}]"
        if not isinstance(m, Mapping):
            raise FactExtractionError(f"{mctx}: 必须是对象。")
        money.append(
            MoneyEvent(
                payer=_req_str(m, "payer", mctx),
                payee=_req_str(m, "payee", mctx),
                amount=_parse_amount(m.get("amount"), f"{mctx}.amount"),
                reason=_req_str(m, "reason", mctx, allow_empty=True),
            )
        )
    secrets: List[RevealedSecret] = []
    for i, s in enumerate(_req_list(data, "revealed_secrets", context)):
        sctx = f"{context}.revealed_secrets[{i}]"
        if not isinstance(s, Mapping):
            raise FactExtractionError(f"{sctx}: 必须是对象。")
        secrets.append(
            RevealedSecret(
                key=_req_str(s, "key", sctx),
                content=_req_str(s, "content", sctx),
                first_time=_req(s, "first_time", bool, sctx),
            )
        )
    addressed: List[str] = []
    for i, k in enumerate(_req_list(data, "addressed_hooks", context)):
        if not isinstance(k, str) or not k.strip():
            raise FactExtractionError(f"{context}.addressed_hooks[{i}]: 必须是非空字符串。")
        addressed.append(k.strip())
    closed: List[ClosedHook] = []
    for i, h in enumerate(_req_list(data, "closed_hooks", context)):
        hctx = f"{context}.closed_hooks[{i}]"
        if not isinstance(h, Mapping):
            raise FactExtractionError(f"{hctx}: 必须是对象。")
        closed.append(ClosedHook(key=_req_str(h, "key", hctx), reason=_req_str(h, "reason", hctx)))
    hooks: List[OpenHook] = []
    for i, h in enumerate(_req_list(data, "open_hooks", context)):
        hctx = f"{context}.open_hooks[{i}]"
        if not isinstance(h, Mapping):
            raise FactExtractionError(f"{hctx}: 必须是对象。")
        hooks.append(
            OpenHook(
                key=_req_str(h, "key", hctx),
                content=_req_str(h, "content", hctx),
                urgent=_req(h, "urgent", bool, hctx),
            )
        )
    conflicts: List[FactConflict] = []
    for i, cf in enumerate(_req_list(data, "conflicts", context)):
        cfctx = f"{context}.conflicts[{i}]"
        if not isinstance(cf, Mapping):
            raise FactExtractionError(f"{cfctx}: 必须是对象。")
        sev = _req_str(cf, "severity", cfctx)
        if sev not in FACT_CONFLICT_SEVERITIES:
            raise FactExtractionError(f"{cfctx}: severity 必须是 {FACT_CONFLICT_SEVERITIES} 之一，实际 {sev!r}。")
        conflicts.append(
            FactConflict(
                severity=sev,
                established=_req_str(cf, "established", cfctx),
                chapter_text=_req_str(cf, "chapter_text", cfctx),
                explanation=_req_str(cf, "explanation", cfctx),
            )
        )
    summary = _req_str(data, "summary", context)
    missed: List[str] = []
    for i, ev in enumerate(_req_list(data, "missed_events", context)):
        if not isinstance(ev, str) or not ev.strip():
            raise FactExtractionError(f"{context}.missed_events[{i}]: 必须是非空字符串。")
        missed.append(ev.strip())
    return ChapterFacts(
        chapter=chapter,
        start_clock=start,
        end_clock=end,
        is_flashback=_req(data, "is_flashback", bool, context),
        end_location=_req_str(data, "end_location", context, allow_empty=True),
        characters=characters,
        items=items,
        money_events=money,
        revealed_secrets=secrets,
        addressed_hooks=addressed,
        closed_hooks=closed,
        open_hooks=hooks,
        conflicts=conflicts,
        summary=summary,
        missed_events=missed,
    )


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


_EXTRACTOR_SYSTEM_PROMPT = """你是网文连载的“事实记录员”。你的工作是只根据本章正文，记录本章确立了哪些事实，并对照“已确立事实”找出矛盾。
规则：
1. 只记录正文写明或明确暗示的事实，不猜、不补、不按常理推断。章纲、人设都不是事实来源。
2. 人物名用正文里的名字；已知人物名单里有的，必须用名单里的写法。同一个人在前文或本章用过别的称呼（外号、还不知道名字时的代称，如“夹克男”），本章知道了是谁，就用正式名字做 name，把其他称呼全部写进 aliases；没有就给空数组。一个称呼只能属于一个人。
3. status 只能是 free（自由行动）/ detained（被捕、被铐、被关、被控制）/ injured（受伤但能行动）/ dead / missing（失踪下落不明）。
4. 时钟：day 是故事内第几天（接着已确立事实里的时钟往下数，正文写“第二天”就加 1）；time 是 24 小时制 HH:MM，正文没给出具体时刻就填空串，不要编。
5. revealed_secrets：本章揭开或提到的身份、真相、线索。key 用 2～8 个字的固定短语；重提已揭晓的事，必须沿用原 key 且 first_time=false。
   同一件事本章揭出了之前没有的新细节，用新 key（例如“原key·后续”），content 只写新揭的那部分。
   first_time 表示本章是否把它写成新发现（人物刚得知、震惊、当众揭晓）；只是提到已知的事就填 false。
6. open_hooks：章末悬而未决、读者等着下一章回应的事，urgent=true 表示下一章必须接（危机当场、人已叩门、刀已架上）。
   addressed_hooks：本章回应了的已有钩子，只能填“尚未回应的钩子”里列出的 key。
   closed_hooks：已有钩子里已经不成立或不用再等的（答案已在本章或前文揭晓、被后来的情节取代、与已揭晓事实矛盾），填 key 和 reason，只能填列出的 key。
   本章接着追同一个悬念时，沿用原 key，不要换个 key 重开。
7. conflicts：本章正文与“已确立事实”的矛盾，例如已在押的人自由走动且没写怎么出来的、已揭过的身份又被当成新发现、东西已被收走却又出现在原主手里、时间倒流、钱付了两次。
   severity：P0 = 硬矛盾，读者一眼看出；P1 = 明显不合理；P2 = 小瑕疵。没有就给空数组。
8. summary：80～200 字，按正文写本章实际发生了什么（不是章纲）。
   missed_events：对照【本章章纲事件】逐条看，正文没有真正写出来（没发生、只被提了一句、或写成了别的结果）的，原样抄进来；都写到了就给空数组。没有给章纲事件时也给空数组。
9. money_events：本章正文里真正到账或付出的每一笔钱。amount 是阿拉伯数字，单位元（“2.1万”写 21000）；只是谈到、许诺、估算、还没到账的不记。付款人/收款人是人物就用人物名，是单位就写单位名。
只输出一个 JSON 对象，不要任何解释、不要代码块标记。"""

_EXTRACTOR_SCHEMA = """{
  "start_clock": {"day": 整数, "time": "HH:MM 或空串"},
  "end_clock": {"day": 整数, "time": "HH:MM 或空串"},
  "is_flashback": true/false（整章主体是回忆/倒叙才为 true）,
  "end_location": "章末主角所在地点",
  "characters": [{"name": "", "aliases": ["这个人的其他称呼"], "status": "free|detained|injured|dead|missing", "location": "", "acted": true/false（本章当下时间线里亲自行动或说话）, "status_change": "本章导致状态变化的事件，没有就空串"}],
  "items": [{"name": "关键物件", "holder": "章末在谁手里", "transferred": true/false, "transfer_detail": "本章怎么易手的，没有就空串"}],
  "money_events": [{"payer": "付钱的人或来源", "payee": "收钱的人", "amount": 阿拉伯数字（元，如 21000）, "reason": ""}],
  "revealed_secrets": [{"key": "", "content": "", "first_time": true/false}],
  "addressed_hooks": ["已有钩子的 key"],
  "closed_hooks": [{"key": "已有钩子的 key", "reason": "为什么不用再等"}],
  "open_hooks": [{"key": "", "content": "", "urgent": true/false}],
  "conflicts": [{"severity": "P0|P1|P2", "established": "已确立事实", "chapter_text": "本章矛盾的原文片段", "explanation": ""}],
  "summary": "",
  "missed_events": ["正文没写出来的章纲事件，原样抄"]
}"""


class FactExtractor:
    """LLM reader that turns a chapter's prose into contract-checked ``ChapterFacts``."""

    def __init__(self, provider: LLMProvider, *, model_label: str = "") -> None:
        if not callable(getattr(provider, "generate", None)):
            raise ValueError("FactExtractor provider must implement generate(LLMRequest).")
        self.provider = provider
        self.model_label = model_label

    def build_user_prompt(
        self,
        *,
        chapter: int,
        chapter_text: str,
        ledger: StoryFactLedger,
        known_characters: Sequence[str],
        known_items: Sequence[str],
        planned_events: Sequence[str] = (),
    ) -> str:
        events_block = "\n".join(f"- {ev}" for ev in planned_events) if planned_events else "（未提供）"
        return (
            f"【已确立事实（截至第{ledger.last_chapter}章）】\n{ledger.format_for_prompt()}\n\n"
            f"【已知人物名单】{'、'.join(known_characters) if known_characters else '（无）'}\n"
            f"【已知关键物件】{'、'.join(known_items) if known_items else '（无）'}\n"
            f"【本章章纲事件】（只用来核对正文写没写到，不是事实来源）\n{events_block}\n\n"
            f"【输出格式】\n{_EXTRACTOR_SCHEMA}\n\n"
            f"【第{chapter}章正文】\n{chapter_text}\n"
        )

    def extract(
        self,
        *,
        chapter: int,
        chapter_text: str,
        ledger: StoryFactLedger,
        known_characters: Sequence[str],
        known_items: Sequence[str],
        attempt: int = 1,
        planned_events: Sequence[str] = (),
    ) -> ChapterFacts:
        """``planned_events`` are the outline events to check off; backfill passes none."""
        if not chapter_text.strip():
            raise FactExtractionError(f"Chapter {chapter}: 正文为空，无法抽取事实。")
        user_prompt = self.build_user_prompt(
            chapter=chapter,
            chapter_text=chapter_text,
            ledger=ledger,
            known_characters=known_characters,
            known_items=known_items,
            planned_events=planned_events,
        )
        last_error: Optional[str] = None
        for contract_try in range(1 + MAX_CONTRACT_RETRIES):
            prompt = user_prompt
            if last_error is not None:
                prompt += (
                    f"\n\n【上一次输出不合格】{last_error}\n请严格按【输出格式】重新输出完整 JSON 对象。"
                )
            req = LLMRequest(
                request_id=f"ch{chapter:04d}_attempt{attempt}_facts_try{contract_try + 1}",
                chapter=chapter,
                attempt=attempt,
                purpose="facts",
                system_prompt=_EXTRACTOR_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.1,
                max_tokens=4096,
            )
            resp = self.provider.generate(req)
            if not isinstance(resp, LLMResponse) or not isinstance(resp.content, str):
                raise FactExtractionError(
                    f"Chapter {chapter}: provider.generate 必须返回含字符串 content 的 LLMResponse。"
                )
            ctx = f"ch{chapter:04d} facts"
            try:
                raw_text = _strip_code_fence(resp.content)
                if not raw_text:
                    raise FactExtractionError(f"{ctx}: 响应为空。")
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise FactExtractionError(f"{ctx}: 不是合法 JSON ({exc})。") from exc
                facts = parse_chapter_facts_payload(data, chapter=chapter, context=ctx)
                check_facts_keys_against_ledger(facts, ledger, ctx)
                unknown = [ev for ev in facts.missed_events if ev not in planned_events]
                if unknown:
                    raise FactExtractionError(
                        f"{ctx}: missed_events 只能原样抄【本章章纲事件】里的条目，这些不在里面：{unknown}"
                    )
            except FactExtractionError as exc:
                last_error = str(exc)
                continue
            facts.model = str(resp.model or self.model_label)
            return facts
        raise FactExtractionError(
            f"Chapter {chapter}: 事实抽取连续 {1 + MAX_CONTRACT_RETRIES} 次不符合 JSON 契约，最后错误：{last_error}"
        )


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------


def _violation(rule_id: str, matched: str, snippet: str, hint: str) -> Violation:
    return Violation(
        rule_id=rule_id,
        category="story_facts",
        severity="CRITICAL",
        matched_text=matched[:120],
        line_number=0,
        context_snippet=snippet[:300],
        fix_hint=hint,
    )


def check_facts_against_plan(
    facts: ChapterFacts,
    scene: SceneOutline,
    project: NovelProject,
) -> List[Violation]:
    """Outline vs prose alignment: what the outline says happens must be what the prose shows."""
    violations: List[Violation] = []
    char_names = {cid: c.name for cid, c in project.characters.items()}

    pov_name = char_names.get(scene.pov_character, scene.pov_character)
    pov_fact = facts.character(pov_name)
    if pov_fact is None:
        violations.append(
            _violation(
                "FACT_PLAN_POV_ABSENT",
                pov_name,
                f"第{scene.chapter}章视角人物 {pov_name} 不在正文事实里。",
                f"本章是 {pov_name} 的视角，正文必须让 {pov_name} 在场并行动。",
            )
        )

    for mut in scene.character_mutations:
        expected = _PLAN_STATUS_TO_FACT.get(str(mut.status or ""))
        if not expected:
            continue
        name = char_names.get(mut.character_id, mut.character_id)
        cf = facts.character(name)
        if cf is None or cf.status not in expected:
            actual = "未出现" if cf is None else _STATUS_LABELS.get(cf.status, cf.status)
            violations.append(
                _violation(
                    "FACT_PLAN_CHAR_STATUS",
                    name,
                    f"章纲要求 {name} 本章变为 {mut.status}，正文事实为：{actual}。",
                    f"按章纲写清 {name} 的结局（{mut.status}），不要省略或改写。",
                )
            )

    for am in scene.post_scene_asset_mutations:
        if not am.holder:
            continue
        asset = project.assets.get(am.asset_id)
        if asset is None:
            continue
        expected_holder = char_names.get(am.holder, am.holder)
        item = next((i for i in facts.items if i.name == asset.name), None)
        if item is None or item.holder != expected_holder:
            actual_holder = "未在正文中交代" if item is None else item.holder
            violations.append(
                _violation(
                    "FACT_PLAN_ITEM_HOLDER",
                    asset.name,
                    f"章纲要求本章结束时 {asset.name} 在 {expected_holder} 手里，正文：{actual_holder}。",
                    f"正文里要写清 {asset.name} 怎么到了 {expected_holder} 手里。",
                )
            )

    violations.extend(_check_plan_money(facts, scene, project, char_names))
    for ev in facts.missed_events:
        violations.append(
            _violation(
                "FACT_PLAN_EVENT_MISSING",
                ev,
                f"第{scene.chapter}章章纲事件「{ev}」正文没有写出来。",
                f"按章纲把「{ev}」写成正文里真实发生的事，不要略过或改成别的结果。",
            )
        )
    return violations


def _fmt_yuan(value: float) -> str:
    return f"{value:,.0f}元" if float(value).is_integer() else f"{value:,.2f}元"


def _check_plan_money(
    facts: ChapterFacts,
    scene: SceneOutline,
    project: NovelProject,
    char_names: Mapping[str, str],
) -> List[Violation]:
    """The cash ledger belongs to the default POV character; its plan delta must equal the prose net."""
    from .ledger_audit import _classify_ledger_key

    owner_id = project.meta.default_pov_character
    owner = char_names.get(owner_id, owner_id)
    planned = sum(
        float(m.delta)
        for m in scene.ledger_mutations
        if _classify_ledger_key(m.ledger_key) == "cash"
    )
    owner_fact = facts.character(owner)
    owner_names = {owner, *(owner_fact.aliases if owner_fact is not None else [])}
    received = sum(e.amount for e in facts.money_events if e.payee in owner_names)
    paid = sum(e.amount for e in facts.money_events if e.payer in owner_names)
    actual = received - paid
    if abs(planned - actual) < 0.005:
        return []
    return [
        _violation(
            "FACT_PLAN_MONEY",
            owner,
            f"第{scene.chapter}章章纲记 {owner} 现金变化 {planned:+,.0f}元，正文写的是 {actual:+,.0f}元"
            f"（收 {_fmt_yuan(received)}，付 {_fmt_yuan(paid)}）。",
            f"正文里 {owner} 收付的钱要和章纲对上：本章净变化应为 {planned:+,.0f}元。",
        )
    ]


_RELEASE_WORDS = ("释放", "放出", "逃", "越狱", "保释", "取保", "放了", "获救", "救出", "归来", "回来", "找到", "现身", "复活", "假死", "出狱", "解救")


def check_facts_against_ledger(
    facts: ChapterFacts,
    ledger: StoryFactLedger,
) -> List[Violation]:
    """Prose vs established facts: the chapter may not silently contradict earlier chapters."""
    violations: List[Violation] = []

    if not facts.is_flashback and ledger.clock is not None and clock_is_before(facts.start_clock, ledger.clock):
        violations.append(
            _violation(
                "FACT_TIME_REVERSED",
                facts.start_clock.label(),
                f"上章结束于{ledger.clock.label()}，本章却从{facts.start_clock.label()}开始。",
                f"本章时间必须接在{ledger.clock.label()}之后；如果是回忆，要写明是回忆。",
            )
        )

    if not facts.is_flashback:
        for cf in facts.characters:
            prev = ledger.characters.get(ledger.canonical(cf.name))
            if prev is None:
                prev = next((ledger.characters[a] for a in cf.aliases if a in ledger.characters), None)
            if prev is None or prev.status not in ("detained", "dead", "missing"):
                continue
            if not cf.acted or cf.status == prev.status:
                continue
            explained = bool(cf.status_change) and any(w in cf.status_change for w in _RELEASE_WORDS)
            if not explained:
                violations.append(
                    _violation(
                        "FACT_CHAR_STATE",
                        cf.name,
                        f"{cf.name} 自第{prev.since_chapter}章起{_STATUS_LABELS[prev.status]}，"
                        f"本章却以{_STATUS_LABELS.get(cf.status, cf.status)}身份行动，正文没交代怎么出来的。",
                        f"要么写清 {cf.name} 被释放/逃脱/归来的经过，要么不要让 {cf.name} 在本章自由行动。",
                    )
                )

    alias_of: Dict[str, str] = {a: c.name for c in facts.characters for a in c.aliases}
    for it in facts.items:
        prev_item = ledger.items.get(it.name)
        if prev_item is None:
            continue
        prev_canon = ledger.canonical(str(prev_item.get("holder", "")))
        if prev_canon in (ledger.canonical(it.holder), alias_of.get(it.holder, it.holder)) or alias_of.get(
            prev_canon
        ) == it.holder:
            continue
        prev_holder = str(prev_item.get("holder", ""))
        # A transfer only explains the change when it starts from the previous holder;
        # otherwise the item jumped hands off-page (seen in the cloud trial, chapter 4).
        prev_names = {prev_holder, prev_canon} | {a for a, c in ledger.aliases.items() if c == prev_canon}
        if it.transferred and any(n and n in it.transfer_detail for n in prev_names):
            continue
        violations.append(
            _violation(
                "FACT_ITEM_HOLDER",
                it.name,
                f"{it.name} 自第{prev_item.get('since_chapter')}章起在{prev_item.get('holder')}手里，"
                f"本章没写交接却到了{it.holder}手里。",
                f"写清 {it.name} 怎么从{prev_item.get('holder')}到了{it.holder}手里，或者保持原持有人。",
            )
        )

    for sec in facts.revealed_secrets:
        if not sec.first_time:
            continue
        # A repeat is the same key, or the same content under a new key.
        hit = (
            (sec.key, ledger.revealed_secrets[sec.key]) if sec.key in ledger.revealed_secrets else None
        ) or next(
            (
                (key, prev_sec)
                for key, prev_sec in ledger.revealed_secrets.items()
                if secret_content_repeats(sec.content, str(prev_sec.get("content", "")))
            ),
            None,
        )
        if hit is None:
            continue
        key, prev_sec = hit
        violations.append(
            _violation(
                "FACT_SECRET_REPEAT",
                sec.key,
                f"[{key}] 第{prev_sec.get('chapter')}章已经揭晓（{prev_sec.get('content', '')}），本章又当成新发现揭一次。",
                f"[{key}] 读者和人物都已知道，本章只能当已知信息用，不能再写成揭晓或震惊。",
            )
        )

    if not facts.is_flashback:
        addressed = set(facts.addressed_hooks)
        for key, hook in ledger.open_hooks.items():
            if not hook.get("urgent") or int(hook.get("chapter", 0)) != ledger.last_chapter:
                continue
            if key in addressed:
                continue
            violations.append(
                _violation(
                    "FACT_HOOK_DROPPED",
                    key,
                    f"上章结尾留下紧迫钩子 [{key}]：{hook.get('content', '')}，本章没有接。",
                    f"本章开头必须先回应 [{key}]（{hook.get('content', '')}），不能跳过。",
                )
            )

    for conflict in facts.conflicts:
        if conflict.severity not in ("P0", "P1"):
            continue
        violations.append(
            _violation(
                "FACT_CONFLICT",
                conflict.chapter_text,
                f"已确立：{conflict.established}；本章：{conflict.chapter_text}。{conflict.explanation}",
                f"改掉与已确立事实矛盾的写法：{conflict.explanation}",
            )
        )
    return violations


# ---------------------------------------------------------------------------
# Planner side: outline scenes checked against the ledger
# ---------------------------------------------------------------------------


_REVEAL_WORDS = (
    "揭开", "揭晓", "揭穿", "揭露", "揭破", "曝光", "得知", "发现", "识破", "认出",
    "真相", "原来", "竟是", "竟然是", "才知道", "终于知道", "暴露",
)
_UNAVAILABLE_STATUSES = ("detained", "dead", "missing")


def check_outline_scenes_against_ledger(
    scenes: Sequence[Mapping[str, Any]],
    ledger: StoryFactLedger,
    char_names: Mapping[str, str],
    *,
    report_range: Tuple[int, int],
) -> List[str]:
    """Check planned scene dicts against what the written prose has established.

    ``scenes`` are the new outline scenes in chapter order (earlier batches of the same
    extension first, so a release written there carries into later chapters). Errors are
    reported only for chapters inside ``report_range``.

    - A character the prose left detained, dead or missing may not be in ``active_characters``
      (or be the POV) unless an event of that chapter or an earlier new chapter names them
      together with a release word.
    - An event may not reveal a secret the prose already revealed (secret key + reveal word).
    """
    errors: List[str] = []
    lo, hi = report_range
    unavailable: Dict[str, Tuple[str, int]] = {
        name: (c.status, c.since_chapter)
        for name, c in ledger.characters.items()
        if c.status in _UNAVAILABLE_STATUSES
    }
    for sc in scenes:
        ch = sc.get("chapter")
        if not isinstance(ch, int) or isinstance(ch, bool):
            continue
        events = [str(e) for e in (sc.get("events") or [])]
        # Releases written in this chapter's events free the character from here on.
        for name in list(unavailable):
            ids = [cid for cid, n in char_names.items() if n == name]
            mentions = [name, *ids]
            if any(any(m in ev for m in mentions) and any(w in ev for w in _RELEASE_WORDS) for ev in events):
                unavailable.pop(name)
        if not lo <= ch <= hi:
            continue
        present_ids: List[str] = []
        pov = str(sc.get("pov_character") or "").strip()
        if pov:
            present_ids.append(pov)
        present_ids.extend(str(c).strip() for c in (sc.get("active_characters") or []) if str(c).strip())
        seen: set[str] = set()
        for cid in present_ids:
            name = char_names.get(cid, cid)
            if name in seen or name not in unavailable:
                continue
            seen.add(name)
            status, since = unavailable[name]
            errors.append(
                f"第{ch}章：{name}（{cid}）自第{since}章起{_STATUS_LABELS[status]}（正文已写定），"
                f"本章却在出场人物里，events 也没写 {name} 怎么被释放/逃脱/归来。"
                f"要么在 events 里写明 {name} 出来的经过，要么把 {name} 从本章出场人物里去掉。"
            )
        for key, secret in ledger.revealed_secrets.items():
            for ev in events:
                if key in ev and any(w in ev for w in _REVEAL_WORDS):
                    errors.append(
                        f"第{ch}章：事件「{ev}」把秘密 [{key}] 又当成新发现揭一次，"
                        f"但它第{secret.get('chapter')}章已经揭晓（{secret.get('content', '')}）。"
                        f"已揭晓的事只能用、不能再揭，请换成新的推进。"
                    )
                    break
    return errors


# ---------------------------------------------------------------------------
# Backfill: build the ledger from chapters already written
# ---------------------------------------------------------------------------


_FACT_SNAPSHOT_RE = re.compile(r"^story_facts_(\d{4,})\.json$")
_CHAPTER_FILE_RE = re.compile(r"^chapter_(\d+)\.txt$")


def written_chapter_numbers(chapters_dir: Path) -> List[int]:
    """Chapter numbers that have a locked chapter text file, sorted."""
    d = Path(chapters_dir)
    if not d.is_dir():
        return []
    nums = set()
    for p in d.iterdir():
        m = _CHAPTER_FILE_RE.match(p.name)
        if m and p.is_file() and int(m.group(1)) > 0:
            nums.add(int(m.group(1)))
    return sorted(nums)


def latest_fact_snapshot_chapter(snapshots_dir: Path) -> Optional[int]:
    """Highest chapter with a story-fact snapshot, or None when there is none."""
    d = Path(snapshots_dir)
    if not d.is_dir():
        return None
    nums = [int(m.group(1)) for p in d.iterdir() if (m := _FACT_SNAPSHOT_RE.match(p.name))]
    return max(nums) if nums else None


@dataclass
class BackfillResult:
    first_chapter: int
    last_chapter: int
    chapters_extracted: int
    conflicts_p0: int
    conflicts_p1: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def backfill_story_facts(
    project: NovelProject,
    extractor: FactExtractor,
    *,
    chapters_dir: Path,
    snapshots_dir: Path,
    to_chapter: Optional[int] = None,
    on_progress: Optional[Any] = None,
) -> BackfillResult:
    """Extract facts from already-written chapters, one by one, and save each ledger snapshot.

    Resumes from the latest existing story-fact snapshot. Chapters must be contiguous from 1;
    a gap stops with ``FactLedgerError``. Nothing is gated here: backfill records what the
    prose says, including its conflicts, so later chapters and the planner build on it.
    """

    written = written_chapter_numbers(chapters_dir)
    if not written:
        raise FactLedgerError(f"No written chapters found in '{chapters_dir}'.")
    target = written[-1] if to_chapter is None else int(to_chapter)
    if target > written[-1]:
        raise FactLedgerError(f"to_chapter {target} is beyond the last written chapter {written[-1]}.")
    missing = sorted(set(range(1, target + 1)) - set(written))
    if missing:
        raise FactLedgerError(
            f"Written chapters are not contiguous: missing {missing[:10]} in '{chapters_dir}'."
        )

    start_at = latest_fact_snapshot_chapter(snapshots_dir)
    if start_at is None:
        ledger = StoryFactLedger()
        save_fact_snapshot(snapshots_dir, ledger, None)
        start_at = 0
    else:
        ledger, _ = load_fact_snapshot(snapshots_dir, start_at)

    known_characters = [c.name for c in project.characters.values()]
    known_items = [a.name for a in project.assets.values()]
    p0 = p1 = 0
    done = 0
    for ch in range(start_at + 1, target + 1):
        path = resolve_chapter_path(chapters_dir, ch)
        if path is None:
            raise FactLedgerError(f"Chapter {ch} text disappeared from '{chapters_dir}'.")
        text = path.read_text(encoding="utf-8")
        facts = extractor.extract(
            chapter=ch,
            chapter_text=text,
            ledger=ledger,
            known_characters=known_characters,
            known_items=known_items,
            attempt=1,
        )
        ledger = ledger.apply(facts)
        save_fact_snapshot(snapshots_dir, ledger, facts)
        done += 1
        p0 += sum(1 for c in facts.conflicts if c.severity == "P0")
        p1 += sum(1 for c in facts.conflicts if c.severity == "P1")
        if on_progress is not None:
            on_progress({"stage": "facts_backfill", "chapter": ch, "target": target})
    return BackfillResult(
        first_chapter=start_at + 1,
        last_chapter=target,
        chapters_extracted=done,
        conflicts_p0=p0,
        conflicts_p1=p1,
    )
