from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .checker import parse_chinese_amount
from .models import CharacterAnchor, LedgerMutation, SceneOutline


# Thresholds aligned with the ledger-vs-prose deterministic pre-check specification
CASH_EVENT_MIN_ABS_DELTA = 50.0
FOLLOWER_EVENT_MIN_ABS_DELTA = 500.0
DELAYED_CASH_MIN_POSITIVE_DELTA = 100.0
REJECTED_CASH_MIN_POSITIVE_DELTA = 1000.0

_CASH_KEYS = frozenset(
    {"cash", "money", "rmb", "funds", "fund", "coins", "coin", "gold", "silver", "yuan", "balance"}
)
_FOLLOWER_KEYS = frozenset(
    {"followers", "follower", "fans", "fan", "subscribers", "popularity", "heat", "views"}
)
_DEBT_KEYS = frozenset({"yin_debt", "debt", "karma_debt"})

# Surnames that collide with money/number keywords if not masked when used as person titles
_MONEY_COLLISION_SURNAMES = frozenset({"钱", "金", "银", "万", "百", "千", "亿"})
_HONORIFIC_SUFFIXES: Tuple[str, ...] = (
    "老板",
    "大老板",
    "先生",
    "女士",
    "夫人",
    "少爷",
    "公子",
    "管家",
    "经理",
    "主任",
    "大爷",
    "大师",
    "掌柜",
    "东家",
    "总",
    "爷",
    "哥",
    "姐",
    "叔",
    "婶",
    "伯",
    "少",
    "某",
)

# Built-in person-title patterns that could otherwise look like cash words even without character_names
_DEFAULT_MONEY_PERSON_TITLE_RE = re.compile(
    r"(?:(?:钱|金|银)(?:大老板|老板|先生|女士|夫人|少爷|公子|管家|经理|主任|大爷|大师|掌柜|东家|总|爷|哥|姐|叔|婶|伯|少|某))"
    r"|(?:(?:老|小|大)(?:钱|金|银)(?![票子元块钞币币值款账袋包]))"
)

# Evidence & anchor regexes (executed on character-name-masked text)
_CASH_ACTION_RE = re.compile(
    r"卦金|卦资|诊金|赏金|酬金|定金|订金|尾款|赔款|赔偿|房租|租金|押金|货款|工钱|跑腿费|带路费|劳务费|"
    r"摊位费|挂号费|咨询费|激励金|奖金|奖励|补贴|红包|借条|欠条|收据|回执|转账|转了|转给|转过|"
    r"微信转|支付宝|收款码|付款码|扫码(?:付|转|支付|结|收)?|收款|付款|支付|结清|结账|结算|账结了|找零|"
    r"退回|退了|退款|进账|入账|到账|出账|汇款|刷卡|提现|买单|买下|付了|付给|花了|花掉|花费|"
    r"现结|现金|钞票|大票|百元|纸币|硬币|零钱|银行卡|打我卡上|打你卡上|余额|账上|欠款|"
    r"(?:掏出|递过|拍在|塞给|收下|揣进|抽了|点了|数了)[^。！？\n]{0,10}(?:块钱|块|元|钞|百|千|万|钱)"
)

_CASH_AMOUNT_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?|[一二三四五六七八九十两百千万亿]+)\s*"
    r"(?P<scale>万|千|百)?\s*"
    r"(?P<unit>块钱|块钱钞票|块|元|张钞票|张大票|张百元|张红票|银子|两银|金币|铜板)"
)

_FOLLOWER_ANCHOR_RE = re.compile(
    r"直播间|直播|短视频|视频|切片|热搜|上热门|热门|弹幕|粉丝|关注度|关注|涨粉|掉粉|"
    r"点赞|转发|评论区|同城热搜|官微|官方通报|通报|微博|抖音|快手|短视频平台|平台|账号|"
    r"博主|主播|网红|录屏|剪辑|播放量|浏览量|热度|爆火|刷屏|水军|连麦|"
    r"(?:偷拍|围观|举着手机|拿手机|手机镜头|镜头)[^。！？\n]{0,12}(?:拍|录|发|传|播|上网|剪)|"
    r"(?:发到网上|发网上|传上网|冲上热搜|刷到)"
)

_DEBT_ANCHOR_RE = re.compile(
    r"阴债|腕印|红印|血印|暗墨(?:旧)?印|墨印|消债|还债|核销|还清|"
    r"手腕[^。！？\n]{0,14}(?:印|淡|褪|消|灼|烫|热|红|少|减|浅|凉)|"
    r"黑线[^。！？\n]{0,8}(?:褪|淡|化|消|散)|"
    r"剩[一二三四五六七八九十两\d]+笔|"
    r"(?:淡|褪|消|少|减)了一(?:笔|分|层|截|寸|圈|道)|"
    r"卦簿[^。！？\n]{0,14}(?:显|字|页|消|勾|划|减|渗|墨)|"
    r"功德|因果(?:秤|债|消|减)"
)

_DELAYED_PAYMENT_RE = re.compile(
    r"(?:明天|明儿|明日|次日|改天|过两天|回头|下周|月底|三(?:个)?工作日|工作日)[^，。！？\n]{0,8}"
    r"(?:转|打款|打过来|付|给|结|到账|汇)|"
    r"(?:转|打款|付|结|到账)[^，。！？\n]{0,6}(?:明天|明儿|明日|次日|改天|三个工作日|工作日)|"
    r"先欠着|改日再结|回头再转"
)

_PAYER_IS_OTHER_RE = re.compile(
    r"(?:顾客|客人|来人|对方|女人|男人|妇人|老太|大妈|大爷|女孩|小伙|摊主|老板|掌柜|收款码)[^，。！？\n]{0,8}$"
)

_OUTFLOW_AMOUNT_RE = re.compile(
    r"(?:付给|付了|支付(?:了)?|转给|转了|掏出[^，。！？\n]{0,6}(?:递给|塞给|付给|给了)|"
    r"递给[^，。！？\n]{0,6}|塞给[^，。！？\n]{0,6}|赔了|赔偿(?:了)?|补交(?:了)?|交了|花了|花掉(?:了)?|结算给[^，。！？\n]{0,6})"
    r"[^，。！？\n]{0,10}?"
    r"(?P<num>\d+(?:\.\d+)?|[一二三四五六七八九十两百千万亿]+)\s*(?P<scale>万|千|百)?\s*"
    r"(?P<unit>块钱|块|元|大票|张钞票|张百元|两银子|两银)?"
)

_INFLOW_AMOUNT_RE = re.compile(
    r"(?:收(?:了|下|到|取|足)|进账|入账|到账|赚(?:了)?|赢(?:了)?|领(?:了|到)|拿(?:了|到)[^，。！？\n]{0,4}(?:卦金|奖励|激励金|奖金|赏金|酬金)|"
    r"拍下|甩出|转来|转过来|扫码(?:付|转)(?:了)?|收款码[^，。！？\n]{0,6}(?:付|转|到账)(?:了)?)"
    r"[^，。！？\n]{0,10}?"
    r"(?P<num>\d+(?:\.\d+)?|[一二三四五六七八九十两百千万亿]+)\s*(?P<scale>万|千|百)?\s*"
    r"(?P<unit>块钱|块|元|大票|张钞票|张百元|两银子|两银)?"
)

_REJECT_MONEY_RE = re.compile(
    r"(?:拒收|拒绝收|退回|退了回去|推回去|推回|不要|不收|原样退|原封退|没收|扔回|摔回)"
)

_SENTENCE_SPLIT_RE = re.compile(r"[^。！？!?\n]+[。！？!?]?")


@dataclass(frozen=True)
class ChapterLedgerAuditInput:
    """Normalized chapter input for deterministic & strong-model ledger-vs-prose auditing."""

    chapter: int
    text: str
    ledger_mutations: Tuple[Dict[str, Any], ...] = ()
    title: str = ""
    events: Tuple[str, ...] = ()
    location_time: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter,
            "title": self.title,
            "location_time": self.location_time,
            "events": list(self.events),
            "ledger_mutations": [dict(m) for m in self.ledger_mutations],
            "char_count": len(re.sub(r"\s+", "", self.text)),
        }


@dataclass(frozen=True)
class DeterministicLedgerFlag:
    """Single deterministic ledger-vs-prose discrepancy flag."""

    rule_id: str
    severity: str  # CRITICAL | WARNING
    chapter: int
    ledger_key: str
    delta: float
    reason: str
    message: str
    evidence_snippets: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["evidence_snippets"] = list(self.evidence_snippets)
        return data


@dataclass(frozen=True)
class LedgerAuditResult:
    """Per-chapter deterministic ledger audit report + extracted evidence sentences."""

    chapter: int
    passed: bool
    ledger_mutations: Tuple[Dict[str, Any], ...]
    flags: Tuple[DeterministicLedgerFlag, ...] = ()
    evidence_sentences: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    sanitized_character_names: Tuple[str, ...] = ()

    @property
    def critical_flags(self) -> List[DeterministicLedgerFlag]:
        return [f for f in self.flags if f.severity == "CRITICAL"]

    @property
    def warning_flags(self) -> List[DeterministicLedgerFlag]:
        return [f for f in self.flags if f.severity == "WARNING"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter,
            "passed": self.passed,
            "critical_count": len(self.critical_flags),
            "warning_count": len(self.warning_flags),
            "ledger_mutations": [dict(m) for m in self.ledger_mutations],
            "deterministic_flags": [f.to_dict() for f in self.flags],
            "evidence_sentences": {k: list(v) for k, v in self.evidence_sentences.items()},
            "sanitized_character_names": list(self.sanitized_character_names),
        }


def _classify_ledger_key(ledger_key: str) -> str:
    low = ledger_key.strip().lower()
    if low in _CASH_KEYS or "cash" in low or "money" in low or "fund" in low:
        return "cash"
    if low in _FOLLOWER_KEYS or "follower" in low or "fan" in low:
        return "followers"
    if low in _DEBT_KEYS or "debt" in low:
        return "yin_debt"
    return "other"


def _normalize_single_mutation(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, LedgerMutation):
        return {
            "ledger_key": str(raw.ledger_key).strip(),
            "delta": float(raw.delta),
            "reason": str(raw.reason or "").strip(),
            "breakthrough": bool(raw.breakthrough),
        }
    if isinstance(raw, Mapping):
        key = str(raw.get("ledger_key") or "").strip()
        if not key:
            raise ValueError(f"ledger_mutation missing non-empty ledger_key: {raw!r}")
        raw_delta = raw.get("delta")
        if isinstance(raw_delta, bool) or not isinstance(raw_delta, (int, float)) or not math.isfinite(float(raw_delta)):
            raise ValueError(f"ledger_mutation '{key}' delta must be a finite number, got {raw_delta!r}")
        return {
            "ledger_key": key,
            "delta": float(raw_delta),
            "reason": str(raw.get("reason") or "").strip(),
            "breakthrough": bool(raw.get("breakthrough", False)),
        }
    raise TypeError(f"Unsupported ledger mutation type: {type(raw).__name__}")


def _extract_scene_fields(scene: Any) -> Tuple[int, str, str, Tuple[str, ...], Tuple[Dict[str, Any], ...]]:
    if isinstance(scene, ChapterLedgerAuditInput):
        return (
            scene.chapter,
            scene.title,
            scene.location_time,
            scene.events,
            scene.ledger_mutations,
        )
    if isinstance(scene, SceneOutline):
        muts = tuple(_normalize_single_mutation(m) for m in (scene.ledger_mutations or ()))
        title = scene.public_title or scene.internal_title or ""
        return (
            int(scene.chapter),
            str(title),
            str(scene.location_time or ""),
            tuple(str(e) for e in (scene.events or ())),
            muts,
        )
    if isinstance(scene, Mapping):
        raw_ch = scene.get("chapter")
        if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or raw_ch < 1:
            raise ValueError(f"scene mapping must contain integer chapter >= 1, got {raw_ch!r}")
        raw_muts = scene.get("ledger_mutations") or ()
        if not isinstance(raw_muts, Sequence) or isinstance(raw_muts, (str, bytes)):
            raise ValueError(f"Chapter {raw_ch}: ledger_mutations must be a sequence")
        muts = tuple(_normalize_single_mutation(m) for m in raw_muts)
        title = str(scene.get("public_title") or scene.get("internal_title") or "")
        loc_time = str(scene.get("location_time") or "")
        raw_events = scene.get("events") or ()
        events = tuple(str(e) for e in raw_events) if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)) else ()
        return raw_ch, title, loc_time, events, muts
    raise TypeError(f"Unsupported scene type for ledger audit: {type(scene).__name__}")


def _resolve_character_names(
    character_names: Optional[Sequence[str] | Mapping[str, Any]],
) -> Tuple[str, ...]:
    if character_names is None:
        return ()
    names: List[str] = []
    if isinstance(character_names, Mapping):
        for val in character_names.values():
            if isinstance(val, CharacterAnchor) and val.name.strip():
                names.append(val.name.strip())
            elif isinstance(val, Mapping) and str(val.get("name") or "").strip():
                names.append(str(val["name"]).strip())
            elif isinstance(val, str) and val.strip():
                names.append(val.strip())
    elif isinstance(character_names, Iterable) and not isinstance(character_names, (str, bytes)):
        for item in character_names:
            if isinstance(item, CharacterAnchor) and item.name.strip():
                names.append(item.name.strip())
            elif isinstance(item, str) and item.strip():
                names.append(item.strip())
            else:
                raise TypeError(f"character_names items must be str or CharacterAnchor, got {type(item).__name__}")
    else:
        raise TypeError("character_names must be a Sequence[str], Mapping, or None")

    # Deduplicate preserving order
    seen: set[str] = set()
    ordered: List[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return tuple(ordered)


def mask_character_names(
    text: str,
    character_names: Optional[Sequence[str] | Mapping[str, Any]] = None,
) -> Tuple[str, Tuple[str, ...]]:
    """Mask character names and surname-based titles (e.g. 钱万顺 / 钱老板) to prevent false cash hits."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    resolved_names = _resolve_character_names(character_names)

    tokens_to_mask: set[str] = set()
    for name in resolved_names:
        tokens_to_mask.add(name)
        surname = name[0]
        if surname in _MONEY_COLLISION_SURNAMES:
            for suffix in _HONORIFIC_SUFFIXES:
                tokens_to_mask.add(f"{surname}{suffix}")

    masked = text
    for tok in sorted(tokens_to_mask, key=len, reverse=True):
        if tok in masked:
            masked = masked.replace(tok, "□" * len(tok))

    # Also mask common surname+honorific forms (e.g. 钱老板 / 老钱) even if character_names wasn't passed
    masked = _DEFAULT_MONEY_PERSON_TITLE_RE.sub(lambda m: "□" * len(m.group(0)), masked)
    return masked, resolved_names


def _split_sentence_pairs(raw_text: str, masked_text: str) -> List[Tuple[str, str]]:
    """Split raw & masked text into aligned sentence pairs (same length preserved by □ masking)."""
    pairs: List[Tuple[str, str]] = []
    for m in _SENTENCE_SPLIT_RE.finditer(raw_text):
        raw_sent = m.group(0).strip()
        if not raw_sent:
            continue
        masked_sent = masked_text[m.start() : m.end()].strip()
        pairs.append((raw_sent, masked_sent))
    return pairs


def _extract_directed_amounts(
    pattern: re.Pattern[str],
    masked_text: str,
    *,
    skip_other_payer: bool = False,
) -> List[float]:
    amounts: List[float] = []
    for m in pattern.finditer(masked_text):
        if skip_other_payer:
            prefix = masked_text[max(0, m.start() - 14) : m.start()]
            if _PAYER_IS_OTHER_RE.search(prefix):
                continue
        num_raw = m.group("num") or ""
        scale_raw = m.group("scale") or ""
        unit_raw = m.group("unit") or ""
        if not (unit_raw or scale_raw or any(ch in num_raw for ch in ("百", "千", "万", "亿"))):
            continue
        val = parse_chinese_amount(num_raw, scale_raw)
        if val is not None and val > 0:
            amounts.append(float(val))
    return amounts


def run_deterministic_ledger_check(
    scene: SceneOutline | Mapping[str, Any] | ChapterLedgerAuditInput,
    text: str,
    *,
    character_names: Optional[Sequence[str] | Mapping[str, Any]] = None,
) -> LedgerAuditResult:
    """Run 0-token deterministic ledger-vs-prose checks and extract evidence sentences for a chapter."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    chapter, _title, _loc_time, _events, mutations = _extract_scene_fields(scene)
    masked_text, resolved_names = mask_character_names(text, character_names=character_names)
    sentence_pairs = _split_sentence_pairs(text, masked_text)

    cash_evidence: List[str] = []
    follower_evidence: List[str] = []
    debt_evidence: List[str] = []
    delayed_evidence: List[str] = []
    rejected_cash_evidence: List[str] = []

    for raw_sent, masked_sent in sentence_pairs:
        has_cash = bool(_CASH_ACTION_RE.search(masked_sent) or _CASH_AMOUNT_RE.search(masked_sent))
        if has_cash:
            cash_evidence.append(raw_sent)
            if _DELAYED_PAYMENT_RE.search(masked_sent):
                delayed_evidence.append(raw_sent)
            if _REJECT_MONEY_RE.search(masked_sent):
                rejected_cash_evidence.append(raw_sent)
        if _FOLLOWER_ANCHOR_RE.search(masked_sent):
            follower_evidence.append(raw_sent)
        if _DEBT_ANCHOR_RE.search(masked_sent):
            debt_evidence.append(raw_sent)

    flags: List[DeterministicLedgerFlag] = []

    # 1. Per-mutation missing reason check (WARNING, sent to strong model & highlighted)
    for mut in mutations:
        delta = float(mut["delta"])
        reason = str(mut["reason"])
        if delta != 0.0 and not reason:
            flags.append(
                DeterministicLedgerFlag(
                    rule_id="LEDGER_REASON_MISSING",
                    severity="WARNING",
                    chapter=chapter,
                    ledger_key=mut["ledger_key"],
                    delta=delta,
                    reason="",
                    message=(
                        f"第 {chapter} 章账本变动 {mut['ledger_key']}({delta:+g}) 缺失 reason 说明，"
                        "须由强模型重点核验正文是否存在对应事件"
                    ),
                )
            )

    # Aggregate mutations by semantic bucket & ledger key
    cash_muts = [m for m in mutations if _classify_ledger_key(m["ledger_key"]) == "cash"]
    follower_muts = [m for m in mutations if _classify_ledger_key(m["ledger_key"]) == "followers"]
    debt_muts = [m for m in mutations if _classify_ledger_key(m["ledger_key"]) == "yin_debt"]

    # 2. Cash checks
    if cash_muts:
        cash_key = cash_muts[0]["ledger_key"]
        cash_net = sum(float(m["delta"]) for m in cash_muts)
        cash_max_abs = max(abs(float(m["delta"])) for m in cash_muts)
        cash_reasons = "；".join(m["reason"] for m in cash_muts if m["reason"])

        if cash_max_abs >= CASH_EVENT_MIN_ABS_DELTA or abs(cash_net) >= CASH_EVENT_MIN_ABS_DELTA:
            if not cash_evidence:
                flags.append(
                    DeterministicLedgerFlag(
                        rule_id="LEDGER_CASH_EVENT_ABSENT",
                        severity="CRITICAL",
                        chapter=chapter,
                        ledger_key=cash_key,
                        delta=cash_net,
                        reason=cash_reasons,
                        message=(
                            f"第 {chapter} 章登记现金变动 {cash_key}({cash_net:+g})，"
                            "但剔除角色姓名干扰后正文未出现任何收支、转账、卦金或货币金额描写（疑似空账）"
                        ),
                    )
                )
            else:
                # Direction / timing suspect warnings for strong-model adjudication
                if cash_net >= DELAYED_CASH_MIN_POSITIVE_DELTA and delayed_evidence:
                    flags.append(
                        DeterministicLedgerFlag(
                            rule_id="LEDGER_DIRECTION_SUSPECT",
                            severity="WARNING",
                            chapter=chapter,
                            ledger_key=cash_key,
                            delta=cash_net,
                            reason=cash_reasons,
                            message=(
                                f"第 {chapter} 章登记现金正向入账 {cash_key}({cash_net:+g})，"
                                "但正文出现延迟到账表述（如明儿转/次日打款/工作日到账），疑似提前记账"
                            ),
                            evidence_snippets=tuple(delayed_evidence[:4]),
                        )
                    )

                outflows = _extract_directed_amounts(_OUTFLOW_AMOUNT_RE, masked_text, skip_other_payer=True)
                inflows = _extract_directed_amounts(_INFLOW_AMOUNT_RE, masked_text)
                if cash_net > 0 and outflows and (sum(outflows) > sum(inflows)):
                    flags.append(
                        DeterministicLedgerFlag(
                            rule_id="LEDGER_DIRECTION_SUSPECT",
                            severity="WARNING",
                            chapter=chapter,
                            ledger_key=cash_key,
                            delta=cash_net,
                            reason=cash_reasons,
                            message=(
                                f"第 {chapter} 章登记现金净增 {cash_key}({cash_net:+g})，"
                                f"但正文提取到明确支出合计 {sum(outflows):g} 大于明确收入合计 {sum(inflows):g}，疑似方向倒挂"
                            ),
                            evidence_snippets=tuple(cash_evidence[:5]),
                        )
                    )
                elif cash_net >= REJECTED_CASH_MIN_POSITIVE_DELTA and rejected_cash_evidence and not inflows:
                    flags.append(
                        DeterministicLedgerFlag(
                            rule_id="LEDGER_DIRECTION_SUSPECT",
                            severity="WARNING",
                            chapter=chapter,
                            ledger_key=cash_key,
                            delta=cash_net,
                            reason=cash_reasons,
                            message=(
                                f"第 {chapter} 章登记大额现金入账 {cash_key}({cash_net:+g})，"
                                "但正文涉款语句出现拒收/退回表述且无明确收款金额，疑似误记"
                            ),
                            evidence_snippets=tuple(rejected_cash_evidence[:4]),
                        )
                    )

    # 3. Follower checks
    if follower_muts:
        f_key = follower_muts[0]["ledger_key"]
        f_net = sum(float(m["delta"]) for m in follower_muts)
        f_max_abs = max(abs(float(m["delta"])) for m in follower_muts)
        f_reasons = "；".join(m["reason"] for m in follower_muts if m["reason"])
        if (f_max_abs >= FOLLOWER_EVENT_MIN_ABS_DELTA or abs(f_net) >= FOLLOWER_EVENT_MIN_ABS_DELTA) and not follower_evidence:
            flags.append(
                DeterministicLedgerFlag(
                    rule_id="LEDGER_FOLLOWER_EVENT_ABSENT",
                    severity="CRITICAL",
                    chapter=chapter,
                    ledger_key=f_key,
                    delta=f_net,
                    reason=f_reasons,
                    message=(
                        f"第 {chapter} 章登记粉丝/流量变动 {f_key}({f_net:+g})，"
                        "但正文未出现任何直播、短视频、切片、热搜、通报或账号传播描写（疑似粉丝空账）"
                    ),
                )
            )

    # 4. Debt reduction checks (delta < 0)
    if debt_muts:
        d_key = debt_muts[0]["ledger_key"]
        d_net = sum(float(m["delta"]) for m in debt_muts)
        has_neg_debt = any(float(m["delta"]) < 0 for m in debt_muts)
        d_reasons = "；".join(m["reason"] for m in debt_muts if m["reason"])
        if has_neg_debt and not debt_evidence:
            flags.append(
                DeterministicLedgerFlag(
                    rule_id="LEDGER_DEBT_EVENT_ABSENT",
                    severity="CRITICAL",
                    chapter=chapter,
                    ledger_key=d_key,
                    delta=d_net,
                    reason=d_reasons,
                    message=(
                        f"第 {chapter} 章登记阴债扣减 {d_key}({d_net:+g})，"
                        "但正文未出现任何阴债核销、腕印淡去或卦簿消债描写（疑似空消阴债）"
                    ),
                )
            )

    evidence_map: Dict[str, Tuple[str, ...]] = {
        "cash": tuple(cash_evidence[:8]),
        "followers": tuple(follower_evidence[:8]),
        "yin_debt": tuple(debt_evidence[:8]),
    }

    passed = not any(f.severity == "CRITICAL" for f in flags)
    return LedgerAuditResult(
        chapter=chapter,
        passed=passed,
        ledger_mutations=mutations,
        flags=tuple(flags),
        evidence_sentences=evidence_map,
        sanitized_character_names=resolved_names,
    )


def extract_chapter_ledger_manifest(
    scenes_or_inputs: Sequence[SceneOutline | Mapping[str, Any] | ChapterLedgerAuditInput],
    chapter_texts: Optional[Mapping[int, str]] = None,
    *,
    character_names: Optional[Sequence[str] | Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build structured per-chapter ledger manifest + deterministic audit summary for volume/repair checks."""
    if isinstance(scenes_or_inputs, (str, bytes)) or not isinstance(scenes_or_inputs, Sequence):
        raise TypeError("scenes_or_inputs must be a sequence of SceneOutline, Mapping, or ChapterLedgerAuditInput")

    chapter_entries: List[Dict[str, Any]] = []
    all_critical: List[Dict[str, Any]] = []
    all_warnings: List[Dict[str, Any]] = []
    chapters_with_mutations = 0

    for item in scenes_or_inputs:
        ch, title, loc_time, events, _muts = _extract_scene_fields(item)
        if isinstance(item, ChapterLedgerAuditInput):
            text = item.text
        else:
            if chapter_texts is None:
                raise ValueError(
                    f"chapter_texts mapping is required when passing {type(item).__name__} (Chapter {ch})"
                )
            if ch not in chapter_texts:
                raise KeyError(f"Missing chapter text for Chapter {ch} in chapter_texts")
            text = chapter_texts[ch]

        res = run_deterministic_ledger_check(item, text, character_names=character_names)
        if res.ledger_mutations:
            chapters_with_mutations += 1

        entry = res.to_dict()
        entry["title"] = title
        entry["location_time"] = loc_time
        entry["events"] = list(events)
        chapter_entries.append(entry)

        for flag in res.critical_flags:
            all_critical.append(flag.to_dict())
        for flag in res.warning_flags:
            all_warnings.append(flag.to_dict())

    chapter_entries.sort(key=lambda e: int(e["chapter"]))
    return {
        "chapter_count": len(chapter_entries),
        "chapters_with_mutations": chapters_with_mutations,
        "passed": len(all_critical) == 0,
        "critical_count": len(all_critical),
        "warning_count": len(all_warnings),
        "critical_flags": all_critical,
        "warning_flags": all_warnings,
        "chapters": chapter_entries,
    }


__all__ = [
    "CASH_EVENT_MIN_ABS_DELTA",
    "ChapterLedgerAuditInput",
    "DELAYED_CASH_MIN_POSITIVE_DELTA",
    "DeterministicLedgerFlag",
    "FOLLOWER_EVENT_MIN_ABS_DELTA",
    "LedgerAuditResult",
    "REJECTED_CASH_MIN_POSITIVE_DELTA",
    "extract_chapter_ledger_manifest",
    "mask_character_names",
    "run_deterministic_ledger_check",
]
