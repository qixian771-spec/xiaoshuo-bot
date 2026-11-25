from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional, Tuple

from .models import SceneOutline


DEFAULT_PREV_TAIL_PARAS = 5
DEFAULT_CURR_HEAD_PARAS = 6
DEFAULT_CURR_TAIL_PARAS = 3

# Time-of-day regexes excluding retrospective ("昨晚") and prospective ("明早") references
_RETROSPECTIVE_NIGHT_RE = re.compile(r"(?:昨晚|昨夜|前晚|前一晚|昨儿夜里|昨儿晚上|那晚|当晚)")
_PROSPECTIVE_MORNING_RE = re.compile(r"(?:明早|明天早上|明天一早|明儿一早|明儿早|明日一早|明晨)")

_NIGHT_TIME_RE = re.compile(
    r"子时|深夜|午夜|半夜|后半夜|入夜|夜色刚沉|夜色正浓|夜里|夜晚|秋夜|冬夜|夏夜|春夜|"
    r"灯串刚亮|夜市[^，。！？\n]{0,6}灯|路灯下|黄灯泡|十一点|十点|九点(?:十|二|三|四|五)|十二点|凌晨"
)
_MORNING_TIME_RE = re.compile(
    r"次日清晨|次日早|第二天清晨|第二天一早|清晨|早晨|早市|晨光|晨雾|清早|天刚亮|黎明|朝阳|"
    r"早上[五六七八九]点|上午|六点刚过|清晨六点|清晨七点"
)
_AFTERNOON_TIME_RE = re.compile(
    r"正午|中午|晌午|午后|下午[一二三四五12345]点|当日下午|烈日当头"
)

_NEXT_DAY_MORNING_JUMP_RE = re.compile(
    r"次日清晨|次日早|第二天清晨|第二天一早|早市|晨光|清晨[五六七八]点|天刚亮|早上[六七八]点"
)

# Hook collision: concrete object/identifier tokens + opposing transfer direction hints
_SPECIAL_ENTITY_RE = re.compile(
    r"(?:[一二三四五六七八九十零两\d]+号[船车门仓巷铺箱柜楼]|[一二三四五六七八九十\d]+层|"
    r"七号船|渡江矿运|古玩仓|西墙|后门|后备箱|尾门|黑轿车|黑色轿车|面包车|货运斜坡|"
    r"铁箱|木箱|铁皮|钢印|铜牌|封条|档案袋|旧照片|账本|假账|血衣|工装|过磅单|旧卦簿|镇纸尺|螺丝刀)"
)

_DIRECTION_LOAD_OUT_RE = re.compile(r"往里塞|塞进|装上车|搬上车|抬上车|装车|拉走|运走")
_DIRECTION_UNLOAD_IN_RE = re.compile(r"抬下来|抬下|搬下来|搬下|卸下|送进|搬进|抬进|运进")

_STOPWORDS = frozenset(
    {
        "一个", "一只", "一条", "一张", "一把", "一双", "一阵", "一声", "一道", "一眼", "一下", "一点",
        "什么", "怎么", "这个", "那个", "这里", "那里", "这边", "那边", "自己", "他们", "她们", "我们",
        "你们", "已经", "突然", "忽然", "立刻", "随即", "没有", "不是", "就是", "还是", "但是", "可是",
        "因为", "所以", "如果", "虽然", "时候", "地方", "东西", "声音", "眼神", "目光", "脸色", "手里",
        "手上", "身上", "脚下", "前面", "后面", "旁边", "里边", "外边", "里面", "外面", "上面", "下面",
        "手机", "屏幕", "灯光", "夜市", "青布", "男人", "女人", "老头", "摊主", "众人", "围观", "人群",
        "开口", "抬头", "低头", "转身", "回头", "说道", "问道", "笑道", "冷笑", "压低", "递到", "递给",
        "看清", "看见", "看到", "听见", "听到", "走出", "走进", "站起", "蹲在", "坐在",
        "许青川", "陈阿强", "宋海潮", "钱万顺", "钱老板", "阿强", "川哥", "老许", "宋队",
    }
)

# Urgent hook categories: (label, trigger regex, resolution/acknowledgment regex)
_URGENT_HOOK_RULES: Tuple[Tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "weapon_or_assault",
        re.compile(
            r"螺丝刀|磨尖|凶器|铁棍|匕首|砍刀|扑向|扑来|砸向|砍来|刺来|捅来|"
            r"摸向[^，。！？\n]{0,8}(?:刀|棍|器)|亮(?:出)?凶器|一触即发"
        ),
        re.compile(
            r"砸|躲|扣住|踢飞|脱手|倒地|按住|掀翻|摔|拦|挡|尺|血|制服|抓|扑|扭打|"
            r"螺丝刀|铁棍|刀|凶器|手腕|腕骨|胳膊|夺下"
        ),
    ),
    (
        "stall_raid_or_seal",
        re.compile(
            r"贴封条|封条|掀翻(?:摊|桌|青布)|掀桌|撕(?:裂|碎|破)[^，。！？\n]{0,6}青布|"
            r"假管理办|砸摊|泼脏水|剪(?:断)?灯线"
        ),
        re.compile(
            r"封条|管理办|撕|掀|砸|泼|剪|灯线|青布[^，。！？\n]{0,8}(?:破|裂|脏|换|补|扯|踩)|"
            r"巡捕|报警|收拾|善后|拉扯|冲进|地痞|闹事"
        ),
    ),
    (
        "vehicle_ambush",
        re.compile(
            r"刺耳(?:急刹|刹车)|急刹|横着刹死|远光灯[^，。！？\n]{0,10}打(?:在|上)|"
            r"无牌黑车|急促(?:的)?电动车|电动车冲|面包车堵|车门弹开"
        ),
        re.compile(
            r"黑车|车门|远光灯|车灯|刹车|轮胎|巷口|电动车|面包车|撞|扑向|掀翻|躲|拦|逃|车牌|上车|下车"
        ),
    ),
    (
        "imminent_countdown",
        re.compile(
            r"(?:明晚|明天|今晚|今夜|明早)[^，。！？\n]{0,10}(?:烧|搬空|动手|血洗|封口|毁尸|灭迹|砸摊|收网)|"
            r"西墙[^，。！？\n]{0,10}(?:搬空|烧|清仓)|烧墙|倒计时|只剩(?:十分钟|一刻钟|半小时)"
        ),
        re.compile(
            r"西墙|古玩仓|仓库|布控|盯梢|蹲守|戒备|通知|宋队|宋海潮|巡捕|连夜|提防|安排|盯着|守着|"
            r"烧|搬空|收网|倒计时|防备|后巷|接头"
        ),
    ),
)


@dataclass(frozen=True)
class AdjacentChapterSlice:
    """Compact boundary slice of two consecutive chapters (N-1 tail + N head + N tail + outline anchors)."""

    prev_chapter: int
    next_chapter: int
    prev_tail: str
    curr_head: str
    curr_tail: str
    prev_location_time: str = ""
    prev_location_id: str = ""
    prev_active_characters: Tuple[str, ...] = ()
    prev_active_assets: Tuple[str, ...] = ()
    prev_cliffhanger_hook: str = ""
    prev_stop_condition: str = ""
    curr_location_time: str = ""
    curr_location_id: str = ""
    curr_calendar_days_elapsed: Optional[int] = None
    curr_active_characters: Tuple[str, ...] = ()
    curr_active_assets: Tuple[str, ...] = ()
    curr_cliffhanger_hook: str = ""
    prev_tail_paragraphs: Tuple[str, ...] = ()
    curr_head_paragraphs: Tuple[str, ...] = ()
    curr_tail_paragraphs: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        for key in (
            "prev_active_characters",
            "prev_active_assets",
            "curr_active_characters",
            "curr_active_assets",
            "prev_tail_paragraphs",
            "curr_head_paragraphs",
            "curr_tail_paragraphs",
        ):
            data[key] = list(data[key])
        return data

    def format_for_judge(self) -> str:
        """Render a compact structured boundary view (~1,800 chars) for strong-model continuity review."""
        days_str = (
            str(self.curr_calendar_days_elapsed)
            if self.curr_calendar_days_elapsed is not None
            else "未标注"
        )
        return (
            f"=== 相邻章边界切片：第 {self.prev_chapter} 章 -> 第 {self.next_chapter} 章 ===\n"
            f"[第 {self.prev_chapter} 章纲锚点]\n"
            f"- location_time: {self.prev_location_time or '未标注'} | location_id: {self.prev_location_id or '未标注'}\n"
            f"- active_characters: {', '.join(self.prev_active_characters) or '无'} | active_assets: {', '.join(self.prev_active_assets) or '无'}\n"
            f"- cliffhanger_hook: {self.prev_cliffhanger_hook or '未标注'}\n"
            f"- stop_condition: {self.prev_stop_condition or '未标注'}\n"
            f"[第 {self.prev_chapter} 章末尾原文]\n{self.prev_tail}\n\n"
            f"[第 {self.next_chapter} 章纲锚点]\n"
            f"- location_time: {self.curr_location_time or '未标注'} | location_id: {self.curr_location_id or '未标注'} | calendar_days_elapsed: {days_str}\n"
            f"- active_characters: {', '.join(self.curr_active_characters) or '无'} | active_assets: {', '.join(self.curr_active_assets) or '无'}\n"
            f"- cliffhanger_hook: {self.curr_cliffhanger_hook or '未标注'}\n"
            f"[第 {self.next_chapter} 章开头原文]\n{self.curr_head}\n\n"
            f"[第 {self.next_chapter} 章末尾原文（用于核查相邻章尾钩子撞车）]\n{self.curr_tail}"
        )


@dataclass(frozen=True)
class ContinuityIssue:
    """Deterministic continuity anomaly or strong-model escalation warning."""

    rule_id: str  # CONT_DET_TIME_CONFLICT | CONT_DET_HOOK_COLLISION | CONT_DET_URGENT_UNANSWERED
    dimension: str  # location | timeline | props | urgent_hook | hook_collision
    severity: str  # CRITICAL | WARNING
    prev_chapter: int
    next_chapter: int
    evidence: str
    repair_hint: str
    matched_terms: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["matched_terms"] = list(self.matched_terms)
        return data


@dataclass(frozen=True)
class ContinuityAuditResult:
    """Deterministic continuity pre-check result for one adjacent chapter pair."""

    prev_chapter: int
    next_chapter: int
    passed: bool
    needs_judge_review: bool
    issues: Tuple[ContinuityIssue, ...] = ()
    slice_summary: Dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.slice_summary is None:
            object.__setattr__(self, "slice_summary", {})

    @property
    def critical_issues(self) -> List[ContinuityIssue]:
        return [i for i in self.issues if i.severity == "CRITICAL"]

    @property
    def warning_issues(self) -> List[ContinuityIssue]:
        return [i for i in self.issues if i.severity == "WARNING"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prev_chapter": self.prev_chapter,
            "next_chapter": self.next_chapter,
            "passed": self.passed,
            "needs_judge_review": self.needs_judge_review,
            "critical_count": len(self.critical_issues),
            "warning_count": len(self.warning_issues),
            "issues": [i.to_dict() for i in self.issues],
            "slice_summary": dict(self.slice_summary),
        }


def _split_paragraphs(text: str) -> List[str]:
    if not isinstance(text, str):
        raise TypeError(f"chapter text must be str, got {type(text).__name__}")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def format_boundary_excerpt(
    text: str,
    *,
    side: str,
    max_paragraphs: int = 4,
    min_chars: int = 400,
) -> str:
    """Extract at least max_paragraphs (expanding if shorter than min_chars) from start or end of chapter."""
    if side not in ("head", "tail"):
        raise ValueError(f"side must be 'head' or 'tail', got {side!r}")
    if isinstance(max_paragraphs, bool) or not isinstance(max_paragraphs, int) or max_paragraphs < 1:
        raise ValueError(f"max_paragraphs must be int >= 1, got {max_paragraphs!r}")
    paras = _split_paragraphs(text)
    if not paras:
        return ""

    if side == "head":
        selected = paras[:max_paragraphs]
        idx = max_paragraphs
        while sum(len(p) for p in selected) < min_chars and idx < len(paras):
            selected.append(paras[idx])
            idx += 1
        return "\n\n".join(selected)

    # side == "tail"
    count = min(len(paras), max_paragraphs)
    selected = paras[-count:]
    while sum(len(p) for p in selected) < min_chars and count < len(paras):
        count += 1
        selected = paras[-count:]
    return "\n\n".join(selected)


def _scene_meta(scene: Optional[SceneOutline | Mapping[str, Any]]) -> Dict[str, Any]:
    if scene is None:
        return {}
    if isinstance(scene, SceneOutline):
        return {
            "location_time": str(scene.location_time or "").strip(),
            "location_id": str(scene.location_id or "").strip(),
            "active_characters": tuple(str(x) for x in (scene.active_characters or ())),
            "active_assets": tuple(str(x) for x in (scene.active_assets or ())),
            "cliffhanger_hook": str(scene.cliffhanger_hook or "").strip(),
            "stop_condition": str(scene.stop_condition or "").strip(),
            "calendar_days_elapsed": int(scene.calendar_days_elapsed),
        }
    if isinstance(scene, Mapping):
        raw_days = scene.get("calendar_days_elapsed")
        days_val: Optional[int] = None
        if raw_days is not None and not isinstance(raw_days, bool) and isinstance(raw_days, int):
            days_val = int(raw_days)
        raw_chars = scene.get("active_characters") or ()
        raw_assets = scene.get("active_assets") or ()
        return {
            "location_time": str(scene.get("location_time") or "").strip(),
            "location_id": str(scene.get("location_id") or "").strip(),
            "active_characters": tuple(str(x) for x in raw_chars) if isinstance(raw_chars, Sequence) and not isinstance(raw_chars, (str, bytes)) else (),
            "active_assets": tuple(str(x) for x in raw_assets) if isinstance(raw_assets, Sequence) and not isinstance(raw_assets, (str, bytes)) else (),
            "cliffhanger_hook": str(scene.get("cliffhanger_hook") or "").strip(),
            "stop_condition": str(scene.get("stop_condition") or "").strip(),
            "calendar_days_elapsed": days_val,
        }
    raise TypeError(f"Unsupported scene metadata type: {type(scene).__name__}")


def extract_adjacent_slice(
    *,
    prev_chapter: int,
    prev_text: str,
    next_chapter: int,
    next_text: str,
    prev_scene: Optional[SceneOutline | Mapping[str, Any]] = None,
    next_scene: Optional[SceneOutline | Mapping[str, Any]] = None,
    prev_tail_paras: int = DEFAULT_PREV_TAIL_PARAS,
    curr_head_paras: int = DEFAULT_CURR_HEAD_PARAS,
    curr_tail_paras: int = DEFAULT_CURR_TAIL_PARAS,
) -> AdjacentChapterSlice:
    """Extract standardized boundary slice (N-1 tail 5 paras + N head 6 paras + N tail 3 paras + outline anchors)."""
    if isinstance(prev_chapter, bool) or not isinstance(prev_chapter, int) or prev_chapter < 1:
        raise ValueError(f"prev_chapter must be int >= 1, got {prev_chapter!r}")
    if isinstance(next_chapter, bool) or not isinstance(next_chapter, int) or next_chapter <= prev_chapter:
        raise ValueError(
            f"next_chapter ({next_chapter!r}) must be int > prev_chapter ({prev_chapter!r})"
        )
    for name, val in (
        ("prev_tail_paras", prev_tail_paras),
        ("curr_head_paras", curr_head_paras),
        ("curr_tail_paras", curr_tail_paras),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{name} must be int >= 1, got {val!r}")

    prev_paras = _split_paragraphs(prev_text)
    next_paras = _split_paragraphs(next_text)
    if not prev_paras:
        raise ValueError(f"Chapter {prev_chapter} text must not be empty")
    if not next_paras:
        raise ValueError(f"Chapter {next_chapter} text must not be empty")

    p_tail = tuple(prev_paras[-prev_tail_paras:])
    c_head = tuple(next_paras[:curr_head_paras])
    c_tail = tuple(next_paras[-curr_tail_paras:])

    pm = _scene_meta(prev_scene)
    nm = _scene_meta(next_scene)

    return AdjacentChapterSlice(
        prev_chapter=prev_chapter,
        next_chapter=next_chapter,
        prev_tail="\n\n".join(p_tail),
        curr_head="\n\n".join(c_head),
        curr_tail="\n\n".join(c_tail),
        prev_location_time=pm.get("location_time", ""),
        prev_location_id=pm.get("location_id", ""),
        prev_active_characters=pm.get("active_characters", ()),
        prev_active_assets=pm.get("active_assets", ()),
        prev_cliffhanger_hook=pm.get("cliffhanger_hook", ""),
        prev_stop_condition=pm.get("stop_condition", ""),
        curr_location_time=nm.get("location_time", ""),
        curr_location_id=nm.get("location_id", ""),
        curr_calendar_days_elapsed=nm.get("calendar_days_elapsed"),
        curr_active_characters=nm.get("active_characters", ()),
        curr_active_assets=nm.get("active_assets", ()),
        curr_cliffhanger_hook=nm.get("cliffhanger_hook", ""),
        prev_tail_paragraphs=p_tail,
        curr_head_paragraphs=c_head,
        curr_tail_paragraphs=c_tail,
    )


def _detect_time_buckets(text: str) -> Tuple[set[str], Dict[str, List[str]]]:
    """Identify present-scene time-of-day buckets while stripping retrospective/prospective time mentions."""
    cleaned = _RETROSPECTIVE_NIGHT_RE.sub("□", text)
    cleaned = _PROSPECTIVE_MORNING_RE.sub("□", cleaned)

    buckets: set[str] = set()
    matches: Dict[str, List[str]] = {"night": [], "morning": [], "afternoon": []}

    for m in _NIGHT_TIME_RE.finditer(cleaned):
        buckets.add("night")
        matches["night"].append(m.group(0))
    for m in _MORNING_TIME_RE.finditer(cleaned):
        buckets.add("morning")
        matches["morning"].append(m.group(0))
    for m in _AFTERNOON_TIME_RE.finditer(cleaned):
        buckets.add("afternoon")
        matches["afternoon"].append(m.group(0))
    return buckets, matches


def _extract_rare_entities(text: str) -> set[str]:
    """Extract salient entity tokens (numbered items, props, named locations, and non-stopword 2-3 char nouns)."""
    entities: set[str] = set()
    for m in _SPECIAL_ENTITY_RE.finditer(text):
        tok = m.group(0)
        if tok not in _STOPWORDS:
            entities.add(tok)

    # Also capture quoted proper terms such as ‘七号船’ / “七号船”
    for m in re.finditer(r"[“‘「『]([\u4e00-\u9fa5\d]{2,8})[”’」』]", text):
        tok = m.group(1)
        if tok not in _STOPWORDS:
            entities.add(tok)

    return entities


def _check_time_conflict(slc: AdjacentChapterSlice) -> List[ContinuityIssue]:
    issues: List[ContinuityIssue] = []
    curr_first3 = "\n".join(slc.curr_head_paragraphs[:3]) if slc.curr_head_paragraphs else slc.curr_head
    head_buckets, head_matches = _detect_time_buckets(curr_first3)

    # 1A. Intra-chapter outline location_time vs opening 3 paragraphs direct contradiction
    if slc.curr_location_time:
        ol_buckets, ol_matches = _detect_time_buckets(slc.curr_location_time)
        if len(ol_buckets) == 1 and len(head_buckets) == 1:
            ol_b = next(iter(ol_buckets))
            hd_b = next(iter(head_buckets))
            opposite_pair = (ol_b == "morning" and hd_b == "night") or (ol_b == "night" and hd_b == "morning")
            if opposite_pair:
                ol_terms = ol_matches[ol_b][:3]
                hd_terms = head_matches[hd_b][:3]
                issues.append(
                    ContinuityIssue(
                        rule_id="CONT_DET_TIME_CONFLICT",
                        dimension="timeline",
                        severity="CRITICAL",
                        prev_chapter=slc.prev_chapter,
                        next_chapter=slc.next_chapter,
                        evidence=(
                            f"第 {slc.next_chapter} 章纲 location_time='{slc.curr_location_time}' 指向 {ol_b}({ol_terms})，"
                            f"但正文前 3 段直接描写 {hd_b}({hd_terms})，章内时段自相矛盾"
                        ),
                        repair_hint=(
                            f"统一第 {slc.next_chapter} 章纲 location_time 与开篇 3 段时段描写，"
                            f"确保与第 {slc.prev_chapter} 章末尾时间线连续"
                        ),
                        matched_terms=tuple(ol_terms + hd_terms),
                    )
                )

    # 1B. Cross-chapter calendar_days_elapsed == 0 jumping from night scene to next morning/early market
    if slc.curr_calendar_days_elapsed == 0:
        prev_ctx = f"{slc.prev_location_time}\n" + "\n".join(slc.prev_tail_paragraphs[-3:])
        prev_buckets, prev_matches = _detect_time_buckets(prev_ctx)
        jump_hits = _NEXT_DAY_MORNING_JUMP_RE.findall(f"{slc.curr_location_time}\n{curr_first3}")
        if "night" in prev_buckets and jump_hits and "night" not in head_buckets:
            issues.append(
                ContinuityIssue(
                    rule_id="CONT_DET_TIME_CONFLICT",
                    dimension="timeline",
                    severity="CRITICAL",
                    prev_chapter=slc.prev_chapter,
                    next_chapter=slc.next_chapter,
                    evidence=(
                        f"第 {slc.prev_chapter} 章处于夜间时段({prev_matches['night'][:3]}) 且第 {slc.next_chapter} 章 "
                        f"calendar_days_elapsed=0，但第 {slc.next_chapter} 章开篇/大纲直接跳至次日清晨/早市({jump_hits[:3]})"
                    ),
                    repair_hint=(
                        f"若紧承第 {slc.prev_chapter} 章当夜冲突，删除次日清晨/早市描写；"
                        f"若确实跨越到次日清晨，须同步调整 calendar_days_elapsed>=1 并交代当夜钩子结果"
                    ),
                    matched_terms=tuple(prev_matches["night"][:3] + jump_hits[:3]),
                )
            )

    return issues


def _check_hook_collision(slc: AdjacentChapterSlice) -> List[ContinuityIssue]:
    prev_end_text = "\n".join(slc.prev_tail_paragraphs[-3:])
    if slc.prev_cliffhanger_hook:
        prev_end_text = f"{prev_end_text}\n{slc.prev_cliffhanger_hook}"

    curr_end_text = "\n".join(slc.curr_tail_paragraphs[-3:])
    if slc.curr_cliffhanger_hook:
        curr_end_text = f"{curr_end_text}\n{slc.curr_cliffhanger_hook}"

    prev_entities = _extract_rare_entities(prev_end_text)
    curr_entities = _extract_rare_entities(curr_end_text)
    overlap = sorted(prev_entities & curr_entities)

    has_numbered_overlap = any(re.search(r"[一二三四五六七八九十零两\d]+号", tok) for tok in overlap)
    prev_loads_out = bool(_DIRECTION_LOAD_OUT_RE.search(prev_end_text))
    curr_unloads_in = bool(_DIRECTION_UNLOAD_IN_RE.search(curr_end_text))
    prev_unloads_in = bool(_DIRECTION_UNLOAD_IN_RE.search(prev_end_text))
    curr_loads_out = bool(_DIRECTION_LOAD_OUT_RE.search(curr_end_text))
    opposing_direction = (prev_loads_out and curr_unloads_in) or (prev_unloads_in and curr_loads_out)

    triggered = (
        (has_numbered_overlap and len(overlap) >= 2)
        or len(overlap) >= 4
        or (opposing_direction and len(overlap) >= 2)
    )
    if not triggered:
        return []

    dir_note = "，且两章结尾动作方向相反（疑似装车 vs 卸车吃书）" if opposing_direction else ""
    return [
        ContinuityIssue(
            rule_id="CONT_DET_HOOK_COLLISION",
            dimension="hook_collision",
            severity="WARNING",
            prev_chapter=slc.prev_chapter,
            next_chapter=slc.next_chapter,
            evidence=(
                f"第 {slc.prev_chapter} 章尾与第 {slc.next_chapter} 章尾高度重叠关键物证/实体词 "
                f"{overlap}{dir_note}，疑似连续两章钩子撞车或重复首次揭晓"
            ),
            repair_hint=(
                f"请强模型重点复核第 {slc.prev_chapter} 与第 {slc.next_chapter} 章结尾："
                "保留唯一压轴揭晓，改写前章或后章结尾钩子以消除重复与方向矛盾"
            ),
            matched_terms=tuple(overlap),
        )
    ]


def _check_urgent_hook_unanswered(slc: AdjacentChapterSlice) -> List[ContinuityIssue]:
    prev_end_text = "\n".join(slc.prev_tail_paragraphs[-3:])
    if slc.prev_cliffhanger_hook:
        prev_end_text = f"{prev_end_text}\n{slc.prev_cliffhanger_hook}"
    curr_first5 = "\n".join(slc.curr_head_paragraphs[:5]) if slc.curr_head_paragraphs else slc.curr_head

    issues: List[ContinuityIssue] = []
    for label, trigger_re, resolve_re in _URGENT_HOOK_RULES:
        m = trigger_re.search(prev_end_text)
        if not m:
            continue
        if resolve_re.search(curr_first5):
            continue
        issues.append(
            ContinuityIssue(
                rule_id="CONT_DET_URGENT_UNANSWERED",
                dimension="urgent_hook",
                severity="WARNING",
                prev_chapter=slc.prev_chapter,
                next_chapter=slc.next_chapter,
                evidence=(
                    f"第 {slc.prev_chapter} 章尾存在即时危机/倒计时钩子（{label}: '{m.group(0)}'），"
                    f"但第 {slc.next_chapter} 章前 5 段未检测到任何直接承接或处置交代词"
                ),
                repair_hint=(
                    f"在第 {slc.next_chapter} 章开篇 1~3 段正面承接或明确交代第 {slc.prev_chapter} 章尾"
                    f"「{m.group(0)}」的后续结果，严禁无视吞钩"
                ),
                matched_terms=(m.group(0),),
            )
        )
    return issues


def run_deterministic_continuity_check(
    adjacent_slice: Optional[AdjacentChapterSlice] = None,
    *,
    prev_chapter: Optional[int] = None,
    prev_text: Optional[str] = None,
    next_chapter: Optional[int] = None,
    next_text: Optional[str] = None,
    prev_scene: Optional[SceneOutline | Mapping[str, Any]] = None,
    next_scene: Optional[SceneOutline | Mapping[str, Any]] = None,
) -> ContinuityAuditResult:
    """Run 0-token deterministic continuity pre-checks on an adjacent chapter boundary slice."""
    if adjacent_slice is None:
        if prev_chapter is None or prev_text is None or next_chapter is None or next_text is None:
            raise ValueError(
                "Either adjacent_slice or (prev_chapter, prev_text, next_chapter, next_text) must be provided"
            )
        slc = extract_adjacent_slice(
            prev_chapter=prev_chapter,
            prev_text=prev_text,
            next_chapter=next_chapter,
            next_text=next_text,
            prev_scene=prev_scene,
            next_scene=next_scene,
        )
    else:
        if not isinstance(adjacent_slice, AdjacentChapterSlice):
            raise TypeError(
                f"adjacent_slice must be AdjacentChapterSlice, got {type(adjacent_slice).__name__}"
            )
        slc = adjacent_slice

    issues: List[ContinuityIssue] = []
    issues.extend(_check_time_conflict(slc))
    issues.extend(_check_hook_collision(slc))
    issues.extend(_check_urgent_hook_unanswered(slc))

    passed = not any(i.severity == "CRITICAL" for i in issues)
    needs_judge = len(issues) > 0
    return ContinuityAuditResult(
        prev_chapter=slc.prev_chapter,
        next_chapter=slc.next_chapter,
        passed=passed,
        needs_judge_review=needs_judge,
        issues=tuple(issues),
        slice_summary={
            "prev_tail_chars": len(re.sub(r"\s+", "", slc.prev_tail)),
            "curr_head_chars": len(re.sub(r"\s+", "", slc.curr_head)),
            "curr_tail_chars": len(re.sub(r"\s+", "", slc.curr_tail)),
            "prev_location_time": slc.prev_location_time,
            "curr_location_time": slc.curr_location_time,
            "curr_calendar_days_elapsed": slc.curr_calendar_days_elapsed,
        },
    )


__all__ = [
    "AdjacentChapterSlice",
    "ContinuityAuditResult",
    "ContinuityIssue",
    "DEFAULT_CURR_HEAD_PARAS",
    "DEFAULT_CURR_TAIL_PARAS",
    "DEFAULT_PREV_TAIL_PARAS",
    "extract_adjacent_slice",
    "format_boundary_excerpt",
    "run_deterministic_continuity_check",
]
