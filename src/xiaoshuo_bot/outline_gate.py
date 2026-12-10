"""Pre-writing volume outline anti-repetition gate (deterministic + optional strong-judge arc precheck).

Prevents structural repetition such as Vol 1's "5-round isomorphic stall-front arrest loop",
"repeated micro-forensic debunking loop", "supporting partner reduced to pure errand/lookout tool",
and "cross-volume routine cloning" BEFORE any prose tokens are spent.

Severity & exit-code contract:
- P0 / P1 findings are BLOCKING -> verdict = "FAIL" (CLI exit code 2, engine & planner hard-block).
- P2 findings are WARNING only -> verdict = "PASS" (CLI exit code 0) when 0 P0 and 0 P1 exist.
- Optional strong-model arc precheck strictly enforces cross-family isolation (judge_model != writer_model
  family) and permanently blocks ``wb/hy4std`` (plus other forbidden WorkBuddy models).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .blueprint import BookBlueprint, VolumeSpec
from .judge import (
    OutlineArcJudgeResult,
    PairwiseJudge,
    _check_same_or_same_family_models,
)
from .llm.base import LLMConfigurationError
from .llm.workbuddy_policy import (
    find_forbidden_model_reason,
    validate_workbuddy_model_allowed,
)
from .models import CharacterAnchor, NovelProject, SHANGHAI_TZ, SceneOutline


OUTLINE_GATE_SEVERITIES = frozenset({"P0", "P1", "P2"})
BLOCKING_OUTLINE_SEVERITIES = frozenset({"P0", "P1"})

OUTLINE_GATE_STATE_APPROVED: str = "APPROVED_PASSED"
OUTLINE_GATE_STATE_BLOCKED: str = "BLOCKED_NEEDS_REVISION"
OUTLINE_GATE_LOCKS_FILENAME: str = "outline_gate_locks.json"

DEFAULT_CONSECUTIVE_SIMILARITY_THRESHOLD: float = 0.62
DEFAULT_CONSECUTIVE_P1_AVG_THRESHOLD: float = 0.68
DEFAULT_CONSECUTIVE_P0_AVG_THRESHOLD: float = 0.78
DEFAULT_ADJACENT_PAIR_P1_THRESHOLD: float = 0.86
DEFAULT_ADJACENT_PAIR_P2_THRESHOLD: float = 0.76
DEFAULT_CONSECUTIVE_RUN_LENGTH: int = 3
DEFAULT_WINDOW_SIZE: int = 10
DEFAULT_INTRA_VOLUME_SIMILARITY_THRESHOLD: float = 0.62
DEFAULT_INTRA_PAIR_CLONE_THRESHOLD: float = 0.80
DEFAULT_CROSS_VOLUME_SIMILARITY_THRESHOLD: float = 0.72
DEFAULT_CROSS_VOLUME_SINGLE_P1_THRESHOLD: float = 0.78
DEFAULT_CROSS_VOLUME_DIST_THRESHOLD: float = 0.85

# Feature-dimension weights summing to 1.0
DIMENSION_WEIGHTS: Dict[str, float] = {
    "case_types": 0.28,
    "resolution_methods": 0.28,
    "face_slap_modes": 0.20,
    "key_props": 0.14,
    "partner_roles": 0.10,
}

# Strip author negative constraints ("严禁出现...", "彻底删除...", "正式停用...") so bans/retirements don't trigger false positives.
_NEGATIVE_META_CLAUSE_RE = re.compile(
    r"(?:严禁(?:出现|写|使用|提|混入|再写)|绝不(?:出现|写|收|提)|不得(?:出现|写|收)|"
    r"不要写|彻底删除|彻底消灭|删(?:除)?旧稿|"
    r"(?:正式)?(?:停用|告别|废弃|弃用|不再(?:使用|沿用|摆)))[^，。；！？）)\n]*"
)
_CHAPTER_NUM_PREFIX_RE = re.compile(r"第\s*[0-9零一二三四五六七八九十百千万]+\s*[章回节日]")
_CHINESE_RUN_RE = re.compile(r"[\u4e00-\u9fa5]{2,}")

# ---------------------------------------------------------------------------
# Five-dimension deterministic feature lexicons
# ---------------------------------------------------------------------------

_CASE_TYPE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "fugitive_stall_bust",
        re.compile(
            r"(?:通缉犯|在逃犯|在逃|通缉协查|通缉令|涉命案(?:通缉|在逃)|抢劫(?:通缉|在逃)?犯|"
            r"集资诈骗[^，。；！？\n]{0,12}(?:主犯|通缉|在逃)|诈骗杀人|假神医[^，。；！？\n]{0,12}带离)"
        ),
    ),
    (
        "counterfeit_book_scam",
        re.compile(
            r"(?:假卦簿|仿制蓝皮线装|线装假卦簿|假传人[^，。；！？\n]{0,14}(?:卦簿|假书|线装)|"
            r"拆(?:假书|假卦簿)|假书装订线|白色尼龙装订线)"
        ),
    ),
    (
        "scam_troll_debunk",
        re.compile(
            r"(?:假神医|香灰包|假药粉|网恋[^，。；！？\n]{0,10}(?:骗|女托儿|置顶)|"
            r"加盟合同|空壳担保|担保章|伪国学大师|伪大师|假大师|托儿[^，。；！？\n]{0,12}(?:挑衅|搅局|反咬|骗|叫骂|拆穿)|"
            r"短秤|磁控(?:转运珠|开关|暗扣)|假玉(?:印|器)|做旧铜件)"
        ),
    ),
    (
        "stall_harassment_raid",
        re.compile(
            r"(?:踢摊|砸摊|砸损[^，。；！？\n]{0,6}摊|掀桌|撬(?:歪)?(?:折叠)?木桌|剪(?:断)?(?:摊)?灯线|"
            r"剪电线|断电排挤|泼脏水|堵巷(?:硬抢|抢证)|强抢[^，。；！？\n]{0,8}帆布包|砸场|收保护费|限他[^，。；！？\n]{0,8}滚出)"
        ),
    ),
    (
        "framed_plant_accusation",
        re.compile(
            r"(?:栽赃|嫁祸|诬告|反咬|控告书|匿?名举报|血衣[^，。；！？\n]{0,8}假(?:黑)?账|"
            r"塞进[^，。；！？\n]{0,8}摊箱|摊箱(?:木板)?夹缝[^，。；！？\n]{0,12}铜牌)"
        ),
    ),
    (
        "warehouse_wharf_recon",
        re.compile(
            r"(?:夜探|暗查|盯梢|蹲守|敲(?:击)?(?:古玩仓)?西墙|空鼓声|旧码头(?:栈桥|趸船)?|"
            r"厢式货车[^，。；！？\n]{0,10}(?:装货|卸|搬)|后门(?:装卸|烧账|铁皮门)|破拆(?:西墙|夹层)|"
            r"北郊冷库|过磅单|废品收购站|端掉[^，。；！？\n]{0,8}黑仓)"
        ),
    ),
    (
        "precinct_procedure_clash",
        re.compile(
            r"(?:巡捕房[^，。；！？\n]{0,10}(?:办公室|值班室|技术室|笔录)|"
            r"断语(?:不入|一个字不进)笔录|程序(?:是底线|正义|冲突)|搜查令|"
            r"声纹图谱|笔迹(?:同源|比对)|补证清单|公证台)"
        ),
    ),
    (
        "folk_livelihood_case",
        re.compile(
            r"(?:寻子|失踪三年|二儿子|搬运老工|压价贩子|卖鱼丸|卖炒粉|外债借条|"
            r"供货行短秤|养老金|街坊难关|民间温情|租约|暖屋)"
        ),
    ),
    (
        "ally_arc_crisis",
        re.compile(
            r"(?:合伙人被撬|撬走[^，。；！？\n]{0,10}合伙人|赌气单干|拉入[^，。；！？\n]{0,6}黑名单|"
            r"私接[^，。；！？\n]{0,10}黑单|赔光(?:二手车)?定金|顶包入狱|"
            r"自营跑单队|自营车队|独立车队|车队排班表|重定[^，。；！？\n]{0,8}规矩)"
        ),
    ),
    (
        "protagonist_cost_setback",
        re.compile(
            r"(?:左臂挨(?:暗)?棍|挂彩|越界强算|腕印(?:乌黑)?灼裂|吐血|呕血|"
            r"被迫(?:停摊|歇业)|当晚歇业吃亏|吃小亏|抢烧走|烧毁[^，。；！？\n]{0,10}录音|"
            r"真砸毁[^，。；！？\n]{0,8}煤炉|禁口六时辰|重伤住院|反噬增债)"
        ),
    ),
    (
        "ritual_or_specialized_duel",
        re.compile(
            r"(?:拆字篇|蘸墨拆|拆(?:偏旁|善字|安善孝|字)|六爻|铜钱(?:起卦|连落)|"
            r"奇门(?:遁甲|九宫|生门)|观香(?:辨|烟路)|活人招魂|哑谜借刀|公证台(?:约战|对决|斗法))"
        ),
    ),
)

_RESOLUTION_METHOD_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "physiognomy_three_step",
        re.compile(
            r"(?:相面(?:篇|三步|观神|点破|断)|三步断语|三步相面|三步破局|三步锁|"
            r"三停(?:气色|五官|破绽)|山根|迁移宫|迁徙宫|财帛宫|子女宫|印堂|眉骨(?:断煞|横煞|旧疤|微整形)|"
            r"观气|开瞳三秒|隔屏微表情观气)"
        ),
    ),
    (
        "micro_forensic_detail_scan",
        re.compile(
            r"(?:袖口[^，。；！？\n]{0,8}(?:桐油灰|白粉|机油|工服|暗扣|折叠刀|收据)|"
            r"鞋底[^，。；！？\n]{0,8}(?:红砂|防滑底|白灰|地坪漆|缺页)|"
            r"鞋垫(?:底下|夹层)|"
            r"(?:虎口|食指|拇指)[^，。；！？\n]{0,10}(?:老茧|斜茧|撬锁茧|刻刀茧|数钞老茧|割出的)|"
            r"表扣(?:磨白)|表盘背面|铆钉走向|白色尼龙(?:装订)?线|竹帘纹|喷墨打印毛刺|"
            r"生猪血|麻绳(?:油污|黑机油)|机油味|内袋[^，。；！？\n]{0,8}(?:断线钳|备用机|副卡)|"
            r"发髻[^，。；！？\n]{0,8}(?:夹子|手机)|夹层[^，。；！？\n]{0,10}(?:断线钳|碎金镯|假身份证))"
        ),
    ),
    (
        "word_splitting_craft",
        re.compile(r"(?:拆字|蘸墨拆|拆偏旁|偏旁部首|手书善字|拆安善孝|伪＝亻＋为)"),
    ),
    (
        "divination_ritual_craft",
        re.compile(r"(?:六爻|三枚(?:旧)?铜钱|变爻|奇门(?:九宫|生门|方位)|观香|三柱清香|烟路)"),
    ),
    (
        "forensic_tech_or_video",
        re.compile(
            r"(?:监控时间戳|公共视频|调取[^，。；！？\n]{0,8}监控|声纹图谱|笔迹(?:比对|同源)|"
            r"基站时间戳|公证录屏|白板(?:对照|资金流|流水)|转账记录|卡口(?:录像|追踪)|高清特写拍下)"
        ),
    ),
    (
        "crowd_mobilization",
        re.compile(
            r"(?:街坊[^，。；！？\n]{0,8}(?:合围|人心|倒戈|力挺)|老摊主[^，。；！？\n]{0,10}(?:合围|开播|接好)|"
            r"围观(?:群众|直播间)[^，。；！？\n]{0,8}(?:倒戈|反转))"
        ),
    ),
    (
        "ally_independent_solve",
        re.compile(
            r"(?:独自识破|主导全场|让位(?:老郑|配角)|自主调度|凭(?:自营)?车队排班|"
            r"设五车口袋阵|凭三十年(?:老船工|旧渡口)眼力|听音辨暗底|叫破(?:当年)?同伙(?:码头)?诨名|"
            r"装怂演戏[^，。；！？\n]{0,8}套出|独立统筹|不等吩咐自主拉)"
        ),
    ),
    (
        "psychological_breakdown",
        re.compile(
            r"(?:心理击溃|直戳心病逼其改口|攻心(?:破防|反策反)|挑动两派[^，。；！？\n]{0,6}互咬|"
            r"震碎[^，。；！？\n]{0,6}心理防线|反设[^，。；！？\n]{0,6}心理)"
        ),
    ),
    (
        "direct_physical_raid",
        re.compile(
            r"(?:大锤(?:落下|砸开)|破拆(?:锤|西墙|夹层)|铁钩横扫|硬撼|枣木(?:镇纸)?尺(?:精准)?(?:砸中|磕中)|"
            r"破门救人|水陆封锁)"
        ),
    ),
)

_FACE_SLAP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "public_police_cuff",
        re.compile(
            r"(?:当场(?:摁倒|按倒|戴铐|带走|刑拘|拘传|控制)|戴上手铐|戴铐(?:抓捕|带人)?|"
            r"巡捕(?:闻讯)?赶到[^，。；！？\n]{0,14}(?:带离|带走|摁倒|按住|抓捕)|"
            r"合围[^，。；！？\n]{0,10}(?:摁倒|制服|抓捕)|押进巡捕车|押上车|扭送|人赃并获|"
            r"撞入[^，。；！？\n]{0,10}口袋阵|带队(?:抓捕|刑拘|带走))"
        ),
    ),
    (
        "reject_bribe_stall_rule",
        re.compile(
            r"(?:拒收(?:五千|万元|一万|高价|插队)|推回(?:对方怀里|现金|谢礼|老人|一半)|"
            r"退回(?:一百五十|五十|红包)|不加价不插队|看事五十[^，。；！？\n]{0,12}(?:每晚三卦|过时不候|子时收摊)|"
            r"子时准点收摊|买断今晚三卦|严格守住摊规)"
        ),
    ),
    (
        "crowd_phone_filming",
        re.compile(
            r"(?:举(?:着)?手机(?:围拍|拍下|录像|偷拍)|十几部手机镜头|围观(?:人群|食客|群众|者)[^，。；！？\n]{0,12}(?:哗然|反转|喝彩|鼓掌|刷出|拍)|"
            r"直播间[^，。；！？\n]{0,10}(?:刷屏|反转|沸腾|涨粉)|短视频[^，。；！？\n]{0,10}(?:发酵|扩散|涨粉)|同城热搜|实涨[一二三四五六七八九十百千万\d]+粉)"
        ),
    ),
    (
        "villain_flee_shamed",
        re.compile(
            r"(?:灰溜溜|仓皇(?:撤离|藏机|逃离)|脸色(?:发青|铁青|骤变)[^，。；！？\n]{0,14}(?:撤离|溜|逃|转身离去|收起|跑)|"
            r"钻(?:暗巷|人缝|进黑轿车)?(?:逃脱|逃走|窜)|收杆就走|冷哼一声[^，。；！？\n]{0,10}折返|跑掉|缩手要溜|猛轰油门窜入夜色)"
        ),
    ),
    (
        "antagonist_scores_hit",
        re.compile(
            r"(?:反派先占上风|反派首次扳回一城|真砸毁|砸损半张摊桌|拉警戒线停摊|当晚歇业吃亏|"
            r"左臂挨暗棍挂彩|烧毁[^，。；！？\n]{0,10}副件|主角(?:吃小亏|重伤住院)|主手机被摔|屏裂成蛛网)"
        ),
    ),
    (
        "strategic_milestone_win",
        re.compile(
            r"(?:当场查封[^，。；！？\n]{0,14}(?:门面|经营部)|端掉[^，。；！？\n]{0,10}黑仓|斩断[^，。；！？\n]{0,6}一臂|"
            r"砸开[^，。；！？\n]{0,8}夹层|起获[^，。；！？\n]{0,12}(?:黑账|旧照)|"
            r"拿下[^，。；！？\n]{0,10}(?:青瓦铺|租约)|解锁[^，。；！？\n]{0,8}(?:拆字篇|第二页)|正式批捕|刑拘收押)"
        ),
    ),
)

# Specific case props (split into general case props vs micro-forensic debunk props)
_MICRO_FORENSIC_PROP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("袖口桐油灰", re.compile(r"桐油灰")),
    ("鞋底红砂", re.compile(r"红砂")),
    ("手部老茧", re.compile(r"(?:老茧|压模斜茧|撬锁茧|刻刀茧|数钞老茧|计算器的茧)")),
    ("假卦簿装订线", re.compile(r"(?:假卦簿|装订线|白色尼龙线|竹帘纹|喷墨打印毛刺)")),
    ("袖口内袋暗物", re.compile(r"(?:袖口(?:内侧|白粉|藏着|工服)|西装内袋|夹克内袋|内袋(?:旧)?备用机|鞋垫底下)")),
    ("假身份证", re.compile(r"(?:假身份证|三本(?:不同名字的)?证件)")),
    ("手表表扣", re.compile(r"(?:表扣磨白|男式(?:钢带)?手表|表盘背面)")),
    ("香灰假药粉", re.compile(r"(?:香灰包|假药粉)")),
    ("猪血麻绳油污", re.compile(r"(?:生猪血|血衣|麻绳(?:油污|黑机油)|机油味)")),
    ("铆钉卡榫", re.compile(r"铆钉走向")),
)

_GENERAL_CASE_PROP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("工具袋凶器", re.compile(r"(?:黑色工具袋|断线钳|螺丝刀|折叠刀)")),
    ("摄像机录音", re.compile(r"(?:摄像机|剪过的录音|声纹图谱|录音副件)")),
    ("假加盟合同", re.compile(r"(?:加盟合同|担保章|对账单)")),
    ("磁控暗扣", re.compile(r"(?:磁控暗扣|磁控开关|白板)")),
    ("旧船票契据", re.compile(r"(?:渡江客票|旧船票|烟盒纸|摊位契据|控告书)")),
    ("煤炉死老鼠", re.compile(r"(?:煤炉|死老鼠)")),
    ("黑铁箱", re.compile(r"(?:黑铁箱|木箱|铁皮箱)")),
    ("过磅货运单", re.compile(r"(?:过磅单|货运单|赃物清单)")),
    ("假车牌", re.compile(r"(?:假车牌|假套牌)")),
    ("蓝印花布屑", re.compile(r"蓝印花布屑")),
    ("渡口旧钥匙", re.compile(r"(?:渡口[^，。；！？\n]{0,4}旧钥匙|黄铜钥匙)")),
    ("六爻铜钱", re.compile(r"(?:旧)?铜钱")),
)

# Partner role patterns (instrumental vs autonomous growth arc)
_PARTNER_INSTRUMENTAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "guide_lookout",
        re.compile(r"(?:带路|望风|盯梢|眼线|蹲点|报信|报数|打听|急电|传消息|尾随|时间表)"),
    ),
    (
        "block_exit",
        re.compile(r"(?:堵(?:住)?巷口|横在巷口|电动车横|绕后堵口|别住(?:胳膊|逃犯)|截回|拽住车把|拦住|按住她的手)"),
    ),
    (
        "photo_record",
        re.compile(r"(?:拍下|拍照|偷拍|备用机|头盔夹层|截屏|发照片|拍车牌|发给宋海潮|核对(?:账号|涨粉)|报喜)"),
    ),
    (
        "haggle_errand",
        re.compile(r"(?:砍价|带路费|跑腿费|掰着手指算账|叫巡捕|骑车去[^，。；！？\n]{0,8}叫|接应|拉来|搬来)"),
    ),
)

_PARTNER_AUTONOMOUS_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "independent_setback",
        re.compile(
            r"(?:合伙人被撬|撬走[^，。；！？\n]{0,10}合伙人|赌气单干|拉入[^，。；！？\n]{0,6}黑名单|"
            r"私接[^，。；！？\n]{0,10}黑单|赔光(?:二手车)?定金|险些[^，。；！？\n]{0,8}顶包|"
            r"真实谷底|翻车低谷|崩溃扇自己耳光|家庭低谷)"
        ),
    ),
    (
        "independent_agency",
        re.compile(
            r"(?:不等吩咐自主|成立(?:独立)?[^，。；！？\n]{0,8}(?:自营跑单队|自营车队)|"
            r"独立车队队长|平等(?:商业)?合伙人|自主调度|重定[^，。；！？\n]{0,8}夜单规矩|"
            r"独自识破|主导全场|指挥[^，。；！？\n]{0,8}口袋阵|装怂演戏[^，。；！？\n]{0,8}套出|"
            r"凭三十年[^，。；！？\n]{0,8}眼力|听音辨暗底|叫破[^，。；！？\n]{0,8}诨名|"
            r"拒绝(?:高薪)?挖角|独立统筹|独立建成|自我救赎|主动具结|撕成两半)"
        ),
    ),
)

_LAW_ENFORCEMENT_ROLE_RE = re.compile(r"(?:巡捕|警|重案|刑侦|经侦|督察|法医|检察)")
_ANTAGONIST_ROLE_RE = re.compile(r"(?:反派|摊霸|销赃头目|伪国学|大师|蛇头|矿霸|主谋|黑手|头目)")

# Pattern-bucket human labels
_BUCKET_LABELS: Dict[str, str] = {
    "stall_fugitive_physiognomy": "摊前/街头相面三步揭底+巡捕抓捕",
    "micro_forensic_slap": "细微物证扫细节（袖口/红砂/老茧/尼龙线/表扣等）当众拆穿打脸",
    "reject_money_crowd_slap": "拒高价/拒插队/退红包立人设+围观齐拍打脸",
    "counterfeit_book_dissect": "假卦簿/假书拆装订线→纸→墨重复桥段",
    "stall_raid_debunk": "地痞/托儿砸摊挑衅+当场揭穿巡捕带离",
}

_FORBIDDEN_NOISE_RE = re.compile(
    r"(?:严禁|禁止|不可|不得|不要|切忌|重复|复用|再用|沿用|复刻|照搬|套路|桥段|模式|起手式|玩法|作为|高潮|手段|方式|出现|使用|进行|变成|写成|继续|本卷|上卷|上一卷|前卷|纯靠|不)"
)


class OutlineRepetitionGateError(RuntimeError):
    """Raised when a volume outline fails the anti-repetition gate (P0/P1 blocking findings)."""

    def __init__(
        self,
        message: str,
        *,
        volume_index: int,
        report: Optional["OutlineGateReport"] = None,
        report_file: str | Path = "",
        lock_file: str | Path = "",
        blocking_findings: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        super().__init__(message)
        self.volume_index: int = int(volume_index)
        self.report: Optional[OutlineGateReport] = report
        self.report_file: str = str(report_file)
        self.lock_file: str = str(lock_file)
        self.blocking_findings: List[Dict[str, Any]] = [
            dict(item) for item in (blocking_findings or [])
        ]


@dataclass(frozen=True)
class ChapterFeatureProfile:
    """Deterministic five-dimension feature profile extracted from a single chapter outline."""

    chapter: int
    volume: int
    scene_id: str
    title: str
    location_id: str
    case_types: Tuple[str, ...]
    resolution_methods: Tuple[str, ...]
    face_slap_modes: Tuple[str, ...]
    key_props: Tuple[str, ...]
    micro_forensic_props: Tuple[str, ...]
    partner_roles: Dict[str, Tuple[str, ...]]
    partner_autonomous: Dict[str, Tuple[str, ...]]
    pattern_buckets: Tuple[str, ...]
    text_ngrams: Tuple[str, ...]
    feature_richness: int
    text_length: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter,
            "volume": self.volume,
            "scene_id": self.scene_id,
            "title": self.title,
            "location_id": self.location_id,
            "case_types": list(self.case_types),
            "resolution_methods": list(self.resolution_methods),
            "face_slap_modes": list(self.face_slap_modes),
            "key_props": list(self.key_props),
            "micro_forensic_props": list(self.micro_forensic_props),
            "partner_roles": {k: list(v) for k, v in self.partner_roles.items()},
            "partner_autonomous": {k: list(v) for k, v in self.partner_autonomous.items()},
            "pattern_buckets": list(self.pattern_buckets),
            "feature_richness": self.feature_richness,
            "text_length": self.text_length,
        }


@dataclass(frozen=True)
class OutlineFinding:
    """Structured repetition/isomorphism finding emitted by the outline gate."""

    rule_id: str
    severity: str  # "P0" | "P1" | "P2"
    category: str  # consecutive_isomorphic | intra_volume_repeat | partner_instrumental | cross_volume_repeat | semantic_arc_precheck
    chapters: Tuple[int, ...]
    evidence: str
    repair_hint: str
    similarity: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.severity not in OUTLINE_GATE_SEVERITIES:
            raise ValueError(
                f"OutlineFinding severity must be one of {sorted(OUTLINE_GATE_SEVERITIES)}, "
                f"got {self.severity!r}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "category": self.category,
            "chapters": list(self.chapters),
            "similarity": round(float(self.similarity), 3) if self.similarity is not None else None,
            "evidence": self.evidence,
            "repair_hint": self.repair_hint,
            "details": dict(self.details),
        }


@dataclass
class OutlineGateReport:
    """Complete pre-writing anti-repetition audit report for one volume's outline."""

    volume_index: int
    volume_title: str
    chapter_start: int
    chapter_end: int
    chapter_count: int
    outline_sha256: str
    verdict: str  # "PASS" | "FAIL"
    passed: bool
    lock_state: str  # OUTLINE_GATE_STATE_APPROVED | OUTLINE_GATE_STATE_BLOCKED
    p0_count: int
    p1_count: int
    p2_count: int
    blocking_count: int
    findings: List[OutlineFinding]
    chapter_profiles: List[ChapterFeatureProfile]
    summary: str
    judge_review: Optional[Dict[str, Any]] = None
    report_file: str = ""
    lock_file: str = ""
    recorded_at: str = ""

    @property
    def blocking_findings(self) -> List[OutlineFinding]:
        return [f for f in self.findings if f.severity in BLOCKING_OUTLINE_SEVERITIES]

    @property
    def chapter_range(self) -> str:
        return f"第 {self.chapter_start}-{self.chapter_end} 章"

    @property
    def judge_used(self) -> bool:
        return self.judge_review is not None

    @property
    def judge_model(self) -> str:
        if isinstance(self.judge_review, MappingABC):
            return str(self.judge_review.get("judge_model") or "")
        return ""

    @property
    def writer_model(self) -> str:
        if isinstance(self.judge_review, MappingABC):
            return str(self.judge_review.get("writer_model") or "")
        return ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "volume_index": self.volume_index,
            "volume_title": self.volume_title,
            "chapter_start": self.chapter_start,
            "chapter_end": self.chapter_end,
            "chapter_count": self.chapter_count,
            "outline_sha256": self.outline_sha256,
            "verdict": self.verdict,
            "passed": self.passed,
            "lock_state": self.lock_state,
            "p0_count": self.p0_count,
            "p1_count": self.p1_count,
            "p2_count": self.p2_count,
            "blocking_count": self.blocking_count,
            "findings": [f.to_dict() for f in self.findings],
            "chapter_profiles": [p.to_dict() for p in self.chapter_profiles],
            "judge_used": self.judge_used,
            "judge_review": dict(self.judge_review) if self.judge_review is not None else None,
            "summary": self.summary,
            "report_file": self.report_file,
            "lock_file": self.lock_file,
            "recorded_at": self.recorded_at,
        }


def _now_shanghai_iso() -> str:
    return datetime.now(SHANGHAI_TZ).isoformat()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _scene_field(scene: Any, key: str, default: Any = None) -> Any:
    if isinstance(scene, MappingABC):
        return scene.get(key, default)
    return getattr(scene, key, default)


def _canonicalize_char_mutation(cm: Any) -> Dict[str, Any]:
    raw_cm = dict(cm) if isinstance(cm, MappingABC) else cm.to_dict()
    out: Dict[str, Any] = {}
    for k, v in raw_cm.items():
        if v is None or v == "" or v == [] or v == 0:
            continue
        out[str(k)] = v
    return out


def _scene_to_canonical_dict(scene: Any) -> Dict[str, Any]:
    if isinstance(scene, SceneOutline):
        raw = scene.to_dict()
    elif isinstance(scene, MappingABC):
        raw = dict(scene)
    else:
        raise TypeError(f"Unsupported scene type: {type(scene).__name__}")
    # Keep deterministic structural fields for hashing and judge prompt rendering
    return {
        "chapter": int(raw["chapter"]),
        "volume": int(raw.get("volume", 1)),
        "scene_id": str(raw.get("scene_id") or "").strip(),
        "internal_title": str(raw.get("internal_title") or "").strip(),
        "public_title": str(raw.get("public_title") or "").strip(),
        "beat_type": str(raw.get("beat_type") or "").strip(),
        "emotion_polarity": str(raw.get("emotion_polarity") or "neutral").strip(),
        "pov_character": str(raw.get("pov_character") or "").strip(),
        "active_characters": [str(c).strip() for c in (raw.get("active_characters") or [])],
        "active_assets": [str(a).strip() for a in (raw.get("active_assets") or [])],
        "location_time": str(raw.get("location_time") or "").strip(),
        "location_id": str(raw.get("location_id") or "").strip(),
        "events": [str(e).strip() for e in (raw.get("events") or []) if str(e).strip()],
        "stop_condition": str(raw.get("stop_condition") or "").strip(),
        "cliffhanger_hook": str(raw.get("cliffhanger_hook") or "").strip(),
        "segment_comment_cue": str(raw.get("segment_comment_cue") or "").strip(),
        "character_mutations": [
            _canonicalize_char_mutation(cm)
            for cm in (raw.get("character_mutations") or [])
        ],
    }


def compute_volume_outline_sha256(scenes: Sequence[SceneOutline | Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA256 fingerprint of a volume's chapter outlines."""
    ordered = sorted(
        (_scene_to_canonical_dict(sc) for sc in scenes),
        key=lambda item: int(item["chapter"]),
    )
    payload = json.dumps(ordered, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _strip_author_negative_instructions(text: str) -> str:
    return _NEGATIVE_META_CLAUSE_RE.sub("", text)


def _scene_combined_text(scene: Any) -> str:
    parts: List[str] = []
    for key in (
        "internal_title",
        "public_title",
        "beat_type",
        "location_time",
        "scene_goal",
        "scene_obstacle",
        "scene_outcome",
        "cliffhanger_hook",
        "segment_comment_cue",
    ):
        val = str(_scene_field(scene, key, "") or "").strip()
        if val:
            parts.append(val)
    raw_events = _scene_field(scene, "events", ()) or ()
    for ev in raw_events:
        ev_s = str(ev or "").strip()
        if ev_s:
            parts.append(ev_s)
    # Include stop_condition after stripping meta prohibitions (e.g. "严禁出现...")
    stop_cond = str(_scene_field(scene, "stop_condition", "") or "").strip()
    if stop_cond:
        parts.append(_strip_author_negative_instructions(stop_cond))
    for cm in (_scene_field(scene, "character_mutations", ()) or ()):
        note = str(_scene_field(cm, "note", "") or "").strip()
        role = str(_scene_field(cm, "role", "") or "").strip()
        if note:
            parts.append(note)
        if role:
            parts.append(role)
    cleaned = "\n".join(_strip_author_negative_instructions(p) for p in parts if p)
    return cleaned


def _extract_chinese_ngrams(text: str, n: int = 3, max_ngrams: int = 120) -> Tuple[str, ...]:
    norm = _CHAPTER_NUM_PREFIX_RE.sub("", text)
    grams: Counter[str] = Counter()
    for seg in _CHINESE_RUN_RE.findall(norm):
        if len(seg) < n:
            if len(seg) >= 2:
                grams[seg] += 1
            continue
        for idx in range(len(seg) - n + 1):
            grams[seg[idx : idx + n]] += 1
    most_common = sorted(grams.keys(), key=lambda g: (-grams[g], g))[:max_ngrams]
    return tuple(sorted(most_common))


def _resolve_character_aliases(
    cid: str,
    characters: Optional[Mapping[str, Any]],
) -> Tuple[str, ...]:
    aliases: List[str] = []
    if characters and cid in characters:
        char_obj = characters[cid]
        name = str(_scene_field(char_obj, "name", "") or "").strip()
        if name:
            aliases.append(name)
            if len(name) >= 3:
                aliases.append(name[1:])  # e.g. 陈阿强 -> 阿强, 何小满 -> 小满
            if len(name) >= 2:
                surname = name[0]
                aliases.append(f"老{surname}")  # e.g. 郑国栋 -> 老郑
                aliases.append(f"小{name[-1]}")
    # Also derive fallback alias from cid segments (e.g. lao_zheng -> 老郑 if not in characters)
    dedup: List[str] = []
    for a in aliases:
        if a and len(a) >= 2 and a not in dedup:
            dedup.append(a)
    return tuple(dedup)


def _is_non_partner_role(
    cid: str,
    *,
    pov_character: str,
    antagonist_ids: Set[str],
    characters: Optional[Mapping[str, Any]],
) -> bool:
    if cid == pov_character or cid in antagonist_ids:
        return True
    low = cid.lower()
    if "boss" in low or "villain" in low or "rival" in low:
        return True
    if characters and cid in characters:
        role_str = str(_scene_field(characters[cid], "role", "") or "")
        if _ANTAGONIST_ROLE_RE.search(role_str):
            return True
    return False


def _is_law_enforcement_character(
    cid: str,
    characters: Optional[Mapping[str, Any]],
) -> bool:
    low = cid.lower()
    if any(tok in low for tok in ("detective", "police", "cop", "inspector")):
        return True
    if characters and cid in characters:
        role_str = str(_scene_field(characters[cid], "role", "") or "")
        if _LAW_ENFORCEMENT_ROLE_RE.search(role_str):
            return True
    return False


def _extract_partner_sentence_context(
    scene: Any,
    cid: str,
    aliases: Sequence[str],
    full_text: str,
) -> str:
    snippets: List[str] = []
    if aliases:
        sentences = re.split(r"[。！？；\n]+", full_text)
        for sent in sentences:
            s = sent.strip()
            if s and any(al in s for al in aliases):
                snippets.append(s)
    for cm in (_scene_field(scene, "character_mutations", ()) or ()):
        cm_cid = str(_scene_field(cm, "character_id", "") or "").strip()
        if cm_cid == cid:
            note = str(_scene_field(cm, "note", "") or "").strip()
            role = str(_scene_field(cm, "role", "") or "").strip()
            if note:
                snippets.append(note)
            if role:
                snippets.append(role)
    return "\n".join(snippets)


def extract_chapter_features(
    scene: SceneOutline | Mapping[str, Any],
    *,
    characters: Optional[Mapping[str, Any]] = None,
    antagonist_ids: Optional[Iterable[str]] = None,
    background_assets: Optional[Set[str]] = None,
    foreshadow_prop_terms: Optional[Set[str]] = None,
) -> ChapterFeatureProfile:
    """Extract deterministic 5-dimension structural features from one chapter outline."""
    chapter = int(_scene_field(scene, "chapter", 0))
    if chapter < 1:
        raise ValueError(f"Scene outline must have chapter >= 1, got {chapter!r}.")
    volume = int(_scene_field(scene, "volume", 1) or 1)
    scene_id = str(_scene_field(scene, "scene_id", "") or "").strip()
    title = str(
        _scene_field(scene, "public_title", "")
        or _scene_field(scene, "internal_title", "")
        or ""
    ).strip()
    location_id = str(_scene_field(scene, "location_id", "") or "").strip()
    pov_char = str(_scene_field(scene, "pov_character", "") or "").strip()
    active_chars = [str(c).strip() for c in (_scene_field(scene, "active_characters", ()) or ()) if str(c).strip()]
    active_assets = [str(a).strip() for a in (_scene_field(scene, "active_assets", ()) or ()) if str(a).strip()]

    full_text = _scene_combined_text(scene)
    text_length = len(re.sub(r"\s+", "", full_text))

    # 1. Case types
    case_types = tuple(
        label for label, pat in _CASE_TYPE_PATTERNS if pat.search(full_text)
    )

    # 2. Resolution methods
    resolution_methods = tuple(
        label for label, pat in _RESOLUTION_METHOD_PATTERNS if pat.search(full_text)
    )

    # 3. Face-slap modes
    face_slap_modes = tuple(
        label for label, pat in _FACE_SLAP_PATTERNS if pat.search(full_text)
    )

    # 4. Key props (micro-forensic + general case props + non-background active_assets)
    bg_assets = background_assets or set()
    fs_terms = foreshadow_prop_terms or set()
    micro_props: List[str] = []
    all_props: List[str] = []
    for label, pat in _MICRO_FORENSIC_PROP_PATTERNS:
        if pat.search(full_text):
            micro_props.append(label)
            all_props.append(label)
    for label, pat in _GENERAL_CASE_PROP_PATTERNS:
        if pat.search(full_text) and label not in all_props:
            if not any(fs_t and (fs_t in label or label in fs_t) for fs_t in fs_terms):
                all_props.append(label)
    for aid in active_assets:
        if aid not in bg_assets:
            tag = f"asset:{aid}"
            if tag not in all_props:
                all_props.append(tag)

    # 5. Partner roles (instrumental vs autonomous)
    antag_set = {str(a).strip() for a in (antagonist_ids or ()) if str(a).strip()}
    partner_roles: Dict[str, Tuple[str, ...]] = {}
    partner_autonomous: Dict[str, Tuple[str, ...]] = {}
    for cid in active_chars:
        if _is_non_partner_role(cid, pov_character=pov_char, antagonist_ids=antag_set, characters=characters):
            continue
        aliases = _resolve_character_aliases(cid, characters)
        ctx = _extract_partner_sentence_context(scene, cid, aliases, full_text)
        if not ctx:
            continue
        inst_tags = tuple(
            label for label, pat in _PARTNER_INSTRUMENTAL_PATTERNS if pat.search(ctx)
        )
        auto_tags = tuple(
            label for label, pat in _PARTNER_AUTONOMOUS_PATTERNS if pat.search(ctx)
        )
        if inst_tags:
            partner_roles[cid] = inst_tags
        if auto_tags:
            partner_autonomous[cid] = auto_tags

    # Canonical high-level pattern buckets for window/intra-volume clustering
    buckets: List[str] = []
    case_set = set(case_types)
    res_set = set(resolution_methods)
    slap_set = set(face_slap_modes)

    if (
        "physiognomy_three_step" in res_set
        and "ally_independent_solve" not in res_set
        and "antagonist_scores_hit" not in slap_set
        and (
            "fugitive_stall_bust" in case_set
            or ("scam_troll_debunk" in case_set and "public_police_cuff" in slap_set)
        )
    ):
        buckets.append("stall_fugitive_physiognomy")

    if (
        "micro_forensic_detail_scan" in res_set
        and (
            "public_police_cuff" in slap_set
            or "villain_flee_shamed" in slap_set
            or "crowd_phone_filming" in slap_set
        )
        and "ally_independent_solve" not in res_set
        and "antagonist_scores_hit" not in slap_set
    ):
        buckets.append("micro_forensic_slap")

    if (
        "reject_bribe_stall_rule" in slap_set
        and (
            "physiognomy_three_step" in res_set
            or "crowd_phone_filming" in slap_set
            or "public_police_cuff" in slap_set
        )
    ):
        buckets.append("reject_money_crowd_slap")

    if "counterfeit_book_scam" in case_set:
        buckets.append("counterfeit_book_dissect")

    if (
        "stall_harassment_raid" in case_set
        and "physiognomy_three_step" in res_set
        and "public_police_cuff" in slap_set
        and "antagonist_scores_hit" not in slap_set
    ):
        buckets.append("stall_raid_debunk")

    richness = sum(
        1
        for dim_nonempty in (
            bool(case_types),
            bool(resolution_methods),
            bool(face_slap_modes),
            bool(all_props),
            bool(partner_roles or partner_autonomous),
        )
        if dim_nonempty
    )

    return ChapterFeatureProfile(
        chapter=chapter,
        volume=volume,
        scene_id=scene_id,
        title=title,
        location_id=location_id,
        case_types=case_types,
        resolution_methods=resolution_methods,
        face_slap_modes=face_slap_modes,
        key_props=tuple(all_props),
        micro_forensic_props=tuple(micro_props),
        partner_roles=partner_roles,
        partner_autonomous=partner_autonomous,
        pattern_buckets=tuple(buckets),
        text_ngrams=_extract_chinese_ngrams(full_text),
        feature_richness=richness,
        text_length=text_length,
    )


def _jaccard(a: Set[str], b: Set[str]) -> Optional[float]:
    if not a and not b:
        return None
    union = a | b
    if not union:
        return None
    return len(a & b) / len(union)


def _flatten_partner_tags(profile: ChapterFeatureProfile) -> Set[str]:
    out: Set[str] = set()
    for cid, tags in profile.partner_roles.items():
        for t in tags:
            out.add(f"{cid}:inst:{t}")
    for cid, tags in profile.partner_autonomous.items():
        for t in tags:
            out.add(f"{cid}:auto:{t}")
    return out


def compute_chapter_similarity(
    a: ChapterFeatureProfile,
    b: ChapterFeatureProfile,
) -> Tuple[float, Dict[str, Any]]:
    """Compute weighted 5-dimension structural similarity in [0.0, 1.0] plus overlap breakdown."""
    # Guard against sparse placeholder outlines (e.g. single-sentence test stubs)
    if a.feature_richness < 2 or b.feature_richness < 2:
        return 0.0, {"skipped_sparse": True, "shared_dimensions": [], "shared_features": 0}

    dim_pairs: Dict[str, Tuple[Set[str], Set[str]]] = {
        "case_types": (set(a.case_types), set(b.case_types)),
        "resolution_methods": (set(a.resolution_methods), set(b.resolution_methods)),
        "face_slap_modes": (set(a.face_slap_modes), set(b.face_slap_modes)),
        "key_props": (set(a.key_props), set(b.key_props)),
        "partner_roles": (_flatten_partner_tags(a), _flatten_partner_tags(b)),
    }

    weighted_sum = 0.0
    active_weight = 0.0
    dim_scores: Dict[str, float] = {}
    shared_dims: List[str] = []
    shared_features = 0
    overlaps: Dict[str, List[str]] = {}

    for dim, (set_a, set_b) in dim_pairs.items():
        score = _jaccard(set_a, set_b)
        if score is None:
            continue
        w = DIMENSION_WEIGHTS[dim]
        weighted_sum += w * score
        active_weight += w
        dim_scores[dim] = round(score, 3)
        common = sorted(set_a & set_b)
        if common:
            shared_dims.append(dim)
            shared_features += len(common)
            overlaps[dim] = common

    if active_weight <= 0.0 or shared_features < 2 or len(shared_dims) < 2:
        return 0.0, {
            "dim_scores": dim_scores,
            "shared_dimensions": shared_dims,
            "shared_features": shared_features,
            "overlaps": overlaps,
            "ngram_similarity": 0.0,
        }

    base_sim = weighted_sum / active_weight
    ngram_sim = _jaccard(set(a.text_ngrams), set(b.text_ngrams)) or 0.0

    # Small boost when text n-grams also strongly mirror each other (copy-paste / near-clone)
    if ngram_sim >= 0.30 and len(shared_dims) >= 3:
        combined = min(1.0, base_sim * 0.85 + ngram_sim * 0.15 + 0.06)
    else:
        combined = base_sim

    return round(combined, 4), {
        "dim_scores": dim_scores,
        "shared_dimensions": shared_dims,
        "shared_features": shared_features,
        "overlaps": overlaps,
        "ngram_similarity": round(ngram_sim, 3),
    }


def _collect_background_assets(scenes: Sequence[Any]) -> Set[str]:
    """Identify protagonist carry-on assets appearing in >75% of scenes (never flagged as case-prop reuse)."""
    total = len(scenes)
    if total < 3:
        return set()
    counts: Counter[str] = Counter()
    for sc in scenes:
        seen = {str(a).strip() for a in (_scene_field(sc, "active_assets", ()) or ()) if str(a).strip()}
        for aid in seen:
            counts[aid] += 1
    return {aid for aid, cnt in counts.items() if cnt / total > 0.75}


def _collect_foreshadow_terms(
    foreshadows: Optional[Mapping[str, Any]],
    blueprint: Optional[BookBlueprint],
) -> Set[str]:
    terms: Set[str] = set()
    if foreshadows:
        for fs in foreshadows.values():
            for kw in (_scene_field(fs, "plant_keywords", ()) or ()):
                if str(kw).strip():
                    terms.add(str(kw).strip())
            for kw in (_scene_field(fs, "payoff_keywords", ()) or ()):
                if str(kw).strip():
                    terms.add(str(kw).strip())
            title = str(_scene_field(fs, "title", "") or "").strip()
            if title:
                terms.add(title)
    if blueprint is not None:
        for item in blueprint.foreshadow_plan:
            if item.title.strip():
                terms.add(item.title.strip())
    return terms


def _collect_antagonist_ids(
    volume_spec: Optional[VolumeSpec],
    prev_volume_spec: Optional[VolumeSpec],
) -> Set[str]:
    ids: Set[str] = set()
    for spec in (volume_spec, prev_volume_spec):
        if spec is not None and spec.antagonist_id.strip():
            ids.add(spec.antagonist_id.strip())
    return ids


def _check_consecutive_isomorphic(
    profiles: Sequence[ChapterFeatureProfile],
    *,
    consecutive_sim_threshold: float,
    consecutive_run_length: int,
    window_size: int,
) -> List[OutlineFinding]:
    findings: List[OutlineFinding] = []
    if len(profiles) < 2:
        return findings

    pair_sims: List[Tuple[int, int, float, Dict[str, Any]]] = []
    for idx in range(len(profiles) - 1):
        p1, p2 = profiles[idx], profiles[idx + 1]
        sim, info = compute_chapter_similarity(p1, p2)
        pair_sims.append((p1.chapter, p2.chapter, sim, info))

    # 1A. Strictly consecutive isomorphic runs
    covered_run_chapters: Set[int] = set()
    run_start = 0
    while run_start < len(pair_sims):
        if pair_sims[run_start][2] < consecutive_sim_threshold:
            run_start += 1
            continue
        run_end = run_start
        while run_end + 1 < len(pair_sims) and pair_sims[run_end + 1][2] >= consecutive_sim_threshold:
            run_end += 1
        run_edges = pair_sims[run_start : run_end + 1]
        run_chs = tuple(
            sorted({ch for a, b, _, _ in run_edges for ch in (a, b)})
        )
        avg_sim = sum(s for _, _, s, _ in run_edges) / len(run_edges)
        max_sim = max(s for _, _, s, _ in run_edges)
        shared_overlaps = sorted(
            {
                f"{dim}:{tok}"
                for _, _, _, info in run_edges
                for dim, toks in (info.get("overlaps") or {}).items()
                for tok in toks
            }
        )

        if len(run_chs) >= consecutive_run_length + 1:
            covered_run_chapters.update(run_chs)
            findings.append(
                OutlineFinding(
                    rule_id="OG_CONSECUTIVE_ISOMORPHIC",
                    severity="P0",
                    category="consecutive_isomorphic",
                    chapters=run_chs,
                    similarity=avg_sim,
                    evidence=(
                        f"连续 {len(run_chs)} 章（第 {run_chs[0]}～{run_chs[-1]} 章）发生严重同构复读，"
                        f"相邻五维均相似度 {avg_sim:.2f}（最高 {max_sim:.2f}），重合特征：{shared_overlaps[:8]}"
                    ),
                    repair_hint=(
                        f"拆散第 {run_chs[0]}～{run_chs[-1]} 章连续同构链：至少改写中段 2 章的案件类型、"
                        "破局手段与爽感方向（穿插反派先得手/主角代价/配角主导或主线调查推进）。"
                    ),
                    details={"avg_similarity": round(avg_sim, 3), "max_similarity": round(max_sim, 3), "overlaps": shared_overlaps[:12]},
                )
            )
        elif len(run_chs) >= consecutive_run_length and avg_sim >= DEFAULT_CONSECUTIVE_P1_AVG_THRESHOLD:
            sev = "P0" if avg_sim >= DEFAULT_CONSECUTIVE_P0_AVG_THRESHOLD else "P1"
            covered_run_chapters.update(run_chs)
            findings.append(
                OutlineFinding(
                    rule_id="OG_CONSECUTIVE_ISOMORPHIC",
                    severity=sev,
                    category="consecutive_isomorphic",
                    chapters=run_chs,
                    similarity=avg_sim,
                    evidence=(
                        f"连续 {len(run_chs)} 章（第 {run_chs[0]}～{run_chs[-1]} 章）结构高度同构，"
                        f"相邻五维均相似度 {avg_sim:.2f}，重合特征：{shared_overlaps[:8]}"
                    ),
                    repair_hint=(
                        f"调整第 {run_chs[1]} 或第 {run_chs[-1]} 章冲突结构，替换破局手段与打脸方式，避免连续 3 章套用同一模板。"
                    ),
                    details={"avg_similarity": round(avg_sim, 3), "max_similarity": round(max_sim, 3), "overlaps": shared_overlaps[:12]},
                )
            )
        elif len(run_chs) == 2:
            c1, c2, sim, info = run_edges[0]
            ngram_sim = float(info.get("ngram_similarity") or 0.0)
            shared_dims = info.get("shared_dimensions") or []
            if sim >= DEFAULT_ADJACENT_PAIR_P1_THRESHOLD and (
                len(shared_dims) >= 3 or ngram_sim >= 0.30
            ):
                findings.append(
                    OutlineFinding(
                        rule_id="OG_CONSECUTIVE_ISOMORPHIC",
                        severity="P1",
                        category="consecutive_isomorphic",
                        chapters=(c1, c2),
                        similarity=sim,
                        evidence=(
                            f"相邻两章（第 {c1}、{c2} 章）几乎复刻，五维相似度 {sim:.2f}（文本重合 {ngram_sim:.2f}），"
                            f"重合维度：{shared_dims}，特征：{shared_overlaps[:8]}"
                        ),
                        repair_hint=f"重写第 {c2} 章核心事件与破局方式，避免紧贴第 {c1} 章原地复读。",
                        details={"similarity": round(sim, 3), "ngram_similarity": ngram_sim, "overlaps": shared_overlaps[:10]},
                    )
                )
            elif sim >= DEFAULT_ADJACENT_PAIR_P2_THRESHOLD:
                findings.append(
                    OutlineFinding(
                        rule_id="OG_CONSECUTIVE_ISOMORPHIC",
                        severity="P2",
                        category="consecutive_isomorphic",
                        chapters=(c1, c2),
                        similarity=sim,
                        evidence=(
                            f"相邻两章（第 {c1}、{c2} 章）结构较相似（五维相似度 {sim:.2f}），"
                            f"重合特征：{shared_overlaps[:6]}"
                        ),
                        repair_hint=f"建议在第 {c2} 章增加场景切换、反派反扑或破局手段变奏。",
                        details={"similarity": round(sim, 3), "overlaps": shared_overlaps[:8]},
                    )
                )

        run_start = run_end + 1

    # 1A-bis. Strictly consecutive identical canonical pattern bucket runs (e.g. Ch 1-2-3 consecutive stall fugitive busts)
    bucket_names = sorted({b for p in profiles for b in p.pattern_buckets})
    for b_name in bucket_names:
        b_run: List[int] = []
        for idx, prof in enumerate(profiles):
            if b_name in prof.pattern_buckets:
                b_run.append(prof.chapter)
            is_last = idx == len(profiles) - 1
            if (b_name not in prof.pattern_buckets or is_last) and len(b_run) >= consecutive_run_length:
                run_tuple = tuple(b_run)
                if not set(run_tuple).issubset(covered_run_chapters):
                    covered_run_chapters.update(run_tuple)
                    sev = "P0" if len(run_tuple) >= consecutive_run_length + 1 else "P1"
                    label = _BUCKET_LABELS.get(b_name, b_name)
                    findings.append(
                        OutlineFinding(
                            rule_id="OG_CONSECUTIVE_ISOMORPHIC",
                            severity=sev,
                            category="consecutive_isomorphic",
                            chapters=run_tuple,
                            similarity=None,
                            evidence=(
                                f"连续 {len(run_tuple)} 章（第 {run_tuple[0]}～{run_tuple[-1]} 章）"
                                f"连续落入同一套路格「{label}」，缺乏节奏变奏。"
                            ),
                            repair_hint=(
                                f"打断第 {run_tuple[0]}～{run_tuple[-1]} 章连续同格：至少将中段或末章改为"
                                "民间日常/反派反扑/配角主导或主线调查推进。"
                            ),
                            details={"bucket": b_name, "consecutive_count": len(run_tuple)},
                        )
                    )
            if b_name not in prof.pattern_buckets:
                b_run = []

    # 1B. Compact sliding-window dense isomorphism (catches e.g. 5 stall-arrests in Ch 1..10 or 5 detail-scans in Ch 23..30)
    if len(profiles) >= 4:
        best_window_by_bucket: Dict[str, Tuple[int, Tuple[int, ...], Tuple[int, int]]] = {}
        for start_i in range(len(profiles)):
            w_end = min(len(profiles), start_i + window_size)
            window = profiles[start_i:w_end]
            bucket_chs: Dict[str, List[int]] = defaultdict(list)
            for prof in window:
                for b in prof.pattern_buckets:
                    bucket_chs[b].append(prof.chapter)
            for b, chs in bucket_chs.items():
                if len(chs) >= 4:
                    prev = best_window_by_bucket.get(b)
                    span = (window[0].chapter, window[-1].chapter)
                    if prev is None or len(chs) > prev[0]:
                        best_window_by_bucket[b] = (len(chs), tuple(chs), span)

        for bucket, (cnt, chs, (win_s, win_e)) in sorted(best_window_by_bucket.items()):
            # Compute mean pairwise similarity inside this dense cluster
            prof_map = {p.chapter: p for p in profiles}
            sims: List[float] = []
            for i in range(len(chs)):
                for j in range(i + 1, len(chs)):
                    s, _ = compute_chapter_similarity(prof_map[chs[i]], prof_map[chs[j]])
                    sims.append(s)
            avg_cluster_sim = (sum(sims) / len(sims)) if sims else 0.0
            if avg_cluster_sim < 0.45 and cnt < 5:
                continue
            label = _BUCKET_LABELS.get(bucket, bucket)
            sev = (
                "P0"
                if (cnt >= 5 or bucket in ("stall_fugitive_physiognomy", "micro_forensic_slap"))
                else "P1"
            )
            findings.append(
                OutlineFinding(
                    rule_id="OG_WINDOW_DENSE_ISOMORPHIC",
                    severity=sev,
                    category="consecutive_isomorphic",
                    chapters=chs,
                    similarity=avg_cluster_sim,
                    evidence=(
                        f"在连续 {window_size} 章窗口（第 {win_s}～{win_e} 章）内密集出现 {cnt} 轮"
                        f"「{label}」同构桥段（涉及章 {list(chs)}，簇内均相似度 {avg_cluster_sim:.2f}）"
                    ),
                    repair_hint=(
                        f"立即拆解窗口内「{label}」高频循环：压缩至 <= 2 轮，"
                        "将其余章节改写为反派实质压迫、配角自主破局、主角反噬代价或主线强推进。"
                    ),
                    details={
                        "bucket": bucket,
                        "window": [win_s, win_e],
                        "count": cnt,
                        "avg_cluster_similarity": round(avg_cluster_sim, 3),
                    },
                )
            )

    return findings


def _check_intra_volume_repeats(
    profiles: Sequence[ChapterFeatureProfile],
    *,
    intra_pair_clone_threshold: float,
) -> List[OutlineFinding]:
    findings: List[OutlineFinding] = []
    total = len(profiles)
    if total < 2:
        return findings

    # 2A. Pattern-bucket volume-wide repetition
    bucket_to_chapters: Dict[str, List[int]] = defaultdict(list)
    for prof in profiles:
        for b in prof.pattern_buckets:
            bucket_to_chapters[b].append(prof.chapter)

    prof_map = {p.chapter: p for p in profiles}
    for bucket, chs in sorted(bucket_to_chapters.items()):
        label = _BUCKET_LABELS.get(bucket, bucket)
        cnt = len(chs)
        ratio = cnt / total
        if bucket == "counterfeit_book_dissect" and cnt >= 2:
            findings.append(
                OutlineFinding(
                    rule_id="OG_INTRA_VOLUME_TEMPLATE_REPEAT",
                    severity="P1",
                    category="intra_volume_repeat",
                    chapters=tuple(chs),
                    evidence=(
                        f"卷内 {cnt} 章（{chs}）重复使用高度具体的「{label}」桥段，"
                        "存在明显同格复读。"
                    ),
                    repair_hint=(
                        f"仅保留第 {chs[0]} 或第 {chs[-1]} 章一处假书拆解，"
                        "其余章节改换案件类型与破局切入点。"
                    ),
                    details={"bucket": bucket, "count": cnt, "ratio": round(ratio, 3)},
                )
            )
            continue

        if cnt >= 5 or (total >= 8 and cnt >= 4 and ratio >= 0.40):
            sims = [
                compute_chapter_similarity(prof_map[chs[i]], prof_map[chs[j]])[0]
                for i in range(cnt)
                for j in range(i + 1, cnt)
            ]
            avg_sim = (sum(sims) / len(sims)) if sims else 0.0
            findings.append(
                OutlineFinding(
                    rule_id="OG_INTRA_VOLUME_TEMPLATE_REPEAT",
                    severity="P0",
                    category="intra_volume_repeat",
                    chapters=tuple(chs),
                    similarity=avg_sim,
                    evidence=(
                        f"全卷 {total} 章中共有 {cnt} 章（占比 {ratio:.0%}，章号 {chs}）落入同一套路格"
                        f"「{label}」（簇内均相似度 {avg_sim:.2f}），结构严重同质化。"
                    ),
                    repair_hint=(
                        f"整卷重构「{label}」对应章节：将同类桥段压回 <= 3 章，"
                        "补入非对称对抗、配角主导局与主线阶段大捷。"
                    ),
                    details={"bucket": bucket, "count": cnt, "ratio": round(ratio, 3)},
                )
            )
        elif cnt == 4 and ratio >= 0.25:
            findings.append(
                OutlineFinding(
                    rule_id="OG_INTRA_VOLUME_TEMPLATE_REPEAT",
                    severity="P1",
                    category="intra_volume_repeat",
                    chapters=tuple(chs),
                    evidence=(
                        f"全卷 {total} 章中有 {cnt} 章（占比 {ratio:.0%}，章号 {chs}）复读同一套路格「{label}」。"
                    ),
                    repair_hint=f"至少改造其中 2 章的冲突形态与打脸模式，降低「{label}」占比。",
                    details={"bucket": bucket, "count": cnt, "ratio": round(ratio, 3)},
                )
            )
        elif cnt == 3 and total >= 8 and ratio >= 0.20:
            findings.append(
                OutlineFinding(
                    rule_id="OG_INTRA_VOLUME_TEMPLATE_REPEAT",
                    severity="P2",
                    category="intra_volume_repeat",
                    chapters=tuple(chs),
                    evidence=(
                        f"卷内有 {cnt} 章（{chs}）采用相近套路格「{label}」（占比 {ratio:.0%}），存在疲劳风险。"
                    ),
                    repair_hint=f"建议对第 {chs[-1]} 章做反差或视角变奏。",
                    details={"bucket": bucket, "count": cnt, "ratio": round(ratio, 3)},
                )
            )

    # 2B. Non-adjacent near-clone chapter pairs
    clone_pairs: List[Tuple[int, int, float, Dict[str, Any]]] = []
    for i in range(total):
        for j in range(i + 2, total):
            sim, info = compute_chapter_similarity(profiles[i], profiles[j])
            ngram_sim = float(info.get("ngram_similarity") or 0.0)
            shared_dims = info.get("shared_dimensions") or []
            if sim >= intra_pair_clone_threshold and (
                len(shared_dims) >= 4 or (len(shared_dims) >= 3 and ngram_sim >= 0.26)
            ):
                clone_pairs.append((profiles[i].chapter, profiles[j].chapter, sim, info))

    for c1, c2, sim, info in clone_pairs[:5]:
        overlaps = sorted(
            {f"{d}:{t}" for d, ts in (info.get("overlaps") or {}).items() for t in ts}
        )
        findings.append(
            OutlineFinding(
                rule_id="OG_INTRA_VOLUME_TEMPLATE_REPEAT",
                severity="P1",
                category="intra_volume_repeat",
                chapters=(c1, c2),
                similarity=sim,
                evidence=(
                    f"卷内非相邻章第 {c1} 章与第 {c2} 章高度同格复刻（五维相似度 {sim:.2f}，"
                    f"文本重合 {info.get('ngram_similarity', 0.0):.2f}），重合特征：{overlaps[:8]}"
                ),
                repair_hint=f"重写第 {c2} 章的案件形态、关键道具或破局手段，避免与第 {c1} 章撞桥段。",
                details={"pair": [c1, c2], "similarity": round(sim, 3), "overlaps": overlaps[:10]},
            )
        )

    # 2C. Repeated disposable micro-forensic prop clichés
    prop_to_chapters: Dict[str, List[int]] = defaultdict(list)
    for prof in profiles:
        for prop in prof.micro_forensic_props:
            prop_to_chapters[prop].append(prof.chapter)

    triple_props: List[Tuple[str, List[int]]] = []
    for prop, chs in sorted(prop_to_chapters.items()):
        if len(chs) >= 4:
            findings.append(
                OutlineFinding(
                    rule_id="OG_INTRA_VOLUME_PROP_REUSE",
                    severity="P1",
                    category="intra_volume_repeat",
                    chapters=tuple(chs),
                    evidence=(
                        f"同一微物证破局道具「{prop}」在卷内被重复复用 {len(chs)} 次（章号 {chs}），"
                        "导致拆穿桥段机械复读。"
                    ),
                    repair_hint=(
                        f"将「{prop}」的使用压减至 <= 2 章，其余章节改用不同物证机制、心理博弈或配角专业技能破局。"
                    ),
                    details={"prop": prop, "count": len(chs), "chapters": chs},
                )
            )
        elif len(chs) == 3:
            triple_props.append((prop, chs))

    if len(triple_props) >= 2:
        all_chs = tuple(sorted({c for _, chs in triple_props for c in chs}))
        desc = "、".join(f"「{p}」({chs})" for p, chs in triple_props)
        findings.append(
            OutlineFinding(
                rule_id="OG_INTRA_VOLUME_PROP_REUSE",
                severity="P1",
                category="intra_volume_repeat",
                chapters=all_chs,
                evidence=f"卷内多类细微物证套路同时高频复用（各自 3 次）：{desc}。",
                repair_hint="减少刑侦扫物证式重复拆穿，补强本卷核心占法与非对称冲突。",
                details={"triple_props": {p: chs for p, chs in triple_props}},
            )
        )
    elif len(triple_props) == 1:
        prop, chs = triple_props[0]
        findings.append(
            OutlineFinding(
                rule_id="OG_INTRA_VOLUME_PROP_REUSE",
                severity="P2",
                category="intra_volume_repeat",
                chapters=tuple(chs),
                evidence=f"微物证道具「{prop}」在卷内出现 3 次（章号 {chs}），建议避免继续复用。",
                repair_hint=f"后续章勿再使用「{prop}」作为揭穿破绽。",
                details={"prop": prop, "count": len(chs), "chapters": chs},
            )
        )

    return findings


def _check_partner_instrumental_loops(
    profiles: Sequence[ChapterFeatureProfile],
    scenes: Sequence[Any],
    *,
    characters: Optional[Mapping[str, Any]],
    antagonist_ids: Set[str],
) -> List[OutlineFinding]:
    findings: List[OutlineFinding] = []
    if len(profiles) < 4:
        return findings

    appear_by_char: Dict[str, List[int]] = defaultdict(list)
    for sc in scenes:
        ch = int(_scene_field(sc, "chapter", 0))
        pov = str(_scene_field(sc, "pov_character", "") or "").strip()
        for cid in (_scene_field(sc, "active_characters", ()) or ()):
            cid_s = str(cid).strip()
            if not cid_s or _is_non_partner_role(
                cid_s, pov_character=pov, antagonist_ids=antagonist_ids, characters=characters
            ):
                continue
            if _is_law_enforcement_character(cid_s, characters):
                continue
            appear_by_char[cid_s].append(ch)

    for cid, appear_chs in sorted(appear_by_char.items()):
        appear_sorted = sorted(set(appear_chs))
        if len(appear_sorted) < 4:
            continue
        inst_only_chs: List[int] = []
        auto_chs: List[int] = []
        inst_tag_counter: Counter[str] = Counter()
        for prof in profiles:
            if prof.chapter not in appear_sorted:
                continue
            i_tags = prof.partner_roles.get(cid, ())
            a_tags = prof.partner_autonomous.get(cid, ())
            if a_tags:
                auto_chs.append(prof.chapter)
            elif i_tags:
                inst_only_chs.append(prof.chapter)
                inst_tag_counter.update(i_tags)

        char_label = cid
        if characters and cid in characters:
            cname = str(_scene_field(characters[cid], "name", "") or "").strip()
            if cname:
                char_label = f"{cname}({cid})"

        ratio = len(inst_only_chs) / len(appear_sorted)
        top_funcs = [k for k, _ in inst_tag_counter.most_common(4)]

        if (len(appear_sorted) >= 5 and len(inst_only_chs) >= 4 and len(auto_chs) == 0) or (
            len(appear_sorted) >= 8 and len(inst_only_chs) >= 6 and ratio >= 0.65 and len(auto_chs) <= 1
        ):
            findings.append(
                OutlineFinding(
                    rule_id="OG_PARTNER_INSTRUMENTAL_LOOP",
                    severity="P1",
                    category="partner_instrumental",
                    chapters=tuple(inst_only_chs),
                    evidence=(
                        f"常驻搭档 {char_label} 本卷出场 {len(appear_sorted)} 章，其中 {len(inst_only_chs)} 章"
                        f"（占比 {ratio:.0%}，章号 {inst_only_chs}）仅承担工具人功能 {top_funcs}，"
                        f"自主受挫/主导弧光仅 {len(auto_chs)} 章，存在明显工具人化。"
                    ),
                    repair_hint=(
                        f"为 {char_label} 在本卷大纲补入至少 1 次真实独立受挫/翻车低谷 + 1 次自主决策主导高光章，"
                        "打破纯带路/望风/堵口/拍照循环。"
                    ),
                    details={
                        "character_id": cid,
                        "appear_count": len(appear_sorted),
                        "instrumental_only_chapters": inst_only_chs,
                        "autonomous_chapters": auto_chs,
                        "top_functions": top_funcs,
                    },
                )
            )
        elif len(appear_sorted) >= 4 and len(inst_only_chs) >= 3 and len(auto_chs) == 0:
            findings.append(
                OutlineFinding(
                    rule_id="OG_PARTNER_INSTRUMENTAL_LOOP",
                    severity="P2",
                    category="partner_instrumental",
                    chapters=tuple(inst_only_chs),
                    evidence=(
                        f"搭档 {char_label} 在 {len(inst_only_chs)}/{len(appear_sorted)} 章"
                        f"（{inst_only_chs}）偏向工具人功能 {top_funcs}，尚无自主弧光推进。"
                    ),
                    repair_hint=f"建议在后续章节为 {char_label} 安排独立目标推进或真实抉择。",
                    details={
                        "character_id": cid,
                        "appear_count": len(appear_sorted),
                        "instrumental_only_chapters": inst_only_chs,
                    },
                )
            )

    return findings


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _distribution_vector(profiles: Sequence[ChapterFeatureProfile]) -> Counter[str]:
    vec: Counter[str] = Counter()
    for p in profiles:
        for t in p.case_types:
            vec[f"case:{t}"] += 1
        for t in p.resolution_methods:
            vec[f"res:{t}"] += 1
        for t in p.face_slap_modes:
            vec[f"slap:{t}"] += 1
        for t in p.micro_forensic_props:
            vec[f"mprop:{t}"] += 1
    return vec


def _extract_forbidden_keywords(rule_text: str) -> List[str]:
    cleaned = _FORBIDDEN_NOISE_RE.sub(" ", rule_text)
    tokens: List[str] = []
    for run in _CHINESE_RUN_RE.findall(cleaned):
        # Split long runs into meaningful 2-char/3-char stems if needed, keep exact run too
        if 2 <= len(run) <= 6:
            tokens.append(run)
        elif len(run) > 6:
            # Break into 2-char chunks for phrase matching
            for idx in range(0, len(run) - 1, 2):
                piece = run[idx : idx + 2]
                if len(piece) == 2:
                    tokens.append(piece)
    dedup: List[str] = []
    for tok in tokens:
        if tok not in dedup:
            dedup.append(tok)
    return dedup


def _check_cross_volume_repetition(
    cur_profiles: Sequence[ChapterFeatureProfile],
    cur_scenes: Sequence[Any],
    prev_profiles: Sequence[ChapterFeatureProfile],
    *,
    volume_index: int,
    volume_spec: Optional[VolumeSpec],
    prev_volume_spec: Optional[VolumeSpec],
    cross_sim_threshold: float,
) -> List[OutlineFinding]:
    findings: List[OutlineFinding] = []
    if volume_index <= 1:
        return findings

    # 4A. Chapter-to-previous-volume structural similarity
    if prev_profiles:
        high_matches: List[Tuple[int, int, float, List[str]]] = []
        for cp in cur_profiles:
            if cp.feature_richness < 2:
                continue
            best_sim = 0.0
            best_prev_ch = 0
            best_overlaps: List[str] = []
            for pp in prev_profiles:
                sim, info = compute_chapter_similarity(cp, pp)
                if sim > best_sim:
                    best_sim = sim
                    best_prev_ch = pp.chapter
                    best_overlaps = sorted(
                        {f"{d}:{t}" for d, ts in (info.get("overlaps") or {}).items() for t in ts}
                    )
            if best_sim >= cross_sim_threshold:
                high_matches.append((cp.chapter, best_prev_ch, best_sim, best_overlaps))

        total_cur = len(cur_profiles)
        if len(high_matches) >= 3 or (
            total_cur <= 5 and len(high_matches) >= 2 and (len(high_matches) / max(1, total_cur)) >= 0.40
        ):
            chs = tuple(sorted(m[0] for m in high_matches))
            avg_sim = sum(m[2] for m in high_matches) / len(high_matches)
            pairs_str = "、".join(f"第{c}章≈前卷第{p}章({s:.2f})" for c, p, s, _ in high_matches[:5])
            findings.append(
                OutlineFinding(
                    rule_id="OG_CROSS_VOLUME_SIMILARITY",
                    severity="P0",
                    category="cross_volume_repeat",
                    chapters=chs,
                    similarity=avg_sim,
                    evidence=(
                        f"第 {volume_index} 卷有 {len(high_matches)} 章与前卷（第 {volume_index - 1} 卷）大纲高度同构"
                        f"（均相似度 {avg_sim:.2f}）：{pairs_str}。"
                    ),
                    repair_hint=(
                        f"严禁复刻第 {volume_index - 1} 卷核心玩法与打脸模板；"
                        f"请按第 {volume_index} 卷新玩法、新舞台与新反派动机重构章号 {list(chs)}。"
                    ),
                    details={
                        "matches": [
                            {"chapter": c, "prev_chapter": p, "similarity": round(s, 3), "overlaps": ov[:8]}
                            for c, p, s, ov in high_matches
                        ]
                    },
                )
            )
        elif len(high_matches) >= 2 or any(m[2] >= DEFAULT_CROSS_VOLUME_SINGLE_P1_THRESHOLD for m in high_matches):
            chs = tuple(sorted(m[0] for m in high_matches))
            max_sim = max(m[2] for m in high_matches)
            pairs_str = "、".join(f"第{c}章≈前卷第{p}章({s:.2f})" for c, p, s, _ in high_matches[:4])
            findings.append(
                OutlineFinding(
                    rule_id="OG_CROSS_VOLUME_SIMILARITY",
                    severity="P1",
                    category="cross_volume_repeat",
                    chapters=chs,
                    similarity=max_sim,
                    evidence=(
                        f"第 {volume_index} 卷存在与前卷高相似复刻章节（最高相似度 {max_sim:.2f}）：{pairs_str}。"
                    ),
                    repair_hint=f"改写章号 {list(chs)} 的冲突入口与破局手段，与第 {volume_index - 1} 卷拉开区分度。",
                    details={
                        "matches": [
                            {"chapter": c, "prev_chapter": p, "similarity": round(s, 3), "overlaps": ov[:8]}
                            for c, p, s, ov in high_matches
                        ]
                    },
                )
            )

        # 4B. Volume-level feature distribution cosine similarity (for >= 4-chapter volumes)
        rich_cur = [p for p in cur_profiles if p.feature_richness >= 2]
        rich_prev = [p for p in prev_profiles if p.feature_richness >= 2]
        if len(rich_cur) >= 4 and len(rich_prev) >= 4:
            dist_sim = _cosine_counter(_distribution_vector(rich_cur), _distribution_vector(rich_prev))
            if dist_sim >= DEFAULT_CROSS_VOLUME_DIST_THRESHOLD:
                all_cur_chs = tuple(p.chapter for p in rich_cur)
                findings.append(
                    OutlineFinding(
                        rule_id="OG_CROSS_VOLUME_SIMILARITY",
                        severity="P1",
                        category="cross_volume_repeat",
                        chapters=all_cur_chs,
                        similarity=dist_sim,
                        evidence=(
                            f"第 {volume_index} 卷整体案件/破局/打脸特征分布与第 {volume_index - 1} 卷高度雷同"
                            f"（分布余弦相似度 {dist_sim:.2f} >= {DEFAULT_CROSS_VOLUME_DIST_THRESHOLD:.2f}）。"
                        ),
                        repair_hint=f"重构第 {volume_index} 卷核心玩法配比，切入本卷新占法与新冲突模式。",
                        details={"distribution_cosine": round(dist_sim, 3)},
                    )
                )

    # 4C. Blueprint explicit forbidden_from_prev_volume rules
    if volume_spec is not None and volume_spec.forbidden_from_prev_volume:
        for rule_text in volume_spec.forbidden_from_prev_volume:
            rule_s = str(rule_text or "").strip()
            if not rule_s:
                continue
            # Special structural check: "禁止纯靠相面破局不拆字" -> Vol 2+ has physiognomy without word_splitting
            if "相面" in rule_s and "拆字" in rule_s:
                phys_chs = [p.chapter for p in cur_profiles if "physiognomy_three_step" in p.resolution_methods]
                split_chs = [p.chapter for p in cur_profiles if "word_splitting_craft" in p.resolution_methods]
                if len(phys_chs) >= 2 and len(split_chs) == 0:
                    findings.append(
                        OutlineFinding(
                            rule_id="OG_CROSS_VOLUME_FORBIDDEN_HIT",
                            severity="P1",
                            category="cross_volume_repeat",
                            chapters=tuple(phys_chs),
                            evidence=(
                                f"触犯本卷禁令「{rule_s}」：第 {volume_index} 卷 {phys_chs} 章仍只用相面破局，"
                                "全卷未落入拆字篇核心玩法。"
                            ),
                            repair_hint="在本卷核心章节落实拆字篇偏旁拆解破局，避免退回前卷单一相面套路。",
                            details={"forbidden_rule": rule_s, "matched_chapters": phys_chs},
                        )
                    )
                continue

            kw_tokens = _extract_forbidden_keywords(rule_s)
            if not kw_tokens:
                continue
            hit_chs: List[int] = []
            hit_terms_by_ch: Dict[int, List[str]] = {}
            min_hits = 2 if len(kw_tokens) >= 2 else 1
            for sc in cur_scenes:
                ch = int(_scene_field(sc, "chapter", 0))
                txt = _scene_combined_text(sc)
                matched = [tok for tok in kw_tokens if tok in txt]
                if len(matched) >= min_hits:
                    hit_chs.append(ch)
                    hit_terms_by_ch[ch] = matched
            if hit_chs:
                findings.append(
                    OutlineFinding(
                        rule_id="OG_CROSS_VOLUME_FORBIDDEN_HIT",
                        severity="P1",
                        category="cross_volume_repeat",
                        chapters=tuple(sorted(hit_chs)),
                        evidence=(
                            f"触犯本卷蓝图禁用套路「{rule_s}」（涉及章 {sorted(hit_chs)}，"
                            f"命中词：{hit_terms_by_ch}）。"
                        ),
                        repair_hint=f"修改章号 {sorted(hit_chs)} 大纲，彻底移除前卷禁用套路「{rule_s}」。",
                        details={"forbidden_rule": rule_s, "hits": hit_terms_by_ch},
                    )
                )

    # 4D. Previous volume primary map location_id reuse
    if prev_volume_spec is not None and prev_volume_spec.map is not None:
        prev_loc = prev_volume_spec.map.location_id.strip()
        cur_loc = (
            volume_spec.map.location_id.strip()
            if (volume_spec is not None and volume_spec.map is not None)
            else ""
        )
        if prev_loc and prev_loc != cur_loc:
            reused_chs = [
                p.chapter for p in cur_profiles if p.location_id and p.location_id == prev_loc
            ]
            if len(reused_chs) >= 2:
                findings.append(
                    OutlineFinding(
                        rule_id="OG_CROSS_VOLUME_FORBIDDEN_HIT",
                        severity="P1",
                        category="cross_volume_repeat",
                        chapters=tuple(reused_chs),
                        evidence=(
                            f"第 {volume_index} 卷有 {len(reused_chs)} 章（{reused_chs}）原地复用上一卷主舞台 "
                            f"location_id={prev_loc!r}（{prev_volume_spec.map.name}）。"
                        ),
                        repair_hint=f"将章号 {reused_chs} 切换至本卷新地图舞台，禁止原地复用前卷主地图。",
                        details={"prev_location_id": prev_loc, "reused_chapters": reused_chs},
                    )
                )

    return findings


_FORBIDDEN_OUTLINE_HY4STD_RE = re.compile(
    r"(?:^|[/:_\-])hy4[-_.]?std(?:$|[/:_\-(])",
    re.IGNORECASE,
)


def find_forbidden_outline_judge_model_reason(model_id: str) -> Optional[str]:
    """Return a clear rejection reason if ``model_id`` is banned from outline-gate judging (incl. wb/hy4std)."""
    cleaned = str(model_id or "").strip()
    if not cleaned:
        return None
    if _FORBIDDEN_OUTLINE_HY4STD_RE.search(cleaned):
        return f"禁止使用 wb/hy4std 作为大纲预审裁判/白名单模型（收到 {cleaned!r}）"
    return find_forbidden_model_reason(cleaned)


def validate_outline_judge(
    judge: Any,
    *,
    allowed_models: Optional[Sequence[str]] = None,
) -> PairwiseJudge:
    """Validate optional strong-model arc precheck judge: cross-family rule + wb/hy4std hard ban."""
    if not isinstance(judge, PairwiseJudge):
        raise TypeError(
            "outline_gate judge must be a PairwiseJudge instance enforcing cross-family isolation, "
            f"got {type(judge).__name__}."
        )
    j_model = str(judge.judge_model or "").strip()
    w_model = str(judge.writer_model or "").strip()
    if not j_model or not w_model:
        raise LLMConfigurationError("judge must have non-empty judge_model and writer_model.")

    forbidden_judge = find_forbidden_outline_judge_model_reason(j_model)
    if forbidden_judge:
        raise LLMConfigurationError(
            f"大纲预审裁判模型被白名单政策禁止：{forbidden_judge}。"
        )
    forbidden_writer = find_forbidden_outline_judge_model_reason(w_model)
    if forbidden_writer:
        raise LLMConfigurationError(
            f"写手模型被白名单政策禁止：{forbidden_writer}。"
        )

    if allowed_models is not None:
        for m in allowed_models:
            bad_wl = find_forbidden_outline_judge_model_reason(str(m or ""))
            if bad_wl:
                raise LLMConfigurationError(
                    f"大纲预审模型白名单包含禁用模型：{bad_wl}。"
                )
        validate_workbuddy_model_allowed(
            j_model,
            allowed_models,
            context="outline_gate judge_model",
        )

    _check_same_or_same_family_models(j_model, w_model)
    return judge


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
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


def _outline_report_filename(volume_index: int) -> str:
    if not _is_strict_int(volume_index) or volume_index < 1:
        raise ValueError(f"volume_index must be an int >= 1, got {volume_index!r}.")
    return f"outline_gate_v{volume_index:04d}.json"


def load_outline_gate_locks(audit_dir: str | Path) -> Dict[str, Any]:
    """Strictly load ``audit_dir/outline_gate_locks.json`` (never silently ignores corruption)."""
    if audit_dir is None or (isinstance(audit_dir, str) and not audit_dir.strip()):
        raise ValueError("audit_dir must be a non-empty path.")
    lock_path = Path(audit_dir) / OUTLINE_GATE_LOCKS_FILENAME
    if not lock_path.exists():
        return {"volumes": {}}
    if not lock_path.is_file():
        raise ValueError(f"Expected regular file for outline gate locks at '{lock_path}'.")
    try:
        raw_text = lock_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to read '{lock_path}': {exc}") from exc
    if not raw_text.strip():
        raise ValueError(f"Corrupted {OUTLINE_GATE_LOCKS_FILENAME} at '{lock_path}': file is empty.")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Corrupted {OUTLINE_GATE_LOCKS_FILENAME} at '{lock_path}': invalid JSON ({exc})."
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("volumes"), dict):
        raise ValueError(
            f"Invalid {OUTLINE_GATE_LOCKS_FILENAME} at '{lock_path}': expected JSON object with 'volumes' dict."
        )
    return data


def save_outline_gate_result(
    audit_dir: str | Path,
    report: OutlineGateReport,
) -> Tuple[Path, Path]:
    """Atomically persist ``outline_gate_vXXXX.json`` and update ``outline_gate_locks.json``."""
    if not isinstance(report, OutlineGateReport):
        raise TypeError(f"report must be OutlineGateReport, got {type(report).__name__}.")
    audit_path = Path(audit_dir)
    locks = load_outline_gate_locks(audit_path)
    audit_path.mkdir(parents=True, exist_ok=True)

    report_path = audit_path / _outline_report_filename(report.volume_index)
    lock_path = audit_path / OUTLINE_GATE_LOCKS_FILENAME
    if not report.recorded_at:
        report.recorded_at = _now_shanghai_iso()
    report.report_file = str(report_path)
    report.lock_file = str(lock_path)

    _write_json_atomic(report_path, report.to_dict())

    judge_failed = bool(
        isinstance(report.judge_review, MappingABC)
        and report.judge_review.get("verdict") == "FAIL"
    )
    locks["volumes"][str(report.volume_index)] = {
        "volume_index": report.volume_index,
        "volume_title": report.volume_title,
        "chapter_start": report.chapter_start,
        "chapter_end": report.chapter_end,
        "outline_sha256": report.outline_sha256,
        "verdict": report.verdict,
        "passed": report.passed,
        "lock_state": report.lock_state,
        "p0_count": report.p0_count,
        "p1_count": report.p1_count,
        "p2_count": report.p2_count,
        "blocking_count": report.blocking_count,
        "judge_failed": judge_failed,
        "judge_model": (
            str(report.judge_review.get("judge_model") or "")
            if isinstance(report.judge_review, MappingABC)
            else ""
        ),
        "blocking_findings": [f.to_dict() for f in report.blocking_findings],
        "summary": report.summary,
        "report_file": str(report_path),
        "recorded_at": report.recorded_at,
    }
    locks["updated_at"] = report.recorded_at
    _write_json_atomic(lock_path, locks)
    return report_path, lock_path


def evaluate_volume_outline(
    *,
    volume_index: int,
    scenes: Sequence[SceneOutline | Mapping[str, Any]],
    prev_scenes: Optional[Sequence[SceneOutline | Mapping[str, Any]]] = None,
    volume_spec: Optional[VolumeSpec] = None,
    prev_volume_spec: Optional[VolumeSpec] = None,
    characters: Optional[Mapping[str, Any]] = None,
    foreshadows: Optional[Mapping[str, Any]] = None,
    blueprint: Optional[BookBlueprint] = None,
    judge: Optional[PairwiseJudge] = None,
    allowed_judge_models: Optional[Sequence[str]] = None,
    audit_dir: Optional[str | Path] = None,
    consecutive_sim_threshold: float = DEFAULT_CONSECUTIVE_SIMILARITY_THRESHOLD,
    consecutive_run_length: int = DEFAULT_CONSECUTIVE_RUN_LENGTH,
    window_size: int = DEFAULT_WINDOW_SIZE,
    intra_pair_clone_threshold: float = DEFAULT_INTRA_PAIR_CLONE_THRESHOLD,
    cross_sim_threshold: float = DEFAULT_CROSS_VOLUME_SIMILARITY_THRESHOLD,
) -> OutlineGateReport:
    """Run deterministic 5-dimension anti-repetition checks (+ optional strong-judge arc precheck)."""
    if not _is_strict_int(volume_index) or volume_index < 1:
        raise ValueError(f"volume_index must be an int >= 1, got {volume_index!r}.")
    if (
        scenes is None
        or isinstance(scenes, (str, bytes, bytearray))
        or not isinstance(scenes, SequenceABC)
        or len(scenes) == 0
    ):
        raise ValueError(f"Volume {volume_index}: scenes must be a non-empty sequence.")

    # Fail fast on forbidden/same-family judge BEFORE doing any work
    validated_judge: Optional[PairwiseJudge] = (
        validate_outline_judge(judge, allowed_models=allowed_judge_models)
        if judge is not None
        else None
    )

    ordered_scenes = sorted(scenes, key=lambda sc: int(_scene_field(sc, "chapter", 0)))
    ordered_prev = (
        sorted(prev_scenes, key=lambda sc: int(_scene_field(sc, "chapter", 0)))
        if prev_scenes
        else []
    )

    antagonist_ids = _collect_antagonist_ids(volume_spec, prev_volume_spec)
    bg_assets = _collect_background_assets(ordered_scenes)
    prev_bg_assets = _collect_background_assets(ordered_prev) if ordered_prev else set()
    fs_terms = _collect_foreshadow_terms(foreshadows, blueprint)

    cur_profiles = [
        extract_chapter_features(
            sc,
            characters=characters,
            antagonist_ids=antagonist_ids,
            background_assets=bg_assets,
            foreshadow_prop_terms=fs_terms,
        )
        for sc in ordered_scenes
    ]
    prev_profiles = [
        extract_chapter_features(
            sc,
            characters=characters,
            antagonist_ids=antagonist_ids,
            background_assets=prev_bg_assets,
            foreshadow_prop_terms=fs_terms,
        )
        for sc in ordered_prev
    ]

    findings: List[OutlineFinding] = []
    findings.extend(
        _check_consecutive_isomorphic(
            cur_profiles,
            consecutive_sim_threshold=consecutive_sim_threshold,
            consecutive_run_length=consecutive_run_length,
            window_size=window_size,
        )
    )
    findings.extend(
        _check_intra_volume_repeats(
            cur_profiles,
            intra_pair_clone_threshold=intra_pair_clone_threshold,
        )
    )
    findings.extend(
        _check_partner_instrumental_loops(
            cur_profiles,
            ordered_scenes,
            characters=characters,
            antagonist_ids=antagonist_ids,
        )
    )
    findings.extend(
        _check_cross_volume_repetition(
            cur_profiles,
            ordered_scenes,
            prev_profiles,
            volume_index=volume_index,
            volume_spec=volume_spec,
            prev_volume_spec=prev_volume_spec,
            cross_sim_threshold=cross_sim_threshold,
        )
    )

    judge_review_payload: Optional[Dict[str, Any]] = None
    if validated_judge is not None:
        compact_outlines = [
            {
                "chapter": p.chapter,
                "title": p.title,
                "location_id": p.location_id,
                "events": list(_scene_field(sc, "events", ()) or ()),
                "cliffhanger_hook": str(_scene_field(sc, "cliffhanger_hook", "") or ""),
                "extracted_features": {
                    "case_types": list(p.case_types),
                    "resolution_methods": list(p.resolution_methods),
                    "face_slap_modes": list(p.face_slap_modes),
                    "key_props": list(p.key_props),
                    "partner_roles": {k: list(v) for k, v in p.partner_roles.items()},
                },
            }
            for sc, p in zip(ordered_scenes, cur_profiles)
        ]
        prev_summary: Optional[Dict[str, Any]] = None
        if prev_volume_spec is not None or prev_profiles:
            prev_summary = {
                "prev_volume_card": prev_volume_spec.to_dict() if prev_volume_spec is not None else None,
                "prev_chapter_count": len(prev_profiles),
                "prev_pattern_distribution": dict(
                    Counter(b for p in prev_profiles for b in p.pattern_buckets)
                ),
            }
        det_summary = {
            "deterministic_finding_count": len(findings),
            "deterministic_findings": [f.to_dict() for f in findings],
        }
        judge_res: OutlineArcJudgeResult = validated_judge.outline_arc_review(
            compact_outlines,
            volume_card=volume_spec.to_dict() if volume_spec is not None else None,
            chapter_numbers=[p.chapter for p in cur_profiles],
            prev_volume_summary=prev_summary,
            deterministic_report=det_summary,
        )
        judge_review_payload = {
            "judge_model": validated_judge.judge_model,
            "writer_model": validated_judge.writer_model,
            "verdict": judge_res.verdict,
            "findings": list(judge_res.findings),
            "summary": judge_res.summary,
        }
        for jf in judge_res.findings:
            findings.append(
                OutlineFinding(
                    rule_id="OG_ARC_JUDGE_DEFECT",
                    severity=str(jf["severity"]),
                    category="semantic_arc_precheck",
                    chapters=tuple(int(c) for c in jf["chapters"]),
                    evidence=f"[{jf['type']}] {jf['evidence']}",
                    repair_hint=str(jf.get("repair_hint") or ""),
                    details={
                        "judge_type": jf["type"],
                        "judge_model": validated_judge.judge_model,
                    },
                )
            )

    # Sort findings deterministically by severity (P0 -> P1 -> P2), then first chapter, then rule_id
    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    findings.sort(
        key=lambda f: (
            sev_rank.get(f.severity, 9),
            f.chapters[0] if f.chapters else 0,
            f.rule_id,
        )
    )

    p0_count = sum(1 for f in findings if f.severity == "P0")
    p1_count = sum(1 for f in findings if f.severity == "P1")
    p2_count = sum(1 for f in findings if f.severity == "P2")
    blocking_count = p0_count + p1_count
    passed = blocking_count == 0
    verdict = "PASS" if passed else "FAIL"
    lock_state = OUTLINE_GATE_STATE_APPROVED if passed else OUTLINE_GATE_STATE_BLOCKED

    ch_start = cur_profiles[0].chapter
    ch_end = cur_profiles[-1].chapter
    vol_title = volume_spec.title if volume_spec is not None else f"第 {volume_index} 卷"
    outline_sha = compute_volume_outline_sha256(ordered_scenes)

    if passed:
        summary = (
            f"第 {volume_index} 卷《{vol_title}》（第 {ch_start}-{ch_end} 章，共 {len(cur_profiles)} 章）"
            f"大纲反重复门禁通过（P0=0, P1=0, P2={p2_count}）。"
        )
    else:
        top_rules = sorted({f.rule_id for f in findings if f.severity in BLOCKING_OUTLINE_SEVERITIES})
        summary = (
            f"第 {volume_index} 卷《{vol_title}》（第 {ch_start}-{ch_end} 章）大纲反重复门禁拦截："
            f"发现 {blocking_count} 项阻断问题（P0={p0_count}, P1={p1_count}, P2={p2_count}；"
            f"命中规则：{', '.join(top_rules)}），须改纲复检通过后方可进入正文写作。"
        )

    report = OutlineGateReport(
        volume_index=volume_index,
        volume_title=vol_title,
        chapter_start=ch_start,
        chapter_end=ch_end,
        chapter_count=len(cur_profiles),
        outline_sha256=outline_sha,
        verdict=verdict,
        passed=passed,
        lock_state=lock_state,
        p0_count=p0_count,
        p1_count=p1_count,
        p2_count=p2_count,
        blocking_count=blocking_count,
        findings=findings,
        chapter_profiles=cur_profiles,
        summary=summary,
        judge_review=judge_review_payload,
        recorded_at=_now_shanghai_iso(),
    )

    if audit_dir is not None:
        save_outline_gate_result(audit_dir, report)

    return report


def _slice_project_volume_scenes(
    project: NovelProject,
    volume: int,
    blueprint: Optional[BookBlueprint] = None,
) -> Tuple[List[SceneOutline], List[SceneOutline], Optional[VolumeSpec], Optional[VolumeSpec]]:
    vol_spec: Optional[VolumeSpec] = None
    prev_spec: Optional[VolumeSpec] = None
    if blueprint is not None:
        vol_spec = next((v for v in blueprint.volumes if v.index == volume), None)
        if volume > 1:
            prev_spec = next((v for v in blueprint.volumes if v.index == volume - 1), None)

    if vol_spec is not None:
        cur_scenes = [
            s
            for s in project.scenes
            if vol_spec.chapter_start <= s.chapter <= vol_spec.chapter_end
        ]
        if not cur_scenes:
            cur_scenes = [s for s in project.scenes if s.volume == volume]
    else:
        cur_scenes = [s for s in project.scenes if s.volume == volume]

    if prev_spec is not None:
        prev_scenes = [
            s
            for s in project.scenes
            if prev_spec.chapter_start <= s.chapter <= prev_spec.chapter_end
        ]
        if not prev_scenes and volume > 1:
            prev_scenes = [s for s in project.scenes if s.volume == volume - 1]
    elif volume > 1:
        prev_scenes = [s for s in project.scenes if s.volume == volume - 1]
    else:
        prev_scenes = []

    cur_scenes.sort(key=lambda s: s.chapter)
    prev_scenes.sort(key=lambda s: s.chapter)
    return cur_scenes, prev_scenes, vol_spec, prev_spec


def run_outline_gate(
    project: NovelProject,
    *,
    volume: int,
    blueprint: Optional[BookBlueprint] = None,
    judge: Optional[PairwiseJudge] = None,
    allowed_judge_models: Optional[Sequence[str]] = None,
    audit_dir: Optional[str | Path] = None,
) -> OutlineGateReport:
    """Evaluate a volume's outline inside a loaded ``NovelProject``."""
    if not _is_strict_int(volume) or volume < 1:
        raise ValueError(f"volume must be an int >= 1, got {volume!r}.")
    cur_scenes, prev_scenes, vol_spec, prev_spec = _slice_project_volume_scenes(
        project, volume, blueprint=blueprint
    )
    if not cur_scenes:
        available_vols = sorted({s.volume for s in project.scenes})
        raise ValueError(
            f"No outline scenes found for Volume {volume} (available volumes: {available_vols})."
        )
    return evaluate_volume_outline(
        volume_index=volume,
        scenes=cur_scenes,
        prev_scenes=prev_scenes or None,
        volume_spec=vol_spec,
        prev_volume_spec=prev_spec,
        characters=project.characters,
        foreshadows=project.foreshadows,
        blueprint=blueprint,
        judge=judge,
        allowed_judge_models=allowed_judge_models,
        audit_dir=audit_dir,
    )


def approve_volume_outline(
    project: NovelProject,
    *,
    volume: int,
    blueprint: Optional[BookBlueprint] = None,
    judge: Optional[PairwiseJudge] = None,
    allowed_judge_models: Optional[Sequence[str]] = None,
    audit_dir: Optional[str | Path] = None,
) -> OutlineGateReport:
    """Approve a volume's outline for prose writing; raises ``OutlineRepetitionGateError`` on any P0/P1."""
    report = run_outline_gate(
        project,
        volume=volume,
        blueprint=blueprint,
        judge=judge,
        allowed_judge_models=allowed_judge_models,
        audit_dir=audit_dir,
    )
    if not report.passed:
        raise OutlineRepetitionGateError(
            report.summary,
            volume_index=volume,
            report=report,
            report_file=report.report_file,
            lock_file=report.lock_file,
            blocking_findings=[f.to_dict() for f in report.blocking_findings],
        )
    return report


def assert_volume_outline_passed(
    project: NovelProject,
    *,
    volume: int,
    blueprint: Optional[BookBlueprint] = None,
    audit_dir: Optional[str | Path] = None,
) -> OutlineGateReport:
    """Enforce the non-bypassable pre-writing outline anti-repetition gate before prose generation.

    Always runs deterministic anti-repetition checks on the current volume outline (0 tokens).
    Also respects persistent judge-level BLOCKED locks in ``audit_dir/outline_gate_locks.json`` so
    an outline rejected by strong-model arc precheck cannot slip into writing without re-approval.
    """
    if not _is_strict_int(volume) or volume < 1:
        raise ValueError(f"volume must be an int >= 1, got {volume!r}.")

    cur_scenes, prev_scenes, vol_spec, prev_spec = _slice_project_volume_scenes(
        project, volume, blueprint=blueprint
    )
    if not cur_scenes:
        raise ValueError(f"No outline scenes found for Volume {volume}.")

    current_sha = compute_volume_outline_sha256(cur_scenes)

    # Check persistent lock registry strictly before writing (catches corrupted locks & strong-judge FAIL blocks)
    existing_entry: Optional[Dict[str, Any]] = None
    if audit_dir is not None:
        locks = load_outline_gate_locks(audit_dir)
        raw_entry = locks["volumes"].get(str(volume))
        if isinstance(raw_entry, dict):
            existing_entry = raw_entry

    # Always run deterministic gate on current outline (0 tokens, impossible to bypass)
    report = evaluate_volume_outline(
        volume_index=volume,
        scenes=cur_scenes,
        prev_scenes=prev_scenes or None,
        volume_spec=vol_spec,
        prev_volume_spec=prev_spec,
        characters=project.characters,
        foreshadows=project.foreshadows,
        blueprint=blueprint,
        judge=None,
        audit_dir=None,
    )

    if not report.passed:
        if audit_dir is not None:
            save_outline_gate_result(audit_dir, report)
        raise OutlineRepetitionGateError(
            f"禁止进入第 {volume} 卷正文写作：{report.summary}",
            volume_index=volume,
            report=report,
            report_file=report.report_file,
            lock_file=report.lock_file,
            blocking_findings=[f.to_dict() for f in report.blocking_findings],
        )

    # Even if deterministic checks pass, honor an unresolved strong-judge FAIL lock
    if existing_entry is not None:
        rec_state = existing_entry.get("lock_state")
        rec_verdict = existing_entry.get("verdict")
        rec_sha = str(existing_entry.get("outline_sha256") or "")
        rec_judge_failed = bool(existing_entry.get("judge_failed", False))
        if rec_state == OUTLINE_GATE_STATE_BLOCKED or rec_verdict == "FAIL":
            if rec_judge_failed:
                reason_tail = (
                    "当前大纲与强模型预审驳回版本完全一致（未改动）"
                    if rec_sha == current_sha
                    else "大纲虽已修改但尚未重跑 outline-check 解除强模型预审驳回锁"
                )
                raise OutlineRepetitionGateError(
                    f"禁止进入第 {volume} 卷正文写作：第 {volume} 卷大纲已被强模型预审锁定"
                    f"（{reason_tail}）。请修改大纲后重新运行 `xiaoshuo-bot outline-check --volume {volume}` 通过解锁。",
                    volume_index=volume,
                    report=report,
                    report_file=str(existing_entry.get("report_file") or ""),
                    lock_file=str(Path(audit_dir) / OUTLINE_GATE_LOCKS_FILENAME) if audit_dir else "",
                    blocking_findings=list(existing_entry.get("blocking_findings") or []),
                )
            # Previous deterministic-only block resolved by outline revision -> refresh lock to APPROVED
            if audit_dir is not None and rec_sha != current_sha:
                save_outline_gate_result(audit_dir, report)

    return report


__all__ = [
    "BLOCKING_OUTLINE_SEVERITIES",
    "ChapterFeatureProfile",
    "DEFAULT_ADJACENT_PAIR_P1_THRESHOLD",
    "DEFAULT_ADJACENT_PAIR_P2_THRESHOLD",
    "DEFAULT_CONSECUTIVE_P0_AVG_THRESHOLD",
    "DEFAULT_CONSECUTIVE_P1_AVG_THRESHOLD",
    "DEFAULT_CONSECUTIVE_RUN_LENGTH",
    "DEFAULT_CONSECUTIVE_SIMILARITY_THRESHOLD",
    "DEFAULT_CROSS_VOLUME_DIST_THRESHOLD",
    "DEFAULT_CROSS_VOLUME_SIMILARITY_THRESHOLD",
    "DEFAULT_CROSS_VOLUME_SINGLE_P1_THRESHOLD",
    "DEFAULT_INTRA_PAIR_CLONE_THRESHOLD",
    "DEFAULT_INTRA_VOLUME_SIMILARITY_THRESHOLD",
    "DEFAULT_WINDOW_SIZE",
    "DIMENSION_WEIGHTS",
    "OUTLINE_GATE_LOCKS_FILENAME",
    "OUTLINE_GATE_SEVERITIES",
    "OUTLINE_GATE_STATE_APPROVED",
    "OUTLINE_GATE_STATE_BLOCKED",
    "OutlineFinding",
    "OutlineGateReport",
    "OutlineRepetitionGateError",
    "approve_volume_outline",
    "assert_volume_outline_passed",
    "compute_chapter_similarity",
    "compute_volume_outline_sha256",
    "evaluate_volume_outline",
    "extract_chapter_features",
    "find_forbidden_outline_judge_model_reason",
    "load_outline_gate_locks",
    "run_outline_gate",
    "save_outline_gate_result",
    "validate_outline_judge",
]
