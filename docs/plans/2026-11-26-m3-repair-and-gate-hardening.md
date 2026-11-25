# M3 改造说明：返修流程闭环与全量门禁加固（R1–R7）

- **实施分支**：`feat/repair-and-gate-hardening`（基于 `feat/pipeline-v2` `6481d1d`）
- **日期**：`2026-11-26`
- **背景**：复盘第 1 卷 33 章试跑与人工返修暴露出的五类系统性漏洞（孤立返修脚本漏清理大纲与快照漂移、`volume-check` 漏扫单章门禁/卫生/哈希、阶段审 `strict_arc_review=False` 放行与相对章号错位、账实对账盲区、相邻章衔接断层），完成 7 张任务卡（R1–R7）系统级加固。

## 改造清单与对应模块

1. **R1 — 文本卫生规则收编与合规补漏**
   - `src/xiaoshuo_bot/sanitizers.py`：`ORG_LAW_ENFORCEMENT` 补齐 `警员` 与 `公安(?!部)`；新增正式函数 `scan_text_hygiene(...)`（`HYG_META_WORD`、`HYG_ASCII_PUNCT`、`HYG_BRACKET`、`HYG_CORNER_QUOTE`、`HYG_UNBALANCED_QUOTE`）。
   - `src/xiaoshuo_bot/checker.py`：接入 `check_text_hygiene`（非 `legacy` 轨道默认开启）。
2. **R2 — 账实对账确定性核心与扩纲 `reason` 强检**
   - `src/xiaoshuo_bot/ledger_audit.py`：角色姓氏屏蔽（防 `钱万顺`/`钱老板` 误判）、现金/粉丝/阴债事件锚点扫描与 `extract_chapter_ledger_manifest(...)`。
   - `src/xiaoshuo_bot/blueprint_planner.py`：扩纲校验强制非零 `ledger_mutations` 提供非空 `reason`。
3. **R3 — 相邻章衔接确定性核心与双向硬约束编译器**
   - `src/xiaoshuo_bot/continuity.py`：标准边界切片（N-1 尾 5 段 + N 头 6 段 + N 尾 3 段 + 大纲锚点）与 0-token 时段/钩子撞车/紧迫钩子未回应预检。
   - `src/xiaoshuo_bot/compiler.py`：为 `compile_scene_prompt` / `compile_rewrite_prompt` 增加 `prev_chapter_ending_constraint`、`next_chapter_opening_constraint`、`repair_directives`。
4. **R4 — 跨族强模型裁判扩展与 `arc_review` 真实章号修复**
   - `src/xiaoshuo_bot/judge.py`：新增 `ledger_alignment_review` 与 `continuity_review`；修复 `arc_review` 全书绝对章号校验与记账章号；升级 `volume_health_review` 对 `VH_05`/`VH_06` 审稿指令。
5. **R5 — `volume-check` 全量门禁升级**
   - `src/xiaoshuo_bot/volume_health.py`、`src/xiaoshuo_bot/cli.py`：默认全量开启 Stage 1E（逐章 `AITicChecker` + 合规 + 卫生 + 磁盘/元数据/快照哈希一致性）、Stage 1F（账实清单入 `VH_06`）、Stage 1G（相邻章衔接）、大卷分片强模型细审、`--fail-fast`（仅确定性失败 0-token 提前锁卷）与 `assert_previous_volume_unlocked` 防篡改硬验。
6. **R6 — 阶段审硬刹车、待修闭环与引擎透传**
   - `src/xiaoshuo_bot/engine.py`：封死 `strict_arc_review=False` 放行后续章路径；阶段审 `FAIL` 原子落盘返修单与持久待修锁并 0-token 拦截 `resume=True` 绕过；接入 `repair_context_by_chapter` 透传、单章确定性账实/衔接预检、可选跨族 `continuity_judge` 与公共 `rebuild_manuscript_artifacts(...)`。
7. **R7 — 正式 `xiaoshuo-bot repair` / `arc-check` 命令与全栈离线 E2E**
   - `src/xiaoshuo_bot/repair.py`、`src/xiaoshuo_bot/cli.py`：实现零残余大纲补丁、双向硬约束返修重写、`--calibrate-ledger`（只校准账本不重写正文）、`--sync-only`、`(N, N+1)` 冲突默认阻断（退出码 `3`）与显式 `--cascade-next`（`--max-cascade-depth` 默认 1、硬上限 3）、先内存全链重放验真再原子替换快照（失败零覆盖）与 `_archive` 自动备份；注册 `xiaoshuo-bot repair` 与 `xiaoshuo-bot arc-check` 子命令。
   - `tests/test_r7_repair_flow_e2e.py`、`deploy/deploy_remote.sh`：本地 `127.0.0.1` 回环全栈 E2E 验真并完成全部 R1–R7 云端测试注册。
