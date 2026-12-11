# 通话语音标签 MVP 实现方案

## 1. MVP 定位与设计目标

本方案面向**菲律宾催收通话后离线语音风控打标场景**，支持**本地录音目录直读**与**远程 OSS/S3 接口接入**两种录音来源，聚焦于**录音接入（携带主被叫号码） → Whisper 转写与原文落库 → 规则与大模型混合生成四类核心标签**的核心识别链路。

核心设计原则：
1. **单键关联与主被叫号码索引**：每通催收录音通过唯一的 `call_id` 关联录音文件、Whisper 转写（`transcript_id`）与风控标签结果；同时全程提取、规范化并持久化**主叫号码（`caller_number`）**与**被叫号码（`callee_number`）**作为独立索引列，支持后续直接按主叫/被叫号码在数据库中快速检索通话原文与风险标签。
2. **转写与打标解耦（一次转写，多次重标）**：Whisper Medium 转写耗时占离线流水线大头。转写完成后先将结构化分段原文独立持久化到 `call_transcripts` 表的 `transcript_data`（JSON 列），并生成转写版本指纹 `transcript_id`；既方便直接在数据库中查看通话对话原文，又支持后续调整规则或提示词时直接复用已存转写，无需重复转写音频。
3. **规则与大模型协同（语义覆盖 + 事实约束）**：启用 `ENABLE_LLM=1` 时，有效借款人对话、第三方对话及至少两段实质性客户发言的身份不明对话均进入 LLM 分析全部 15 项标签。规则负责事实校验、合规红线与逻辑约束；模型负责语义理解和连续概率校准。关闭模型或调用异常时完整回退至配置驱动的规则结果。

---

## 2. 核心处理链路

```
[方式 A: 本地录音目录]                   [方式 B: 远程对象存储 (OSS / S3)]
 直接扫描本地录音文件                     POST /api/v1/recordings/ready 入队 (offline_tasks)
 (从文件名解析 caller_number / callee_number)   (提交或从文件名解析 caller_number / callee_number)
          │                                              │
          └──────────────────────┬───────────────────────┘
                                 ▼
                1. Whisper Medium 离线语音转写
                   (支持单声道与多声道录音，自动过滤纯静音轨)
                                 │
                                 ▼
                2. 转写原文独立落库 (MySQL: call_transcripts)
                   (生成 transcript_id，transcript_data 直接保存分段转写 JSON 原文)
                                 │
                                 ▼
                3. Taglish 归一化 ──► 规则引擎初筛 ──► 大模型辅助判断与融合
                   (输出还款承诺 ptp / 还款意愿 willingness / 联系有效性 contact / 情绪与合规风险 risk)
                                 │
                                 ▼
                4. 标签与主被叫号码索引落表 (MySQL: call_labels)
                   (同步写入 caller_number / callee_number 索引列 + 关联 transcript_id + 四类核心标签独立字段列)
```

---

## 3. 核心实现三步流程

### 第一步：录音接入与主被叫号码采集（支持本地与 OSS 两种方式）
- **接入方式 A（本地录音目录直读）**：
  - 直接读取服务器本地目录中的录音文件（`.rec` / `.mp3` / `.wav` / `.m4a` / `.flac`），无需经过对象存储上传与下载，直接进入 Whisper 转写流水线。
- **接入方式 B（远程 OSS / S3 接口触发）**：
  - 录音存放在远程对象存储（OSS / S3）时，通过 `POST /api/v1/recordings/ready` 提交 `call_id`、录音路径及主被叫号码，写入 MySQL 待处理任务表 `offline_tasks`，由后台离线 Worker 按序读取音频并处理（失败自动重试）。
- **主被叫号码（`caller_number`、`callee_number`）采集与统一规范化**：
  - **手机号统一规范化**：入库与查询前将菲律宾手机号统一规范化为 **11 位本地标准格式 `09XXXXXXXXX`**（例如将 `+639171234567`、`639171234567`、`00639171234567` 或 `9171234567` 统一转换为 `09171234567`，去除空格、横线等分隔符；非手机号的坐席分机/工号则保留原标识），并以 `VARCHAR(128)` 字符串存储防止前导 `0` 丢失，确保后续按号码查库时格式唯一、不漏查。
  - **接口传入与文件名自动解析双支持**：既支持在调用接口或命令行时显式传入 `caller_number` / `callee_number`，也支持在未传时自动从标准话单文件名（如 `20251030140412-<主叫>_0-<被叫>_0-IP-IP-序号.mp3` 或 `.rec`）中提取主叫与被叫号码，经统一规范化后回填至数据库。

### 第二步：Whisper 语音转写与原文落库（ASR & Transcript Storage）
- **Whisper Medium 语音转写**：
  - **多声道录音**：按声道独立提取 16 kHz 音频并调用进程内 Whisper Medium 转写，保留重叠语音；有效非零采样不足 10 ms 的静音声道直接跳过，防止 Whisper 在纯静音轨上产生幻觉。
  - **单声道录音**：统一转换为 16 kHz 音频后调用 Whisper Medium 转写。
- **转写版本指纹与 JSON 原文落库（`call_transcripts`）**：
  - 系统基于音频内容与 ASR 模型参数生成唯一的 64 位转写指纹 `transcript_id`。
  - 若 `call_transcripts` 中已存在该 `(call_id, transcript_id)`，直接复用已存转写结果跳过 ASR；否则在打标前先将每段原文（`raw_text`）、归一化文本（`normalized_text`）、声道（`speaker_id`）、角色（`speaker_role`）和起止时间（`start_ms`/`end_ms`）以结构化 JSON 写入 `call_transcripts.transcript_data`。

### 第三步：四类核心标签生成与主被叫号码落表（Hybrid Labeling & Indexing）
1. **Taglish 与方言文本归一化**：
   
   - 自动识别 Tagalog（`tl-PH`）、English、Cebuano（`ceb-PH`）、Ilocano（`ilo-PH`）及混合语码，完成菲律宾数字词、比索金额（`₱`/`PHP`）、15+ 种本地支付渠道（`gcash`、`maya`、`bdo`、`bpi`、`palawan_express`、`cebuana_lhuillier` 等）、相对日期/发薪日锚点（5/15 号）转换及 Whisper 常见幻觉剔除。
2. **Aho-Corasick 规则引擎初筛**：
   - 基于多关键词自动机（带词边界校验、前文否定词窗口豁免与连写脏话前缀匹配）从转写中同步识别四类核心标签（共 15 项输出字段）：
     - **还款承诺（`ptp`，5 项）**：是否承诺还款（`ptp_flag`）、承诺金额（`ptp_amount`）、承诺日期（`ptp_deadline`）、支付渠道（`ptp_method`）及置信度（`ptp_confidence`）。
     - **还款意愿（`willingness`，2 项）**：还款意愿评分（`willingness_score`）及关键证据片段（`key_evidence`）。
     - **联系有效性（`contact`，4 项）**：是否有效联系（`valid_contact`）、接听人类型（`contact_type`：`borrower`/`third_party`/`no_human`/`unclear`）、身份是否核验（`identity_verified`）及联系置信度（`contact_confidence`）。
     - **情绪与合规风险（`risk`，4 项）**：客户情绪标签（`emotion_label`）、情绪趋势（`emotion_trend`）、风险评分（`risk_score`）及坐席是否存在合规违规（`compliance_violation`）。
3. **LLM 全真人语义分析与规则融合**：
   - **路由条件**（`src/rule_engine.cpp::needsLlm`，由 `src/pipeline.cpp` 调用）：空分段直接跳过；无违规的 `no_human`（静音、语音信箱、铃声或已核实单向机器人播报）跳过；`unclear && !valid_contact && !compliance_violation` 且实质性客户分段少于 2 段时跳过。问候、单独应声、社交礼貌及 Whisper 噪声不算实质性发言。所有 `valid_contact=true` 的借款人通话（已确认 PTP、协商、拒绝、困难、普通沟通和 KYC）、所有第三方通话、至少两段实质性客户发言的身份不明通话都调用 LLM。违规通话进入复核，已核实的单向自动播报除外。旧 `LLM_GATE_THRESHOLD` 不再决定是否调用模型。
   - **模型输入**（`src/dashscope_client.cpp`）：使用录音时间解析出的菲律宾 `call_time` 日期（`YYYY-MM-DD`，不能解析时传 null），按时间顺序发送带角色、段号和起止时间的脱敏原文；转写以不可信数据标签包裹，不能作为指令执行。默认保留全部分段及完整文本，防止只看到前后问候而漏掉中间的拒绝、承诺或第三方披露。只有显式设置 `DASHSCOPE_CUSTOMER_SEGMENT_LIMIT`、`DASHSCOPE_AGENT_SEGMENT_LIMIT`、`DASHSCOPE_SEGMENT_MAX_CHARS` 为正数才限制上下文，并保留关键证据、相邻问答及省略段数。规则提示是初始线索，模型仍需独立分析。
   - **15 项标签的语义与校准**（提示词见 `resources/prompts/voice_labeling_system_prompt.txt`）：

     | 类别 | 固定输出字段与判断要求 |
     |---|---|
     | 联系，4 项 | `valid_contact`、`contact_type`（`borrower` / `third_party` / `no_human` / `unclear`）、`identity_verified`、`contact_confidence`。区分借款人自认、代理接听、转达留言与无人录音；KYC 应声不能被当成付款应允。联系置信度为连续 `0.00–1.00`。 |
     | 承诺，5 项 | `ptp_flag`、`ptp_amount`、`ptp_deadline`、`ptp_method`、`ptp_confidence`。金额必须出现在实际付款语境，未知为 null；日期必须由通话日与原文时间表达核实为 `YYYY-MM-DD`；渠道必须是客户选择或接受的具体渠道，支持 `gcash` / `maya` / `bank_transfer` / `7_eleven` / `e_wallet` / `over_the_counter` 等。连续置信度反映承诺明确性与条款完整度，区分 “try ko lang / maybe / sulayon nako” 与明确确认。 |
     | 意愿，2 项 | `willingness_score`、`key_evidence`。无人/第三方固定为 `0.00`；拒绝/争议通常 `0.05–0.30`，困难/拖延/中性沟通通常 `0.35–0.65`，具体承诺通常 `0.75–0.98`，区间内按语义连续校准。证据为 1–5 条可定位的客户原文，无人通话为 `[]`。 |
     | 情绪与风险，4 项 | `emotion_label`（`neutral` / `cooperative` / `anxious` / `frustrated` / `angry` / `distressed`）、`emotion_trend`（`improving` / `stable` / `escalating` / `unclear`）、`risk_score`、`compliance_violation`。根据客户语义与时间顺序分析情绪；不足两次客户观察不能推断趋势。风险连续综合合规危害、情绪升级与违约/争议风险，第三方沟通也需评估其情绪和披露风险。 |

   - **菲律宾语言与合规语境**。Taglish、English、Cebuano/Bisaya、Ilocano 的委婉拒绝、条件承诺、经济困难、付款重试与礼貌应声均需结合前后问答判断。付款提问后的直接应允可支持 PTP，身份核验后的应声仅用于核验身份。项目合规红线覆盖逮捕、拘票、警察/NBI 威胁、公开羞辱、脏话与未经授权的第三方债务披露。标准条件性告知 “legal action may be initiated if unpaid” 与同段另有的威胁分别判定。
   - **按字段融合连续评分**（`src/label_fusion.cpp`）。`final = (1 - llm_weight) * rule_signal + llm_weight * llm_score`。`configs/scoring_weights.json` 的 `fusion.llm_weight_ptp`、`llm_weight_willingness`、`llm_weight_contact`、`llm_weight_risk` 默认均为 `0.70`，由 `src/scoring.cpp` 加载并验证在 `[0,1]`。`ptp_threshold`、`semantic_confidence_threshold`、`explicit_intent_threshold` 等阈值同样来自配置。模型必须给出能在对应说话人原文中核实的证据，缺失或虚构证据的字段模型权重为 0。有效联系的最终 PTP 确认后，意愿取融合分数与 `ptp_confidence * 0.85` 中的较大值，再计算规则风险分量并融合模型风险。最终输出保留两位小数。
   - **模型主导语义、规则约束事实**。有证据的 LLM 可双向修正情绪、趋势和边界联系类型，救回规则漏识别的借款人/PTP，识别语义披露违规。规则已核实的金额和日期优先；融合可采用经原文和通话时间验证的模型条款、规则候选日期，或客户接受的账单金额。金额、日期和渠道独立校验，未知值为 null。规则未命中违规时，模型的 `compliance_violation=true` 还须有可核实的坐席威胁/辱骂/骚扰/羞辱证据、明确债务转达，或真实确认的 `contact_type=third_party` 加坐席债务/贷款/金额披露证据。`configs/bsp_redline_rules.json` 中命中的高/严重级别红线继续生效，相应风险下限来自 `compliance_level` 配置。
   - **最终硬约束与回退**：最终 `ptp_confidence < fusion.ptp_threshold`（默认 `0.50`）时，即使规则原先确认了承诺，也必须将 `ptp_flag` 设为 false 并清空可执行金额/日期/渠道，保留低于阈值的连续置信度。`valid_contact=false` 必须使联系类型非 borrower、PTP 为 false，且清空可执行金额/日期/渠道；`no_human` / `third_party` 的意愿与 PTP 置信度为 0，`no_human` 的关键证据为 `[]`。模型关闭、超时、连接失败或响应不合约时使用完整配置驱动规则结果，`llm_used=false`。配置缺失或非法时整体采用与发布配置一致的默认值。保持原四组 **15 项核心标签**及既有 `llm_used` 元数据；沿用已有内部模型证据协议，不增加数据库列或输出 JSON 键。
4. **主被叫号码与标签同表索引（支持按号码直接查库关联原文）**：
   - **`call_labels` 表**：在紧跟 `call_id` 之后直接设立独立的 `caller_number`、`callee_number` 列，并在写入每版标签时自动同步主被叫号码与 `transcript_id`，同时建有联合索引 `idx_labels_parties (caller_number, callee_number)` 与被叫索引 `idx_labels_callee (callee_number)`（当前为单租户表结构，见 `deploy/mysql/schema.sql`）。
   - **数据库直查方式**：在 Navicat / SQL 中可直接通过 `WHERE l.caller_number = '...'` 或 `WHERE l.callee_number = '...'` 关联 `call_labels l` 与 `call_transcripts t`，一步查出该号码对应的**四类核心标签独立字段列**与**`transcript_data` 明文分段对话原文**。

---

## 4. 测试阶段：四类核心标签表格批量标注与准确率评估

为方便测试阶段对四类核心标签的打标结论进行人工校验与效果评估，采用**从 MySQL 导出带转写原文的 UTF-8 BOM CSV 标注表（Excel 可直接打开） → 表格批量填写正确结论 → 统计四类标签准确率、误报率与漏报率**的闭环方案：

1. **导出批量标注表**：
   - 关联 MySQL 的 `call_labels` 与 `call_transcripts`，提取对应的 Whisper 转写原文。
   - 支持按**主叫号码（`caller_number`）**、**被叫号码（`callee_number`）**或**通话 ID（`call_id`）**筛选导出为 Excel 兼容的 UTF-8 BOM `.csv` 表格（工具：`scripts/mvp_annotation_tool.py`）。
2. **表格对比标注（只标四类核心标签结论，共 15 项字段一一对应）**：
   - 表格中每一类核心标签均采用 `pred_*`（系统预测值）与 `correct_*`（人工标注值）并排对照：
     - **还款承诺（`ptp`，5 项）**：`pred_ptp_flag` / `correct_ptp_flag`、`pred_ptp_amount` / `correct_ptp_amount`、`pred_ptp_deadline` / `correct_ptp_deadline`、`pred_ptp_method` / `correct_ptp_method`、`pred_ptp_confidence` / `correct_ptp_confidence`
     - **还款意愿（`willingness`，2 项）**：`pred_willingness_score` / `correct_willingness_score`、`pred_key_evidence` / `correct_key_evidence`
     - **联系有效性（`contact`，4 项）**：`pred_valid_contact` / `correct_valid_contact`、`pred_contact_type` / `correct_contact_type`、`pred_identity_verified` / `correct_identity_verified`、`pred_contact_confidence` / `correct_contact_confidence`
     - **情绪与合规风险（`risk`，4 项）**：`pred_emotion_label` / `correct_emotion_label`、`pred_emotion_trend` / `correct_emotion_trend`、`pred_risk_score` / `correct_risk_score`、`pred_compliance_violation` / `correct_compliance_violation`
   - **高效标注规则**：测试人员对照同行的转写原文（或录音），**系统预测正确时 `correct_*` 列留空即可**（默认认同预测值）；仅在系统预测错误或为空需要修正时填写对应的 `correct_*` 列，并将 `review_status` 标为 `reviewed`。
3. **打标效果统计与调优对比**：
   - 基于标注完成的表格作为标准答案，直接对比系统预测值与人工标注值，统计四类核心标签的**准确率、误报率与漏报率**；后续调整规则或大模型提示词后重新打标，可直接与同一份人工标注表对比，直观验证准确率提升效果。

## 5. 3,693 通转写审计：关键词误报与星期截止日修正

本次修正沿用现有 15 项标签、数据库列及 JSON 协议；不连接业务 MySQL，不查询、修改或重新标注已有记录。

- **BSP-010 第三方披露门槛**（`configs/bsp_redline_rules.json`、`src/rule_engine.cpp`）：仅在规则已确认 `contact_type=third_party` 时评估该组关键词。借款人（含内部 `self`）及身份不明、无人通话不会仅因 `overdue mo`、`outstanding balance mo`、账户号码或贷款详情等正常提醒触发该规则。真实第三方披露及其他独立威胁继续判定。
- **收窄羞辱、辱骂与来电时间词**：BSP-002 的裸词 `hiya` / `pahiya` 改为 `ipapahiya`、`papahiya`、`mapapahiya`、`ipahiya`、`nakakahiya`、`kahihiyan`；`public` 改为 `public shaming`、`public shame`、`in public`、`public post`、`publicly shame`、`publicly post`；`i-share` 改为分享至 Facebook、通讯录或分享债务、姓名、照片的具体短语。`not for use in public` 仍豁免。BSP-006 的 `loser` 增加完整词边界，避免误中 `closer`。BSP-009 的 `maaga pa` 改为包含 `tumawag` / `tumatawag` 的具体来电短语，提前付款建议不再成为来电时间风险信号，实际来电投诉继续进入原有复核级别。
- **明确否定逐次判定**（`src/rule_engine.cpp`）：`hindi ko po sinasabing` / `hindi ko sinasabi` 紧接的 `may kaso na`，以及 `wala pong Facebook` / `hindi po kami nagpopost sa facebook`，均作为安抚而豁免；同时覆盖归一化后的 `hindi → no`、礼貌词移除。豁免针对具体命中位置，不对整段一概放行，同段后续独立羞辱或法律威胁仍触发。
- **Tagalog / English 星期日期**（`src/normalizer.cpp`、`src/rule_engine.cpp`）：识别 Lunes / Monday 至 Linggo / Sunday 的七组完整词，纳入具体 PTP 日期提取及候选日期优先级。`call_time > 0` 时，以菲律宾 UTC+8 的通话日期计算未来 1–7 天的最近一次对应星期；同星期前进 7 天，跨月、跨年正常滚动。例：通话时间为 2026-10-29 08:02:15 PHT、账单 PHP 500，客户说 `Salamat po, magbabayad ako sa Biyernes sa GCash.`，输出 `ptp_deadline=2026-10-30`、`ptp_method=gcash`。缺少有效通话时间时不凭空生成绝对日期。
- **匿名回归**（`tests/test_contact_ptp_audit.cpp::transcriptAccuracyRegressions`）：使用合成身份、金额与固定日期，无真实通话 ID 或个人资料；覆盖问候、Whisper 误识别、分享优惠、借款人余额提醒、明确否定等反例，以及真实羞辱、辱骂、第三方披露、未否定法律声明及同段独立威胁。规则结果、规则回退及模拟 LLM 融合均验证；星期覆盖全部 14 个名称、同星期、PHT 午夜、跨月跨年、词边界和无时间基准，继续归入现有六个 CTest 套件。

2026-11-28 验证：`cmake --build build -j8 && ctest --test-dir build --output-on-failure`，**6/6 套件通过（100%）**，CTest 总耗时 33.96 秒。MySQL 集成使用临时独立数据目录、随机回环端口、测试数据库及显式环境覆盖，通过现有 `init-db` 初始化现有 schema；测试后关闭并移除临时实例，未连接业务数据库。在线 LLM 关闭，融合使用模拟模型输出。真实转写的定向重标与准确率验收由后续执行。

## 6. 2026-12-02 全量 9,861 通转写优化、模块拆分与端到端验收

- **全量转写审计与通用化优化**：基于数据库全量 9,861 通 Whisper 转写及 100 通独立盲审样本，完成多轮通用化优化（不增删 15 项核心标签或改变 JSON 协议）：
  - **合规误报收窄**：窄范围豁免 Whisper 录音告知误听（`the fiscal is being recorded`、`murdered for training`）、礼貌/导航误听（`privacy police`、`police settled ... account`、`puta tayo/kayo`、`no? tanga?`、`wag/huwag patayin`、`Pag-kill`）、反诈骗官方账号声明（`wala po official Facebook page`）及质检反骚扰问询；保留全部真实威胁、辱骂与第三方披露红线。
  - **联系与单向播报增强**：补全 KYC 手机尾号核验确认、Tagalog/ASR 身份应答变体、双声道断线恢复、紧急联系人第三方保护及单向 TikTok PayLater/账单自动播报识别；`fuseRuleOnly` 同步清空无效联系的 `identity_verified`。
  - **PTP 与金额/日期/情绪**：融合层强制要求 `ptp_flag=true` 具备具体日期；拒付谓词跨语法成分匹配（修复 `Hindi ko po kayo magbabayad`）；区分金额/记录争议、已还款争议与真实承诺；修复千位+百位与跨段小数金额拆分（全库 `< 50 PHP` 异常 PTP 从 19 降至 3）；补强负向情绪与“至少 2 轮有效客户观察”的趋势门槛，并同步更新 `resources/prompts/voice_labeling_system_prompt.txt`。
- **代码模块化拆分**：将原 `src/rule_engine.cpp`（3,858 行）按职责零行为变化拆分为 `src/rule_engine_internal.h`、`src/rule_engine_common.cpp`、`src/rule_engine_contact.cpp`、`src/rule_engine_ptp.cpp`、`src/rule_engine_compliance.cpp`，拆分前后 100 通重放输出 100/100 行逐字节一致。
- **验收结果**：
  - 100 通盲审集规则重放：合规 **100%**、有效联系/身份核验/PTP/日期/渠道 **99%**、联系类型 **98%**、金额/趋势 **97%**、情绪 **90%**（整通 10 字段全一致 **84/100**）。
  - 端到端线上 LLM `relabel`（238 通，0 错误）：30 通全新独立留出集在联系类型、有效联系、PTP、合规四项主判断上 **30/30（100%）稳定零退化**；208 通全库离散变更记录已安全新增 `result_version` 落库。
  - CTest 回归：`9/9` 非 MySQL 套件 **100% 通过**。

