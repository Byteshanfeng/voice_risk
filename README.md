# 菲律宾离线通话打标 MVP

从项目根目录运行命令。程序使用 C++20、CMake、pkg-config、MySQL 8、libmysqlclient、libcurl、OpenSSL、ffmpeg 和 ffprobe。Whisper 源码、cpp-httplib 和 nlohmann/json 已随项目提供。默认模型文件为 `third_party/whisper.cpp/ggml-medium.bin`，也可通过 `WHISPER_MODEL_PATH` 指定本地 Whisper Medium 权重。

## 构建和运行

```sh
cmake -S . -B build
cmake --build build -j
./build/voice_risk_mvp init-db
ctest --test-dir build --output-on-failure
./build/voice_risk_mvp batch samples/
```

程序读取项目根目录的 `.env`，已导出的环境变量优先。MySQL 默认连接 `127.0.0.1:3307` 的 `voice_risk_mvp`，用户名为 `voice_risk`。密码由 `MYSQL_PASSWORD` 提供。

`offline-worker`、`batch` 和 `relabel-batch` 共用标签队列。标签线程数 W 由 `LABEL_WORKERS` 控制（默认 4，范围 1–32），每批上限 B 由 `DASHSCOPE_BATCH_SIZE` 控制（默认 5，范围 1–20）。队列容量为 `max(2*W, B)`，每个线程最多持有 B 条，生产者最多额外准备一条。ASR 串行运行，标签线程各自持有数据库连接和 CURL 句柄。W 和 B 同时为 1 时录音同步处理。收到 SIGINT/SIGTERM 后停止接收新任务并排空队列，排队与处理期间持续续租。`batch` 按文件名顺序输出 JSON。

录音通过本地目录或远程 OSS/S3 接入后，先经 Whisper Medium 离线转写并将分段原文沉淀至 MySQL `call_transcripts` 表；随后不再经过旧规则引擎或规则融合层，统一直接调用 LLM 大模型输出完整结构化标签并落库至 `call_labels` 表（空转写或纯静音/噪声直接输出 `unavailable` 状态，不消耗模型调用）。

核心输出仅聚焦用户类型与 6 组关键词标签：
- **客户类型**：`customer_type`（`lending` / `gaming` / `both` / `other` / `unknown`）、`customer_type_confidence`。
- **借贷 / 游戏用户判断（`user_type`）**：`is_lending_user`、`is_gaming_user`，以及借贷 4 组（`L01`–`L04`）与游戏 2 组（`G01`–`G02`）的命中状态、命中标准关键词与原文证据。
- **查询过滤**：`GET /api/v1/calls` 支持 `caller_number`、`callee_number`、`call_id`、`customer_type` 组合筛选。

## 结构化日志与可观测性

应用日志写入 stderr 和可选日志文件。CLI 和 worker 仍将业务结果写入 stdout。Docker 的 `json-file` 会同时采集两个流，业务结果可能包含主被叫号码，日志中的通话标识和对象键可能包含录音路径。只分析运行日志时按 `stream=stderr` 筛选。通过 `.env` 或进程环境变量配置以下选项。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | `DEBUG`、`INFO`、`WARN`、`ERROR`，忽略大小写；无效值采用 INFO |
| `LOG_FORMAT` | `text` | `text` 或 `json`；json 每行一个 JSON 对象，可接入 ELK/Loki/SLS |
| `LOG_FILE` | 空 | 空值仅输出 stderr；设置后同时写入指定文件，父目录必须存在且可写 |
| `LOG_MAX_BYTES` | `52428800` | 单文件 50 MiB；下一行会超限时先轮转，单条超大日志保持完整，在下一次写入时轮转 |
| `LOG_BACKUP_COUNT` | `5` | 保留 `.1`（最新）至 `.N`，范围 0–1000；0 表示轮转时丢弃旧文件 |
| `LOG_STDERR` | `1` | 仅在设置 LOG_FILE 时，0 关闭 stderr；文件打开、写入或轮转失败时仍回退到 stderr |

数值配置无效时使用默认值，`LOG_MAX_BYTES` 必须为正整数；`LOG_FORMAT` 无效时使用 text。配置在首次日志时读取，主程序在加载 `.env` 后调用 `configureLoggerFromEnv()`；嵌入调用者可显式调用此函数重载。不要在日志线程运行期间修改进程环境变量。文件轮转由进程内互斥锁保护；多个进程应各用独立的 LOG_FILE，或通过 stderr 交给日志采集器。

```sh
LOG_FORMAT=json LOG_LEVEL=INFO ./build/voice_risk_mvp offline-worker >results.jsonl 2>events.jsonl
# 同时输出到 stderr 和轮转文件：
LOG_FILE=/var/log/voice-risk/worker.log LOG_MAX_BYTES=52428800 LOG_BACKUP_COUNT=5 ./build/voice_risk_mvp offline-worker
```

日志包含 UTC 毫秒时间、级别、线程 ID、组件和当前线程的关联标识。提交录音后，用响应头 `X-Request-Id` 搜索 HTTP 访问日志中的 `request_id`，从该事件取得 `call_id`，再用它查询 worker 的 `task_id`、执行次数 `attempt` 和失败原因。HTTP 请求标识只在请求内有效。请求体解析失败或没有有效长度的通话标识时，访问日志可能只有 `request_id`。

流水线记录下载、ASR（含段数与缓存命中）、LLM、数据库保存与总耗时。单通完成日志的 `total_ms` 包含标签队列等待时间。`batch completed` 记录目录内支持的录音数 `total`、成功数 `succeeded`、失败数 `failed`、未处理数 `unprocessed` 和整批耗时 `total_ms`。

Whisper 和 GGML 的常规诊断在 `LOG_LEVEL=DEBUG` 时可见，警告和错误保留原级别。FFmpeg 和 FFprobe 的诊断按进程合并，`detail` 最多采集前 4096 字节，超出时标记 `truncated=true`。进程退出状态记录在 `exit_code`。

日志文件首次写入失败时，stderr 会收到一条 `component=logger` 的 ERROR，`operation` 区分打开文件（`open`）、轮转（`rotate`）和写入（`write`）。同一故障期间原始事件持续回退到 stderr。恢复写入时会在 INFO 或 DEBUG 级别报告一次 `log file recovered`。

HTTP 响应增加 `X-Request-Id`：长度 1–128、仅含字母、数字、点、下划线或短横线的传入 ID 原样回传，其余情况生成新 ID。访问日志记录 method、path、status、latency_ms 和 remote_addr；延迟统计至响应准备完成。访问日志不包含查询参数、请求/响应正文或认证头。存储日志仅记录去除 URL 用户信息、查询参数和片段后的 host/key，LLM 日志记录模型、状态码、尝试次数、耗时、批量大小及服务端返回的 Token 用量。不要在对象键或关联 ID 中放置凭据。

日志边界会递归遮盖凭据字段、认证头文本和配置中已知的密钥值，包括 DASHSCOPE_API_KEY、S3_ACCESS_KEY、S3_SECRET_KEY、HTTP_API_KEY、MYSQL_PASSWORD 及 MinIO 兼容配置。文本与 JSON 均转义换行，避免消息破坏行边界；每条记录在同一互斥锁内写入并 flush。

## Docker 部署

Compose 提供 MySQL 8.4、HTTP API 和 CPU 转写 worker。首次启动会等数据库就绪，再运行 `init-db` 建表。任务、转写和标签保存在 MySQL 命名卷中，执行 `docker compose down` 后仍会保留。

**在服务器上构建。** 将项目放到安装了 Docker Engine 和 Compose 的服务器，在项目根目录准备配置和录音目录。

```sh
test -f .env || install -m 600 .env.example .env
mkdir -p recordings
```

- 首次启动前，在 `.env` 设置独立的 `MYSQL_PASSWORD` 和强随机 `HTTP_API_KEY`（可用 `openssl rand -hex 32` 生成；`compose.yaml` 强制要求两项非空）。Compose 自动将应用连接到 `mysql:3306`，数据库端口仅供容器访问。已有数据卷会沿用初始化时的账号和密码。
- 从源码构建前，将 Whisper Medium 权重放到 `third_party/whisper.cpp/ggml-medium.bin`。该文件约 1.4 GiB，未纳入 Git。构建会将它复制到镜像内的 `/models/ggml-medium.bin`，同时打包 VAD 模型、提示词与标签结构文件。更换内置权重后需要重新构建镜像。
- Compose 固定使用镜像内的权重。宿主机上的 `WHISPER_MODEL_PATH` 仅供直接运行本地程序使用。`RECORDINGS_DIR` 中的录音需要允许容器用户（UID 65532）读取。
- 使用 DashScope 或 S3 时，在 `.env` 填写密钥和容器可访问的端点。如果仅处理本地录音，设置 `S3_ENABLED=0`，并确保已配置 `DASHSCOPE_BASE_URL`、`DASHSCOPE_MODEL` 和 `DASHSCOPE_API_KEY`。

```sh
docker compose up -d --build
docker compose ps -a
curl -fsS http://127.0.0.1:18090/health
```

健康接口返回 `{"status":"ok"}`，`init-db` 正常结束时退出码为 0。默认只在服务器的 `127.0.0.1:18090` 发布 API，宿主机监听地址和端口可通过 `HTTP_HOST`、`HTTP_PORT` 修改。

**在本机打包后上传。** 例如从 Mac 打包到支持 AVX2、FMA、F16C 和 BMI2 的 x86-64 Linux 服务器，可在项目根目录导出镜像。ARM64 服务器将平台改为 `linux/arm64`。

```sh
docker buildx build --platform linux/amd64 -t voice-risk-mvp:local \
  --output type=docker,dest=/tmp/voice-risk-mvp.tar .
```

将镜像包、`compose.yaml` 和 `.env.example` 复制到服务器同一目录，按上文准备 `.env` 和录音目录。服务器无需单独部署 Whisper 权重。MySQL 镜像会在首次启动时拉取。

```sh
docker load -i voice-risk-mvp.tar
docker run --rm --entrypoint sh voice-risk-mvp:local -c 'test -r "$WHISPER_MODEL_PATH" && sha256sum "$WHISPER_MODEL_PATH"'
docker compose up -d --no-build
```

**提交本地录音。** 将文件放入 `RECORDINGS_DIR` 后，接口的 `audio_path` 使用 worker 内的路径。例如宿主机的 `recordings/call.wav` 对应 `/recordings/call.wav`。Compose 在 API 和 worker 中显式设置 `AUDIO_LOCAL_ROOT=/recordings`，并共享只读挂载。直接运行二进制时，必须在两端显式设置同一允许目录；默认拒绝排队任务读取本地文件，也拒绝符号链接逃逸。CLI `run` 和 `batch` 仍可直接读取本地文件。

```sh
curl -fsS http://127.0.0.1:18090/api/v1/recordings/ready \
  -H "Authorization: Bearer $HTTP_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"call_id":"call-001","audio_path":"/recordings/call.wav"}'
docker compose logs --tail=50 worker
```

也可以用 `docker compose run --rm worker batch /recordings` 批处理。导出标注数据时，执行 `docker compose exec api python3 scripts/mvp_annotation_tool.py export --output /tmp/review.csv`，再用 `docker compose cp api:/tmp/review.csv ./review.csv` 取回文件。

## 命令行模式

| 命令 | 用途 |
|---|---|
| `init-db` | 根据 `deploy/mysql/schema.sql` 初始化数据库。 |
| `run <audio> [call_id [caller_number [callee_number]]]` | 处理一个文件。默认通话 ID 为去掉最后一层扩展名的文件名。 |
| `batch <directory>` | 扫描该目录中的五种录音格式，每通成功录音输出一行结果 JSON。 |
| `relabel <call_id> [transcript_id]` | 从 MySQL 分段转写重标。省略指纹时使用最新转写。每次重标新增标签版本。 |
| `relabel-batch <call_id_file>` | 按文件中的 `call_id` 列表以 `LABEL_WORKERS` 并发批量重标（复用进程内转写缓存与 HTTP 长连接）。 |
| `http` | 启动 HTTP 接口，监听地址和端口由 `HTTP_HOST` 和 `HTTP_PORT` 设置。 |
| `offline-once` / `offline-worker` | 领取一条任务或持续处理。任务租期由 `OFFLINE_LEASE_SECONDS` 控制（默认 600 秒 / 10 分钟，范围 60..3600），心跳按租期动态续租（`clamp(lease/3, 10, 60)` 秒）。失败后间隔 5 秒重试，最多尝试三次。 |

录音按实际文件头识别。版本 3 的分包 REC（文件头为 `FF FF 00 03`）在 worker 内按方向还原音轨，支持 PCMU、PCMA 和 G.729，保留两侧起始偏移和缺包间隔。未知的 RTP 编码会返回错误。以 `.rec` 命名的普通音频仍交由 FFmpeg 探测。

多声道录音按轨独立转写，过滤静音轨。打标时根据整轨的坐席话术及语音信箱提示推断角色。只有一轨有语音时，根据前后问答逐段识别。

统一由大模型执行打标，需配置 `DASHSCOPE_BASE_URL`、`DASHSCOPE_MODEL` 和 `DASHSCOPE_API_KEY`（兼容所有 OpenAI Chat Completions 接口，支持 DashScope `qwen-plus`/`qwen-turbo`/`qwen-flash` 以及 DeepSeek `deepseek-chat` / `workbuddy-ai/deepseek-v4.1-flash` 等模型），系统提示词、Few-shot 示例与输出 Schema 分别位于 `resources/prompts/voice_labeling_system_prompt.txt`、`resources/prompts/voice_labeling_fewshot.json` 与 `resources/schemas/voice_risk_label_schema.json`。默认超时 60 秒、最大输出 512 tokens、可重试错误及偶发 JSON 格式异常自动重试 2 次；若最终失败则报错进入队列重试，不静默写假标签。

### 省 Token 优化机制（已内置，按环境变量可调）
1. **紧凑输出协议 + 服务端还原**：模型仅输出命中组 `{"t","c","h":[...]}`（未命中仅约 15 tokens），由 C++ 确定性展开为完整 6 组 JSON 落库，并强制做 6 组规范词白名单映射与 `到期` 双组同步。
2. **多通合并**。三个批处理入口共享系统提示词。首条入队满 `DASHSCOPE_BATCH_WAIT_MS`（默认 2000 毫秒）或队列关闭即发送未满批次。合并后的用户消息受 `DASHSCOPE_BATCH_MAX_BYTES`（默认 6000 字节）约束。单条消息超过该值一半、含 CALL 标记、使用完整 Schema 或附带示例时按单通处理。此限制只决定分批，不缩短转写。
3. **极简 Prompt + 行式对话合并 + 智能长文本截断**：固定系统提示词（利于服务端 Prompt Caching）、默认 `DASHSCOPE_FEWSHOT_COUNT=0`、合并同声道碎片、超长转写按 `DASHSCOPE_MAX_TRANSCRIPT_CHARS=6000` 保留头尾及中段高价值线索行。
4. **空音/纯寒暄 0-Token 短路 + 持久化缓存**：空/纯静音转写直接判 `unavailable`，极短纯寒暄（`LLM_SKIP_TRIVIAL_GREETING=1`）直接判 `unknown`，重复转写命中 SHA-256 内存/磁盘缓存（`LLM_TRANSCRIPT_CACHE=1` / `LLM_CACHE_FILE`），均为 0 Token。
5. **DeepSeek 批量推理**。使用配置的 WorkBuddy 端点和 `DASHSCOPE_MODEL=workbuddy-ai/deepseek-v4.1-flash` 时，默认在多通请求中附加 `reasoning_effort=none`。设置 `DEEPSEEK_BATCH_NO_REASONING=0` 或 `DASHSCOPE_DISABLE_THINKING=0` 可关闭此优化。单通请求保留原有模型设置，复核可能产生推理 Token，需为 `DASHSCOPE_MAX_TOKENS` 留出余量。
6. **逐通校验**。批量返回的编号缺失或重复、结构异常、关键词无效、命中证据无法在本通输入中定位、遗漏明显的贷款、支付渠道或游戏平台线索、同时命中利息和零利息，或置信度低于 `DASHSCOPE_ESCALATE_THRESHOLD`（默认 0.70）时，单独重新请求该通。单通仍低于阈值且另配了升级模型时再升级。每通独立保存和处理失败。鉴权失败和重试耗尽的限流、服务端故障不会触发整批逐通重发。
7. **并发去重**。启用缓存时，进程内相同的请求共享计算结果。缓存键包含服务端地址、模型、策略和脱敏后的完整消息，单通与批量采用不同的键。升级后旧缓存自然失效。磁盘缓存默认关闭，启用时应保护其中的证据文本。

### 验证 Token 用量与分类

以下命令会调用配置的真实模型，仅使用 `tests/fixtures/token_eval.json` 中的合成样本，关闭本地缓存，不访问 MySQL。常规 CTest 不会执行这项评测。将两次结果的末行及每条命中词、证据对照检查。设置 `DASHSCOPE_BATCH_SIZE=1` 可让批处理恢复逐通模式。

```sh
for size in 1 5; do
  LOG_FORMAT=json ./build/test_mvp --token-eval "$size" > "build/eval-$size.jsonl" 2> "build/usage-$size.jsonl"
  tail -1 "build/eval-$size.jsonl"
done
```

按 `LLM request completed` 事件累加 `total_tokens`，包含所有有用量记录的重试和单通复核，再除以样本数。日志中的 `tokens_per_call` 只反映单个请求的均摊值。`cached_tokens` 与 `reasoning_tokens` 按服务端返回值记录，已包含在相应输入和输出中。接口未报告的用量无法统计。

```sh
./build/voice_risk_mvp relabel "$CALL_ID" "$TRANSCRIPT_ID"
```

## 使用 Kaggle 转写结果

可用 `scripts/pack_kaggle_asr.py` 将选定录音和项目的 ASR 源码打包。输入清单为 JSON 数组，每项的 `path` 是文件在 `samples/` 下的相对路径。上传到私有 Kaggle Dataset 并挂到双 T4 Notebook 后，在 Notebook 运行包里的脚本。

```sh
python3 <挂载目录>/kaggle_asr.py <挂载目录> /kaggle/working
```

下载 `whisper-transcripts.zip`，解压到本地目录，启动处理这些录音的正式 worker 时设置 `ASR_ARTIFACT_DIR` 指向该目录。应在对应转写全部准备好后领取任务。worker 会将录音的 SHA-256 与文件名及转写元数据匹配，检查模型配置，保留原文、声道、时间戳和置信度，并按正常流程写入 `call_transcripts` 和 `call_labels`。外部转写在接口中标记为 `asr_source=external`。配置外部目录后，结果缺失或检查失败会进入任务重试流程，禁止回退到本地 Whisper。

## HTTP 与对象存储

| 接口 | 输入和结果 |
|---|---|
| `GET /health` | 返回服务状态。 |
| `POST /api/v1/recordings/ready` | JSON 包含 `call_id` 及 `audio_path` 或 `audio_object_key`，可附主被叫号码和 `call_time_epoch`。新增任务返回 202，相同提交返回 200，同一标识的元数据冲突返回 409。 |
| `GET /api/v1/calls` | 可按 `caller_number`、`callee_number`、`call_id`、`customer_type` 筛选，用 `limit`（1..500）、`offset`（0..10000）分页。`calls` 数组每项含最新标签及对应的 `transcript_data`。 |
| `GET /api/v1/calls/{call_id}/transcript` | 返回分段转写、指纹和主被叫号码，支持可选 `?transcript_id=<id>` 指定转写版本。 |
| `GET /api/v1/metrics` | 返回任务队列状态、最新标签分布与转写总数的 Prometheus 指标（加 `?format=json` 返回 JSON）。 |

所有 `/api/v1/*` 请求默认启用鉴权（Fail-Closed）：设置 `HTTP_API_KEY` 后须携带 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`，未设置密钥时默认返回 401（本地开发需显式设置 `HTTP_ALLOW_UNAUTHENTICATED=1` 才放行）；`/health` 保持公开。上方 curl 示例使用已导出到当前 shell 的 `HTTP_API_KEY`。

查询参数中的加号应编码为 `%2B`。远程任务可使用桶内对象键、`s3://bucket/key` 或 `oss://bucket/key`，配置 `S3_ENDPOINT`、`S3_REGION`、`S3_BUCKET_AUDIO`、`S3_ACCESS_KEY` 和 `S3_SECRET_KEY`。URI 中的桶必须符合 S3 命名规则；默认只允许下载 `S3_BUCKET_AUDIO` 中的对象，跨桶需要显式设置 `S3_ALLOW_CROSS_BUCKET=1`。HTTP 路径拒绝控制字符、`#`、`?` 和目录穿越。

`S3_ADDRESSING_STYLE=auto` 对 Alibaba Cloud OSS（`*.aliyuncs.com`）和已带桶名前缀的端点采用虚拟主机寻址，其他端点（例如 MinIO）采用路径寻址。也可显式指定 `virtual` 或 `path`。例如 OSS 可设置 `S3_ENDPOINT=https://oss-ap-southeast-6.aliyuncs.com`、`S3_BUCKET_AUDIO=my-audio-bucket`、`S3_REGION=ap-southeast-6`，请求发往 `https://my-audio-bucket.oss-ap-southeast-6.aliyuncs.com/key`；已含桶名前缀的端点不会重复添加桶名。端点须支持 AWS SigV4 GET/PUT。路径模式保留端点的基础路径。

下载默认上限为 256 MiB（`S3_MAX_DOWNLOAD_BYTES=268435456`），`S3_TIMEOUT_SECONDS` 代码默认 30 秒（`.env.example` 推荐生产设为 60 秒），`S3_CA_BUNDLE` 可指定自定义 CA 文件，TLS 验证始终开启。FFmpeg 和 FFprobe 每次调用受 `FFMPEG_TIMEOUT_SECONDS` 限制（默认 120 秒，范围 5..3600）；超时会强制结束并回收子进程。API 收到 SIGINT/SIGTERM 后停止接收请求并等待 HTTP 工作线程退出，Compose 为 worker 保留 10 分钟（`stop_grace_period: 10m`）完成在途任务。

## 批量标注和评估

导出工具使用系统的 `mysql` 命令和 Python 3 标准库，按通话关联最新标签与对应的 Whisper 原文。可组合使用 `--caller-number`、`--callee-number`、`--call-id`、`--customer-type` 和 `--limit` 筛选。

```sh
python3 scripts/mvp_annotation_tool.py export --limit 400 --output build/review.csv
python3 scripts/mvp_annotation_tool.py evaluate --input build/review.csv --output build/evaluation.json
```

用表格软件打开 UTF-8 BOM CSV 时，将号码和标识列按文本导入。6 个 V2.0 字段（`customer_type`、`customer_type_confidence`、`is_lending_user`、`is_gaming_user`、`matched_groups`、`matched_keywords`）各有相邻的 `pred_*`、`correct_*` 列。预测正确时留空修正列，需要清空可空值时填 `null`，`matched_groups`/`matched_keywords` 用 JSON 字符串数组（集合判等，与顺序无关）。核对整行后将 `review_status` 设为 `reviewed`。

评估只统计已复核行，逐字段报告准确率、误报率和漏报率，并按 `customer` / `lending` / `gaming` / `keywords` 四组报告整组完全匹配率。分母为零时显示 `null`。
