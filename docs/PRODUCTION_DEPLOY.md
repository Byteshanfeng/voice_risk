# Production Deployment & Release Runbook

This guide covers production configuration, deployment, monitoring, and canary rollout for `voice_risk_mvp`.

---

## 1. Topology & Resource Sizing

- **API + LLM Labeling Service (`http` / `relabel-batch`)**: Lightweight (~200–512 MB RAM). Can run on standard `2C 8G` ECS nodes alongside other services.
- **Whisper Medium ASR Worker (`offline-worker`)**: Requires **>= 4 GB free RAM** (and ideally a GPU such as NVIDIA T4/L4 for low latency). **Do not** co-locate Whisper Medium on `2C 8G` nodes that already have < 4 GB available memory; deploy ASR on a dedicated GPU/large-RAM node or use external ASR artifacts via `ASR_ARTIFACT_DIR`.

---

## 2. Production `.env` Checklist

Copy `.env.example` to `.env` (`chmod 600 .env`) and verify every required item before starting:

| Variable | Production Requirement |
| --- | --- |
| `HTTP_API_KEY` | **Required** (fail-closed). Generate via `openssl rand -hex 32`. |
| `HTTP_ALLOW_UNAUTHENTICATED` | Must be `0` (or unset). Never enable in production. |
| `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_USER` / `MYSQL_PASSWORD` | Dedicated least-privilege MySQL 8 account (no root). |
| `DASHSCOPE_BASE_URL` / `DASHSCOPE_API_KEY` / `DASHSCOPE_MODEL` | Commercial API endpoint & key with SLA (e.g., `deepseek-chat` or `qwen-plus`). |
| `WHISPER_INITIAL_PROMPT` | Keep empty `""` to prevent Whisper brand-list hallucinations during silence/noise. |
| `ASR_WORKERS` | `2`–`4` on GPU / multi-core nodes (shares one loaded Whisper model across threads, naturally overlapping OSS downloads with ASR). |
| `ASR_MAX_DURATION_SEC` | `300` (5 min cap prevents 10+ min outlier calls from blocking workers; set `0` for unlimited). |
| `OFFLINE_LEASE_SECONDS` | `600` (10 min; clamped `60..3600`) so extra-long 10+ min `.rec` files do not expire mid-ASR. |
| `FFMPEG_TIMEOUT_SECONDS` | `120`–`300` (clamped `5..3600`). |
| `S3_TIMEOUT_SECONDS` | `60` (handles 10+ MB `.rec` downloads over cross-region OSS). |
| `S3_ACCESS_KEY` / `S3_SECRET_KEY` | Dedicated RAM user with read-only access scoped to `S3_BUCKET_AUDIO`. |
| `S3_ALLOW_CROSS_BUCKET` | `0` (default). |
| `DASHSCOPE_BATCH_SIZE` | `5` (cuts prompt tokens by ~60% in batch/worker mode). |
| `LLM_SKIP_TRIVIAL_GREETING` | `1` (0-token short-circuit for pure empty/greeting transcripts). |
| `LOG_FORMAT` | `json` (JSONL structured logs for SLS/ELK/Loki). |

---

## 3. Build, Init & Launch

```bash
# 1. Build image and start services
docker compose build
docker compose up -d

# 2. Verify DB schema initialization and container health
docker compose ps
curl -fsS http://127.0.0.1:18090/health

# 3. Verify API authentication is enforced (must return 401 without key)
curl -i http://127.0.0.1:18090/api/v1/metrics

# 4. Verify metrics with API key (Prometheus text & JSON formats)
curl -fsS -H "Authorization: Bearer $HTTP_API_KEY" http://127.0.0.1:18090/api/v1/metrics
curl -fsS -H "Authorization: Bearer $HTTP_API_KEY" "http://127.0.0.1:18090/api/v1/metrics?format=json"
```

---

## 4. Monitoring & Alerts

Scrape `GET /api/v1/metrics` (with `Authorization: Bearer <HTTP_API_KEY>` or `X-API-Key`):

- **Queue backlog**: alert when `voice_risk_offline_tasks{status="pending"}` grows continuously or `status="failed"` increases.
- **Process/DB health**: alert on `/health` non-200 or `/api/v1/metrics` returning HTTP 500 (DB failure).
- **Logs (`LOG_FORMAT=json`)**: track `outcome=failure` / `level=ERROR`, `asr_ms` P95, `llm_ms` P95, and `tokens_per_call`.

---

## 5. Canary Rollout (Recommended 3–5 Days)

1. Route **500–1,000 calls/day** into `POST /api/v1/recordings/ready` (or `offline-worker`).
2. Monitor `/api/v1/metrics` failure rate (< 1%), P95 latency, and daily LLM token spend.
3. Sample **100 calls** from `call_transcripts` + `call_labels` after 48h to confirm no domain drift.
4. Ramp to full traffic once stable.

### Rollback

```bash
# Stop worker cleanly (waits up to stop_grace_period=10m for in-flight tasks)
docker compose stop worker api
# Check out previous release tag and restart
git checkout <previous-tag>
docker compose up -d --build
```
