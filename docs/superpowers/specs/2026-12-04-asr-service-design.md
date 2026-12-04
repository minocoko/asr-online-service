# SenseVoiceSmall 在线 ASR 服务 — 设计规格 v1.0

日期：2026-12-04
状态：待用户评审（评审通过后才进入实现计划）

## 1. 背景与目标

建一个**独立通用 ASR HTTP API**，在阿里云 ECS 上常驻运行，模型为 `iic/SenseVoiceSmall`，推理栈为 FunASR + PyTorch CPU。

- 首个接入方：courses-rocks-web「跟读 · 语音转写」的 `local` 座。**必须先跑 A/B 达标才切换**，不达标就只作为通用 API 存在。
- 后续接入方：课文流水线配音初筛（`audio_review.py --stage filter`），本规格只保证 API 契约与后处理口径兼容，不改调用方代码。
- 开发方式：VS Code Remote-SSH 直连 ECS；代码、venv、模型、日志全部只在 ECS 上，本机零大文件。

## 2. 范围

### 2.1 做
- HTTP 服务（Python 标准库 `http.server`，不引 Web 框架）
- Bearer 鉴权、12 MB 请求上限、时长上限、错误码
- FunASR `AutoModel` 单例 + 串行锁 + `rich_transcription_postprocess`
- 浏览器录音 `audio/webm;codecs=opus` / `audio/mp4` 经 ffmpeg 转 16 kHz 单声道 wav
- systemd 常驻服务 + ECS 现有 nginx 直接对外 HTTPS（只加一个 conf，复用已有通配符证书）
- ECS 初始化脚本、模型下载脚本（需显式确认才执行）
- A/B 验收脚本（20 缺陷 + 9 干净样本）
- mock 推理层的单元测试（不加载模型即可跑）

### 2.2 不做
- 不改 courses-rocks-web（Worker 换 URL、`audio_review.py` HTTP 化均为后续独立任务）
- 不内置判据：跟读逐字对照、课文同音容忍 diff 都在调用方
- 不做流式 WebSocket、热词、时间戳、置信度（SenseVoice 本身不提供）
- 不用 Docker
- 不依赖 Cloudflare / Tunnel / certbot：ECS 现有 nginx + 通配符证书直接反代
- 不在本机下载 torch / 模型

## 3. 对外契约

### 3.1 `GET /health`
- 不鉴权；`200 {"status":"ok"}`
- 不回显模型路径、版本、密钥

### 3.2 `POST /v1/audio/transcriptions`
- 鉴权：`Authorization: Bearer <ASR_API_KEY>`；`ASR_REQUIRE_KEY=1` 时缺失或错误一律 `401`
- `Content-Type`：`audio/*` 或 `application/octet-stream`；其他 `415`
- Body：**裸音频字节**（不是 multipart / JSON），上限 12 MB（与 Worker `MAX_AUDIO_BYTES` 一致）
- 查询参数 `language`：可选 `zh`（默认）/ `auto` / `en` / `ja` / `ko` / `yue`
  - 跟读座不传该参数 → 走默认 `zh`
  - 课文初筛后续 HTTP 化时必须显式传 `language=zh`，保证与现役 `generate(language='zh')` 一致
- 成功：`200 {"text": "<非空字符串>"}`。不返回其他必需字段（Worker 的 `parseLocalText()` 只取 `text`）
- 错误体统一 `{"error": "<code>"}`：
  - `400 bad_request`（参数非法 / 空 body）
  - `401 unauthorized`
  - `413 payload_too_large`（>12 MB 或解码后时长 >600 秒）
  - `415 unsupported_media_type`
  - `500 inference_error`（不回显异常栈、不回显密钥）
  - `503 model_not_ready`
- 请求体只在临时文件中转，`finally` 删除；日志不记录 body、不记录 key

### 3.3 调用方映射
| 调用方 | 请求 | 使用的响应字段 |
|---|---|---|
| 跟读 Worker `transcribeLocal()` | Bearer + `audio/*` 裸字节 + 30 s 超时 | `text`（`parseLocalText` 忽略其余） |
| 课文初筛（后续） | Bearer + `language=zh` + 裸字节 | `text` + 可选耗时；判据仍在 Python 侧 |

## 4. 架构与组件

目录：`~/project/sense-voice-small-online-service/`（ECS 上的 `/home/dev/project/...`）

| 文件 | 职责 |
|---|---|
| `asr_service.py` | HTTP 层：路由、鉴权、限额、临时文件、错误码、启动加载模型 |
| `engine.py` | FunASR `AutoModel` 单例、串行锁、`generate(language, use_itn=False)`、`rich_transcription_postprocess`；延迟导入 |
| `audio.py` | ffmpeg 转码 webm/mp4/opus → 16 kHz 单声道 wav；探测时长 |
| `config.py` | 环境变量解析与默认值 |
| `requirements.txt` | 锁定 `funasr` / `torch` / `modelscope` 版本；版本变更必须重跑 A/B |
| `deploy/setup.sh` | ECS 初始化：Python 3.11 venv、pip 安装、ffmpeg、systemd 单元 |
| `deploy/nginx.conf` | 443 → `127.0.0.1:8765` 反代，80 → 443 |
| `scripts/download_model.sh` | 从 ModelScope 下载 `iic/SenseVoiceSmall` 到 `models/SenseVoiceSmall`；**必须显式 `--yes` 才下载** |
| `scripts/ab_check.py` | A/B 验收：复用 20 缺陷 + 9 干净样本，按 `normalize` + `diff_segments` 口径判定 |
| `tests/` | mock engine 的单元测试，不加载模型 |

关键实现约束：
1. `engine.generate` 必须传 `use_itn=False`，输出必须过 `rich_transcription_postprocess`，与现役 `audio_review.py:283-294` 完全一致。
2. 模型在启动/镜像初始化阶段下载到本地目录，运行时 `AutoModel(model=<本地目录>, device='cpu', disable_update=True)`，**运行期不联网**。
3. 推理串行：`threading.Lock` 包住 `generate`；`ThreadingHTTPServer` 提供并发接入但同一时刻只跑一次推理。
4. 不留存录音：临时文件 `tempfile.NamedTemporaryFile(delete=False)`，`finally` 中 `unlink`。
5. 不记录 key：鉴权用 `hmac.compare_digest` 常量时间比较；错误日志不打印请求体。

## 5. 部署（ECS 实例已存在）

实例：AlmaLinux 9.0 64 位，2 vCPU / 8 GiB，40 GiB ESSD，当前公网 IP `8.130.30.25`。

步骤：
1. 控制台把公网 IP 转为 EIP；安全组入方向：`22/TCP` 仅本机 IP，`80/TCP`、`443/TCP` 开放。
2. `deploy/setup.sh`：安装 Python 3.11（AlmaLinux 9 自带 3.9 不够）、建 `.venv`、装锁定依赖、装 ffmpeg（AlmaLinux 默认源没有，走 EPEL/RPMFusion 或静态二进制）。
3. `scripts/download_model.sh --yes`：ModelScope 下载约 900 MB 模型到 `models/SenseVoiceSmall`（入向流量免费）。
4. 写 `.env`：`ASR_API_KEY`（openssl 生成，600 权限）、`ASR_MODEL_DIR`、`ASR_PORT=8765`、`ASR_REQUIRE_KEY=1`、`ASR_MAX_BYTES=12582912`、`ASR_DEFAULT_LANGUAGE=zh`。
5. systemd 单元 `sense-voice-asr.service`：`User=dev`、`WorkingDirectory=<项目目录>`、`EnvironmentFile=<项目目录>/.env`、`ExecStart=<venv>/bin/python asr_service.py --serve`、`Restart=on-failure`；日志走 journald。
6. 域名用 **`asr.socx.vip`**（DNS A 记录指向 EIP）。ECS 已有 nginx 1.20.1 + `*.socx.vip` 通配符证书，**不引入 Cloudflare / certbot**：只新增 `/etc/nginx/conf.d/asr.conf`，复用 `/etc/nginx/certs/socx.vip.pem`、`/etc/nginx/certs/socx.vip.key`、`/etc/letsencrypt/options-ssl-nginx.conf`、`/etc/letsencrypt/ssl-dhparams.pem`，`listen 443 ssl http2` 反代 `127.0.0.1:8765`；80 端口 rewrite 到 https。
7. `nginx -t && systemctl reload nginx`；先在本机 `curl -k https://127.0.0.1/health` 验证，再切 DNS。

## 6. 验收

### 6.1 单元（不加载模型）
- `GET /health` 200
- 无 Bearer / 错误 Bearer → 401
- 错误 Content-Type → 415
- 超限 body → 413
- 响应体解析：空 `text` 视为失败
- ffmpeg 转码：用现有小样本验证 webm → wav

### 6.2 集成（ECS）
- 真实录音 `curl` 打 `https://asr-service.courses.rocks/v1/audio/transcriptions`，返回非空 `text`
- systemd 重启后自动恢复；`journalctl -u sense-voice-asr` 无异常

### 6.3 A/B 门禁（切换跟读座之前）
- 样本：`output/asr-defect-ab/manifest.json` 的 20 条截断缺陷 + 9 条干净原文（从 courses-rocks-web 拷到 ECS）
- 判据：与跟读同一套 `normalize` + `diff_segments`
- 通过条件：**检出率 20/20** 且 **干净样本误报 0/9**（现役 Qwen3-ASR-1.7B 基线）
- 不通过：记录报告，不切换跟读座；服务仍可作为通用 ASR API 使用

### 6.4 性能记录
记录每样本音频时长、推理耗时、RTF；确认单请求 30 秒内返回（Worker 超时）。

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| SenseVoiceSmall 是课文初筛模型（容忍同音），跟读逐字对照可能掉准确率 | A/B 门禁；不达标不切 |
| FunASR / 后处理版本差异导致文本口径漂移 | `requirements.txt` 锁版本；版本变更重跑 A/B |
| AlmaLinux 9 无官方 ffmpeg 包 | setup 脚本走 EPEL/RPMFusion 或静态二进制，失败即 fail-fast |
| 域名 DNS 未生效或证书不匹配 | 先本地 `curl -k` 验证 8765 与 nginx，再切 DNS；证书沿用 `*.socx.vip` |
| 2 vCPU 下并发推理堆积 | 单实例串行锁 + 请求限额；吞吐不足再考虑多实例 |

## 8. 明确后续（不在本规格）
- courses-rocks-web Worker：`ASR_SERVICE_URL` 改新地址（key 可复用 `ASR_SERVICE_API_KEY`）
- `audio_review.py --stage filter` HTTP 化（需传 `language=zh`）
- 隐私政策文案更新（自建服务域名从 `asr-service.courses.rocks` 改为 `asr.socx.vip`）
