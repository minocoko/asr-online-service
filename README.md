# SenseVoiceSmall 在线 ASR 服务

独立通用 ASR HTTP API：FastAPI + uvicorn（多进程）+ FunASR + PyTorch CPU，部署在阿里云 ECS，域名 `asr.socx.vip`。

## 接口

```
GET  /health                       -> {"status":"ok"}
POST /v1/audio/transcriptions      -> {"text":"..."}
     Authorization: Bearer <ASR_API_KEY>
     Content-Type: audio/* | application/octet-stream
     body: 裸音频字节，<= 12 MB
     ?language=zh|auto|en|ja|ko|yue   （默认 zh）
```

请求示例：

```bash
curl -sS -X POST https://asr.socx.vip/v1/audio/transcriptions \
  -H "Authorization: Bearer $ASR_API_KEY" \
  -H 'Content-Type: audio/wav' \
  --data-binary @audio.wav
```

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `ASR_API_KEY` | 必填 | Bearer token；`ASR_REQUIRE_KEY=1` 时缺失即拒绝启动 |
| `ASR_MODEL_DIR` | 必填 | 本地模型目录 |
| `ASR_REQUIRE_KEY` | `1` | 是否强制鉴权（`1/true/yes`） |
| `ASR_HOST` | `127.0.0.1` | 监听地址 |
| `ASR_PORT` | `8765` | 监听端口 |
| `ASR_MAX_BYTES` | `12582912` | 请求体上限（12 MB） |
| `ASR_DEFAULT_LANGUAGE` | `zh` | `language` 缺省值 |

## 依赖与版本

`funasr==1.4.29`、`torch==2.6.0+cpu`（PyTorch CPU 索引）、`modelscope`、`pypinyin`、`pytest`、`fastapi`、`uvicorn`、`httpx`。
torch 必须先从 CPU 索引安装，避免拉入 CUDA 依赖：

```bash
python3.11 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
.venv/bin/pip install -r requirements.txt
```

## 模型

`iic/SenseVoiceSmall`，来源 ModelScope，约 900 MB。下载脚本需显式 `--yes`（见 `scripts/download_model.sh`）。
模型许可：SenseVoiceSmall 为 Apache-2.0（见 Hugging Face 模型卡 FunAudioLLM/SenseVoiceSmall）。注意 funasr 工具包本身为 MIT，但每个模型权重的许可以各自模型卡为准，不可一概而论。

## 测试

```bash
.venv/bin/pytest -q
```


## 部署（ECS）

1. `bash deploy/setup.sh`（Python 3.11 venv + CPU torch + 依赖）。本机 Python 装在 `~/.local/python311/bin/python3`，setup 脚本自动使用；可用 `PYTHON_BIN` 覆盖。
2. `bash scripts/download_model.sh --yes` 下载模型（约 900 MB，需明确同意）。
3. 写 `.env`（权限 600）：`ASR_API_KEY`、`ASR_MODEL_DIR=<项目>/models/SenseVoiceSmall`、
   `ASR_PORT=8765`、`ASR_REQUIRE_KEY=1`。
4. `sudo cp deploy/sense-voice-asr.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now sense-voice-asr`（unit 以 uvicorn `--workers 2` 运行，每 worker 各加载一份模型，约 1.5 GB RSS/worker）。
5. `sudo cp deploy/asr.conf /etc/nginx/conf.d/ && sudo nginx -t && sudo systemctl reload nginx`。
6. DNS A 记录 `asr.socx.vip` → ECS EIP；`curl https://asr.socx.vip/health` 验证。

nginx 复用 ECS 已有的 `*.socx.vip` 证书，不引入 Cloudflare / certbot / Docker。

## A/B 门禁

切换跟读座之前必须跑 `scripts/ab_check.py`：20 条截断缺陷检出 20/20、9 条干净样本误报 0/9。
未达标则本服务仅作通用 API，不切跟读座。
