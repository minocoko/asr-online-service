# SenseVoiceSmall 在线 ASR 服务 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在已有阿里云 ECS 上交付常驻 ASR 服务（`asr.socx.vip`，返回 `{"text": ...}`），并通过跟读座切换前的 A/B 门禁。

**Architecture:** Python 标准库 `http.server` 作 HTTP 层，FunASR + PyTorch CPU 作唯一推理后端，ffmpeg 把浏览器录音转成 16 kHz wav；systemd 常驻，ECS 现有 nginx 复用 `*.socx.vip` 证书反代。开发/测试/生产都在 ECS 上，本机零大文件。

**Tech Stack:** Python 3.11、funasr 1.4.29、torch CPU、ffmpeg/ffprobe、pytest、systemd、nginx 1.20.1

**Spec:** `docs/superpowers/specs/2026-12-04-asr-service-design.md`

## Global Constraints

- 只在 ECS 上开发与运行；本机不下载 torch / 模型 / 大依赖。
- 模型下载脚本必须显式 `--yes` 才执行；未经批准不得运行下载命令。
- 推理参数固定：`language` 默认 `zh`，`use_itn=False`，输出必须过 `rich_transcription_postprocess`。
- 响应体唯一必需字段：`text`（非空字符串）；错误体 `{"error": "<code>"}`。
- 请求上限 12 MB = `12582912` 字节；解码后时长 >600 秒返回 `413`。
- Bearer 用 `hmac.compare_digest` 常量时间比较；日志不记录 body、不记录 key。
- 域名 `asr.socx.vip`；证书 `/etc/nginx/certs/socx.vip.pem` / `.key`；nginx conf 放 `/etc/nginx/conf.d/asr.conf`。
- 不用 Docker、Cloudflare、certbot；不流式、不热词、不时间戳。
- A/B 切换门禁：检出 **20/20** 且干净样本误报 **0/9**；不达标不切跟读座。

## Review Focus

- `?language=` 传未知值（如 `xx`）→ 必须回落默认 `zh`，不得崩溃或透传给模型。测试：Task 4 `test_parse_language_unknown_falls_back`。
- `multipart/form-data` 请求 → 必须 `415`，不得进推理层报 500。测试：Task 4 `test_multipart_rejected`。
- 引擎返回空 / 纯空白 `text` → 必须 `500 inference_error`，不得 200 空文本。测试：Task 4 `test_empty_text_is_error`。
- 转码或推理抛异常后临时文件残留 → 必须删除。测试：Task 4 `test_temp_file_removed_on_failure`。
- ffmpeg 缺失 / 转码失败 → 必须 fail-fast 带明确错误，不得静默产出空转写。测试：Task 2 `test_transcode_raises_on_nonzero_exit`。

---

### Task 1: 项目骨架与配置

**Files:**
- Create: `config.py`, `requirements.txt`, `tests/test_config.py`, `.gitignore`, `README.md`

**Interfaces:**
- Produces: `config.Config(host: str, port: int, api_key: str, require_key: bool, model_dir: str, max_bytes: int, default_language: str)`；`config.load_config(environ: Mapping[str, str] | None = None) -> Config`

- [ ] **Step 1: Write the failing test**

```python
def test_defaults():
    c = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    assert (c.host, c.port, c.max_bytes, c.default_language) == ("127.0.0.1", 8765, 12582912, "zh")
    assert c.require_key is True

def test_require_key_without_key_exits():
    try:
        load_config({"ASR_MODEL_DIR": "/m", "ASR_REQUIRE_KEY": "1"})
    except SystemExit:
        return
    raise AssertionError("must fail fast")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_config.py -v`（venv 未建时用系统 `python3 -m pytest`）
Expected: FAIL，`load_config` 未定义

- [ ] **Step 3: Implement `config.py` 与 `requirements.txt`**

用 `@dataclass(frozen=True)`；`ASR_REQUIRE_KEY` 接受 `1/true/yes`；默认 `require_key=True`；`ASR_MODEL_DIR` 必填。
`requirements.txt` 固定：`funasr==1.4.29`、`torch`（锁定解析到的版本并写入 README）、`modelscope`、`pypinyin`、`pytest`。

- [ ] **Step 4: Run test to verify it passes**

Run: 同 Step 2；Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add config.py requirements.txt tests/test_config.py .gitignore README.md
git commit -m "feat: add config loader and pinned dependencies"
```

### Task 2: 音频转码模块

**Files:**
- Create: `audio.py`, `tests/test_audio.py`

**Interfaces:**
- Produces: `audio.AudioError`; `audio.build_ffmpeg_command(src: str, dst: str) -> list[str]`; `audio.build_ffprobe_command(path: str) -> list[str]`; `audio.parse_duration(stdout: str) -> float`; `audio.transcode_to_wav(src: str, dst: str) -> None`; `audio.probe_duration(path: str) -> float`

- [ ] **Step 1: Write the failing tests**

```python
def test_ffmpeg_command():
    assert build_ffmpeg_command("a.webm", "b.wav") == [
        "ffmpeg", "-y", "-loglevel", "error", "-i", "a.webm",
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "b.wav"]

def test_parse_duration():
    assert parse_duration("5.25\n") == 5.25
    try:
        parse_duration("nope")
    except AudioError:
        return
    raise AssertionError("must reject garbage")

def test_transcode_raises_on_nonzero_exit(monkeypatch):
    import audio
    monkeypatch.setattr(audio.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr=b"bad"))
    try:
        transcode_to_wav("a", "b")
    except AudioError:
        return
    raise AssertionError("must fail")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_audio.py -v`；Expected: FAIL

- [ ] **Step 3: Implement `audio.py`**

`subprocess.run(..., check=False, capture_output=True)`；非零退出或 `ffprobe` 输出不可解析时抛 `AudioError`，消息只含 stderr 摘要。

- [ ] **Step 4: Run tests to verify they pass**

Run: 同 Step 2；Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add audio.py tests/test_audio.py
git commit -m "feat: add ffmpeg transcode helpers"
```

### Task 3: 推理引擎

**Files:**
- Create: `engine.py`, `tests/test_engine.py`

**Interfaces:**
- Consumes: 无（独立模块）
- Produces: `engine.postprocess(text: str) -> str`; `engine.SenseVoiceEngine(model_dir: str, model_factory: Callable[[str], Any] | None = None)`；`.transcribe(audio_path: str, language: str = "zh") -> str`

- [ ] **Step 1: Write the failing tests**

```python
def test_generate_kwargs_and_postprocess(monkeypatch):
    calls = {}
    class Fake:
        def generate(self, **kw):
            calls.update(kw)
            return [{"text": "<|zh|>你好。"}]
    monkeypatch.setattr(engine, "_load_postprocess", lambda: lambda t: t.strip("<|>"))
    e = SenseVoiceEngine("/m", model_factory=lambda d: Fake())
    assert e.transcribe("a.wav", "zh") == "zh|>你好。"
    assert calls == {"input": "a.wav", "cache": {}, "language": "zh", "use_itn": False, "batch_size_s": 240}

def test_module_imports_without_funasr():
    import importlib, sys
    sys.modules.pop("funasr", None)
    importlib.reload(engine)  # 顶层不得 import funasr
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_engine.py -v`；Expected: FAIL

- [ ] **Step 3: Implement `engine.py`**

`_load_postprocess()` 延迟 `from funasr.utils.postprocess_utils import rich_transcription_postprocess`；默认 factory 用 `AutoModel(model=model_dir, device="cpu", disable_update=True, disable_pbar=True)`；`transcribe` 用 `threading.Lock` 串行，调用 `generate` 后把 `out[0]["text"]` 交给 `postprocess`，返回去空白后的字符串；空结果抛 `ValueError`。

- [ ] **Step 4: Run tests to verify they pass**

Run: 同 Step 2；Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add engine.py tests/test_engine.py
git commit -m "feat: add FunASR engine with postprocess parity"
```

### Task 4: HTTP 服务层

**Files:**
- Create: `asr_service.py`, `tests/test_service.py`

**Interfaces:**
- Consumes: `config.load_config`, `engine.SenseVoiceEngine`, `audio.transcode_to_wav`, `audio.probe_duration`
- Produces: `asr_service.validate_auth(header: str | None, expected_key: str, require_key: bool) -> bool`; `validate_content_type(ctype: str) -> bool`; `parse_language(query: str, default: str) -> str`; `validate_body_size(length: int, max_bytes: int) -> bool`; `build_handler(config: Config, engine: engine.SenseVoiceEngine) -> type[BaseHTTPRequestHandler]`; `main(argv: list[str] | None = None) -> None`

- [ ] **Step 1: Write the failing tests**

```python
import json, os
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

class FakeEngine:
    def __init__(self, text="你好"):
        self.text = text
    def transcribe(self, path, language="zh"):
        return self.text

def _call(handler, body=b"audio", ctype="audio/wav", auth="Bearer k"):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        conn.request("POST", "/v1/audio/transcriptions?language=zh", body=body,
                     headers={"Authorization": auth, "Content-Type": ctype})
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    finally:
        srv.shutdown()

def test_validate_auth():
    assert validate_auth("Bearer k", "k", True) is True
    assert validate_auth("Bearer x", "k", True) is False
    assert validate_auth(None, "", False) is True

def test_parse_language_unknown_falls_back():
    assert parse_language("language=xx", "zh") == "zh"
    assert parse_language("language=en", "zh") == "en"

def test_multipart_rejected():
    assert validate_content_type("multipart/form-data; boundary=x") is False
    assert validate_content_type("audio/webm;codecs=opus") is True

def test_body_size_limit():
    assert validate_body_size(12582912, 12582912) is True
    assert validate_body_size(12582913, 12582912) is False

def test_empty_text_is_error():
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    status, body = _call(build_handler(cfg, FakeEngine(text="   ")))
    assert status == 500 and body == {"error": "inference_error"}

def test_model_not_ready():
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    status, body = _call(build_handler(cfg, None))
    assert status == 503 and body == {"error": "model_not_ready"}

def test_temp_file_removed_on_failure(monkeypatch):
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    paths = []
    def boom(src, dst):
        paths.append(src)
        raise RuntimeError("boom")
    monkeypatch.setattr(asr_service.audio, "transcode_to_wav", boom)
    status, _ = _call(build_handler(cfg, FakeEngine()))
    assert status == 500
    assert len(paths) == 1 and not os.path.exists(paths[0])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_service.py -v`；Expected: FAIL

- [ ] **Step 3: Implement `asr_service.py`**

`do_GET` 只处理 `/health`；`do_POST` 只处理 `/v1/audio/transcriptions`；按 `validate_*` 顺序校验；body 写 `tempfile.NamedTemporaryFile(delete=False)`，`finally` 删除；转码后 `probe_duration>600` 返回 413；引擎为 `None` 返回 `503 model_not_ready`；引擎异常返回 500 且不回显异常栈；`main()` 启动时加载引擎失败即退出。

- [ ] **Step 4: Run tests to verify they pass**

Run: 同 Step 2；Expected: PASS；另加一条端到端测试：`ThreadingHTTPServer(("127.0.0.1", 0), build_handler(cfg, FakeEngine()))`，`urllib` POST `audio/wav` 裸字节，断言 `200 {"text": ...}`。

- [ ] **Step 5: Commit**

```bash
git add asr_service.py tests/test_service.py
git commit -m "feat: add OpenAI-compatible HTTP service"
```

### Task 5: 部署资产（systemd / nginx / 脚本 / README）

**Files:**
- Create: `deploy/sense-voice-asr.service`, `deploy/asr.conf`, `deploy/setup.sh`, `scripts/download_model.sh`
- Modify: `README.md`

**Interfaces:**
- Produces: `deploy/asr.conf` 监听 443 ssl http2，复用 `/etc/nginx/certs/socx.vip.{pem,key}`、`/etc/letsencrypt/options-ssl-nginx.conf`、`ssl-dhparams.pem`，反代 `127.0.0.1:8765`，80 rewrite 到 https；`deploy/setup.sh` 建 Python 3.11 venv、装锁定依赖、装 ffmpeg；`scripts/download_model.sh` 仅在 `--yes` 时从 ModelScope 下载到 `models/SenseVoiceSmall`。

- [ ] **Step 1: Write the assets**

按上述接口写文件；README 写接口示例、env 表、FunASR MODEL_LICENSE 署名、模型体积与下载来源说明。

- [ ] **Step 2: Verify syntax and download gate**

Run: `bash -n deploy/setup.sh scripts/download_model.sh`；`bash scripts/download_model.sh` → Expected: 非 0 退出、未调用 `modelscope`（用 PATH stub 验证）。

- [ ] **Step 3: Commit**

```bash
git add deploy scripts/download_model.sh README.md
git commit -m "feat: add deployment assets"
```

### Task 6: ECS 环境搭建与启动（下载需用户确认）

**Files:** 无仓库改动（运行时）

- [ ] **Step 1: 取得用户明确同意后执行下载**

先报告：Python 3.11 + 依赖约 200 MB、模型约 900 MB，来源 PyPI 与 ModelScope，全部在 ECS 上。未同意不执行。

- [ ] **Step 2: 运行环境初始化**

Run: `bash deploy/setup.sh`；Expected: `.venv/bin/python --version` 为 3.11、`pip check` 无冲突、`ffmpeg -version` 成功。

- [ ] **Step 3: 下载模型并启动服务**

Run: `bash scripts/download_model.sh --yes`；`sudo cp deploy/sense-voice-asr.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable --now sense-voice-asr`。
Expected: 模型目录含 `model.pt`/配置/词表；`curl -k -s https://127.0.0.1/health` 返回 `{"status":"ok"}`（经 nginx 后）；直连 `curl -s http://127.0.0.1:8765/health` 同样 200。

### Task 7: nginx 接入与 DNS

**Files:** 无仓库改动（运行时）

- [ ] **Step 1: 安装 conf 并验证**

Run: `sudo cp deploy/asr.conf /etc/nginx/conf.d/asr.conf && sudo nginx -t && sudo systemctl reload nginx`
Expected: `nginx: configuration file ... test is successful`；`curl -k https://127.0.0.1/health` 200。

- [ ] **Step 2: 切 DNS（用户操作）**

在域名 DNS 处加 A 记录 `asr.socx.vip` → EIP `8.130.30.25`。
Expected: `curl -s https://asr.socx.vip/health` 返回 `{"status":"ok"}`；真实录音 POST 返回非空 `text`。

### Task 8: A/B 验收门禁

**Files:**
- Create: `scripts/ab_check.py`, `tests/test_ab_check.py`, `ab-samples/defect.json`

**Interfaces:**
- Consumes: 样本条目 `{id, audio, lessonText, kind}`，`kind` 为 `defect` / `clean`
- Produces: `ab_check.normalize(text: str) -> str`; `ab_check.diff_segments(want: str, got: str, pinyin_of=default_pinyin) -> list[dict]`; `ab_check.run(manifest_path: str, endpoint: str, api_key: str) -> dict`

- [ ] **Step 1: Write the failing tests**

```python
from ab_check import normalize, diff_segments, summarize

def test_normalize_drops_numerals_and_er():
    assert normalize("他她它儿 一二三") == "他他他"

def test_homophone_not_substantive():
    rows = diff_segments(normalize("我在家"), normalize("我再家"))  # 在/再 同音
    assert len(rows) == 1 and rows[0]["homophone"] is True
    assert summarize("filter", rows)["counts"]["substantive"] == 0

def test_detected_and_false_positive_counts():
    defect = diff_segments(normalize("每周次口语"), normalize("每周口语"))
    assert summarize("filter", defect)["verdict"] == "suspect"
    clean = diff_segments(normalize("他来了"), normalize("她来了"))
    assert clean == []
    assert summarize("filter", clean)["verdict"] == "pass"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_ab_check.py -v`；Expected: FAIL

- [ ] **Step 3: Implement `ab_check.py`**

从 `audio_review.py` 逐字移植 `normalize` / `default_pinyin` / `diff_segments` / `summarize`（docstring 注明来源），`run` 用 `urllib` 带 Bearer POST 每段音频，汇总 `detected`、`false_positive`、`verdict`；样本缺失时 fail-fast 并列出缺失项。

- [ ] **Step 4: 准备样本并跑真实 A/B**

把 courses-rocks-web 的 `output/asr-defect-ab/manifest.json` 20 条转成 `ab-samples/defect.json`（audio 改成本地/绝对地址，保留 `lessonText`）。**9 条干净样本需用户提供**（音频 + 原文，字段同上）；缺失则报告 blocked，不得用缺陷样本冒充。
Run: `.venv/bin/python scripts/ab_check.py --manifest ab-samples/ --endpoint https://asr.socx.vip --key "$ASR_API_KEY"`
Expected: `detected == 20` 且 `false_positive == 0`；否则报告不达标，**不切换跟读座**。

- [ ] **Step 5: Commit**

```bash
git add scripts/ab_check.py tests/test_ab_check.py ab-samples/defect.json
git commit -m "feat: add A/B gate for shadowing seat switch"
```
