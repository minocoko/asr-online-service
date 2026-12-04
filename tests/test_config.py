from config import load_config


def test_defaults():
    c = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    assert (c.host, c.port, c.max_bytes, c.default_language) == (
        "127.0.0.1", 8765, 12582912, "zh")
    assert c.require_key is True


def test_require_key_without_key_exits():
    try:
        load_config({"ASR_MODEL_DIR": "/m", "ASR_REQUIRE_KEY": "1"})
    except SystemExit:
        return
    raise AssertionError("must fail fast")
