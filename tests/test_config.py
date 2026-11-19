from pathlib import Path

import crsrec.config as config


def test_credit_target_defaults():
    assert (config.DEFAULT_CREDITS_MIN, config.DEFAULT_CREDITS_MAX) == (12, 18)


def test_paths_are_paths_and_llm_settings_are_nonempty_strings():
    for name in ("DATA_DIR", "DB_PATH", "QDRANT_PATH", "CACHE_DIR"):
        assert isinstance(getattr(config, name), Path), name
    for name in ("LLM_BASE_URL", "LLM_MODEL", "EMBED_MODEL", "USER_AGENT"):
        value = getattr(config, name)
        assert isinstance(value, str) and value, name


def test_llm_endpoint_and_models_match_global_constraints():
    assert config.LLM_BASE_URL == "http://0.0.0.0:9931/v1/chat/completions"
    assert config.LLM_MODEL == "Qwen4-35B-A3B-exl3"
    assert config.EMBED_MODEL == "BAAI/bge-small-en-v1.5"
    assert config.RERANK_CANDIDATES == 60