"""Tests that dry-run helpers read the cache and never call a model."""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.llm_client import LLMClient  # noqa: E402


def client(tmp_path):
    return LLMClient("claude-haiku-4-5-20251001", n_runs=1, temperature=0.0, max_tokens=4096,
                     api_key="unused", cache_dir=tmp_path)


def seed(c, system, user, text):
    p = c._cache_path(c._key(system, user, 0))
    p.write_text(json.dumps({"text": text, "snapshot": c.snapshot, "provider": c.provider}))


def test_status_counts_without_creating_directories(tmp_path):
    c = client(tmp_path)
    seed(c, "s", "u1", "[]")
    n_cached, missing = c.cache_status([("s", "u1"), ("s", "u2")])
    assert n_cached == 1 and missing == [1]
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1


def test_cache_only_never_reaches_the_network(tmp_path):
    c = client(tmp_path)
    seed(c, "s", "u1", '["ok"]')
    c._one_call = lambda *a, **k: (_ for _ in ()).throw(AssertionError("model was called"))
    res = c.map([("s", "u1"), ("s", "u2")], workers=2, cache_only=True)
    assert res[0].text == '["ok"]' and res[0].cached
    assert res[1].error == "cache miss" and c.stats["cache_miss"] == 1 and c.stats["api_call"] == 0


def test_cache_key_is_stable(tmp_path):
    c = client(tmp_path)
    assert c._key("s", "u", 0) == client(tmp_path)._key("s", "u", 0)
    assert c._key("s", "u", 0) != c._key("s", "u!", 0)


def test_environment_switch_makes_every_call_cache_only(tmp_path, monkeypatch):
    c = client(tmp_path)
    seed(c, "s", "u1", '["ok"]')
    c._one_call = lambda *a, **k: (_ for _ in ()).throw(AssertionError("model was called"))
    monkeypatch.setenv("NLA_CACHE_ONLY", "1")
    res = c.map([("s", "u1"), ("s", "u2")], workers=2)
    assert res[0].text == '["ok"]' and res[1].error == "cache miss" and c.stats["api_call"] == 0
