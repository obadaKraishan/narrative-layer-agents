"""Tests for batch submission and collection against a fake API."""

import json
import pathlib
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src import batches as B  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402


class FakeBatches:
    def __init__(self):
        self.created, self.status = [], {}

    def create(self, requests):
        bid = f"b{len(self.created)}"
        self.created.append((bid, requests))
        self.status[bid] = "in_progress"
        return NS(id=bid, processing_status="in_progress")

    def retrieve(self, bid):
        return NS(processing_status=self.status[bid])

    def results(self, bid):
        reqs = dict(self.created)[bid]
        for i, r in enumerate(reqs):
            if i == 1:
                yield NS(custom_id=r["custom_id"], result=NS(type="errored"))
                continue
            msg = NS(content=[NS(type="text", text=f"[\"{r['params']['messages'][0]['content']}\"]")],
                     usage=NS(input_tokens=10, output_tokens=5), stop_reason="end_turn")
            yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=msg))


def _client(tmp_path):
    c = LLMClient("claude-haiku-4-5-20251001", n_runs=1, temperature=0.0, max_tokens=4096, api_key="unused",
                  cache_dir=tmp_path / "llm")
    fake = FakeBatches()
    c._client = NS(messages=NS(batches=fake))
    return c, fake


def test_pending_dedupes_and_skips_cached(tmp_path):
    c, _ = _client(tmp_path)
    items = [("s", "a"), ("s", "a"), ("s", "b")]
    c._cache_path(c._key("s", "b", 0)).write_text(json.dumps({"text": "x"}))
    todo = B.pending(c, items)
    assert list(todo.values()) == [("s", "a")]


def test_submit_and_collect_fill_the_same_cache_the_sync_client_reads(tmp_path):
    c, fake = _client(tmp_path)
    todo = B.pending(c, [("s", "a"), ("s", "b"), ("s", "c")])
    path = tmp_path / "state.json"
    st = B.submit(c, "job", todo, path, 0.01)
    params = fake.created[0][1][0]["params"]
    assert params["temperature"] == 0.0 and params["max_tokens"] == 4096 and params["system"] == "s"
    st = B.collect(c, B.refresh(c, st, path), path)
    assert not st.done and st.n_succeeded == 0
    fake.status["b0"] = "ended"
    st = B.collect(c, B.refresh(c, st, path), path)
    assert st.done and st.n_succeeded == 2 and st.n_failed == 1 and st.usage == {"input_tokens": 20, "output_tokens": 10}
    assert c.complete("a", "s", cache_only=True).text == '["a"]'
    assert c.complete("b", "s", cache_only=True).error == "cache miss"
    assert B.BatchState.load(path).collected == ["b0"]


def test_usd_for_applies_the_batch_discount():
    assert abs(B.usd_for(1_000_000, 1_000_000, {"input": 1.0, "output": 5.0}, 0.5) - 3.0) < 1e-12
