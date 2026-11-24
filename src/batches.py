"""Message Batches submission and collection into the shared disk cache."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import json
import pathlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

__all__ = ["BatchState", "pending", "request_params", "submit", "refresh", "collect", "usd_for",
           "MAX_REQUESTS", "MAX_BYTES"]

MAX_REQUESTS = 20_000
MAX_BYTES = 150_000_000


@dataclass
class BatchState:
    label: str
    snapshot: str
    batch_ids: list[str] = field(default_factory=list)
    n_requests: list[int] = field(default_factory=list)
    status: dict[str, str] = field(default_factory=dict)
    collected: list[str] = field(default_factory=list)
    submitted_at: float = 0.0
    estimate_usd: float = 0.0
    usage: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    n_succeeded: int = 0
    n_failed: int = 0
    n_max_tokens: int = 0
    chars: int = 0
    settled: bool = False

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: pathlib.Path) -> "BatchState":
        return cls(**json.loads(path.read_text()))

    @property
    def done(self) -> bool:
        return bool(self.batch_ids) and set(self.collected) >= set(self.batch_ids)


def pending(client, items: Iterable[tuple[str, str]]) -> dict[str, tuple[str, str]]:
    """Unique uncached prompts, keyed by their cache key."""
    out: dict[str, tuple[str, str]] = {}
    for system, user in items:
        key = client._key(system, user, 0)
        if key not in out and not client._cache_file(key).exists():
            out[key] = (system, user)
    return out


def request_params(client, system: str, user: str) -> dict[str, Any]:
    """The same request the synchronous client sends."""
    return {"model": client.snapshot, "max_tokens": client.max_tokens, "temperature": client.temperature,
            "system": system, "messages": [{"role": "user", "content": user}]}


def _chunks(reqs: list[dict]) -> list[list[dict]]:
    out, cur, size = [], [], 0
    for r in reqs:
        n = len(json.dumps(r))
        if cur and (len(cur) >= MAX_REQUESTS or size + n > MAX_BYTES):
            out.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += n
    if cur:
        out.append(cur)
    return out


def submit(client, label: str, todo: dict[str, tuple[str, str]], state_path: pathlib.Path,
           estimate_usd: float) -> BatchState:
    """Create one or more batches for the uncached prompts and record their ids."""
    api = client._ensure_client()
    state = BatchState.load(state_path) if state_path.exists() else BatchState(label, client.snapshot)
    reqs = [{"custom_id": k, "params": request_params(client, s, u)} for k, (s, u) in todo.items()]
    for chunk in _chunks(reqs):
        b = api.messages.batches.create(requests=chunk)
        state.batch_ids.append(b.id)
        state.n_requests.append(len(chunk))
        state.status[b.id] = b.processing_status
        state.save(state_path)
    state.submitted_at = state.submitted_at or time.time()
    state.chars += sum(len(s) + len(u) for s, u in todo.values())
    state.estimate_usd += estimate_usd
    state.save(state_path)
    return state


def refresh(client, state: BatchState, state_path: pathlib.Path) -> BatchState:
    api = client._ensure_client()
    for bid in state.batch_ids:
        if bid not in state.collected:
            state.status[bid] = api.messages.batches.retrieve(bid).processing_status
    state.save(state_path)
    return state


def usd_for(input_tokens: int, output_tokens: int, price: dict, discount: float) -> float:
    return (input_tokens * float(price["input"]) + output_tokens * float(price["output"])) / 1e6 * discount


def collect(client, state: BatchState, state_path: pathlib.Path) -> BatchState:
    """Write every finished batch's results into the cache. Failed requests stay uncached."""
    api = client._ensure_client()
    for bid in state.batch_ids:
        if bid in state.collected or state.status.get(bid) != "ended":
            continue
        for res in api.messages.batches.results(bid):
            r = res.result
            if r.type != "succeeded":
                state.n_failed += 1
                continue
            msg = r.message
            text = "".join(b.text for b in msg.content if b.type == "text")
            state.usage["input_tokens"] += int(msg.usage.input_tokens)
            state.usage["output_tokens"] += int(msg.usage.output_tokens)
            state.n_succeeded += 1
            state.n_max_tokens += int(msg.stop_reason == "max_tokens")
            path = client._cache_path(res.custom_id)
            if not path.exists():
                path.write_text(json.dumps({"text": text, "snapshot": client.snapshot, "provider": "anthropic",
                                            "batch_id": bid, "stop_reason": msg.stop_reason,
                                            "usage": {"input_tokens": int(msg.usage.input_tokens),
                                                      "output_tokens": int(msg.usage.output_tokens)}}))
        state.collected.append(bid)
        state.save(state_path)
    return state
