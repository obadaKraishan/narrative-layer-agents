"""Language model client with a disk cache, pinned snapshots and parallel calls."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import collections
import hashlib
import json
import os
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any

from src.paths import DATA_CACHE, ENV_FILE

__all__ = ["LLMClient", "LLMResult", "LLMError", "LLMAuthError"]


class LLMError(RuntimeError):
    pass


class LLMAuthError(LLMError):
    """Credentials are wrong or missing. Retrying cannot fix this."""


_PERMANENT = ("authentication", "unauthorized", "invalid_api_key", "invalid x-api-key",
              "permission", "forbidden", "not_found_error", "model not found",
              "invalid_request", "401", "403", "404")


def _is_permanent(exc: Exception) -> bool:
    s = f"{type(exc).__name__} {exc}".lower()
    if "rate" in s and "limit" in s:      # 429 is transient, keep retrying
        return False
    return any(k in s for k in _PERMANENT)


def _env(key: str) -> str | None:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.split("#")[0].strip()
            if line.startswith(f"{key}="):
                v = line.partition("=")[2].strip().strip("\"'")
                if v:
                    return v
    return os.environ.get(key)


@dataclass
class LLMResult:
    text: str
    runs: list[str] = field(default_factory=list)
    cached: bool = False
    snapshot: str = ""
    provider: str = ""
    agreement: float = 1.0          # fraction of runs matching the majority
    error: str | None = None

    def json(self) -> Any:
        """Parse the response as JSON, tolerating code fences."""
        t = self.text.strip()
        if t.startswith("```"):
            t = t.split("```")[1]
            t = t.partition("\n")[2] if t[:4].lower().startswith("json") else t
        try:
            return json.loads(t)
        except Exception:
            start = min((i for i in (t.find("["), t.find("{")) if i >= 0), default=-1)
            end = max(t.rfind("]"), t.rfind("}"))
            if start >= 0 and end > start:
                try:
                    return json.loads(t[start:end + 1])
                except Exception:
                    pass
            return None


class LLMClient:
    """One client per snapshot. Construct it once and reuse it."""

    def __init__(self, snapshot: str, cfg: Any = None, provider: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 cache_dir: pathlib.Path | None = None, n_runs: int | None = None,
                 temperature: float | None = None, max_tokens: int | None = None,
                 provider_pin: dict[str, Any] | None = None):
        if not snapshot or str(snapshot).startswith("REPLACE_WITH"):
            raise LLMError(
                "No model snapshot pinned. Set llm.extractor_snapshot in "
                "config/config.yaml to a dated snapshot ID. An alias is not a snapshot "
                "and makes the study unreplicable.")
        self.snapshot = snapshot
        llm = getattr(cfg, "llm", None)
        self.n_runs = n_runs if n_runs is not None else getattr(llm, "n_runs", None) or \
            getattr(getattr(cfg, "run", None), "n_runs", 1)
        self.temperature = temperature if temperature is not None else getattr(llm, "temperature", 0.0)
        self.max_tokens = max_tokens or getattr(llm, "max_tokens", 4096)
        self.max_retries = getattr(llm, "max_retries", 5)
        self.timeout = getattr(llm, "timeout_seconds", 120)
        self.provider_pin = provider_pin or {}
        # base_url is only what the caller passes. Reading an environment
        # variable here would route every client through one endpoint
        # regardless of which snapshot was requested.
        self.base_url = base_url
        self.provider = provider or self._infer_provider()
        self.api_key = api_key or self._infer_key()
        self.cache_dir = pathlib.Path(cache_dir or DATA_CACHE / "llm")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = collections.Counter()
        self._client = None

    # -- provider wiring --------------------------------------------------
    def _infer_provider(self) -> str:
        """Snapshot name decides the provider, not an unrelated env var."""
        s = self.snapshot.lower()
        if s.startswith("claude"):
            return "anthropic"
        if self.base_url and "openrouter" in self.base_url:
            return "openrouter"
        if s.startswith(("gpt", "o1", "o3", "o4")):
            return "openai"
        return "openai_compatible"

    def _infer_key(self) -> str | None:
        return {
            "anthropic": _env("ANTHROPIC_API_KEY"),
            "openai": _env("OPENAI_API_KEY"),
        }.get(self.provider)

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout)
        else:
            import openai
            self._client = openai.OpenAI(api_key=self.api_key or "unused",
                                         base_url=self.base_url, timeout=self.timeout)
        return self._client

    # -- cache ------------------------------------------------------------
    def _key(self, system: str, user: str, run_idx: int) -> str:
        payload = json.dumps({
            "snapshot": self.snapshot, "system": system, "user": user,
            "temperature": self.temperature, "max_tokens": self.max_tokens,
            "run": run_idx, "pin": self.provider_pin,
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_file(self, key: str) -> pathlib.Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_path(self, key: str) -> pathlib.Path:
        p = self._cache_file(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def is_cached(self, system: str, user: str) -> bool:
        """True when every run of this exact prompt is already on disk."""
        return all(self._cache_file(self._key(system, user, i)).exists()
                   for i in range(max(1, self.n_runs)))

    def cache_status(self, items: list[tuple[str, str]]) -> tuple[int, list[int]]:
        """(cached count, indices of uncached items). Makes no calls and writes nothing."""
        missing = [i for i, (s, u) in enumerate(items) if not self.is_cached(s, u)]
        return len(items) - len(missing), missing

    # -- the call ---------------------------------------------------------
    def _one_call(self, system: str, user: str) -> tuple[str, str]:
        client = self._ensure_client()
        last = None
        for attempt in range(self.max_retries):
            try:
                if self.provider == "anthropic":
                    r = client.messages.create(
                        model=self.snapshot, max_tokens=self.max_tokens,
                        temperature=self.temperature, system=system,
                        messages=[{"role": "user", "content": user}])
                    served = self.snapshot
                    return "".join(b.text for b in r.content if b.type == "text"), served
                kwargs: dict[str, Any] = dict(
                    model=self.snapshot, max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}])
                if self.provider == "openrouter" and self.provider_pin:
                    kwargs["extra_body"] = {"provider": self.provider_pin}
                r = client.chat.completions.create(**kwargs)
                served = getattr(r, "provider", None) or self.snapshot
                return (r.choices[0].message.content or ""), str(served)
            except Exception as e:
                last = e
                if _is_permanent(e):
                    raise LLMAuthError(
                        f"{self.provider} rejected the request permanently: {e}\n"
                        f"  Check the API key for {self.provider} in .env, and that "
                        f"'{self.snapshot}' is a snapshot your account can call."
                    ) from None
                time.sleep(min(2 ** attempt, 30))
        raise LLMError(f"{self.provider} call failed after {self.max_retries} tries: {last}")

    def complete(self, user: str, system: str = "", n_runs: int | None = None,
                 use_cache: bool = True, cache_only: bool = False) -> LLMResult:
        """n_runs samples, majority vote, cached per run index.

        With NLA_CACHE_ONLY=1 in the environment, every call is cache-only: a miss returns an error result and
        nothing is sent, so a full pipeline run can be guaranteed to make no model calls.
        """
        cache_only = cache_only or os.environ.get("NLA_CACHE_ONLY") == "1"
        n = n_runs if n_runs is not None else self.n_runs
        texts, served, any_cached = [], self.snapshot, False
        for i in range(max(1, n)):
            key = self._key(system, user, i)
            cp = self._cache_path(key)
            if use_cache and cp.exists():
                try:
                    obj = json.loads(cp.read_text())
                    texts.append(obj["text"])
                    served = obj.get("provider", served)
                    any_cached = True
                    self.stats["cache_hit"] += 1
                    continue
                except Exception:
                    pass
            if cache_only:
                self.stats["cache_miss"] += 1
                return LLMResult("", [], False, self.snapshot, self.provider, 0.0, "cache miss")
            try:
                text, served = self._one_call(system, user)
            except LLMError as e:
                self.stats["error"] += 1
                return LLMResult("", [], False, self.snapshot, self.provider, 0.0, str(e))
            texts.append(text)
            self.stats["api_call"] += 1
            cp.write_text(json.dumps({"text": text, "snapshot": self.snapshot,
                                      "provider": served}))
        counts = collections.Counter(t.strip() for t in texts)
        best, hits = counts.most_common(1)[0]
        return LLMResult(best, texts, any_cached, self.snapshot, str(served),
                         hits / len(texts))

    def preflight(self) -> tuple[bool, str]:
        """One cheap live call. Returns (ok, message).

        Run this before any batch. A credential problem must surface in two
        seconds, not after thirteen hours of silent retries.
        """
        try:
            r = self._one_call("Reply with the single word: ok", "ping")
            return True, f"{self.provider} / {self.snapshot} responded"
        except LLMAuthError as e:
            return False, str(e)
        except Exception as e:
            return False, f"{self.provider} unreachable: {e}"

    def map(self, items: list[tuple[str, str]], workers: int = 8,
            progress=None, cache_only: bool = False) -> list["LLMResult"]:
        """Run many prompts concurrently. items = [(system, user), ...].

        Serial calls were the wrong choice for thousands of requests: 7,000
        spans at 1.5s each is three hours even when everything works.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        out: list[LLMResult | None] = [None] * len(items)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(self.complete, u, s, None, True, cache_only): i
                    for i, (s, u) in enumerate(items)}
            for f in as_completed(futs):
                i = futs[f]
                try:
                    out[i] = f.result()
                except Exception as e:
                    out[i] = LLMResult("", [], False, self.snapshot,
                                       self.provider, 0.0, str(e))
                done += 1
                if progress and (done % 10 == 0 or done == len(items)):
                    progress(done, len(items))
        return [o or LLMResult("", [], False, self.snapshot, self.provider, 0.0, "missing")
                for o in out]

    def cache_hit_rate(self) -> float:
        total = self.stats["cache_hit"] + self.stats["api_call"]
        return self.stats["cache_hit"] / total if total else 0.0

    def summary(self) -> dict[str, Any]:
        return {"snapshot": self.snapshot, "provider": self.provider,
                "api_calls": self.stats["api_call"], "cache_hits": self.stats["cache_hit"],
                "errors": self.stats["error"],
                "cache_hit_rate": round(self.cache_hit_rate(), 3)}


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    try:
        c = LLMClient(cfg.llm.extractor_snapshot, cfg)
        print("client ready:", c.summary())
    except LLMError as e:
        print("LLMError (expected before you pin a snapshot):\n ", e)
