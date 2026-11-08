"""Token and cost estimates for dry runs. Makes no model calls."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from src.paths import LOGS_DIR

__all__ = ["estimate_tokens", "CostEstimate", "estimate", "check_cap", "SpendCapExceeded", "spent_so_far",
           "record_spend"]

SPEND_FILE = LOGS_DIR / "round_spend.json"


class SpendCapExceeded(RuntimeError):
    pass


def estimate_tokens(text: str, chars_per_token: float = 3.5) -> int:
    return int(math.ceil(len(text or "") / chars_per_token))


@dataclass
class CostEstimate:
    snapshot: str
    n_items: int
    n_cached: int
    n_uncached: int
    input_tokens: int
    output_tokens: int
    usd: float
    usd_batched: float
    priced: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate(items: list[tuple[str, str]], n_cached: int, missing: list[int], snapshot: str, cfg: Any,
             output_tokens_per_call: int) -> CostEstimate:
    """Cost of the uncached items at the snapshot's configured price."""
    ratio = float(cfg.spend.get("chars_per_token", 3.5))
    inp = sum(estimate_tokens(items[i][0], ratio) + estimate_tokens(items[i][1], ratio) for i in missing)
    out = output_tokens_per_call * len(missing)
    price = cfg.prices.get(snapshot)
    usd = ((inp * float(price["input"]) + out * float(price["output"])) / 1e6) if price else float("nan")
    discount = float(cfg.spend.get("batch_discount", 0.5))
    return CostEstimate(snapshot, len(items), n_cached, len(missing), inp, out, usd, usd * discount,
                        bool(price))


def check_cap(est_usd: float, spent_usd: float, cap_usd: float, what: str) -> None:
    """Raise when a planned spend would take the round over its cap."""
    if est_usd != est_usd:
        raise SpendCapExceeded(f"{what}: no price configured, so the spend cannot be bounded")
    if spent_usd + est_usd > cap_usd:
        raise SpendCapExceeded(
            f"{what}: {est_usd:.4f} USD on top of {spent_usd:.4f} USD exceeds the cap of {cap_usd:.2f} USD")


def spent_so_far() -> float:
    """USD already committed this round, across every script that can spend."""
    return float(json.loads(SPEND_FILE.read_text()).get("usd", 0.0)) if SPEND_FILE.exists() else 0.0


def record_spend(usd: float) -> None:
    SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.write_text(json.dumps({"usd": spent_so_far() + usd}))
