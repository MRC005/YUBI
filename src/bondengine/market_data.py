"""Market-data ingestion with defensive validation.

The pricing engine must never publish a price derived from a bad tick, so
every quote passes through two gates:

1. ``validate_raw``: structural checks on the raw quote (finite, positive,
   not crossed, known instrument, sane width).
2. ``QuoteBook.admit``: stateful checks in clean-price space (out-of-order,
   stale, and a jump filter that requires a confirming tick before accepting
   a large move, so a single fat-finger print cannot move the mark).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Iterable


class QuoteType(str, Enum):
    PRICE = "PRICE"   # clean price per 100 face
    YIELD = "YIELD"   # decimal yield in the bond's yield convention


class RejectReason(str, Enum):
    UNKNOWN_BOND = "UNKNOWN_BOND"
    NON_FINITE = "NON_FINITE"
    NON_POSITIVE = "NON_POSITIVE"
    CROSSED = "CROSSED"
    TOO_WIDE = "TOO_WIDE"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    STALE = "STALE"
    PRICE_JUMP_UNCONFIRMED = "PRICE_JUMP_UNCONFIRMED"
    UNPRICEABLE = "UNPRICEABLE"
    YIELD_OUT_OF_RANGE = "YIELD_OUT_OF_RANGE"


@dataclass(frozen=True)
class Quote:
    seq: int
    timestamp: datetime
    bond_id: str
    bid: float
    ask: float
    quote_type: QuoteType
    source: str = ""

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


@dataclass(frozen=True)
class MarketDataConfig:
    max_price_width_pct: float = 5.0      # (ask-bid)/mid in %
    max_yield_width_bps: float = 300.0
    max_jump_pct: float = 5.0             # mid move vs last accepted mark
    stale_after: timedelta = timedelta(hours=1)
    max_yield: float = 5.0                # 500 %; anything above is a bad print
    min_yield: float = -0.05              # -5 %; a price implying less is a bad print


class RejectedQuote(Exception):
    def __init__(self, reason: RejectReason, detail: str = "") -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason
        self.detail = detail


def validate_raw(q: Quote, known_ids: set[str] | frozenset[str], cfg: MarketDataConfig) -> None:
    if q.bond_id not in known_ids:
        raise RejectedQuote(RejectReason.UNKNOWN_BOND, q.bond_id)
    if not (math.isfinite(q.bid) and math.isfinite(q.ask)):
        raise RejectedQuote(RejectReason.NON_FINITE, f"bid={q.bid} ask={q.ask}")
    if q.quote_type is QuoteType.PRICE:
        if q.bid <= 0 or q.ask <= 0:
            raise RejectedQuote(RejectReason.NON_POSITIVE, f"bid={q.bid} ask={q.ask}")
        if q.bid > q.ask:
            raise RejectedQuote(RejectReason.CROSSED, f"bid {q.bid} > ask {q.ask}")
        if (q.ask - q.bid) / q.mid * 100.0 > cfg.max_price_width_pct:
            raise RejectedQuote(RejectReason.TOO_WIDE, f"{q.ask - q.bid:.4f}")
    else:
        if not (cfg.min_yield <= q.ask and q.bid <= cfg.max_yield):
            raise RejectedQuote(RejectReason.YIELD_OUT_OF_RANGE, f"bid={q.bid} ask={q.ask}")
        # Yield quotes: the bid (buyer) demands the HIGHER yield.
        if q.bid < q.ask:
            raise RejectedQuote(RejectReason.CROSSED, f"bid yield {q.bid} < ask yield {q.ask}")
        if (q.bid - q.ask) * 1e4 > cfg.max_yield_width_bps:
            raise RejectedQuote(RejectReason.TOO_WIDE, f"{(q.bid - q.ask) * 1e4:.1f}bp")


@dataclass
class _BondState:
    last_ts: datetime | None = None
    mark: float | None = None             # last accepted clean mid
    pending: float | None = None          # unconfirmed jump candidate


@dataclass
class QuoteBook:
    """Per-bond mark state. Single-writer: feed it from one ordered stream."""

    cfg: MarketDataConfig = field(default_factory=MarketDataConfig)
    _state: dict[str, _BondState] = field(default_factory=dict)
    _watermark: datetime | None = None

    def admit(self, bond_id: str, ts: datetime, clean_mid: float) -> None:
        st = self._state.setdefault(bond_id, _BondState())
        if self._watermark is not None and ts < self._watermark - self.cfg.stale_after:
            raise RejectedQuote(RejectReason.STALE, f"{ts} older than watermark {self._watermark}")
        if st.last_ts is not None and ts < st.last_ts:
            raise RejectedQuote(RejectReason.OUT_OF_ORDER, f"{ts} < {st.last_ts}")
        if st.mark is not None:
            move = abs(clean_mid / st.mark - 1.0) * 100.0
            if move > self.cfg.max_jump_pct:
                confirmed = st.pending is not None and abs(clean_mid / st.pending - 1.0) * 100.0 <= self.cfg.max_jump_pct
                if not confirmed:
                    st.pending = clean_mid
                    raise RejectedQuote(RejectReason.PRICE_JUMP_UNCONFIRMED, f"{move:.2f}% move held for confirmation")
        st.pending = None
        st.mark = clean_mid
        st.last_ts = ts
        if self._watermark is None or ts > self._watermark:
            self._watermark = ts

    def mark(self, bond_id: str) -> float | None:
        st = self._state.get(bond_id)
        return st.mark if st else None


def load_quotes(path: str | Path) -> list[Quote]:
    quotes = []
    with open(path, newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            quotes.append(Quote(
                seq=int(row.get("seq") or i),
                timestamp=datetime.fromisoformat(row["timestamp"]),
                bond_id=row["bond_id"].strip(),
                bid=_to_float(row["bid"]),
                ask=_to_float(row["ask"]),
                quote_type=QuoteType(row.get("quote_type", "PRICE").strip().upper()),
                source=row.get("source", ""),
            ))
    return quotes


def _to_float(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def ordered(quotes: Iterable[Quote]) -> list[Quote]:
    """Deterministic processing order: feed arrival sequence number.

    Deliberately NOT re-sorted by event time: a tick that arrives late must
    be rejected (OUT_OF_ORDER / STALE), never silently re-sequenced so that
    it overwrites a newer mark. Ties (equal seq) keep input order.
    """
    return sorted(quotes, key=lambda q: q.seq)
