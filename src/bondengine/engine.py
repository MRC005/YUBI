"""PricingEngine: the façade the CLI, HTTP API and batch jobs talk to.

Design:
* Term sheets are validated and their cash flows built ONCE at load time
  (fail fast; a malformed bond can never reach the pricing path).
* Settlement views are memoised per (bond, settlement date); every quote for
  that bond that day reuses them, so the hot path is pure arithmetic.
* All state is immutable after construction except the memo cache, which is
  guarded by a lock, so the engine is safe to share across threads.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Sequence

from .batch import BatchBook
from .calendar import BusinessDayConvention, CalendarRegistry
from .cashflows import CashFlow, build_cashflows
from .curve import ZeroCurve, curve_dirty_price, z_spread
from .instruments import BondSpec
from .market_data import (MarketDataConfig, Quote, QuoteBook, QuoteType, RejectedQuote,
                          RejectReason, ordered, validate_raw)
from .pricing import (BondAnalytics, SettlementView, analytics, dirty_price, settlement_view,
                      yield_from_clean)
from .solver import NoSolutionError


@dataclass(frozen=True)
class QuoteResult:
    seq: int
    timestamp: str
    bond_id: str
    status: str                       # ACCEPTED | REJECTED
    reason: str = ""
    settlement_date: str = ""
    bid_clean: float = math.nan
    ask_clean: float = math.nan
    bid_yield: float = math.nan
    ask_yield: float = math.nan
    mid_clean: float = math.nan
    mid_dirty: float = math.nan
    accrued: float = math.nan
    mid_yield: float = math.nan
    modified_duration: float = math.nan
    convexity: float = math.nan
    dv01: float = math.nan
    z_spread_bps: float = math.nan

    def to_dict(self) -> dict:
        return asdict(self)


class PricingEngine:
    def __init__(self, specs: Iterable[BondSpec], calendars: CalendarRegistry | None = None,
                 curve: ZeroCurve | None = None) -> None:
        self.calendars = calendars or CalendarRegistry()
        self.curve = curve
        self._specs: dict[str, BondSpec] = {}
        self._flows: dict[str, tuple[CashFlow, ...]] = {}
        for spec in specs:
            if spec.bond_id in self._specs:
                raise ValueError(f"duplicate bond_id {spec.bond_id!r}")
            self._specs[spec.bond_id] = spec
            self._flows[spec.bond_id] = build_cashflows(spec, self.calendars.get(spec.calendar))
        self._views: dict[tuple[str, date], SettlementView] = {}
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- loading
    @classmethod
    def from_directory(cls, path: str | Path) -> "PricingEngine":
        path = Path(path)
        specs = [BondSpec.from_dict(d) for d in json.loads((path / "term_sheets.json").read_text())]
        calendars = CalendarRegistry()
        if (path / "holidays.json").exists():
            calendars = CalendarRegistry.from_mapping(json.loads((path / "holidays.json").read_text()))
        curve = None
        if (path / "curve.json").exists():
            curve = ZeroCurve.from_dict(json.loads((path / "curve.json").read_text()))
        return cls(specs, calendars, curve)

    # --------------------------------------------------------------- accessors
    @property
    def bond_ids(self) -> frozenset[str]:
        return frozenset(self._specs)

    def spec(self, bond_id: str) -> BondSpec:
        try:
            return self._specs[bond_id]
        except KeyError:
            raise KeyError(f"unknown bond {bond_id!r}") from None

    def cashflows(self, bond_id: str) -> tuple[CashFlow, ...]:
        self.spec(bond_id)
        return self._flows[bond_id]

    def settlement_date(self, bond_id: str, trade_date: date) -> date:
        spec = self.spec(bond_id)
        cal = self.calendars.get(spec.calendar)
        return cal.add_business_days(cal.adjust(trade_date, BusinessDayConvention.FOLLOWING),
                                     spec.settlement_days)

    def view(self, bond_id: str, settle: date) -> SettlementView:
        key = (bond_id, settle)
        v = self._views.get(key)
        if v is None:
            v = settlement_view(self.spec(bond_id), self.cashflows(bond_id), settle)
            with self._lock:
                self._views.setdefault(key, v)
        return v

    # ------------------------------------------------------------------ pricing
    def from_yield(self, bond_id: str, settle: date, y: float) -> BondAnalytics:
        return analytics(self.view(bond_id, settle), y)

    def from_clean_price(self, bond_id: str, settle: date, clean: float) -> BondAnalytics:
        v = self.view(bond_id, settle)
        return analytics(v, yield_from_clean(v, clean))

    def z_spread(self, bond_id: str, settle: date, clean: float) -> float:
        if self.curve is None:
            raise ValueError("no curve loaded")
        v = self.view(bond_id, settle)
        return z_spread(v, self.curve, clean + v.accrued)

    def curve_price(self, bond_id: str, settle: date, spread: float = 0.0) -> float:
        if self.curve is None:
            raise ValueError("no curve loaded")
        v = self.view(bond_id, settle)
        return curve_dirty_price(v, self.curve, spread) - v.accrued

    def batch(self, bond_ids: Sequence[str], settle: date) -> BatchBook:
        return BatchBook.from_views([self.view(b, settle) for b in bond_ids])

    # ------------------------------------------------------------ quote stream
    def process_quotes(self, quotes: Iterable[Quote], cfg: MarketDataConfig | None = None) -> list[QuoteResult]:
        cfg = cfg or MarketDataConfig()
        book = QuoteBook(cfg)
        known = self.bond_ids
        out: list[QuoteResult] = []
        for q in ordered(quotes):
            try:
                out.append(self._price_quote(q, known, cfg, book))
            except RejectedQuote as rej:
                out.append(QuoteResult(q.seq, q.timestamp.isoformat(), q.bond_id, "REJECTED",
                                       f"{rej.reason.value}: {rej.detail}"))
        return out

    def _price_quote(self, q: Quote, known: frozenset[str], cfg: MarketDataConfig,
                     book: QuoteBook) -> QuoteResult:
        validate_raw(q, known, cfg)
        try:
            settle = self.settlement_date(q.bond_id, q.timestamp.date())
            v = self.view(q.bond_id, settle)
            if q.quote_type is QuoteType.PRICE:
                bid_c, ask_c = q.bid, q.ask
                bid_y, ask_y = yield_from_clean(v, bid_c), yield_from_clean(v, ask_c)
            else:
                bid_y, ask_y = q.bid, q.ask
                bid_c = dirty_price(v, bid_y) - v.accrued
                ask_c = dirty_price(v, ask_y) - v.accrued
        except (NoSolutionError, ValueError) as exc:
            raise RejectedQuote(RejectReason.UNPRICEABLE, str(exc)) from exc
        # A price can be mathematically solvable yet economically absurd (a 30y
        # annual bond printed at 1e12 solves to -62 %). Bound the implied yield.
        if not (cfg.min_yield <= ask_y and bid_y <= cfg.max_yield):
            raise RejectedQuote(RejectReason.YIELD_OUT_OF_RANGE, f"implied yields {bid_y:.4%} / {ask_y:.4%}")
        mid_c = 0.5 * (bid_c + ask_c)
        book.admit(q.bond_id, q.timestamp, mid_c)
        mid_y = yield_from_clean(v, mid_c, guess=0.5 * (bid_y + ask_y))
        a = analytics(v, mid_y)
        zs = math.nan
        if self.curve is not None and self.curve.applies_to(v.spec.currency, settle):
            zs = z_spread(v, self.curve, a.dirty_price) * 1e4
        return QuoteResult(
            q.seq, q.timestamp.isoformat(), q.bond_id, "ACCEPTED", "", settle.isoformat(),
            bid_c, ask_c, bid_y, ask_y, mid_c, a.dirty_price, a.accrued_interest, mid_y,
            a.modified_duration, a.convexity, a.dv01, zs,
        )
