"""Minimal JSON-over-HTTP pricing service (standard library only).

Endpoints
  GET  /health                       liveness
  GET  /bonds                        loaded term sheets
  GET  /bonds/<id>/cashflows         full cash-flow schedule
  POST /analytics                    {"bond_id", "settlement_date" | "trade_date",
                                      "yield" | "clean_price"}

ThreadingHTTPServer handles requests concurrently; this is safe because the
engine is immutable apart from a lock-guarded memo cache.
"""
from __future__ import annotations

import json
import math
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import PricingEngine

MAX_BODY = 64 * 1024


def handle_analytics(engine: PricingEngine, req: dict) -> dict:
    bond_id = req.get("bond_id")
    if not isinstance(bond_id, str):
        raise ValueError("bond_id (string) is required")
    if "settlement_date" in req:
        settle = date.fromisoformat(req["settlement_date"])
    elif "trade_date" in req:
        settle = engine.settlement_date(bond_id, date.fromisoformat(req["trade_date"]))
    else:
        raise ValueError("settlement_date or trade_date is required")
    has_y, has_p = "yield" in req, "clean_price" in req
    if has_y == has_p:
        raise ValueError("give exactly one of yield or clean_price")
    value = float(req["yield"] if has_y else req["clean_price"])
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    a = engine.from_yield(bond_id, settle, value) if has_y else engine.from_clean_price(bond_id, settle, value)
    out = a.to_dict()
    if engine.curve is not None and engine.curve.applies_to(engine.spec(bond_id).currency, settle):
        out["z_spread_bps"] = engine.z_spread(bond_id, settle, a.clean_price) * 1e4
    return out


def make_handler(engine: PricingEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "bondengine/1.0"

        def _send(self, status: int, payload: object) -> None:
            body = json.dumps(payload, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: object) -> None:  # keep test output quiet
            pass

        def do_GET(self) -> None:  # noqa: N802
            parts = [p for p in self.path.split("/") if p]
            if parts == ["health"]:
                return self._send(HTTPStatus.OK, {"status": "ok", "bonds": len(engine.bond_ids)})
            if parts == ["bonds"]:
                return self._send(HTTPStatus.OK, [engine.spec(b).to_dict() for b in sorted(engine.bond_ids)])
            if len(parts) == 3 and parts[0] == "bonds" and parts[2] == "cashflows":
                try:
                    flows = engine.cashflows(parts[1])
                except KeyError as exc:
                    return self._send(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return self._send(HTTPStatus.OK, [{
                    "accrual_start": f.accrual_start.isoformat(), "accrual_end": f.accrual_end.isoformat(),
                    "payment_date": f.payment_date.isoformat(), "notional": f.notional,
                    "coupon": f.coupon, "principal": f.principal, "regular": f.period.is_regular,
                } for f in flows])
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/analytics":
                return self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("body missing or too large")
                req = json.loads(self.rfile.read(length))
                if not isinstance(req, dict):
                    raise ValueError("JSON object expected")
                self._send(HTTPStatus.OK, handle_analytics(engine, req))
            except KeyError as exc:
                self._send(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return Handler


def serve(engine: PricingEngine, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(engine))
