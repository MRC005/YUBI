from datetime import date

import numpy as np
import pytest

from bondengine.datagen import random_universe
from bondengine.engine import PricingEngine

ASOF = date(2026, 12, 4)


@pytest.fixture(scope="module")
def setup():
    specs = random_universe(600, seed=3, asof=ASOF)
    eng = PricingEngine(specs)
    ids = []
    for s in specs:
        try:
            eng.view(s.bond_id, ASOF)
            ids.append(s.bond_id)
        except ValueError:
            pass
    return eng, ids, eng.batch(ids, ASOF)


def test_batch_price_parity_with_scalar(setup):
    eng, ids, book = setup
    ys = np.linspace(-0.01, 0.25, len(ids))
    batch = book.clean_prices(ys)
    scalar = np.array([eng.from_yield(b, ASOF, float(y)).clean_price for b, y in zip(ids, ys)])
    np.testing.assert_allclose(batch, scalar, rtol=1e-12, atol=1e-11)


def test_batch_yield_round_trip(setup):
    _, ids, book = setup
    ys = np.linspace(0.0, 0.3, len(ids))
    solved = book.yields_from_clean(book.clean_prices(ys))
    np.testing.assert_allclose(solved, ys, atol=1e-12)


def test_batch_unreachable_prices_are_nan_not_garbage(setup):
    _, ids, book = setup
    prices = book.clean_prices(np.full(len(ids), 0.05))
    prices[0], prices[1], prices[2] = 1e100, -1e4, np.nan
    solved = book.yields_from_clean(prices)
    assert np.isnan(solved[:3]).all()
    assert np.isfinite(solved[3:]).all()


def test_batch_is_deterministic(setup):
    _, ids, book = setup
    ys = np.linspace(0.01, 0.2, len(ids))
    a = book.yields_from_clean(book.clean_prices(ys))
    b = book.yields_from_clean(book.clean_prices(ys))
    assert np.array_equal(a, b)


def test_batch_arrays_are_read_only(setup):
    _, _, book = setup
    with pytest.raises(ValueError):
        book.amounts[0, 0] = 1.0
