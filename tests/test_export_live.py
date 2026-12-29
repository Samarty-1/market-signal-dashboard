"""The live snapshot must have enough history to compute every feature."""

import numpy as np
import pandas as pd

from src import export_frontend_data as export


class _Model:
    def predict_proba(self, rows):
        return np.tile([0.4, 0.6], (len(rows), 1))


def _fake_fetch(tickers, period="5y", interval="1d"):
    """Business-day prices covering exactly the requested period, as Yahoo returns them."""
    end = pd.Timestamp("2026-12-28")
    unit = "mo" if period.endswith("mo") else "y"
    n = int(period.removesuffix(unit))
    start = end - (pd.DateOffset(months=n) if unit == "mo" else pd.DateOffset(years=n))
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    return pd.DataFrame({"date": dates, "ticker": tickers[0], "open": close, "high": close * 1.01,
                         "low": close * 0.99, "close": close, "volume": 1_000_000})


def test_every_ticker_gets_a_live_prediction(monkeypatch):
    monkeypatch.setattr(export, "fetch_prices", _fake_fetch)
    live = export._live_snapshot(_Model(), ["AAPL", "MSFT"])
    assert {t: v.get("error") for t, v in live.items()} == {"AAPL": None, "MSFT": None}
    assert all(v["price"] > 0 and v["proba"] == 0.6 for v in live.values())


def test_live_prediction_uses_the_newest_day(monkeypatch):
    """Its next-day outcome is unknown, which must not drop it as it does in training."""
    monkeypatch.setattr(export, "fetch_prices", _fake_fetch)
    live = export._live_snapshot(_Model(), ["AAPL"])
    assert live["AAPL"]["asOf"] == "2026-12-28"
    assert live["AAPL"]["price"] == round(float(_fake_fetch(["AAPL"], "2y")["close"].iloc[-1]), 4)
