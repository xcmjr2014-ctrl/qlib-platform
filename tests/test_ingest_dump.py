"""ingest 与 dump 的回归测试（全部离线，用 FakeClient 代替 rqdatac）。

运行：
    python3 tests/test_ingest_dump.py

覆盖：字段规范化、前视校验、快照幂等、对账差异、.bin 写出与回读、
后复权累乘、供应商因子缺失时的分红自算 fallback。
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qplat.data import dump_qlib  # noqa: E402
from qplat.data.ingest import IngestPipeline, RqSource  # noqa: E402

A = "600000.XSHG"  # 有供应商复权因子
B = "000001.XSHE"  # 第 6 天退市，无供应商因子，但有分红 → 走自算
Cx = "300001.XSHE"


class FakeClient:
    """模拟 rqdatac 的返回结构（含 None、索引名、'0000-00-00' 这些坑）。"""

    def __init__(self, n_days: int = 10, extra_day: bool = False):
        self.days = pd.bdate_range("2024-01-01", periods=n_days + (1 if extra_day else 0))
        self.ids = [A, B, Cx]

    def get_trading_dates(self, start, end):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        return [d.date() for d in self.days if s <= d <= e]

    def all_instruments(self, type="CS", date=None):
        return pd.DataFrame(
            [
                {
                    "order_book_id": cid,
                    "symbol": f"S{ i }",
                    "exchange": cid.split(".")[1],
                    "board_type": "MainBoard",
                    "special_type": "Normal",
                    "status": "Active",
                    "listed_date": "2020-01-01",
                    "de_listed_date": "0000-00-00",
                    "market_tplus": 1,
                    "round_lot": 100,
                }
                for i, cid in enumerate(self.ids)
            ]
        )

    def _days_for(self, cid):
        return self.days[:6] if cid == B else self.days

    def get_price(self, ids, start_date, end_date, frequency="1d", adjust_type="none"):
        rows = []
        for cid in ids:
            base = 10.0 if cid == A else 20.0
            for i, d in enumerate(self._days_for(cid)):
                close = base + 0.1 * i
                rows.append(
                    {
                        "order_book_id": cid,
                        "date": d,
                        "open": close,
                        "high": close,
                        "low": close,
                        "close": close,
                        "prev_close": base + 0.1 * (i - 1) if i else close,
                        "volume": 1e6,
                        "total_turnover": close * 1e6,
                        "num_trades": 1000.0,
                        "limit_up": close * 1.1,
                        "limit_down": close * 0.9,
                    }
                )
        return pd.DataFrame(rows).set_index(["order_book_id", "date"])

    def is_suspended(self, ids, start_date, end_date):
        return pd.DataFrame(False, index=self.days, columns=list(ids))

    def get_ex_factor(self, ids, start_date, end_date):
        if A not in ids:
            return None  # 供应商在该区间无除权记录时返回 None
        d = self.days[4]
        return pd.DataFrame(
            {
                "order_book_id": [A],
                "announcement_date": [d - pd.Timedelta(days=2)],
                "ex_cum_factor": [2.0],
                "ex_end_date": [d],
                "ex_factor": [0.5],
                "rice_create_tm": ["2024-01-01"],
            },
            index=pd.DatetimeIndex([d], name="ex_date"),
        )

    def get_dividend(self, ids, start_date, end_date):
        if B not in ids:
            return None
        d = self.days[2]
        return pd.DataFrame(
            {
                "dividend_cash_before_tax": [1.0],
                "book_closure_date": [d],
                "ex_dividend_date": [d],
                "payable_date": [d],
                "round_lot": [10],
                "advance_date": [d],
                "quarter": ["2023q4"],
                "rice_create_tm": ["2024-01-01"],
            },
            index=pd.MultiIndex.from_arrays(
                [[B], [d]], names=["order_book_id", "declaration_announcement_date"]
            ),
        )

    def get_pit_financials_ex(self, ids, fields, start_quarter, end_quarter, statements="latest"):
        rows = []
        for cid in ids:
            row = {
                "order_book_id": cid,
                "quarter": "2023q4",
                "info_date": self.days[0] - pd.Timedelta(days=5),
                "if_adjusted": 0,
                "rice_create_tm": pd.Timestamp("2024-01-01"),
            }
            row.update({f: 1.0 for f in fields})
            rows.append(row)
        return pd.DataFrame(rows).set_index(["order_book_id", "quarter"])


def _ingest(root: str, client=None, start="2024-01-01", end="2024-02-15"):
    pipe = IngestPipeline(RqSource(client=client or FakeClient()), root=root)
    return pipe, pipe.run(start, end, ingest_date="2026-12-22")


# ---------------------------------------------------------------- ingest


def test_ingest_normalizes_fields():
    with tempfile.TemporaryDirectory() as tmp:
        _, snap = _ingest(tmp)
        inst = snap.load("instruments")
        assert set(inst["qlib_code"]) == {"SH600000", "SZ000001", "SZ300001"}
        assert inst["de_listed_date"].isna().all()  # '0000-00-00' 已清洗

        bars = snap.load("daily_bars")
        assert snap.counts["daily_bars"] == 10 + 6 + 10
        assert bars["is_suspended"].dtype == bool
        # 收盘可成交：available_time 必须是当日 15:00
        assert (bars["available_time"] == bars["date"] + pd.Timedelta(hours=15)).all()


def test_ingest_fin_pit_available_next_open():
    with tempfile.TemporaryDirectory() as tmp:
        _, snap = _ingest(tmp)
        fin = snap.load("fin_pit")
        assert (fin["available_time"] > fin["info_date"]).all()
        assert (fin["available_time"].dt.hour == 9).all()


def test_snapshot_id_is_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        first = _ingest(tmp)[1]
        second = _ingest(tmp)[1]
        assert first.snapshot_id == second.snapshot_id
        meta = pd.read_parquet(os.path.join(tmp, "meta", "snapshots.parquet"))
        assert meta["snapshot_id"].nunique() == 1
        assert len(meta) == 6  # 六张表各一行


def test_reconcile_reports_row_delta():
    with tempfile.TemporaryDirectory() as tmp:
        _ingest(tmp)
        pipe = IngestPipeline(RqSource(client=FakeClient(extra_day=True)), root=tmp)
        snap = pipe.run("2024-01-01", "2024-02-15", ingest_date="2026-12-23")
        assert any("daily_bars 行数" in w for w in snap.warnings), snap.warnings


def test_include_delisted_keeps_history_stocks():
    """退市/已调出标的只有 date=None 才返回；包含它们才能避免幸存者偏差。"""

    class DelistedClient(FakeClient):
        def all_instruments(self, type="CS", date=None):
            df = super().all_instruments(type, date)
            if date is None:
                extra = pd.DataFrame(
                    [{
                        "order_book_id": "000413.XSHE",
                        "symbol": "D",
                        "exchange": "XSHE",
                        "board_type": "MainBoard",
                        "special_type": "Normal",
                        "status": "Delisted",
                        "listed_date": "2010-01-01",
                        "de_listed_date": "2021-06-01",
                        "market_tplus": 1,
                        "round_lot": 100,
                    }]
                )
                df = pd.concat([df, extra], ignore_index=True)
            return df

    with tempfile.TemporaryDirectory() as tmp:
        pipe = IngestPipeline(RqSource(client=DelistedClient()), root=tmp)
        snap = pipe.run(
            "2024-01-01", "2024-02-15", universe=[A, B, Cx, "000413.XSHE"],
            include_delisted=True, ingest_date="2026-12-22",
        )
        inst = snap.load("instruments")
        assert "000413.XSHE" in set(inst["order_book_id"])

        snap2 = pipe.run(
            "2024-01-01", "2024-02-15", universe=[A, B, Cx, "000413.XSHE"],
            include_delisted=False, ingest_date="2026-12-23",
        )
        assert "000413.XSHE" not in set(snap2.load("instruments")["order_book_id"])


def test_unavailable_rows_are_dropped_not_silently_kept():
    class LateClient(FakeClient):
        def get_pit_financials_ex(self, ids, fields, start_quarter, end_quarter, statements="latest"):
            df = super().get_pit_financials_ex(ids, fields, start_quarter, end_quarter)
            df["info_date"] = self.days[-1] + pd.Timedelta(days=10)  # 公告日晚于日历末端
            return df

    with tempfile.TemporaryDirectory() as tmp:
        pipe = IngestPipeline(RqSource(client=LateClient()), root=tmp)
        snap = pipe.run("2024-01-01", "2024-02-15", ingest_date="2026-12-22")
        assert snap.load("fin_pit").empty
        assert any("可用时点缺失" in w for w in snap.warnings), snap.warnings


# ---------------------------------------------------------------- dump


def _build(tmp: str) -> dump_qlib.BuildResult:
    _ingest(tmp)
    return dump_qlib.build_provider(root=tmp, provider_root=os.path.join(tmp, "bin"))


def test_dump_writes_qlib_layout():
    with tempfile.TemporaryDirectory() as tmp:
        res = _build(tmp)
        assert os.path.exists(os.path.join(res.provider_uri, "calendars", "day.txt"))
        assert os.path.exists(os.path.join(res.provider_uri, "instruments", "all.txt"))
        assert res.calendar_days == 10
        assert res.instruments == 3
        cal = dump_qlib.load_calendar(res.provider_uri)
        assert len(cal) == 10
        # future 日历必须是「完整日历 + 一个未来交易日」，qlib 回测末日取区间右端点要用
        with open(os.path.join(res.provider_uri, "calendars", "day_future.txt"), encoding="utf-8") as fh:
            future = [x for x in fh.read().split("\n") if x]
        assert len(future) == 11, future


def test_dump_roundtrip_close():
    with tempfile.TemporaryDirectory() as tmp:
        res = _build(tmp)
        close = dump_qlib.read_field(res.provider_uri, "SH600000", "close")
        assert len(close) == 10
        assert np.allclose(close.to_numpy(), 10.0 + 0.1 * np.arange(10))


def test_dump_delisted_instrument_window():
    with tempfile.TemporaryDirectory() as tmp:
        res = _build(tmp)
        close = dump_qlib.read_field(res.provider_uri, "SZ000001", "close")
        assert len(close) == 6  # 退市后不写空区间


def test_dump_vendor_factor_cumprod():
    with tempfile.TemporaryDirectory() as tmp:
        res = _build(tmp)
        factor = dump_qlib.read_field(res.provider_uri, "SH600000", "factor")
        assert np.allclose(factor.to_numpy()[:4], 1.0)
        assert np.allclose(factor.to_numpy()[4:], 0.5)


def test_dump_selfcomputed_factor_from_dividend():
    with tempfile.TemporaryDirectory() as tmp:
        res = _build(tmp)
        factor = dump_qlib.read_field(res.provider_uri, "SZ000001", "factor")
        expected = (20.1 - 0.1) / 20.1  # (前收 - 每股现金) / 前收
        assert np.isclose(factor.iloc[2], expected, rtol=1e-5)
        assert np.allclose(factor.iloc[3:].to_numpy(), expected)
        assert any("自算" in w for w in res.warnings)


def test_dump_rejects_calendar_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        snap = _ingest(tmp)[1]
        bars = snap.load("daily_bars")
        bars.loc[bars.index[0], "date"] = pd.Timestamp("2024-03-01")  # 不在日历里
        bars.to_parquet(snap.clean_path("daily_bars"), index=False)
        try:
            dump_qlib.build_provider(root=tmp, provider_root=os.path.join(tmp, "bin"))
        except ValueError as exc:
            assert "不在交易日历" in str(exc)
            return
        raise AssertionError("日历不一致必须硬失败")


# ---------------------------------------------------------------- runner


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
