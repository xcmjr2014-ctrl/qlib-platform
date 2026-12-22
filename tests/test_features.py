"""PIT 财务特征的无前视校验（合成数据，逐日可验证）。

运行：python3 tests/test_features.py
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qplat import features as F  # noqa: E402

CAL = pd.DatetimeIndex(pd.bdate_range("2022-04-01", "2023-12-29"))


def _pit(restate: bool = True) -> pd.DataFrame:
    rows = [
        # 2022q1 首次披露：净利 10、收入 100
        dict(order_book_id="600000.XSHG", quarter="2022q1", info_date="2022-04-20",
             available_time="2022-04-21 09:30", revenue=100.0, net_profit=10.0,
             total_equity=100.0, total_assets=200.0, total_liabilities=100.0),
        # 2023q1：收入 150 → 同比 +50%（相对去年同期首次披露的 100）
        dict(order_book_id="600000.XSHG", quarter="2023q1", info_date="2023-04-20",
             available_time="2023-04-21 09:30", revenue=150.0, net_profit=15.0,
             total_equity=110.0, total_assets=220.0, total_liabilities=110.0),
    ]
    if restate:
        # 2022q1 的更正版：2023-08-01 起才可用，净利改为 12
        rows.append(
            dict(order_book_id="600000.XSHG", quarter="2022q1", info_date="2022-04-20",
                 available_time="2023-08-01 09:30", revenue=100.0, net_profit=12.0,
                 total_equity=100.0, total_assets=200.0, total_liabilities=100.0)
        )
    df = pd.DataFrame(rows)
    df["available_time"] = pd.to_datetime(df["available_time"])
    df["info_date"] = pd.to_datetime(df["info_date"])
    return df


def _build(restate: bool = True, cross_section: bool = False) -> pd.DataFrame:
    return F.build_features(
        _pit(restate), CAL, {"600000.XSHG": "SH600000"}, cross_section=cross_section
    )


def test_no_value_before_available_time():
    f = _build()
    first = pd.Timestamp("2022-04-21")
    early = f.loc[(slice(None), f.index.get_level_values(1) < first), :]
    assert len(early) == 0 or early.isna().all().all(), "可用时点之前泄露了财务值"


def test_first_value_starts_on_available_date():
    f = _build()
    roe = f["roe"].xs("SH600000", level=0)
    assert np.isclose(roe.loc["2022-04-21"], 0.10), roe.head(3).to_dict()
    assert np.isclose(roe.loc["2023-03-31"], 0.10)


def test_restatement_takes_effect_only_when_available():
    f = _build()
    roe = f["roe"].xs("SH600000", level=0)
    # 更正版 2023-08-01 才可用；之前看到的是 2023q1 的 15/110
    assert np.isclose(roe.loc["2023-07-31"], 15 / 110), roe.loc["2023-07-31"]
    assert np.isclose(roe.loc["2023-08-01"], 0.12), roe.loc["2023-08-01"]


def test_yoy_uses_first_disclosure_not_restatement():
    f = _build()
    yoy = f["revenue_yoy"].xs("SH600000", level=0)
    # 150 / 100 - 1，而不是 150/110-1 也不是取更正后的口径
    assert np.isclose(yoy.loc["2023-04-21"], 0.5), yoy.loc["2023-04-21"]


def test_instrument_mapped_to_qlib_code():
    f = _build()
    assert list(f.index.get_level_values(0).unique()) == ["SH600000"]


def test_no_restatement_keeps_original():
    f = _build(restate=False)
    roe = f["roe"].xs("SH600000", level=0)
    # 没有更正版时，2023q1 披露后一直沿用 15/110
    assert np.isclose(roe.loc["2023-08-01"], 15 / 110), roe.loc["2023-08-01"]


# ---------------------------------------------------------------- 横截面分位


def _two_stock_pit() -> pd.DataFrame:
    """同一天两只股票，ROE 分别为 0.10 与 0.30，用于验证横截面排名。"""
    rows = []
    for code, npf in (("600000.XSHG", 10.0), ("000001.XSHE", 30.0)):
        rows.append(
            dict(order_book_id=code, quarter="2022q1", info_date="2022-04-20",
                 available_time="2022-04-21 09:30", revenue=100.0, net_profit=npf,
                 total_equity=100.0, total_assets=200.0, total_liabilities=100.0)
        )
    df = pd.DataFrame(rows)
    df["available_time"] = pd.to_datetime(df["available_time"])
    df["info_date"] = pd.to_datetime(df["info_date"])
    return df


def test_cross_section_rank_within_date():
    f = F.build_features(
        _two_stock_pit(), CAL, {"600000.XSHG": "SH600000", "000001.XSHE": "SZ000001"},
        cross_section=True,
    )
    day = pd.Timestamp("2022-04-21")
    roe = f["roe"].xs(day, level=1)
    assert np.isclose(roe.loc["SZ000001"], 1.0), roe.to_dict()  # 最高的排 1.0
    assert np.isclose(roe.loc["SH600000"], 0.5), roe.to_dict()   # 最低的排 0.5
    assert roe.between(0, 1).all()


def test_cross_section_rank_has_no_lookahead():
    """某天之后的披露不能影响之前日期的排名（排名只在同一天内横向比较）。"""
    base = F.build_features(_two_stock_pit(), CAL, cross_section=True)
    extra = _two_stock_pit()
    # 追加一条 2023-08 才可用的新披露
    extra = pd.concat([extra, pd.DataFrame([{
        "order_book_id": "600000.XSHG", "quarter": "2023q1", "info_date": "2023-07-30",
        "available_time": pd.Timestamp("2023-08-01 09:30"), "revenue": 500.0,
        "net_profit": 50.0, "total_equity": 100.0, "total_assets": 200.0,
        "total_liabilities": 100.0,
    }])], ignore_index=True)
    later = F.build_features(extra, CAL, cross_section=True)
    cutoff = pd.Timestamp("2023-07-31")
    before_a = base.loc[base.index.get_level_values(1) <= cutoff].sort_index()
    before_b = later.loc[later.index.get_level_values(1) <= cutoff].sort_index()
    assert before_a.equals(before_b), "未来披露改变了历史横截面排名"


def test_cross_section_keeps_nan():
    """只有一只股票时，缺失值不应被排名成 0/1 之外的假值。"""
    pit = _two_stock_pit()
    pit.loc[pit["order_book_id"] == "000001.XSHE", ["net_profit"]] = np.nan
    f = F.build_features(
        pit, CAL, {"600000.XSHG": "SH600000", "000001.XSHE": "SZ000001"}, cross_section=True
    )
    day = pd.Timestamp("2022-04-21")
    roe = f["roe"].xs(day, level=1)
    assert np.isnan(roe.loc["SZ000001"])
    assert np.isclose(roe.loc["SH600000"], 1.0)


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
