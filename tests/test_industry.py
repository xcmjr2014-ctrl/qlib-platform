"""行业中性化的行为测试（合成数据，不依赖 rqdatac）。

运行：python3 tests/test_industry.py
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qplat.industry import neutralize  # noqa: E402


def _pred() -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [["A", "B", "C", "D"], pd.to_datetime(["2023-05-04", "2023-05-05"])],
        names=["instrument", "datetime"],
    )
    return pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]}, index=idx)


def _industry() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "instrument": ["A", "B", "C", "D"],
            "year": [2023, 2023, 2023, 2023],
            "industry": ["bank", "bank", "tech", "tech"],
        }
    )


def test_within_industry_mean_is_zero():
    out = neutralize(_pred(), _industry())
    # 每个日期整体均值不必为 0，但每个 (日期, 行业) 均值必须为 0
    df = out.reset_index().merge(_industry(), on="instrument")
    g = df.groupby(["datetime", "industry"])["score"].mean()
    assert np.allclose(g.to_numpy(), 0.0, atol=1e-12), g


def test_relative_order_within_industry_preserved():
    pred = _pred()
    out = neutralize(pred, _industry())
    day = out.xs(pd.Timestamp("2023-05-04"), level=1)["score"]
    raw = pred.xs(pd.Timestamp("2023-05-04"), level=1)["score"]
    # 行业内相对排序与差距不变：bank A<B、tech C<D，且各自差值与原值相同
    assert day["A"] < day["B"]
    assert day["C"] < day["D"]
    assert np.isclose(day["B"] - day["A"], raw["B"] - raw["A"])
    assert np.isclose(day["D"] - day["C"], raw["D"] - raw["C"])


def test_missing_industry_untouched():
    ind = _industry()
    ind.loc[ind["instrument"] == "A", "industry"] = np.nan
    pred = _pred()
    out = neutralize(pred, ind)
    day = out.xs(pd.Timestamp("2023-05-04"), level=1)["score"]
    assert day["A"] == pred.xs(pd.Timestamp("2023-05-04"), level=1)["score"]["A"]
    # 有行业的 B 仍被去均值（只与同行业有行业的样本比较）
    assert np.isclose(day["B"], 0.0)


def test_empty_industry_returns_input():
    pred = _pred()
    out = neutralize(pred, pd.DataFrame(columns=["instrument", "year", "industry"]))
    assert out.equals(pred)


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
