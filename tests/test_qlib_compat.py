"""用真实 qlib 加载自建 .bin，防止"格式约定错但自测全绿"的静默回归。

为什么单列一个文件：.bin 的真正约定（首元素是起始索引、数值写到日历末端）
只有在 qlib 实际读取时才暴露，自建 reader 会和 writer 一起错。所以这条校验
必须跑在真 qlib 上。

没装 pyqlib 的环境自动 skip（不影响主测试套件）：
    python3 tests/test_qlib_compat.py                    # skip
    ~/.venvs/qplat-qlib/bin/python tests/test_qlib_compat.py   # 真跑
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
import traceback
from unittest import SkipTest

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

try:  # pragma: no cover - 依赖是否装了 pyqlib
    import qlib
    from qlib.data import D

    HAS_QLIB = True
except ImportError:  # pragma: no cover
    HAS_QLIB = False

from qplat.data import dump_qlib  # noqa: E402
from qplat.data.ingest import IngestPipeline, RqSource  # noqa: E402
from test_ingest_dump import FakeClient  # noqa: E402

# FakeClient 的合成行情：A 每天 +0.1，B 第 6 天后无行情（模拟退市），C 同 B 的价格区间
A, B = "SH600000", "SZ000001"
DAYS = 10

_state = {"provider": None}


def _provider() -> str:
    if not HAS_QLIB:
        raise SkipTest("未安装 pyqlib，跳过真 qlib 校验")
    if _state["provider"]:
        return _state["provider"]

    root = tempfile.mkdtemp(prefix="qplat_qlib_")
    atexit.register(shutil.rmtree, root, True)
    pipe = IngestPipeline(RqSource(client=FakeClient(n_days=DAYS)), root=root)
    pipe.run("2024-01-01", "2024-01-31", ingest_date="2026-12-22")
    res = dump_qlib.build_provider(root=root, provider_root=os.path.join(root, "bin"))
    qlib.init(provider_uri=res.provider_uri, region="cn")
    _state["provider"] = res.provider_uri
    return res.provider_uri


def _features(codes, fields):
    return D.features(
        codes, fields, start_time="2024-01-01", end_time="2024-01-31", freq="day"
    )


# ---------------------------------------------------------------- 基础加载


def test_qlib_loads_calendar_and_instruments():
    _provider()
    cal = D.calendar(start_time="2024-01-01", end_time="2024-01-31", freq="day")
    inst = D.list_instruments(D.instruments("all"), as_list=True)
    assert len(cal) == DAYS, len(cal)
    assert sorted(inst) == ["SH600000", "SZ000001", "SZ300001"], inst


def test_qlib_future_calendar_covers_last_step():
    """回测末步需要日历下一格；缺 day_future.txt 会在末日 IndexError。"""
    _provider()
    from qlib.data.data import Cal

    plain = D.calendar(start_time="2024-01-01", end_time="2024-01-31", freq="day")
    future = Cal.calendar(freq="day", future=True)
    assert len(future) >= len(plain) + 1, (len(future), len(plain))


def test_qlib_reads_bin_values_exactly():
    _provider()
    df = _features([A], ["$close", "$volume", "$amount", "$limit_up"])
    expected = 10.0 + 0.1 * np.arange(DAYS)
    got = df["$close"].to_numpy()
    assert len(got) == DAYS
    assert np.allclose(got, expected, atol=1e-5), got
    # float32 存浮点价格必然有精度损失，这里确认量级正确而不是被当作索引
    assert np.allclose(df["$limit_up"].to_numpy(), expected * 1.1, atol=1e-4)


def test_qlib_start_index_not_mistaken_for_price():
    """回归：首元素若没写起始索引，qlib 会把首个价格当索引，整段静默 NaN。"""
    _provider()
    df = _features([A], ["$close"])
    assert df.isna().sum().iloc[0] == 0, "出现 NaN 说明 .bin 首元素约定被破坏"
    assert df["$close"].iloc[0] == np.float32(10.0)


# ---------------------------------------------------------------- 表达式与复权


def test_qlib_expression_engine_close_to_close():
    _provider()
    df = _features([A], ["Ref($close, -1)/$close - 1"]).dropna()
    closes = 10.0 + 0.1 * np.arange(DAYS)
    expected = closes[1:] / closes[:-1] - 1
    assert len(df) == DAYS - 1  # 末日本身无未来价
    assert np.allclose(df.iloc[:, 0].to_numpy(), expected, atol=1e-5)


def test_qlib_vendor_factor_applied():
    _provider()
    factor = _features([A], ["$factor"]).iloc[:, 0]
    # FakeClient 在第 5 个交易日（索引 4）给出 ex_factor=0.5
    assert np.allclose(factor.to_numpy()[:4], 1.0)
    assert np.allclose(factor.to_numpy()[4:], 0.5)

    adj = _features([A], ["$close*$factor"]).iloc[:, 0]
    raw = _features([A], ["$close"]).iloc[:, 0]
    # 后复权的语义就是「原价 × 累计因子」。价格是否连续取决于行情本身有没有除权跳空，
    # 合成数据没模拟跳空，所以这里只校验乘法关系，不校验连续性。
    assert np.allclose(adj.to_numpy(), raw.to_numpy() * factor.to_numpy(), atol=1e-4)


def test_qlib_selfcomputed_factor_from_dividend():
    _provider()
    factor = _features([B], ["$factor"]).iloc[:, 0].dropna()
    expected = (20.1 - 0.1) / 20.1  # 供应商无因子 → 由现金分红自算
    assert np.isclose(factor.iloc[2], expected, rtol=1e-4), (factor.iloc[2], expected)


# ---------------------------------------------------------------- 退市与 padding


def test_qlib_delisted_instrument_padded_with_nan():
    _provider()
    df = _features([B], ["$close"])
    # qlib 返回全区间，退市后为 NaN；我们的 padding 不能把长度截断
    assert len(df) == DAYS, len(df)
    assert df.isna().sum().iloc[0] == DAYS - 6
    assert df.dropna().index[-1][1].strftime("%Y-%m-%d") == "2024-01-08"


# ---------------------------------------------------------------- runner


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    passed = failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS {name}")
        except SkipTest as exc:
            skipped += 1
            print(f"SKIP {name} — {exc}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
