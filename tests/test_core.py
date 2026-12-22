"""核心契约与评估指标的回归测试。

没有安装 pytest 也能跑：
    python3 tests/test_core.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qplat.data import contract  # noqa: E402
from qplat.eval import gate, metrics, registry  # noqa: E402

RNG = np.random.default_rng(20261222)


# ---------------------------------------------------------------- 数据契约


def test_symbol_roundtrip():
    for raw in ("000001.XSHE", "600000.XSHG", "830799.BJSE"):
        assert contract.rq_code(contract.qlib_code(raw)) == raw
    assert contract.qlib_code("600000.XSHG") == "SH600000"


def test_clean_rq_date():
    assert contract.clean_rq_date("0000-00-00") is None
    assert contract.clean_rq_date(None) is None
    assert contract.clean_rq_date("2999-12-31") is None  # 尚未退市的哨兵值
    assert contract.clean_rq_date("2024-04-20") == pd.Timestamp("2024-04-20")


def test_next_trading_open():
    cal = pd.bdate_range("2024-04-19", periods=4)
    ts = contract.next_trading_open("2024-04-20", cal)  # 周六公告
    assert ts == pd.Timestamp("2024-04-22 09:30")


def _fin_pit_frame():
    return pd.DataFrame(
        {
            "order_book_id": ["000001.XSHE"],
            "quarter": ["2024q1"],
            "info_date": [pd.Timestamp("2024-04-20")],
            "if_adjusted": [0],
            "record_create_time": [pd.Timestamp("2024-04-19 20:11")],
            "revenue": [1.0],
            "operating_revenue": [1.0],
            "net_profit": [1.0],
            "total_assets": [1.0],
            "total_liabilities": [1.0],
            "total_equity": [1.0],
            "available_time": [pd.Timestamp("2024-04-22 09:30")],
            "ingest_time": [pd.Timestamp("2026-12-22")],
        }
    )


def test_validate_accepts_good_frame():
    report = contract.validate(_fin_pit_frame(), "fin_pit")
    assert report.rows == 1


def test_validate_rejects_lookahead():
    df = _fin_pit_frame()
    df.loc[0, "available_time"] = pd.Timestamp("2024-04-19 09:30")  # 早于公告日
    try:
        contract.validate(df, "fin_pit")
    except ValueError as exc:
        assert "前视偏差" in str(exc)
    else:
        raise AssertionError("应拒绝 available_time 早于 event_time 的记录")


def test_validate_rejects_duplicate_pk():
    df = pd.concat([_fin_pit_frame(), _fin_pit_frame()], ignore_index=True)
    try:
        contract.validate(df, "fin_pit")
    except ValueError as exc:
        assert "主键重复" in str(exc)
    else:
        raise AssertionError("应拒绝主键重复")


# ---------------------------------------------------------------- 指标


def test_dsr_penalizes_more_trials():
    r = RNG.normal(0.0008, 0.01, 756)
    loose = metrics.deflated_sharpe_ratio(r, n_trials=1)
    strict = metrics.deflated_sharpe_ratio(r, n_trials=1000, trial_sr_std=0.02)
    assert loose > 0.85, loose
    assert strict < loose - 0.1, (loose, strict)


def test_pbo_high_for_pure_noise():
    rng = np.random.default_rng(13)
    rs = pd.DataFrame(rng.normal(0, 0.01, (800, 30)))
    res = metrics.pbo_cscv(rs, n_blocks=16)
    assert 0.2 < res.pbo < 0.8, res.pbo


def test_pbo_low_for_real_edge():
    rng = np.random.default_rng(11)
    data = rng.normal(0, 0.01, (800, 30))
    data[:, 0] += 0.0015  # 只有一个配置真有边际
    rs = pd.DataFrame(data)
    res = metrics.pbo_cscv(rs, n_blocks=16)
    assert res.pbo < 0.3, res.pbo


def test_cost_and_capacity():
    gross = np.full(5, 0.001)
    turnover = np.full(5, 0.5)
    net = metrics.net_returns(gross, turnover, 8.0)
    assert np.all(net < gross)
    assert metrics.capacity_cny(1e9) < metrics.capacity_cny(2e9)
    assert metrics.a_share_cost_bps_per_side(2e9) < metrics.a_share_cost_bps_per_side(1e7)


# ---------------------------------------------------------------- 关口


def _returns_frame(mean: float, periods: int = 756, n_noise: int = 20, seed: int = 20261222):
    # 每次调用用独立的 RNG：否则测试之间共享全局 RNG，增删一个用例就会改变
    # 后续用例的数据，出现"加个测试导致旧测试挂掉"的伪失败。
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=periods)
    data = {"signal": rng.normal(mean, 0.01, periods)}
    for i in range(n_noise):
        data[f"noise_{i}"] = rng.normal(0, 0.01, periods)
    return pd.DataFrame(data, index=idx)


def _fingerprint():
    return {
        "snapshot_id": "cn_v20261222",
        "config_hash": "abc123",
        "git_sha": "deadbeef",
        "seed": 42,
        "qlib_version": "0.9.7",
        "deps_hash": "lock123456",
    }


def test_gate_pass_with_peers():
    df = _returns_frame(0.0025)
    res = gate.evaluate_gate(
        df["signal"],
        n_trials=12,
        trial_sr_std=0.01,
        turnover=np.full(len(df), 0.04),
        adv_cny=5e8,
        peer_returns=df,
        fingerprint=_fingerprint(),
    )
    assert res.status == "pass", res.render()
    assert res.metrics["ir_net"] > 0.5


def test_gate_conditional_without_peers():
    df = _returns_frame(0.0015)
    res = gate.evaluate_gate(
        df["signal"],
        n_trials=3,
        turnover=np.full(len(df), 0.04),
        adv_cny=5e8,
        fingerprint=_fingerprint(),
    )
    assert res.status == "conditional", res.render()
    assert any("PBO" in w for w in res.warnings)


def test_gate_fail_on_noise():
    df = _returns_frame(0.0)
    res = gate.evaluate_gate(
        df["signal"],
        n_trials=500,
        trial_sr_std=0.01,
        turnover=np.full(len(df), 0.04),
        adv_cny=5e8,
        peer_returns=df,
        fingerprint=_fingerprint(),
    )
    assert res.status == "fail", res.render()
    assert res.metrics["dsr"] < 0.95


def test_gate_capacity_scales_with_holding_days():
    """容量 = ADV × 参与率 × 持有天数，持有期越长容量越大，不能写死 5 天。"""
    df = _returns_frame(0.0012)
    kwargs = dict(
        n_trials=1,
        turnover=np.full(len(df), 0.04),
        adv_cny=2.5e8,
        peer_returns=df,
        fingerprint=_fingerprint(),
    )
    r5 = gate.evaluate_gate(df["signal"], holding_days=5, **kwargs)
    r20 = gate.evaluate_gate(df["signal"], holding_days=20, **kwargs)
    cap = lambda res: next(c.value for c in res.checks if c.name == "capacity_cny")
    assert np.isclose(cap(r20), cap(r5) * 4)


def test_gate_worst_rolling_ir_is_soft_check():
    """全样本很强但有一年亏钱：硬性检查全过，软性检查把它降为 conditional。"""
    df = _returns_frame(0.0025)
    sig = df["signal"].copy()
    sig.iloc[252:504] = -0.002  # 中间一年为负
    res = gate.evaluate_gate(
        sig, n_trials=1, turnover=np.full(len(sig), 0.04), adv_cny=5e8,
        fingerprint=_fingerprint(),
    )
    chk = next(c for c in res.checks if c.name == "worst_rolling_ir")
    assert chk.value < 0 and not chk.passed and not chk.hard, res.render()
    assert res.status == "conditional", res.render()


def test_gate_flags_missing_fingerprint():
    df = _returns_frame(0.0012)
    res = gate.evaluate_gate(
        df["signal"],
        n_trials=1,
        turnover=np.full(len(df), 0.04),
        adv_cny=5e8,
        peer_returns=df,
        fingerprint={},
    )
    assert any("指纹缺字段" in w for w in res.warnings)


def test_gate_returns_basis_net_does_not_double_cost():
    """收益已是净口径时显式声明 net，关口不能再扣一次成本。"""
    df = _returns_frame(0.002)
    kwargs = dict(
        n_trials=1,
        turnover=np.full(len(df), 0.5),
        adv_cny=5e8,
        peer_returns=df,
        fingerprint=_fingerprint(),
    )
    gross_basis = gate.evaluate_gate(df["signal"], returns_basis="gross", **kwargs)
    net_basis = gate.evaluate_gate(df["signal"], returns_basis="net", **kwargs)
    assert net_basis.metrics["ir_net"] > gross_basis.metrics["ir_net"]
    assert net_basis.metrics["ir_net"] == net_basis.metrics["ir_gross"]
    assert any("避免重复扣费" in w for w in net_basis.warnings)
    try:
        gate.evaluate_gate(df["signal"], returns_basis="bad", **kwargs)
    except ValueError:
        pass
    else:
        raise AssertionError("非法收益口径应报错")


def test_purge_segments_leaves_horizon_gap():
    """train/valid/test 边界要按交易日历留出 horizon 天 embargo，且三段不重叠。"""
    from qplat.run import purge_segments

    cal = pd.bdate_range("2022-01-03", "2023-12-29")
    raw = {
        "train": ("2022-01-03", "2022-06-30"),
        "valid": ("2022-06-30", "2022-12-30"),
        "test": ("2022-12-30", "2023-12-29"),
    }
    out = purge_segments(raw, horizon=5, calendar=cal)
    pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(cal)}
    assert pos[out["valid"][0]] - pos[out["train"][1]] == 6  # 5 天 embargo + 1 天边界
    assert pos[out["test"][0]] - pos[out["valid"][1]] == 6
    assert out["train"][1] < out["valid"][0] < out["valid"][1] < out["test"][0]


def test_gate_warns_when_metric_uncomputable():
    """样本短于 2 年时 worst_rolling_ir 算不出来，必须显式报警而不是留 NaN。"""
    df = _returns_frame(0.0012, periods=242)
    res = gate.evaluate_gate(
        df["signal"],
        n_trials=1,
        turnover=np.full(len(df), 0.04),
        adv_cny=5e8,
        peer_returns=df,
        fingerprint=_fingerprint(),
    )
    assert not np.isfinite(res.metrics["worst_rolling_ir"])
    assert any("worst_rolling_ir" in w for w in res.warnings), res.warnings
    # 已单独说明的指标不重复报警
    assert not any("pbo" in w and "未能计算" in w for w in res.warnings)


# ---------------------------------------------------------------- 登记表


def test_registry_counts_all_trials_including_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        reg = registry.TrialRegistry(os.path.join(tmp, "trials.jsonl"))
        reg.log("momentum", "20d 动量有效", metrics={"period_sharpe": 0.05}, status="promising")
        reg.log("momentum", "10d 动量有效", metrics={"period_sharpe": 0.02}, status="rejected")
        reg.log("momentum", "5d 反转有效", metrics={"period_sharpe": -0.01}, status="tried")
        assert reg.n_trials("momentum") == 3
        assert reg.n_trials("value") == 0
        std = reg.sr_std("momentum")
        assert std is not None and std > 0
        assert reg.summary()["by_family"]["momentum"]["rejected"] == 1


def test_family_key_scopes_hypothesis_not_evaluation_choices():
    """DSR 的 N 按假设族计数：换时段/种子算同族，换股票池/标签/特征算另一族。"""
    from qplat.run import _family

    u = ["SH600000", "SZ000001"]
    base = _family("lgbm", "Ref($close,-20)/$close-1", 20, True, "industry", "snap1", u)
    assert _family("lgbm", "Ref($close,-20)/$close-1", 20, True, "industry", "snap1", u) == base
    assert _family("lgbm", "Ref($close,-20)/$close-1", 20, True, "industry", "snap1", u + ["SH600001"]) != base
    assert _family("lgbm", "Ref($close,-5)/$close-1", 20, True, "industry", "snap1", u) != base
    assert _family("lgbm", "Ref($close,-20)/$close-1", 40, True, "industry", "snap1", u) != base
    assert _family("lgbm", "Ref($close,-20)/$close-1", 20, False, "industry", "snap1", u) != base
    assert _family("lgbm", "Ref($close,-20)/$close-1", 20, True, "none", "snap1", u) != base
    assert _family("lgbm", "Ref($close,-20)/$close-1", 20, True, "industry", "snap2", u) != base


def test_registry_roundtrip_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "sub", "trials.jsonl")
        reg = registry.TrialRegistry(path)
        t = reg.log("x", "h", fingerprint={"snapshot_id": "s1"})
        assert len(reg.read()) == 1
        assert reg.read()[0].trial_id == t.trial_id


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
