"""Qlib 回测产物 → 评估关口的桥。

作用：把 qlib.backtest 的 portfolio report（日 return / turnover / cost）
直接喂给 gate，避免在别处重新计算收益、口径漂移。
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from .gate import GateResult, GateThresholds, evaluate_gate


def gate_from_portfolio(
    report: pd.DataFrame,
    *,
    n_trials: int,
    trial_sr_std: Optional[float] = None,
    peer_returns: Optional[pd.DataFrame] = None,
    adv_cny: Optional[float] = None,
    holding_days: int = 5,
    fingerprint: Optional[Dict[str, object]] = None,
    returns_basis: str = "gross",
    thresholds: GateThresholds = GateThresholds(),
) -> GateResult:
    """report 需包含 qlib 标准的 return / turnover 两列。

    口径说明（已核对 qlib/backtest/account.py）：
    - qlib report 的 `return` 是**毛收益**：return_rate = (now_earning + now_cost) / last_account_value，
      其中 now_earning 已包含被扣掉的成本，加回 now_cost 即还原为扣费前收益；
    - `turnover` 为当日双边成交额 / 账户净值；
    - 因此这里把 return 作为 gross 传入关口，由关口按 turnover + ADV 分档成本模型统一扣费，
      不是重复扣费。若未来接入的收益源本身已是净收益，必须显式传 returns_basis="net"。
    """
    missing = [c for c in ("return", "turnover") if c not in report.columns]
    if missing:
        raise ValueError(f"回测报告缺少列 {missing}，现有 {list(report.columns)}")

    returns = report["return"].astype(float)
    turnover = report["turnover"].astype(float)
    return evaluate_gate(
        returns,
        n_trials=n_trials,
        trial_sr_std=trial_sr_std,
        turnover=turnover,
        adv_cny=adv_cny,
        holding_days=holding_days,
        peer_returns=peer_returns,
        fingerprint=fingerprint,
        returns_basis=returns_basis,
        thresholds=thresholds,
    )


def returns_matrix(series_map: Dict[str, pd.Series]) -> pd.DataFrame:
    """把多个配置的收益序列对齐成 PBO 需要的矩阵（按日期交集）。"""
    if len(series_map) < 2:
        raise ValueError("PBO 至少需要 2 个配置")
    df = pd.concat(series_map, axis=1)
    df.columns = list(series_map.keys())
    return df.dropna(how="all")
