"""评估关口：一个策略想被"承认"，必须整条穿过这里。

输入是纯数据（收益、换手、ADV、试验次数、指纹），不依赖 Qlib / MLflow，
因此可以单测、也可以脱离 Qlib 复用。

三种结论：
- pass         全部硬性 + 软性检查通过
- conditional  硬性通过，但软性不过或缺少 PBO 所需的同族收益矩阵
- fail         任一硬性检查不过（DSR / 净IR / PBO）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import metrics as m

FINGERPRINT_KEYS = (
    "snapshot_id",
    "config_hash",
    "git_sha",
    "seed",
    "qlib_version",
    "deps_hash",
)


@dataclass(frozen=True)
class GateThresholds:
    min_dsr: float = 0.95
    max_pbo: float = 0.50
    min_ir_gross: float = 0.80
    min_ir_net: float = 0.50
    max_annual_turnover: float = 12.0
    min_worst_rolling_ir: float = 0.0
    min_days: int = 504
    min_capacity_cny: float = 2e7
    n_blocks: int = 16
    periods_per_year: int = m.TRADING_DAYS


@dataclass
class Check:
    name: str
    value: Optional[float]
    threshold: float
    op: str  # ">=" | "<="
    passed: bool
    hard: bool
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": None if self.value is None else float(self.value),
            "threshold": float(self.threshold),
            "op": self.op,
            "passed": bool(self.passed),
            "hard": bool(self.hard),
            "note": self.note,
        }


@dataclass
class GateResult:
    status: str
    checks: List[Check]
    metrics: Dict[str, float]
    fingerprint: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "fingerprint": self.fingerprint,
            "metrics": {k: (None if v is None else float(v)) for k, v in self.metrics.items()},
            "checks": [c.as_dict() for c in self.checks],
            "warnings": self.warnings,
        }

    def to_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, ensure_ascii=False, indent=2)
        return path

    def render(self) -> str:
        lines = [f"gate: {self.status.upper()}"]
        for c in self.checks:
            mark = "PASS" if c.passed else "FAIL"
            shown = "n/a" if c.value is None else f"{c.value:.4g}"
            lines.append(
                f"  [{mark}] {c.name}: {shown} {c.op} {c.threshold:.4g}"
                + (f"  ({c.note})" if c.note else "")
            )
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)


def _check(name, value, threshold, op, hard, note="") -> Check:
    if value is None or not np.isfinite(value):
        ok = False
        note = (note + " 指标缺失").strip()
    else:
        ok = value >= threshold if op == ">=" else value <= threshold
    return Check(name=name, value=value, threshold=threshold, op=op, passed=bool(ok), hard=hard, note=note)


def evaluate_gate(
    returns: pd.Series,
    *,
    n_trials: int,
    trial_sr_std: Optional[float] = None,
    turnover: Optional[Sequence[float]] = None,
    adv_cny: Optional[float] = None,
    holding_days: int = 5,
    peer_returns: Optional[pd.DataFrame] = None,
    fingerprint: Optional[Dict[str, Any]] = None,
    returns_basis: str = "gross",
    thresholds: GateThresholds = GateThresholds(),
) -> GateResult:
    """跑一遍评估关口。

    returns      周期收益。Qlib 回测报告的 return 为毛收益（见 account.py），
                 returns_basis="gross" 时由关口按 turnover + ADV 分档成本模型扣成本；
                 returns_basis="net" 时视为已扣成本，不再重复扣。
    n_trials     同一假设族累计试验次数，来自 TrialRegistry
    trial_sr_std 同族各试验夏普的横截面标准差，用于 DSR 的 SR0 估计
    peer_returns 同族各配置的收益矩阵，用于 PBO；缺失则结论最高只能是 conditional
    adv_cny      组合层面日均成交额（元），用于容量
    returns_basis "gross" | "net"，显式声明收益口径，避免重复扣成本
    """
    warnings: List[str] = []
    r = returns.dropna().astype(float)
    if r.empty:
        raise ValueError("收益序列为空")
    if returns_basis not in ("gross", "net"):
        raise ValueError(f"未知收益口径 returns_basis={returns_basis!r}，只允许 gross / net")

    fp = dict(fingerprint or {})
    missing_fp = [k for k in FINGERPRINT_KEYS if not fp.get(k)]
    if missing_fp:
        warnings.append(f"指纹缺字段 {missing_fp}，该结论不可复现，不予认可")

    gross = r
    if returns_basis == "net":
        net = gross
        if turnover is not None:
            warnings.append("收益已按净口径提供（returns_basis=net），关口不再按换手扣成本，避免重复扣费")
    elif turnover is not None:
        net = pd.Series(
            m.net_returns(gross.values, np.asarray(turnover, dtype=float), _cost_bps(adv_cny)),
            index=gross.index,
        )
    else:
        net = gross
        warnings.append("未提供换手率，无法扣成本，净收益按毛收益处理")

    checks: List[Check] = []

    dsr = m.deflated_sharpe_ratio(net.values, n_trials=n_trials, trial_sr_std=trial_sr_std)
    checks.append(_check("dsr", dsr, thresholds.min_dsr, ">=", True, f"N={n_trials}"))

    ir_gross = m.annualized_ir(gross.values, thresholds.periods_per_year)
    ir_net = m.annualized_ir(net.values, thresholds.periods_per_year)
    checks.append(_check("ir_gross", ir_gross, thresholds.min_ir_gross, ">=", False))
    checks.append(_check("ir_net", ir_net, thresholds.min_ir_net, ">=", True))

    pbo_val: Optional[float] = None
    if peer_returns is not None and peer_returns.shape[1] >= 2:
        try:
            pbo_val = m.pbo_cscv(peer_returns, n_blocks=thresholds.n_blocks).pbo
            checks.append(_check("pbo", pbo_val, thresholds.max_pbo, "<=", True))
        except ValueError as exc:
            warnings.append(f"PBO 无法计算: {exc}")
            pbo_val = None
    if pbo_val is None:
        warnings.append("缺少可用的同族收益矩阵，PBO 未计算 → 结论最高只能到 conditional")
        checks.append(
            Check(
                name="pbo",
                value=None,
                threshold=thresholds.max_pbo,
                op="<=",
                passed=False,
                hard=False,
                note="未计算",
            )
        )

    if turnover is not None:
        to_annual = m.annual_turnover(turnover, thresholds.periods_per_year)
        checks.append(_check("annual_turnover", to_annual, thresholds.max_annual_turnover, "<=", False))

    worst_ir = m.worst_rolling_ir(net, thresholds.periods_per_year)
    checks.append(_check("worst_rolling_ir", worst_ir, thresholds.min_worst_rolling_ir, ">=", False))

    checks.append(_check("sample_days", float(r.size), float(thresholds.min_days), ">=", False))

    if adv_cny is not None:
        # 容量取决于实际持有期：持有 20 天时每天只需换 1/20 的仓位
        cap = m.capacity_cny(adv_cny, holding_days=holding_days)
        checks.append(_check("capacity_cny", cap, thresholds.min_capacity_cny, ">=", False))

    hard_fail = any(c.hard and not c.passed for c in checks)
    soft_fail = any((not c.hard) and (not c.passed) for c in checks)
    status = "fail" if hard_fail else ("conditional" if soft_fail else "pass")

    metrics = {
        "dsr": dsr,
        "ir_gross": ir_gross,
        "ir_net": ir_net,
        "pbo": pbo_val,
        "period_sharpe_net": m.period_sharpe(net.values),
        "worst_rolling_ir": worst_ir,
        "trimmed_monthly_ir": _safe_trimmed_ir(net, warnings),
        "annual_turnover": (
            m.annual_turnover(turnover, thresholds.periods_per_year)
            if turnover is not None
            else float("nan")
        ),
    }
    if turnover is not None and returns_basis == "gross":
        metrics["cost_bps_per_side"] = float(_cost_bps(adv_cny))
    _warn_uncomputable(metrics, warnings, explained={"pbo", "annual_turnover"})

    return GateResult(
        status=status,
        checks=checks,
        metrics=metrics,
        fingerprint=fp,
        warnings=warnings,
    )


def _warn_uncomputable(
    metrics: Dict[str, Optional[float]], warnings: List[str], explained: set
) -> None:
    """指标算不出来必须显式说出来，而不是留一个 NaN 在结果里。

    worst_rolling_ir 在样本短于 2 年时会静默返回 NaN——这正是关口该拦的失效模式：
    结论看起来算完了，实际少了一项检验。
    """
    for key, val in metrics.items():
        if key in explained:
            continue
        if val is None or not np.isfinite(val):
            warnings.append(f"指标 {key} 未能计算（样本或输入不足），结果中为 NaN")


def _safe_trimmed_ir(net: pd.Series, warnings: List[str]) -> float:
    if not isinstance(net.index, pd.DatetimeIndex):
        warnings.append("收益索引非 DatetimeIndex，已跳过月度稳健性检验")
        return float("nan")
    return m.trimmed_ir(net)


def _cost_bps(adv_cny: Optional[float]) -> float:
    return m.a_share_cost_bps_per_side(adv_cny if adv_cny is not None else 0.0)
