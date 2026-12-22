"""评估层的核心指标。

与 Qlib 自带 IC/IR/回撤的差别：这里每个指标都回答"结论可不可信"，而不是"收益高不高"。

约定（全局统一，避免跨模块口径漂移）：
- 收益率一律是**周期收益**（日频即日收益），夏普默认按周期计算，需年化时显式乘 sqrt(252)。
- turnover 是**期间双边换手之和**（0~2），成本按"每单位换手付一次单边成本"计。
- 所有随机相关的检验都用固定 seed，保证可复现。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, rankdata, skew

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------- 夏普与 DSR


def period_sharpe(returns: Sequence[float]) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else float("nan")


def annualized_ir(returns: Sequence[float], periods_per_year: int = TRADING_DAYS) -> float:
    return period_sharpe(returns) * np.sqrt(periods_per_year)


def expected_max_sharpe(n_trials: int, trial_sr_std: float) -> float:
    """N 次独立试验下，纯噪声能达到的最大夏普的期望（Bailey & López de Prado）。"""
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    return trial_sr_std * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))
    )


def deflated_sharpe_ratio(
    returns: Sequence[float],
    n_trials: int = 1,
    trial_sr_std: Optional[float] = None,
) -> float:
    """DSR：扣掉"试了 N 次"带来的选择偏差后，真实夏普大于 0 的概率。

    n_trials 应来自试验登记表（含被否掉的试验），不是"最后留下的那一个"。
    trial_sr_std 是各试验夏普的横截面标准差；拿不到时用 1/sqrt(T) 这一保守替代
    （等价于假设单次试验夏普的不确定性全部来自样本噪声）。
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    t = r.size
    if t < 30:
        raise ValueError(f"样本过短（T={t}），DSR 不可信")

    sr = period_sharpe(r)
    if not np.isfinite(sr):
        return float("nan")
    if trial_sr_std is None:
        trial_sr_std = 1.0 / np.sqrt(t)

    sr0 = expected_max_sharpe(n_trials, trial_sr_std)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    denom = np.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    return float(norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom))


# ---------------------------------------------------------------- PBO / CSCV


@dataclass
class PBOResult:
    pbo: float  # 过拟合概率：样本内最优在样本外落到下半区的比例
    n_combinations: int
    mean_logit: float
    top_is_config: Optional[str] = None

    def as_dict(self) -> Dict[str, float]:
        return {
            "pbo": self.pbo,
            "n_combinations": self.n_combinations,
            "mean_logit": self.mean_logit,
        }


def _sr_from_sums(s: np.ndarray, q: np.ndarray, n: float) -> np.ndarray:
    """由 (Σx, Σx², n) 直接算夏普，避免重复切数组。"""
    mean = s / n
    var = (q - s**2 / n) / (n - 1)
    var = np.where(var > 0, var, np.nan)
    return mean / np.sqrt(var)


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16) -> PBOResult:
    """CSCV 过拟合概率（Bailey et al., 2017）。

    returns: index=时间，columns=同一假设族的各配置收益。
    切 S 段 → 穷举 S/2 段为样本内 → 记录样本内最优配置在样本外的相对排名。
    """
    if n_blocks % 2 or n_blocks < 4:
        raise ValueError("n_blocks 必须是不小于 4 的偶数")
    if returns.shape[1] < 2:
        raise ValueError("PBO 需要至少 2 个配置做横截面比较")

    values = returns.to_numpy(dtype=float)
    t_total, k = values.shape
    if t_total < n_blocks * 2:
        raise ValueError(f"样本 {t_total} 期不足以切成 {n_blocks} 段")

    blocks = np.array_split(np.arange(t_total), n_blocks)
    n_b = np.array([b.size for b in blocks], dtype=float)
    sums = np.stack([values[b].sum(axis=0) for b in blocks])
    sqs = np.stack([(values[b] ** 2).sum(axis=0) for b in blocks])

    half = n_blocks // 2
    logits: List[float] = []
    is_winners: List[int] = []

    for combo in itertools.combinations(range(n_blocks), half):
        idx = list(combo)
        s_is, q_is = sums[idx].sum(axis=0), sqs[idx].sum(axis=0)
        n_is = n_b[idx].sum()
        s_oos, q_oos = sums.sum(axis=0) - s_is, sqs.sum(axis=0) - q_is
        n_oos = t_total - n_is

        sr_is = _sr_from_sums(s_is, q_is, n_is)
        sr_oos = _sr_from_sums(s_oos, q_oos, n_oos)
        if np.all(np.isnan(sr_is)):
            continue

        best = int(np.nanargmax(sr_is))
        is_winners.append(best)

        ranks = rankdata(sr_oos, method="average")  # 1 = 最差
        omega = ranks[best] / (k + 1)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        logits.append(float(np.log(omega / (1 - omega))))

    if not logits:
        raise ValueError("所有切分组合均无法计算，检查收益矩阵是否全为常数")

    arr = np.asarray(logits)
    counts = np.bincount(is_winners, minlength=k)
    top = returns.columns[int(counts.argmax())]
    return PBOResult(
        pbo=float((arr <= 0).mean()),
        n_combinations=len(logits),
        mean_logit=float(arr.mean()),
        top_is_config=str(top),
    )


# ---------------------------------------------------------------- 成本与容量


def a_share_cost_bps_per_side(adv_cny: float) -> float:
    """按成交额分档的单边全成本（佣金 + 印花税均摊 + 滑点估计）。

    分档是经验值，不是精确值：用来做"成本能否吃掉信号"的量级判断。
    """
    if not np.isfinite(adv_cny) or adv_cny <= 0:
        return 20.0
    if adv_cny >= 1e9:
        return 6.0
    if adv_cny >= 1e8:
        return 8.0
    if adv_cny >= 2e7:
        return 12.0
    return 20.0


def net_returns(
    gross: Sequence[float],
    turnover: Sequence[float],
    cost_bps_per_side: float,
) -> np.ndarray:
    """毛收益扣成本。turnover 为期间双边换手之和。"""
    g = np.asarray(gross, dtype=float)
    to = np.asarray(turnover, dtype=float)
    if g.shape != to.shape:
        raise ValueError(f"gross 与 turnover 长度不一致: {g.shape} vs {to.shape}")
    return g - to * cost_bps_per_side / 1e4


def capacity_cny(adv_cny: float, participation: float = 0.01, holding_days: int = 5) -> float:
    """容量上限：每日成交额不超过 ADV 的 participation，持有 holding_days 天。"""
    if participation <= 0 or holding_days <= 0:
        raise ValueError("participation 与 holding_days 必须为正")
    return float(adv_cny * participation * holding_days)


# ---------------------------------------------------------------- 稳健性


def monthly_returns(returns: pd.Series) -> pd.Series:
    """周期收益 → 月度收益（先按 1+ r 累积，避免简单加总偏差）。"""
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns 必须是 DatetimeIndex，否则无法按月聚合")
    return (1 + returns).groupby(pd.Grouper(freq="ME")).prod() - 1


def trimmed_ir(returns: pd.Series, trim: float = 0.1) -> float:
    """剔除最好/最差各 trim 比例的月份后重算年化 IR。

    用来回答：收益是不是靠两个暴涨月撑起来的。
    """
    m = monthly_returns(returns).dropna()
    if m.size < 10:
        return float("nan")
    k = int(np.floor(m.size * trim))
    if k == 0:
        return float(m.mean() / m.std(ddof=1) * np.sqrt(12))
    core = m.sort_values().iloc[k : m.size - k]
    sd = core.std(ddof=1)
    return float(core.mean() / sd * np.sqrt(12)) if sd > 0 else float("nan")


def worst_rolling_ir(
    returns: pd.Series, window: int = TRADING_DAYS, periods_per_year: int = TRADING_DAYS
) -> float:
    """滚动窗口中最差的年化 IR —— 比全样本 IR 更能暴露"只在某一段有效"。"""
    r = returns.dropna()
    if r.size < window * 2:
        return float("nan")
    mu = r.rolling(window).mean()
    sd = r.rolling(window).std(ddof=1)
    ir = (mu / sd) * np.sqrt(periods_per_year)
    return float(ir.min())


def annual_turnover(turnover: Sequence[float], periods_per_year: int = TRADING_DAYS) -> float:
    to = np.asarray(turnover, dtype=float)
    to = to[~np.isnan(to)]
    if to.size == 0:
        return float("nan")
    return float(to.mean() * periods_per_year)
