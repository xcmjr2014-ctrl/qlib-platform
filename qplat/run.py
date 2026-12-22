"""端到端闭环入口：快照 → Alpha158 → LGBM → 回测 → 评估关口 → 试验登记。

用法：
    python -m qplat.run --root data --snapshot <id> --universe-file ids.txt \
        --start 2021-01-01 --train-end 2022-06-30 --valid-end 2022-12-31 --end 2023-12-31

设计取舍：
- 参数网格只用来生成 PBO 需要的同族收益矩阵，不用于"挑最好的那个"；
  n_trials 取本轮实际试验数，失败/难看的配置也一并登记。
- 执行假设为收盘成交（与契约一致），exchange 的 deal_price 显式设为 close。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .eval import bridge
from .eval.registry import TrialRegistry


# ---------------------------------------------------------------- 工具


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git_sha() -> str:
    """当前代码提交；工作区有未提交改动时带 -dirty，避免把脏代码当可复现版本。"""
    try:
        root = _project_root()
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
        if not sha:
            return "nogit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "nogit"


def _qlib_version() -> str:
    try:
        import qlib

        v = getattr(qlib, "__version__", None)
        if v:
            return str(v)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version("pyqlib")
    except Exception:
        return "unknown"


def _deps_hash(lock_path: Optional[str] = None) -> str:
    """依赖锁文件内容哈希；锁文件不存在时显式返回 nolock，不静默通过。"""
    path = lock_path or os.environ.get("QPLAT_LOCK") or os.path.join(_project_root(), "requirements.lock")
    if not os.path.exists(path):
        return "nolock"
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:10]


def _config_hash(obj: Dict) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def purge_segments(
    segments: Dict[str, Sequence[str]], horizon: int, calendar: Sequence
) -> Dict[str, tuple]:
    """按交易日历在 train/valid/test 之间留出 horizon 天 embargo，并消除边界重叠。

    标签是未来 horizon 日收益（Ref($close,-horizon)/$close-1），若不 purge，
    训练集最后几天的标签会用到验证期/测试期价格，形成隐性前视。
    这里把 train 最后 horizon 个交易日、valid 最后 horizon 个交易日裁掉，
    同时保证三段日期区间互不重叠。
    """
    if horizon < 0:
        raise ValueError("horizon 必须非负")
    cal = pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize().drop_duplicates().sort_values()
    if cal.empty:
        raise ValueError("交易日历为空，无法切分")

    def _first_ge(ts) -> int:
        pos = int(cal.searchsorted(pd.Timestamp(ts).normalize(), side="left"))
        if pos >= len(cal):
            raise ValueError(f"日期 {ts} 晚于日历末尾 {cal[-1]}")
        return pos

    def _last_le(ts) -> int:
        pos = int(cal.searchsorted(pd.Timestamp(ts).normalize(), side="right")) - 1
        if pos < 0:
            raise ValueError(f"日期 {ts} 早于日历起点 {cal[0]}")
        return pos

    train_start = _first_ge(segments["train"][0])
    valid_start_orig = _first_ge(segments["valid"][0])
    test_start_orig = _first_ge(segments["test"][0])

    train_end_bound = min(_last_le(segments["train"][1]), valid_start_orig - 1)
    valid_end_bound = min(_last_le(segments["valid"][1]), test_start_orig - 1)
    test_end = _last_le(segments["test"][1])

    train_end = train_end_bound - horizon
    valid_start = train_end_bound + 1
    valid_end = valid_end_bound - horizon
    test_start = valid_end_bound + 1

    if train_start > train_end:
        raise ValueError(f"训练集扣除 embargo={horizon} 天后为空")
    if valid_start > valid_end:
        raise ValueError(f"验证集扣除 embargo={horizon} 天后为空")
    if test_start > test_end:
        raise ValueError("测试集为空")

    def fmt(i: int) -> str:
        return cal[i].strftime("%Y-%m-%d")

    return {
        "train": (fmt(train_start), fmt(train_end)),
        "valid": (fmt(valid_start), fmt(valid_end)),
        "test": (fmt(test_start), fmt(test_end)),
    }


def ensure_provider(root: str, snapshot: Optional[str]) -> str:
    from .data import dump_qlib

    snap = dump_qlib.resolve_snapshot(root, snapshot)
    provider = os.path.abspath(os.path.join(root, "bin", snap))
    if not os.path.exists(os.path.join(provider, "instruments", "all.txt")):
        res = dump_qlib.build_provider(
            root=root, snapshot_id=snap, provider_root=os.path.join(root, "bin")
        )
        provider = os.path.abspath(res.provider_uri)
    return provider


def load_universe(path: Optional[str], market: Optional[str]) -> Sequence[str]:
    """统一成 qlib 代码（SH600519）。允许传入 RQData 风格的 600519.XSHG。"""
    from .data.contract import qlib_code

    if not path:
        return market or "all"

    def _norm(x: str) -> str:
        return qlib_code(x) if "." in x else x

    with open(path, encoding="utf-8") as fh:
        return [_norm(x.strip()) for x in fh if x.strip()]


# ---------------------------------------------------------------- 单次实验


def run_variant(
    dataset, segments, topk: int, n_drop: int, lr: float, seed: int,
    model_kind: str = "lgbm", benchmark: Optional[str] = "SH000300",
    hold_thresh: int = 1, extra=None, neutralize_industry: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    from qlib.backtest import backtest
    from qlib.contrib.strategy import TopkDropoutStrategy

    from .model import build_model

    model = build_model(model_kind, learning_rate=lr, seed=seed, extra=extra)
    model.fit(dataset)
    pred = model.predict(dataset)
    if isinstance(pred, pd.Series):
        pred = pred.to_frame("score")
    if neutralize_industry is not None and not neutralize_industry.empty:
        from .industry import neutralize

        pred = neutralize(pred, neutralize_industry)

    strategy = TopkDropoutStrategy(signal=pred, topk=topk, n_drop=n_drop, hold_thresh=hold_thresh)
    test_start, test_end = segments["test"]
    pmd, _ = backtest(
        start_time=test_start,
        end_time=test_end,
        strategy=strategy,
        executor={
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        benchmark=benchmark,
        account=1e8,
        exchange_kwargs={
            "freq": "day",
            "limit_threshold": 0.095,
            "deal_price": "close",  # 与契约的执行假设一致
            "open_cost": 0.0005,
            "close_cost": 0.0015,
            "min_cost": 5,
        },
    )
    report, _positions = pmd["1day"]
    return report


def build_dataset(universe, segments, label: str):
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH

    handler = Alpha158(
        instruments=universe,
        start_time=segments["train"][0],
        end_time=segments["test"][1],
        fit_start_time=segments["train"][0],
        fit_end_time=segments["train"][1],
        label=[label],
    )
    return DatasetH(
        handler=handler,
        segments={
            "train": segments["train"],
            "valid": segments["valid"],
            "test": segments["test"],
        },
    )


def estimate_adv(instruments) -> float:
    """单票日均成交额（中位数）。容量 = 该值 × 参与率 × 持有天数。"""
    from qlib.data import D

    df = D.features(instruments, ["$amount"], freq="day")
    if df.empty:
        return 0.0
    per_stock = df.groupby(level=0)["$amount"].mean()
    return float(per_stock.median())

def _family(model: str, label: str, hold_thresh: int, with_fin: bool, neutralize: str,
            snapshot_id: str, universe: Sequence[str]) -> str:
    """DSR 的"假设族"：同一预测问题下的所有试验算一族。

    族内 = 同一模型、同一特征集、同一标签、同一持有约束、同一中性化方式、同一快照与股票池。
    换股票池/标签/特征是在问另一个问题，把那些试验混进 N 会把 DSR 门槛抬到与本次
    结论无关的高度（实测混计 N=76 时要求年化净 IR≈2.4）。
    族内的 topk/lr/seed/测试时段仍逐条计数（含失败），多重检验不会被低估。
    """
    return (
        f"{model}|{'fin' if with_fin else 'base'}|h{hold_thresh}|{neutralize}"
        f"|{snapshot_id}|{_config_hash({'codes': sorted(universe)})[:8]}"
        f"|lbl{_config_hash({'label': label})[:6]}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="qplat 端到端闭环")
    ap.add_argument("--root", default="data")
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--universe-file", default=None)
    ap.add_argument("--market", default=None)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--train-end", default="2022-06-30")
    ap.add_argument("--valid-end", default="2022-12-31")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--label", default=None, help="自定义标签表达式；留空则按 label-horizon 生成")
    ap.add_argument("--label-horizon", type=int, default=None, help="标签周期 N（Ref($close,-N)/$close-1），默认与 hold-thresh 对齐")
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "hgb", "ridge"])
    ap.add_argument("--benchmark", default="SH000300", help="留空则不计算基准")
    ap.add_argument("--hold-thresh", type=int, default=1, help="最短持有天数，用于降频")
    ap.add_argument("--with-fin", action="store_true", help="拼接 PIT 财务特征")
    ap.add_argument("--neutralize", default="none", choices=["none", "industry"], help="预测分数中性化")
    ap.add_argument("--topk", default="30,50", help="逗号分隔，用于生成同族收益矩阵")
    ap.add_argument("--lr", default="0.05,0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--no-purge", action="store_true", help="关闭 train/valid/test 边界的 embargo（仅用于复现旧结果，不建议）")
    args = ap.parse_args(argv)

    import qlib

    provider = ensure_provider(args.root, args.snapshot)
    qlib.init(provider_uri=provider, region="cn")
    snapshot_id = os.path.basename(provider)
    universe = load_universe(args.universe_file, args.market)

    raw_segments = {
        "train": (args.start, args.train_end),
        "valid": (args.train_end, args.valid_end),
        "test": (args.valid_end, args.end),
    }
    horizon = args.label_horizon if args.label_horizon is not None else args.hold_thresh
    label = args.label or f"Ref($close,-{horizon})/$close-1"
    if args.no_purge:
        segments = raw_segments
        purge_days = 0
    else:
        from qlib.data import D

        cal = D.calendar(start_time=args.start, end_time=args.end, freq="day")
        segments = purge_segments(raw_segments, horizon, cal)
        purge_days = horizon
    print(f"[label] {label}  (horizon={horizon}, hold_thresh={args.hold_thresh}, purge_days={purge_days})")
    print(f"[segments] raw={raw_segments}")
    print(f"[segments] used={segments}")
    dataset = build_dataset(universe, segments, label)

    extra = None
    if args.with_fin:
        from qlib.data import D

        from .features import attach, build_features, load_pit

        cal = D.calendar(start_time=segments["train"][0], end_time=segments["test"][1], freq="day")
        pit = load_pit(args.root, snapshot_id)
        inst = pd.read_parquet(os.path.join(args.root, "clean", "instruments", f"{snapshot_id}.parquet"))
        code_map = dict(zip(inst["order_book_id"], inst["qlib_code"]))
        extra = attach(build_features(pit, cal, code_map))
        print(f"[fin] features {extra.shape}, 覆盖 {extra.index.get_level_values(0).nunique()} 只")

    industry_map = None
    if args.neutralize == "industry":
        from .industry import fetch_industry

        years = sorted({pd.Timestamp(d).year for d in pd.bdate_range(args.start, args.end)})
        industry_map = fetch_industry(universe, years)
        print(f"[neutralize] industry map rows={len(industry_map)}, 覆盖 {industry_map['instrument'].nunique()} 只")

    topks = [int(x) for x in args.topk.split(",") if x]
    lrs = [float(x) for x in args.lr.split(",") if x]
    variants = [
        {"topk": t, "n_drop": max(1, t // 10), "lr": lr, "seed": args.seed}
        for t in topks
        for lr in lrs
    ]

    family = _family(
        args.model, label, args.hold_thresh, args.with_fin, args.neutralize, snapshot_id, universe
    )
    base_config = {
        "variants": variants,
        "label": label,
        "segments": segments,
        "raw_segments": raw_segments,
        "purge_days": purge_days,
        "model": args.model,
        "hold_thresh": args.hold_thresh,
        "with_fin": "cs_rank" if args.with_fin else False,
        "neutralize": args.neutralize,
        "snapshot_id": snapshot_id,
        # 股票池不同结果就不可比，必须进指纹，否则会覆盖同名产物
        "universe": _config_hash({"codes": sorted(universe)}),
        "returns_basis": "gross",
    }
    fingerprint = {
        "snapshot_id": snapshot_id,
        "config_hash": _config_hash(base_config),
        "family": family,
        "git_sha": _git_sha(),
        "seed": args.seed,
        "qlib_version": _qlib_version(),
        "deps_hash": _deps_hash(),
    }

    reg = TrialRegistry(os.path.join(args.runs_dir, "trials.jsonl"))
    reports: Dict[str, pd.DataFrame] = {}
    for v in variants:
        name = f"topk{v['topk']}_lr{v['lr']}"
        print(f"[run] {name}")
        rep = run_variant(
            dataset, segments, v["topk"], v["n_drop"], v["lr"], v["seed"], args.model,
            benchmark=args.benchmark or None,
            hold_thresh=args.hold_thresh,
            extra=extra,
            neutralize_industry=industry_map,
        )
        reports[name] = rep
        # 每个配置跑完立刻登记：即使后面关口失败/中断，试验次数 N 也不会漏记
        reg.log(
            family=family,
            hypothesis=f"Alpha158 + {args.model} {name}",
            fingerprint={
                **fingerprint,
                "variant": name,
                "variant_hash": _config_hash({**base_config, "variant": v}),
            },
            metrics={"period_sharpe": float(rep["return"].mean() / rep["return"].std(ddof=1))},
            status="tried",
        )

    primary = next(iter(reports))
    peer = bridge.returns_matrix({k: r["return"] for k, r in reports.items()})

    adv = estimate_adv(universe)
    # DSR 的 N 必须来自登记表累计（含历史失败/当前所有配置），不能只用本轮 variant 数
    n_trials = reg.n_trials(family)
    trial_sr_std = reg.sr_std(family)
    gate_fp = {
        **fingerprint,
        "n_trials": n_trials,
        "trial_sr_std": trial_sr_std,
        "returns_basis": "gross",
    }
    print(f"[gate] family={family} N={n_trials} trial_sr_std={trial_sr_std}")
    result = bridge.gate_from_portfolio(
        reports[primary],
        n_trials=n_trials,
        trial_sr_std=trial_sr_std,
        peer_returns=peer,
        adv_cny=adv,
        holding_days=args.hold_thresh,
        fingerprint=gate_fp,
        returns_basis="gross",
    )

    os.makedirs(args.runs_dir, exist_ok=True)
    gate_path = os.path.join(args.runs_dir, f"gate_{fingerprint['config_hash']}.json")
    result.to_json(gate_path)

    print(result.render())
    print(f"\ngate json: {gate_path}")
    return 0 if result.status != "fail" else 2


if __name__ == "__main__":
    sys.exit(main())
