"""行业中性化：把预测分数在每个交易日的行业内部做去均值。

为什么放在预测层而不是特征层：Alpha158 是量价因子，天然带行业暴露（比如同行业
股票同步波动）；对最终打分做行业中性化，能直接压掉"押行业"带来的 beta，留下
行业内选股能力。这是策略层处理，不需要改动数据契约。

行业分类按"年初快照"取：每年 1 月初查一次，用于该年全年。这样只用当时已知的
分类，不引入前视（行业调整频率低，一年一换足够）。
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from .data.contract import qlib_code, rq_code


def fetch_industry(
    qlib_codes: Sequence[str],
    years: Sequence[int],
    source: str = "citics_2019",
    level: int = 1,
    client=None,
) -> pd.DataFrame:
    """返回长表：(instrument, year, industry)。instrument 为 qlib 代码。

    client 可注入，方便离线单测；默认走本机 rqdatac。
    """
    if client is None:
        from .data.ingest.rq_source import default_client

        client = default_client()

    rq_codes = [rq_code(c) for c in qlib_codes]
    frames = []
    for y in years:
        try:
            raw = client.get_instrument_industry(
                rq_codes, source=source, level=level, date=f"{y}-01-03"
            )
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        col = "first_industry_code" if "first_industry_code" in raw.columns else raw.columns[0]
        codes = raw.index.astype(str)
        frames.append(
            pd.DataFrame(
                {
                    "instrument": [qlib_code(c) for c in codes],
                    "year": y,
                    "industry": raw[col].astype(str).to_numpy(),
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=["instrument", "year", "industry"])
    out = pd.concat(frames, ignore_index=True)
    out = out[out["instrument"].isin(set(qlib_codes))]
    return out.drop_duplicates(["instrument", "year"], keep="last").reset_index(drop=True)


def neutralize(pred: pd.DataFrame, industry: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """按 (日期, 行业) 去均值。pred: index=(instrument, datetime) 或 (datetime, instrument)。

    缺失行业分类的样本不参与去均值，也不改变其分数。
    """
    if industry.empty:
        return pred

    df = pred.reset_index()
    idx_names = list(pred.index.names)
    if "datetime" not in df.columns or "instrument" not in df.columns:
        raise ValueError(f"pred 索引需要包含 instrument/datetime，现有 {idx_names}")

    df["_year"] = pd.to_datetime(df["datetime"]).dt.year
    merged = df.merge(
        industry.rename(columns={"year": "_year"}),
        on=["instrument", "_year"],
        how="left",
    )
    has_ind = merged["industry"].notna()
    group = merged[has_ind].groupby(["datetime", "industry"])[score_col]
    merged.loc[has_ind, score_col] = merged.loc[has_ind, score_col] - group.transform("mean")
    merged = merged.drop(columns=["_year", "industry"])
    return merged.set_index(idx_names).sort_index()
