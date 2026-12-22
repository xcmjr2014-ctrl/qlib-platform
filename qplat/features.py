"""PIT 财务特征：把 clean/fin_pit 变成日频特征矩阵。

两条硬规矩：
1. 只用 available_time 做 as-of join，绝不用 info_date 或报告期（那是前视）。
2. 同一报告期有多个版本（追述/更正）时，任何一天只能看到"当天已可用"的最新版本；
   同比类特征在计算时，把可用时点推迟到"本期与去年同期都可用"的那一刻。
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

FEATURES = ("roe", "net_margin", "debt_ratio", "revenue_yoy")


def load_pit(clean_root: str, snapshot_id: str, codes: Optional[Sequence[str]] = None) -> pd.DataFrame:
    path = os.path.join(clean_root, "clean", "fin_pit", f"{snapshot_id}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少 fin_pit 快照: {path}")
    df = pd.read_parquet(path)
    if df.empty:
        return df
    if codes is not None:
        df = df[df["order_book_id"].isin(set(codes))]
    return df.sort_values(["order_book_id", "quarter", "available_time"]).reset_index(drop=True)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def compute_features(pit: pd.DataFrame) -> pd.DataFrame:
    """在当前记录上算比率，并把同比所需的"去年同期首次披露"信息合并进来。"""
    df = pit.copy()
    df["q"] = df["quarter"].str[-2:]

    # 同比基准用"去年同期首次披露值"，避免用后来的修正值倒推历史
    first = (
        df.sort_values(["order_book_id", "quarter", "available_time"])
        .groupby(["order_book_id", "quarter"], as_index=False)
        .first()[["order_book_id", "quarter", "revenue", "net_profit", "available_time"]]
    )
    first["q"] = first["quarter"].str[-2:]
    first = first.sort_values(["order_book_id", "quarter"])
    first["revenue_prev"] = first.groupby(["order_book_id", "q"], sort=False)["revenue"].shift(1)
    first["prev_available"] = first.groupby(["order_book_id", "q"], sort=False)["available_time"].shift(1)

    prev = first.set_index(["order_book_id", "quarter"])[["revenue_prev", "prev_available"]]
    df = df.join(prev, on=["order_book_id", "quarter"])

    df["roe"] = _safe_div(df["net_profit"], df["total_equity"])
    df["net_margin"] = _safe_div(df["net_profit"], df["revenue"])
    df["debt_ratio"] = _safe_div(df["total_liabilities"], df["total_assets"])
    df["revenue_yoy"] = _safe_div(df["revenue"], df["revenue_prev"]) - 1

    # 同比要等去年同期也可见；两面取较晚者为该记录的可用时点
    late = df[["available_time", "prev_available"]].max(axis=1)
    df["available_time"] = late.where(df["prev_available"].notna(), df["available_time"])
    return df.dropna(subset=["available_time"])


def build_features(
    pit: pd.DataFrame,
    calendar: Sequence,
    code_map: Optional[dict] = None,
    cross_section: bool = True,
) -> pd.DataFrame:
    """返回 index=(instrument, datetime) 的日频特征，instrument 为 qlib 代码。

    code_map: {order_book_id: qlib_code}；不传则原样使用 order_book_id。
    cross_section: 是否做横截面分位。财务水平值在不同年份分布漂移，直接喂给树模型
    会学到"年份"而不是"公司差异"；转成当日池内排名（0~1）后只剩相对强弱。
    只按同一日期横向排名，不跨日期取任何信息，不引入前视。
    """
    if pit.empty:
        return pd.DataFrame(columns=list(FEATURES))

    feats = compute_features(pit)
    cal = pd.DataFrame({"datetime": pd.DatetimeIndex(pd.to_datetime(list(calendar))).normalize()})
    cal = cal.sort_values("datetime")

    frames = []
    for obid, grp in feats.groupby("order_book_id", sort=True):
        g = grp.sort_values("available_time")[["available_time", *FEATURES]].copy()
        # 日频日历是零点，可用时点是 09:30；按"日期"对齐才符合收盘可成交的假设：
        # 当日开盘前已可用 → 当日日频特征即可用。
        g["avail_date"] = g["available_time"].dt.normalize()
        merged = pd.merge_asof(cal, g, left_on="datetime", right_on="avail_date", direction="backward")
        if merged[list(FEATURES)].isna().all().all():
            continue
        merged["instrument"] = code_map.get(obid, obid) if code_map else obid
        frames.append(merged[["instrument", "datetime", *FEATURES]])

    if not frames:
        return pd.DataFrame(columns=list(FEATURES))
    out = pd.concat(frames, ignore_index=True)
    if cross_section:
        for col in FEATURES:
            out[col] = out.groupby("datetime", sort=False)[col].rank(pct=True)
    return out.set_index(["instrument", "datetime"]).sort_index()


def attach(features: pd.DataFrame) -> pd.DataFrame:
    """转成与 qlib DatasetH 一致的二级列名，便于和 Alpha158 特征横向拼接。"""
    df = features.copy()
    df.columns = pd.MultiIndex.from_product([["feature"], df.columns])
    return df
