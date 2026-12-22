"""轻量模型层：用 sklearn 风格估计器接 qlib 的 DatasetH。

为什么自己包一层而不用 qlib 的 LGBModel：qlib.contrib.model 的 __init__ 会 import
lightgbm，一处环境问题就连带所有模型不可用；这里只依赖估计器本身，接口统一。
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from qlib.data.dataset.handler import DataHandlerLP
from qlib.model.base import Model


class SklearnModel(Model):
    """把任意 sklearn 风格回归器包装成 qlib Model。

    extra: 额外的日频特征（index 与 DatasetH 一致：(instrument, datetime)），
    用于拼接 Alpha158 之外的特征（如 PIT 财务）。
    """

    def __init__(self, estimator=None, extra: Optional[pd.DataFrame] = None, **kwargs):
        self.estimator = estimator
        self.extra = extra
        self.params = kwargs
        self._fitted = False

    def _augment(self, x: pd.DataFrame) -> pd.DataFrame:
        if self.extra is None or self.extra.empty:
            return x
        extra = self.extra
        # DatasetH.prepare 在 fit（col_set 为列表）时是二级列名，predict（col_set 为字符串）
        # 时只有一级；统一拍平成 x 的层级，保证两次拼接列顺序一致。
        if extra.columns.nlevels != x.columns.nlevels:
            extra = extra.copy()
            extra.columns = extra.columns.get_level_values(-1)

        # 不用 index.join：qlib 返回的 datetime 分辨率（s/us/ns）与自建特征可能不同，
        # pandas 会把不同分辨率的同一时刻当成不相交，直接拼出两倍行数。显式降为 ns 再合并。
        left = x.reset_index()
        right = extra.reset_index()
        for frame in (left, right):
            frame["datetime"] = pd.to_datetime(frame["datetime"]).astype("datetime64[ns]")
            frame["instrument"] = frame["instrument"].astype(str)
        merged = left.merge(right, on=["instrument", "datetime"], how="left")
        return merged.set_index(["instrument", "datetime"])

    def fit(self, dataset, reweighter=None) -> "SklearnModel":
        out = dataset.prepare(
            "train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L
        )
        # 不同 qlib 版本这里可能返回 tuple 或带 MultiIndex 列的单个 DataFrame
        if isinstance(out, tuple):
            x, y = out
        else:
            x, y = out["feature"], out["label"]
        if x.empty or y.empty:
            raise ValueError("训练集为空，检查日期区间与股票池")
        x = self._augment(x)
        # 列是 MultiIndex，直接转 numpy 交给 sklearn；HistGBDT 原生支持 NaN
        self.estimator.fit(x.to_numpy(dtype="float32"), y.iloc[:, 0].to_numpy())
        self._fitted = True
        return self

    def predict(self, dataset, segment: str = "test") -> pd.Series:
        if not self._fitted:
            raise ValueError("模型尚未训练")
        x = dataset.prepare(segment, col_set="feature", data_key=DataHandlerLP.DK_I)
        if x.empty:
            raise ValueError(f"{segment} 集为空，无法预测")
        x = self._augment(x)
        pred = self.estimator.predict(x.to_numpy(dtype="float32"))
        return pd.Series(pred, index=x.index, name="score")


def make_estimator(kind: str = "lgbm", learning_rate: float = 0.05, seed: int = 42):
    """候选模型。lgbm 为默认基线；hgb 是同源 GBDT，无原生依赖，可作对照。"""
    if kind == "lgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=learning_rate,
            num_leaves=31,
            max_depth=6,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=learning_rate,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    raise ValueError(f"未知模型类型: {kind}")


def build_model(
    kind: str = "lgbm",
    learning_rate: float = 0.05,
    seed: int = 42,
    extra: Optional[pd.DataFrame] = None,
) -> SklearnModel:
    return SklearnModel(estimator=make_estimator(kind, learning_rate, seed), extra=extra)
