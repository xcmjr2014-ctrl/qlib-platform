"""试验登记表 —— DSR 里那个 N 的唯一来源。

规则：每跑一次回测就登记一条，包括跑出来很丑、决定不用的那些。
只有"N 是真的"，DSR 才有意义；否则就是给自欺披了层数学外衣。

存储用 JSONL（追加写、易 diff、无需起服务），后续要换 SQLite/MLflow 只要保持接口。
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

STATUSES = ("tried", "promising", "rejected", "retired")


@dataclass
class Trial:
    trial_id: str
    family: str
    hypothesis: str
    created_at: str
    fingerprint: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    status: str = "tried"
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrialRegistry:
    def __init__(self, path: str = "runs/trials.jsonl"):
        self.path = path

    # ---------------------------------------------------------------- 写
    def log(
        self,
        family: str,
        hypothesis: str,
        fingerprint: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
        status: str = "tried",
        note: str = "",
    ) -> Trial:
        if status not in STATUSES:
            raise ValueError(f"未知状态 {status}，允许: {STATUSES}")
        trial = Trial(
            trial_id=uuid.uuid4().hex[:12],
            family=family,
            hypothesis=hypothesis,
            created_at=datetime.now().isoformat(timespec="seconds"),
            fingerprint=dict(fingerprint or {}),
            metrics={k: float(v) for k, v in (metrics or {}).items() if v is not None},
            status=status,
            note=note,
        )
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(trial.as_dict(), ensure_ascii=False) + "\n")
        return trial

    # ---------------------------------------------------------------- 读
    def read(self) -> List[Trial]:
        if not os.path.exists(self.path):
            return []
        out: List[Trial] = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(Trial(**json.loads(line)))
        return out

    def trials(self, family: Optional[str] = None) -> List[Trial]:
        data = self.read()
        return [t for t in data if family is None or t.family == family]

    def n_trials(self, family: Optional[str] = None) -> int:
        """试验次数 N —— 直接喂给 DSR。含 rejected，这是重点。"""
        return len(self.trials(family))

    def sr_std(self, family: str, metric: str = "period_sharpe") -> Optional[float]:
        """同族各试验夏普的横截面标准差，用于 DSR 的 SR0 估计。

        metric 约定为**周期**夏普，与 metrics.deflated_sharpe_ratio 的 sr 同口径。
        少于 2 个样本时返回 None，由 DSR 内部用 1/sqrt(T) 保守替代。
        """
        vals = [
            t.metrics[metric]
            for t in self.trials(family)
            if metric in t.metrics and np.isfinite(t.metrics[metric])
        ]
        if len(vals) < 2:
            return None
        return float(np.std(vals, ddof=1))

    def summary(self) -> Dict[str, Any]:
        data = self.read()
        by_family: Dict[str, Dict[str, int]] = {}
        for t in data:
            bucket = by_family.setdefault(t.family, {s: 0 for s in STATUSES})
            bucket[t.status] += 1
        return {"total": len(data), "by_family": by_family}
