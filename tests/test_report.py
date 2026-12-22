"""可审计报告生成的回归测试。

运行：python3 tests/test_report.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qplat import report  # noqa: E402


def test_report_renders_and_escapes():
    with tempfile.TemporaryDirectory() as tmp:
        runs = os.path.join(tmp, "runs")
        os.makedirs(runs)
        gate = {
            "status": "conditional",
            "fingerprint": {
                "snapshot_id": "snap1",
                "config_hash": "cfg1",
                "git_sha": "abc123",
                "seed": 42,
                "qlib_version": "0.9.7",
                "deps_hash": "lock123",
                "n_trials": 7,
            },
            "metrics": {"dsr": 0.97, "ir_net": 1.2, "pbo": 0.1, "worst_rolling_ir": -0.2},
            "checks": [
                {"name": "dsr", "value": 0.97, "threshold": 0.95, "op": ">=",
                 "passed": True, "hard": True, "note": "N=7"},
            ],
            "warnings": ["<script>alert(1)</script>"],
        }
        with open(os.path.join(runs, "gate_cfg1.json"), "w", encoding="utf-8") as fh:
            json.dump(gate, fh)
        with open(os.path.join(runs, "trials.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "trial_id": "t1", "family": "f", "hypothesis": "<b>x</b>",
                "created_at": "2026-12-22T00:00:00", "status": "tried",
                "fingerprint": {"snapshot_id": "snap1", "config_hash": "cfg1"},
                "metrics": {"period_sharpe": 0.1},
            }) + "\n")

        html = report.build_report(runs, os.path.join(tmp, "data"))
        assert "qplat 可审计评估报告" in html
        assert "CONDITIONAL" in html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
        assert "<script>alert(1)</script>" not in html
        assert "&lt;b&gt;x&lt;/b&gt;" in html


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
