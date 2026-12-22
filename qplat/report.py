"""生成可审计的 HTML 评估报告。

数据来源全部是落盘产物：
    runs/gate_*.json      每次过关口的结果（状态、指标、检查项、指纹、警告）
    runs/trials.jsonl     试验登记表（DSR 的 N 的唯一来源）
    data/meta/snapshots.parquet  快照台账（数据覆盖范围、行数、内容哈希）

报告不重新计算指标，只做只读汇总，并把口径、指纹、遗留风险显式写出来，
避免“只看一个 pass 徽章”的自欺。

用法：
    python -m qplat.report --runs runs --data data --out reports/audit_report.html
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import html
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from .run import _deps_hash, _git_sha, _qlib_version


CHECK_LABELS = {
    "dsr": "DSR（去偏夏普）",
    "ir_gross": "毛 IR",
    "ir_net": "净 IR",
    "pbo": "PBO（过拟合概率）",
    "annual_turnover": "年化换手",
    "worst_rolling_ir": "最差滚动年 IR",
    "sample_days": "样本天数",
    "capacity_cny": "容量（元）",
}

REQUIRED_FP = ("snapshot_id", "config_hash", "git_sha", "seed", "qlib_version", "deps_hash")


def _sha256(path: str) -> str:
    if not os.path.exists(path):
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_gates(runs_dir: str) -> List[Dict[str, Any]]:
    gates: List[Dict[str, Any]] = []
    for path in glob.glob(os.path.join(runs_dir, "gate_*.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue
        data["_path"] = path
        data["_name"] = os.path.basename(path)
        data["_mtime"] = os.path.getmtime(path)
        data["_sha256"] = _sha256(path)
        gates.append(data)
    gates.sort(key=lambda x: x["_mtime"])
    return gates


def _load_trials(runs_dir: str) -> List[Dict[str, Any]]:
    path = os.path.join(runs_dir, "trials.jsonl")
    if not os.path.exists(path):
        return []
    out: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
    return out


def _snapshot_rows(data_dir: str, snapshot_id: Optional[str]) -> List[Dict[str, Any]]:
    path = os.path.join(data_dir, "meta", "snapshots.parquet")
    if not snapshot_id or not os.path.exists(path):
        return []
    try:
        df = pd.read_parquet(path)
    except Exception:
        return []
    if "snapshot_id" not in df.columns:
        return []
    df = df[df["snapshot_id"].astype(str) == str(snapshot_id)]
    rows = []
    for rec in df.to_dict("records"):
        clean = {}
        for k, v in rec.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "strftime"):
                clean[k] = v.strftime("%Y-%m-%d %H:%M:%S")
            else:
                clean[k] = v
        rows.append(clean)
    return rows


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return html.escape(str(value))
    if v != v:  # NaN
        return "NaN"
    if abs(v) >= 1e8:
        return f"{v / 1e8:.2f} 亿"
    if abs(v) >= 1e4:
        return f"{v / 1e4:.1f} 万"
    if abs(v) >= 1:
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return f"{v:.4g}"


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _badge(status: str) -> str:
    cls = {"pass": "pass", "conditional": "warn", "fail": "fail"}.get(status, "neutral")
    return f'<span class="badge {cls}">{_esc(status.upper())}</span>'


def _check_value(checks: List[Dict[str, Any]], name: str) -> Optional[float]:
    for c in checks:
        if c.get("name") == name:
            return c.get("value")
    return None


def _check_passed(checks: List[Dict[str, Any]], name: str) -> Optional[bool]:
    for c in checks:
        if c.get("name") == name:
            return bool(c.get("passed"))
    return None


def _card(title: str, value: str, sub: str = "", ok: Optional[bool] = None) -> str:
    cls = "ok" if ok is True else ("bad" if ok is False else "")
    return (
        f'<div class="card {cls}"><div class="card-title">{_esc(title)}</div>'
        f'<div class="card-value">{_esc(value)}</div>'
        f'<div class="card-sub">{_esc(sub)}</div></div>'
    )


def _snapshot_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return '<p class="muted">未找到快照台账或该快照不存在。</p>'
    cols = ["table", "vendor", "row_count", "symbol_count", "min_date", "max_date", "content_hash", "created_at"]
    headers = "".join(f"<th>{_esc(c)}</th>" for c in cols)
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            if c == "content_hash" and v:
                v = str(v)[:12]
            cells.append(f"<td>{_esc(v)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table><thead><tr>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def _checks_table(checks: List[Dict[str, Any]]) -> str:
    headers = "<th>检查项</th><th>数值</th><th>阈值</th><th>结果</th><th>类型</th><th>说明</th>"
    rows = []
    for c in checks:
        name = c.get("name", "")
        label = CHECK_LABELS.get(name, name)
        op = _esc(c.get("op", ""))
        thr = _fmt(c.get("threshold"))
        passed = bool(c.get("passed"))
        badge = '<span class="badge pass">PASS</span>' if passed else '<span class="badge fail">FAIL</span>'
        hard = "硬性" if c.get("hard") else "软性"
        rows.append(
            f"<tr><td>{_esc(label)}<div class='mono muted'>{_esc(name)}</div></td>"
            f"<td>{_fmt(c.get('value'))}</td><td>{op} {thr}</td><td>{badge}</td>"
            f"<td>{hard}</td><td>{_esc(c.get('note', ''))}</td></tr>"
        )
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _history_table(gates: List[Dict[str, Any]]) -> str:
    headers = (
        "<th>时间</th><th>文件</th><th>状态</th><th>快照</th><th>配置</th>"
        "<th>N</th><th>DSR</th><th>净 IR</th><th>PBO</th><th>换手</th>"
        "<th>最差滚动 IR</th><th>容量</th><th>git</th><th>qlib</th><th>deps</th><th>完整性</th>"
    )
    rows = []
    for g in gates:
        fp = g.get("fingerprint") or {}
        checks = g.get("checks") or []
        metrics = g.get("metrics") or {}
        missing = [k for k in REQUIRED_FP if not fp.get(k)]
        legacy = "缺字段: " + ",".join(missing) if missing else "完整"
        if fp.get("git_sha") == "nogit":
            legacy += "（无 git）"
        when = datetime.fromtimestamp(g["_mtime"]).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(
            f"<tr><td>{_esc(when)}</td><td class='mono'>{_esc(g['_name'])}</td>"
            f"<td>{_badge(str(g.get('status', '')))}</td>"
            f"<td class='mono'>{_esc(fp.get('snapshot_id'))}</td>"
            f"<td class='mono'>{_esc(fp.get('config_hash'))}</td>"
            f"<td>{_esc(fp.get('n_trials', 'n/a'))}</td>"
            f"<td>{_fmt(metrics.get('dsr'))}</td><td>{_fmt(metrics.get('ir_net'))}</td>"
            f"<td>{_fmt(metrics.get('pbo'))}</td><td>{_fmt(metrics.get('annual_turnover'))}</td>"
            f"<td>{_fmt(metrics.get('worst_rolling_ir'))}</td>"
            f"<td>{_fmt(_check_value(checks, 'capacity_cny'))}</td>"
            f"<td class='mono'>{_esc(fp.get('git_sha'))}</td>"
            f"<td class='mono'>{_esc(fp.get('qlib_version'))}</td>"
            f"<td class='mono'>{_esc(fp.get('deps_hash'))}</td>"
            f"<td>{_esc(legacy)}</td></tr>"
        )
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _trial_summary(trials: List[Dict[str, Any]]) -> str:
    if not trials:
        return '<p class="muted">没有试验登记记录。</p>'
    by_family: Dict[str, int] = {}
    by_status: Dict[str, int] = {}
    by_snapshot: Dict[str, int] = {}
    sharpes = []
    for t in trials:
        by_family[t.get("family", "?")] = by_family.get(t.get("family", "?"), 0) + 1
        by_status[t.get("status", "?")] = by_status.get(t.get("status", "?"), 0) + 1
        snap = (t.get("fingerprint") or {}).get("snapshot_id", "?")
        by_snapshot[snap] = by_snapshot.get(snap, 0) + 1
        v = (t.get("metrics") or {}).get("period_sharpe")
        if isinstance(v, (int, float)):
            sharpes.append(float(v))
    def _kv(d: Dict[str, int]) -> str:
        return "，".join(f"{_esc(k)}: {v}" for k, v in sorted(d.items()))
    s_min = f"{min(sharpes):.4f}" if sharpes else "n/a"
    s_med = f"{sorted(sharpes)[len(sharpes) // 2]:.4f}" if sharpes else "n/a"
    s_max = f"{max(sharpes):.4f}" if sharpes else "n/a"
    return (
        f'<div class="kv-grid">'
        f'<div><b>累计试验数 N</b><div class="big">{len(trials)}</div></div>'
        f'<div><b>按 family</b><div>{_kv(by_family)}</div></div>'
        f'<div><b>按状态</b><div>{_kv(by_status)}</div></div>'
        f'<div><b>按快照</b><div>{_kv(by_snapshot)}</div></div>'
        f'<div><b>周期 Sharpe</b><div>min {s_min} / 中位 {s_med} / max {s_max}</div></div>'
        f"</div>"
    )


def _trial_table(trials: List[Dict[str, Any]], limit: int = 60) -> str:
    if not trials:
        return ""
    headers = "<th>时间</th><th>family</th><th>假设</th><th>状态</th><th>周期 Sharpe</th><th>快照</th><th>配置</th><th>variant</th>"
    rows = []
    for t in list(reversed(trials))[:limit]:
        fp = t.get("fingerprint") or {}
        rows.append(
            f"<tr><td>{_esc(t.get('created_at'))}</td><td>{_esc(t.get('family'))}</td>"
            f"<td>{_esc(t.get('hypothesis'))}</td><td>{_esc(t.get('status'))}</td>"
            f"<td>{_fmt((t.get('metrics') or {}).get('period_sharpe'))}</td>"
            f"<td class='mono'>{_esc(fp.get('snapshot_id'))}</td>"
            f"<td class='mono'>{_esc(fp.get('config_hash'))}</td>"
            f"<td class='mono'>{_esc(fp.get('variant'))}</td></tr>"
        )
    note = f"（共 {len(trials)} 条，展示最近 {min(limit, len(trials))} 条）"
    return f"<p class='muted'>{note}</p><table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def build_report(runs_dir: str = "runs", data_dir: str = "data", gate_name: Optional[str] = None) -> str:
    gates = _load_gates(runs_dir)
    trials = _load_trials(runs_dir)
    latest = gates[-1] if gates else None
    if gate_name:
        matches = [g for g in gates if g["_name"] == gate_name or g["_path"] == gate_name]
        if not matches:
            raise FileNotFoundError(f"未找到指定 gate: {gate_name}")
        latest = matches[0]
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trials_path = os.path.join(runs_dir, "trials.jsonl")

    current_git = _git_sha()
    current_qlib = _qlib_version()
    current_deps = _deps_hash()

    sections: List[str] = []

    if latest:
        fp = latest.get("fingerprint") or {}
        checks = latest.get("checks") or []
        metrics = latest.get("metrics") or {}
        status = str(latest.get("status", ""))
        snapshot_id = fp.get("snapshot_id")
        n_trials = fp.get("n_trials")
        sr_std = fp.get("trial_sr_std")
        cap = _check_value(checks, "capacity_cny")
        days = _check_value(checks, "sample_days")

        cards = "".join([
            _card("关口结论", status.upper(), f"DSR 试验数 N = {n_trials if n_trials is not None else 'n/a'}", ok=(status == "pass")),
            _card("DSR", _fmt(metrics.get("dsr")), "阈值 >= 0.95", ok=_check_passed(checks, "dsr")),
            _card("净 IR", _fmt(metrics.get("ir_net")), "阈值 >= 0.50", ok=_check_passed(checks, "ir_net")),
            _card("毛 IR", _fmt(metrics.get("ir_gross")), "阈值 >= 0.80", ok=_check_passed(checks, "ir_gross")),
            _card("PBO", _fmt(metrics.get("pbo")), "阈值 <= 0.50", ok=_check_passed(checks, "pbo")),
            _card("最差滚动年 IR", _fmt(metrics.get("worst_rolling_ir")), "阈值 >= 0", ok=_check_passed(checks, "worst_rolling_ir")),
            _card("年化换手", _fmt(metrics.get("annual_turnover")), "阈值 <= 12", ok=_check_passed(checks, "annual_turnover")),
            _card("容量", _fmt(cap), "阈值 >= 2000 万", ok=_check_passed(checks, "capacity_cny")),
            _card("样本天数", _fmt(days), "阈值 >= 504", ok=_check_passed(checks, "sample_days")),
        ])

        warnings_html = (
            "<ul>" + "".join(f"<li>{_esc(w)}</li>" for w in (latest.get("warnings") or [])) + "</ul>"
            if latest.get("warnings")
            else '<p class="muted">无警告。</p>'
        )
        checks_html = _checks_table(checks)
        fp_json = json.dumps(fp, ensure_ascii=False, indent=2)
        snap_rows = _snapshot_rows(data_dir, snapshot_id)

        sections.append(f"""
        <section>
          <h2>最新关口结果 <span class="mono muted">{_esc(latest.get('_name'))}</span></h2>
          <div class="cards">{cards}</div>
          <div class="grid2">
            <div>
              <h3>检查项</h3>
              {checks_html}
            </div>
            <div>
              <h3>指纹</h3>
              <pre class="code">{_esc(fp_json)}</pre>
              <h3>警告</h3>
              {warnings_html}
            </div>
          </div>
          <h3>数据快照 <span class="mono muted">{_esc(snapshot_id)}</span></h3>
          {_snapshot_table(snap_rows)}
        </section>
        """)
    else:
        sections.append('<section><h2>最新关口结果</h2><p class="muted">runs/ 下没有 gate_*.json。</p></section>')

    sections.append(f"""
    <section>
      <h2>试验台账（DSR 的 N 来源）</h2>
      {_trial_summary(trials)}
      <p class="muted">trials.jsonl SHA-256: <span class="mono">{_esc(_sha256(trials_path))}</span></p>
      {_trial_table(trials)}
    </section>
    """)

    sections.append(f"""
    <section>
      <h2>历史关口结果</h2>
      <p class="muted">“完整性”列标出早期产物缺失的指纹字段；缺失字段的旧结果不应作为当前口径下的正式结论。</p>
      {_history_table(gates)}
    </section>
    """)

    sections.append(f"""
    <section>
      <h2>口径与审计说明</h2>
      <ul>
        <li><b>收益口径：</b>Qlib 回测报告的 <span class="mono">return</span> 是毛收益
          （<span class="mono">account.py</span> 中 <span class="mono">return_rate = (now_earning + now_cost) / last_account_value</span>），
          关口以 <span class="mono">returns_basis=gross</span> 接收，再按换手与 ADV 分档成本模型统一扣费；若收益源本身是净收益必须显式传 <span class="mono">returns_basis=net</span>，防止重复扣费。</li>
        <li><b>DSR 的 N：</b>来自 <span class="mono">TrialRegistry</span> 同 family 累计次数（包含历史失败、当前所有 variant），并传入同族周期 Sharpe 的横截面标准差作为 <span class="mono">trial_sr_std</span>。</li>
        <li><b>Embargo：</b>标签为未来 horizon 日收益，train/valid/test 边界按交易日历裁掉 horizon 个交易日，避免标签跨越边界造成前视。</li>
        <li><b>可复现指纹：</b>snapshot_id + config_hash + git_sha + seed + qlib_version + deps_hash；工作区有未提交改动时 git_sha 带 <span class="mono">-dirty</span>。</li>
        <li><b>当前生成环境：</b>git=<span class="mono">{_esc(current_git)}</span>，qlib=<span class="mono">{_esc(current_qlib)}</span>，deps=<span class="mono">{_esc(current_deps)}</span>。</li>
      </ul>
      <h3>尚未解决的审计风险（不在本轮 P0 范围）</h3>
      <ul>
        <li>股票池若为区间并集而非按日期动态生效，仍存在成分股前视；需补 PIT 指数成分/行业/ST 历史。</li>
        <li>执行假设仍偏乐观：收盘成交、未显式接入 T+1、涨跌停不可成交、停牌与滑点/冲击模型。</li>
        <li>关口目前评估绝对收益，尚未改为相对中证 500 的超额收益与风格暴露归因。</li>
        <li>容量口径传入的是单票 ADV 中位数，组合容量与成本分档口径需进一步统一。</li>
        <li>样本仅覆盖 2017–2023，单模型单随机种子，尚未做 walk-forward 多折与多 seed 稳健性检验。</li>
      </ul>
      <p class="muted">复现命令：<span class="mono">python -m qplat.report --runs runs --data data --out reports/audit_report.html</span></p>
    </section>
    """)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>qplat 可审计评估报告</title>
<style>
:root {{
  --bg:#f5f6f8; --surface:#ffffff; --text:#1c2430; --muted:#6b7785;
  --border:#e3e7ed; --ok:#137a3f; --ok-bg:#e9f7ef; --bad:#b42318;
  --bad-bg:#fdecea; --warn:#8a5a00; --warn-bg:#fff4d6; --brand:#1f4e79;
}}
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:28px; background:var(--bg); color:var(--text);
  font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
.wrap {{ max-width:1280px; margin:0 auto; }}
header {{ margin-bottom:20px; }}
h1 {{ font-size:24px; margin:0 0 6px; }}
h2 {{ font-size:17px; margin:0 0 14px; }}
h3 {{ font-size:14px; margin:18px 0 8px; color:var(--brand); }}
section {{ background:var(--surface); border:1px solid var(--border); border-radius:12px;
  padding:20px 22px; margin-bottom:18px; }}
.muted {{ color:var(--muted); }}
.mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:16px; }}
.card {{ border:1px solid var(--border); border-radius:10px; padding:12px 14px; background:#fbfcfd; }}
.card.ok {{ border-left:4px solid var(--ok); }}
.card.bad {{ border-left:4px solid var(--bad); }}
.card-title {{ color:var(--muted); font-size:12px; }}
.card-value {{ font-size:22px; font-weight:600; margin:4px 0 2px; }}
.card-sub {{ color:var(--muted); font-size:11px; }}
.grid2 {{ display:grid; grid-template-columns:1.15fr 1fr; gap:18px; align-items:start; }}
@media (max-width: 900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ text-align:left; padding:8px 9px; border-bottom:1px solid var(--border); vertical-align:top; }}
th {{ color:var(--muted); font-weight:600; background:#fafbfc; }}
tr:last-child td {{ border-bottom:none; }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
.badge.pass {{ background:var(--ok-bg); color:var(--ok); }}
.badge.fail {{ background:var(--bad-bg); color:var(--bad); }}
.badge.warn {{ background:var(--warn-bg); color:var(--warn); }}
.badge.neutral {{ background:#eef1f5; color:var(--muted); }}
pre.code {{ background:#0f1720; color:#e6edf3; padding:12px; border-radius:8px;
  overflow:auto; max-height:360px; font-size:12px; line-height:1.5; }}
.kv-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin-bottom:12px; }}
.kv-grid > div {{ background:#fafbfc; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
.big {{ font-size:20px; font-weight:700; }}
ul {{ margin:6px 0; padding-left:20px; }}
li {{ margin:4px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>qplat 可审计评估报告</h1>
    <div class="muted">生成时间：{_esc(generated)} · 产物目录：<span class="mono">{_esc(os.path.abspath(runs_dir))}</span></div>
  </header>
  {''.join(sections)}
</div>
</body>
</html>
"""


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="生成 qplat 可审计 HTML 报告")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--gate", default=None, help="指定作为主展示的 gate 文件名（默认取最新修改的一个）")
    ap.add_argument("--out", default="reports/audit_report.html")
    args = ap.parse_args(argv)
    html_text = build_report(args.runs, args.data, gate_name=args.gate)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(html_text)
    print(f"report: {os.path.abspath(args.out)} ({len(html_text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
