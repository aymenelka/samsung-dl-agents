"""Readable views generated automatically from a ledger (never edited by hand):
ledger/<mode>_ledger_view.csv and ledger/<mode>_ledger_view.html (filters + integrity status)."""
from __future__ import annotations

import html
import json

import pandas as pd

from src.blockchain.chain import load_public_key, read_blocks, verify_blocks
from src.common import ROOT, path

COLUMNS = ["block", "trading_date", "fill_date", "decision_id", "agent", "action", "quantity",
           "price_krw", "costs_krw", "portfolio_value_krw", "reason", "run_label", "short_hash",
           "timestamp_utc", "timestamp_seoul"]


def view_frame(blocks: list[dict]) -> pd.DataFrame:
    rows = []
    for b in blocks:
        after = b.get("portfolio_after") or {}
        rows.append({"block": b["index"], "trading_date": b["trading_date"], "fill_date": b.get("fill_date"),
                     "decision_id": b["decision_id"], "agent": b["agent_id"], "action": b["action"],
                     "quantity": b.get("quantity"), "price_krw": b.get("price_krw"),
                     "costs_krw": b.get("costs_krw"), "portfolio_value_krw": after.get("value_krw"),
                     "reason": b["reason"], "run_label": b.get("run_label"), "short_hash": b["hash"][:12],
                     "timestamp_utc": b["timestamp_utc"], "timestamp_seoul": b["timestamp_seoul"]})
    return pd.DataFrame(rows, columns=COLUMNS)


def write_views(cfg: dict, mode: str) -> dict:
    fp = ROOT / cfg["blockchain"]["ledgers"][mode]
    blocks = read_blocks(fp)
    status = verify_blocks(blocks, load_public_key(cfg))
    df = view_frame(blocks)
    df.to_csv(path(f"ledger/{mode}_ledger_view.csv"), index=False)
    path(f"ledger/{mode}_ledger_view.html").write_text(_html(df, status, mode), encoding="utf-8")
    path(f"ledger/{mode}_LATEST_HASH.txt").write_text(
        f"{status['head_hash'] or ''}\nblocks={status['n_blocks']} ok={status['ok']}\n", encoding="utf-8")
    return status


def _html(df: pd.DataFrame, status: dict, mode: str) -> str:
    ok = status["ok"]
    badge = (f"<span class='ok'>CHAIN VALID</span> {status['n_blocks']} blocks, all hashes, links and "
             f"Ed25519 signatures verified. Head hash <code>{status['head_hash']}</code>"
             if ok else "<span class='bad'>CHAIN INVALID</span> " + html.escape("; ".join(status["errors"][:5])))
    data = json.dumps(df.fillna("").to_dict("records"), ensure_ascii=False, default=str)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{mode.capitalize()} ledger - Samsung multi-agent system</title>
<style>
body{{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:20px;color:#1d2433;background:#fafbfc}}
h1{{font-size:20px;margin:0 0 6px}} .ok{{background:#1f7a3a;color:#fff;padding:2px 8px;border-radius:4px}}
.bad{{background:#b3261e;color:#fff;padding:2px 8px;border-radius:4px}}
.filters{{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}} select,input{{padding:4px 6px}}
table{{border-collapse:collapse;width:100%;background:#fff}} th,td{{border-bottom:1px solid #e3e6eb;padding:5px 7px;
text-align:left;vertical-align:top}} th{{position:sticky;top:0;background:#eef1f5;font-weight:600}}
td.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} td.reason{{max-width:520px}}
tr.ForecastAgent td:first-child{{border-left:4px solid #3b6fd4}} tr.StrategyAgent td:first-child{{border-left:4px solid #8a4fd1}}
tr.RiskAgent td:first-child{{border-left:4px solid #d18a1f}} tr.ExecutionAgent td:first-child{{border-left:4px solid #1f8a5a}}
code{{font-size:12px}} .note{{color:#5b6475;font-size:13px}}
</style></head><body>
<h1>{mode.capitalize()} ledger &mdash; Samsung Electronics (005930.KS) simulated multi-agent system</h1>
<p>{badge}</p>
<p class="note">Generated automatically from <code>{mode}_ledger.jsonl</code>; never edited by hand. One block per agent
action; the four blocks of one decision share a <code>decision_id</code>. Virtual portfolio only: no real orders or money.
The chain proves the records were not changed afterwards; it does not prove the forecasts are accurate or profitable.</p>
<div class="filters">
<label>Agent <select id="fa"><option value="">all</option><option>ForecastAgent</option><option>StrategyAgent</option>
<option>RiskAgent</option><option>ExecutionAgent</option></select></label>
<label>Action contains <input id="fx" placeholder="e.g. BUY, REJECTED"></label>
<label>From <input id="fd1" type="date"></label><label>To <input id="fd2" type="date"></label>
<span id="cnt" class="note"></span></div>
<table><thead><tr><th>Block</th><th>Trading date</th><th>Decision ID</th><th>Agent</th><th>Action</th><th>Qty</th>
<th>Price (KRW)</th><th>Costs (KRW)</th><th>Portfolio value (KRW)</th><th>Reason</th><th>Hash</th></tr></thead>
<tbody id="tb"></tbody></table>
<script>
const D={data};
const f=(v,d=0)=>v===""||v===null?"":Number(v).toLocaleString("en-US",{{maximumFractionDigits:d}});
const esc=s=>String(s).replace(/[&<>]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;"}}[c]));
function draw(){{const a=fa.value,x=fx.value.toUpperCase(),d1=fd1.value,d2=fd2.value;
const r=D.filter(b=>(!a||b.agent===a)&&(!x||String(b.action).toUpperCase().includes(x))&&(!d1||b.trading_date>=d1)&&(!d2||b.trading_date<=d2));
cnt.textContent=r.length+" of "+D.length+" blocks";
tb.innerHTML=r.slice(-3000).map(b=>`<tr class="${{b.agent}}"><td class=num>${{b.block}}</td><td>${{b.trading_date}}${{b.fill_date?"<br><span class=note>fill "+b.fill_date+"</span>":""}}</td>
<td>${{b.decision_id}}</td><td>${{b.agent}}</td><td>${{esc(b.action)}}</td><td class=num>${{f(b.quantity)}}</td>
<td class=num>${{f(b.price_krw,2)}}</td><td class=num>${{f(b.costs_krw)}}</td><td class=num>${{f(b.portfolio_value_krw)}}</td>
<td class=reason>${{esc(b.reason)}}</td><td><code>${{b.short_hash}}</code></td></tr>`).join("");}}
[fa,fx,fd1,fd2].forEach(e=>e.addEventListener("input",draw));draw();
</script></body></html>"""
