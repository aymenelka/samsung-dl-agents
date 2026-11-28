"""Streamlit dashboard:  streamlit run dashboard/app.py

Tabs: Overview | Validation | Backtest (last year) | Replay | Live | Ledger & integrity.
Everything is read from files produced by the code (reports/, ledger/, live/); nothing is
computed by hand. Backtest, replay and live results are kept in separate tabs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.blockchain.chain import load_public_key, read_blocks, verify_blocks  # noqa: E402
from src.blockchain.view import view_frame  # noqa: E402
from src.common import load_config  # noqa: E402

st.set_page_config(page_title="Samsung multi-agent DL system", layout="wide")
cfg = load_config()


def jload(rel):
    fp = ROOT / rel
    return json.loads(fp.read_text()) if fp.exists() else None


def csv(rel, **kw):
    fp = ROOT / rel
    return pd.read_csv(fp, **kw) if fp.exists() else None


def equity_chart(df: pd.DataFrame, title: str, cols: dict):
    fig = go.Figure()
    for c, name in cols.items():
        if c in df:
            fig.add_scatter(x=df.index, y=df[c], name=name, mode="lines")
    fig.update_layout(title=title, height=380, yaxis_title="KRW", margin=dict(t=40, b=10))
    return fig


def dd_chart(df: pd.DataFrame, cols: dict):
    fig = go.Figure()
    for c, name in cols.items():
        if c in df:
            fig.add_scatter(x=df.index, y=100 * (df[c] / df[c].cummax() - 1), name=name, mode="lines")
    fig.update_layout(title="Drawdown (%)", height=260, margin=dict(t=40, b=10))
    return fig


def fmt_metrics(m: dict) -> pd.Series:
    keys = {"final_value_krw": "Final value (KRW)", "net_profit_krw": "Net profit (KRW)",
            "total_return": "Total return", "annual_return": "Annualised return",
            "max_drawdown": "Max drawdown", "sharpe": "Sharpe", "n_trades": "Trades (fills)",
            "win_rate": "Win rate (round trips)", "costs_total_krw": "Costs paid (KRW)",
            "exposure": "Average exposure"}
    out = {}
    for k, lab in keys.items():
        v = m.get(k)
        if v is None:
            continue
        if k in ("total_return", "annual_return", "max_drawdown", "win_rate", "exposure"):
            out[lab] = f"{v:.2%}" if v == v else "n/a"
        elif k == "sharpe":
            out[lab] = f"{v:.2f}"
        else:
            out[lab] = f"{v:,.0f}"
    return pd.Series(out)


st.title("Samsung Electronics (005930.KS) - simulated investment with DL forecasts, 4 agents and a blockchain")
st.caption("Everything is virtual: no broker, no real order, no real money. Past simulated results do not "
           "guarantee future profits.")
tabs = st.tabs(["Overview", "Validation", "Backtest (last year)", "Replay", "Live", "Ledger & integrity"])

fz = cfg.get("frozen") or {}
test = jload("reports/test_results.json")
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Model", f"{fz.get('model', '-')}".upper())
    c[1].metric("Horizon (sessions)", fz.get("horizon", "-"))
    c[2].metric("Strategy", fz.get("strategy_label", "-"))
    c[3].metric("Frozen at (UTC)", (fz.get("frozen_at_utc") or "-")[:16])
    if test:
        a = test["agents"]
        c = st.columns(4)
        c[0].metric("Test net profit (KRW)", f"{a['net_profit_krw']:,.0f}", f"{a['total_return']:.2%}")
        c[1].metric("Test max drawdown", f"{a['max_drawdown']:.2%}")
        c[2].metric("Test Sharpe", f"{a['sharpe']:.2f}")
        c[3].metric("Test result in USD", f"{test['agents_fx']['net_profit_usd']:,.0f}",
                    f"FX effect {test['agents_fx']['fx_effect_usd']:,.0f} USD")
    img = ROOT / "reports/figures/architecture.png"
    if img.exists():
        st.image(str(img), caption="Architecture")

with tabs[1]:
    st.subheader("Model comparison (walk-forward validation, 3 yearly folds)")
    mc = csv("reports/model_comparison.csv")
    if mc is not None:
        st.dataframe(mc, use_container_width=True)
    sel = jload("reports/selection.json")
    if sel:
        st.subheader("Selected pair")
        st.json({k: sel[k] for k in ("model", "horizon", "strategy_label", "strategy_params", "rule")})
    sg = csv("reports/strategy_grid.csv")
    if sg is not None:
        st.subheader("Strategy grid (top 50 by stability score)")
        st.dataframe(sg.head(50), use_container_width=True)
    bv = csv("reports/benchmarks_validation.csv")
    if bv is not None:
        st.subheader("Benchmarks on the validation folds")
        st.dataframe(bv[["model", "fold", "net_profit_krw", "total_return", "max_drawdown", "sharpe"]])

with tabs[2]:
    if not test:
        st.info("Test not run yet.")
    else:
        st.caption(f"{test['label']} - period {test['period'][0]} to {test['period'][1]}")
        eq = csv("reports/test_equity.csv", index_col=0, parse_dates=True)
        cols = {"agents": "Agents (frozen DL strategy)", "buy_and_hold": "Buy and Hold", "sma_crossover": "SMA crossover"}
        st.plotly_chart(equity_chart(eq, "Portfolio value after all costs", cols), use_container_width=True)
        st.plotly_chart(dd_chart(eq, cols), use_container_width=True)
        st.subheader("Indicators")
        st.dataframe(pd.DataFrame({"Agents": fmt_metrics(test["agents"]), "Buy and Hold": fmt_metrics(test["buy_and_hold"]),
                                   "SMA crossover": fmt_metrics(test["sma_crossover"])}), use_container_width=True)
        st.subheader("USD view: trading result vs exchange-rate effect")
        st.dataframe(pd.DataFrame({"Agents": test["agents_fx"], "Buy and Hold": test["buy_and_hold_fx"],
                                   "SMA crossover": test["sma_fx"]}))
        st.subheader("Forecasts on the test period")
        fc = csv("reports/test_forecasts.csv", index_col=0, parse_dates=True)
        if fc is not None:
            fig = go.Figure()
            fig.add_scatter(x=fc.index, y=100 * fc["mu"], name="predicted return (%)")
            fig.add_scatter(x=fc.index, y=100 * (fc["mu"] + fc["unc"]), name="+1 seed std", line=dict(dash="dot"))
            fig.add_scatter(x=fc.index, y=100 * (fc["mu"] - fc["unc"]), name="-1 seed std", line=dict(dash="dot"))
            fig.update_layout(height=300, margin=dict(t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        st.write("Forecast metrics (test):", test["forecast_metrics_test"])
        st.subheader("Operations")
        days = csv("reports/test_days.csv")
        if days is not None:
            st.dataframe(days[days["fill_qty"] > 0], use_container_width=True)
        st.subheader("Sensitivity: doubled costs")
        st.dataframe(pd.DataFrame({k: fmt_metrics(v) for k, v in test["doubled_costs"].items()}))

with tabs[3]:
    st.warning("REPLAY = demonstration that steps through recent history. Never mixed with live results.")
    blocks = read_blocks(ROOT / cfg["blockchain"]["ledgers"]["replay"])
    if blocks:
        st.dataframe(view_frame(blocks), use_container_width=True, height=500)
    else:
        st.info("Run `python -m src.simulation.replay` to create a replay.")

with tabs[4]:
    status = jload("live/status.json")
    hist = csv("live/history.csv", index_col=0, parse_dates=True)
    state = jload("live/state.json")
    if state:
        c = st.columns(4)
        c[0].metric("Live since", state.get("live_start", "-"))
        c[1].metric("Last processed session", state.get("last_date", "-"))
        pf = state["engine"]["portfolio"]
        c[2].metric("Shares held", pf["shares"])
        c[3].metric("Cash (KRW)", f"{pf['cash']:,.0f}")
    if status:
        st.write("Last run:", status.get("run_at_seoul"), "| chain valid:", status.get("chain_ok"))
        st.write(status.get("events"))
    if hist is not None and len(hist):
        st.plotly_chart(equity_chart(hist, "Live paper portfolio value", {"equity": "Live portfolio"}),
                        use_container_width=True)
        st.dataframe(hist.tail(30), use_container_width=True)
    else:
        st.info("No live session processed yet.")

with tabs[5]:
    mode = st.radio("Ledger", ["backtest", "live", "replay"], horizontal=True)
    blocks = read_blocks(ROOT / cfg["blockchain"]["ledgers"][mode])
    r = verify_blocks(blocks, load_public_key(cfg))
    if not blocks:
        st.info("Empty ledger.")
    elif r["ok"]:
        st.success(f"Chain VALID - {r['n_blocks']} blocks; hashes, links and Ed25519 signatures verified. "
                   f"Head hash: {r['head_hash']}")
    else:
        st.error("Chain INVALID: " + "; ".join(r["errors"][:5]))
    if blocks:
        v = view_frame(blocks)
        c = st.columns(3)
        ag = c[0].multiselect("Agent", sorted(v["agent"].unique()))
        act = c[1].text_input("Action contains")
        dr = c[2].date_input("Date range", [])
        if ag:
            v = v[v["agent"].isin(ag)]
        if act:
            v = v[v["action"].str.contains(act, case=False)]
        if len(dr) == 2:
            v = v[(v["trading_date"] >= str(dr[0])) & (v["trading_date"] <= str(dr[1]))]
        st.dataframe(v, use_container_width=True, height=600)
        st.caption("The chain proves the records were not modified afterwards. It does not prove that the "
                   "forecasts are accurate or that the strategy is profitable.")
