"""Samsung Electronics (005930.KS) research & decision dashboard.

    python -m streamlit run dashboard/app.py

READ-ONLY. The dashboard never trains, re-tunes, refits, re-simulates or writes files. It reads what the
pipeline already wrote (reports/, ledger/, live/, data/processed/, config.yaml). Computations done here are
limited to: rebasing / scaling stored equity curves, metrics on those stored curves, sign/decile statistics on
stored forecasts vs stored targets, position paths inferred from stored equity, and hash-chain verification.

Honesty rules: every view carries a "hypothetical / simulated" badge; the headline strategy is the one frozen
in config.yaml before the test (not the best performer); every strategy is shown next to buy & hold and every
accuracy next to a naive baseline. Backtest, replay and live-paper windows are never mixed.

The previous dashboard is kept as dashboard/app_legacy.py.
"""
from __future__ import annotations

import copy
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.blockchain.chain import (BlockError, GENESIS_PREV, _verify_sig, block_hash,  # noqa: E402
                                  load_public_key, read_blocks)
from src.blockchain.view import view_frame  # noqa: E402
from src.common import load_config  # noqa: E402

# =============================================================================================== tokens
T = dict(
    bg="#0f1419", panel="#161c24", panel2="#1c2430", line="#263040", grid="#1f2834",
    ink="#e6edf3", muted="#8b98a9", faint="#5b6878",
    accent="#2dd4bf", ok="#34d399", bad="#f87171", warn="#fbbf24",
    radius="5px", gap="10px",
    sans="'IBM Plex Sans','Segoe UI',system-ui,sans-serif",
    mono="'JetBrains Mono','IBM Plex Mono','Cascadia Mono',Consolas,monospace",
)
# one fixed colour per strategy, used by every chart
COL = {"agents": "#2dd4bf", "v1_frozen": "#94a3b8", "buy_and_hold": "#a78bfa", "sma_crossover": "#fbbf24"}
NAME = {"agents": "Agents v2 · GRU + 200-day trend", "v1_frozen": "Agents v1 · first frozen version",
        "buy_and_hold": "Buy & hold", "sma_crossover": "SMA 20/50 crossover"}
FAMILY = {"agents": "Headline", "v1_frozen": "Previous", "buy_and_hold": "Baseline", "sma_crossover": "Rule"}
# separate fixed dict for actions
ACT = {"BUY": "#34d399", "SELL": "#f87171", "STOP": "#fb923c", "HOLD": "#64748b", "NONE": "#64748b"}
HEADLINE = "agents"

st.set_page_config(page_title="005930.KS · research dashboard", layout="wide",
                   initial_sidebar_state="collapsed")
cfg = load_config()
FZ = cfg.get("frozen") or {}
H = int(FZ.get("horizon", 5))
COSTS = cfg["costs"]
RF = cfg["metrics"]["risk_free_annual"]
NYEAR = cfg["metrics"]["trading_days_per_year"]

st.markdown(f"""<style>
html, body, [class*="css"], .stMarkdown, .stText, label, p, li {{ font-family:{T['sans']}; }}
[data-testid="stHeader"] {{ display:none; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display:none; }}
.block-container {{ padding-top:0.6rem; max-width:1600px; }}
h1,h2,h3,h4 {{ font-family:{T['sans']}; letter-spacing:-0.01em; color:{T['ink']}; }}
h3 {{ font-size:1.05rem; font-weight:600; margin-top:0.6rem; }}
[data-testid="stMetricValue"], [data-testid="stDataFrame"] {{ font-variant-numeric:tabular-nums; }}
/* sticky command bar */
.st-key-cmdbar {{ position:sticky; top:0; z-index:999; background:{T['bg']};
  border-bottom:1px solid {T['line']}; padding:6px 0 4px 0; }}
/* left rail */
.st-key-rail {{ position:sticky; top:86px; }}
.st-key-nav [role="radiogroup"] {{ gap:2px; }}
.st-key-nav label[data-baseweb="radio"] {{ width:100%; margin:0; padding:7px 10px; border-radius:{T['radius']};
  border:1px solid transparent; }}
.st-key-nav label[data-baseweb="radio"] > div:first-child {{ display:none; }}
.st-key-nav label[data-baseweb="radio"]:has(input:checked) {{ background:{T['panel2']}; border-color:{T['line']};
  box-shadow: inset 2px 0 0 {T['accent']}; }}
/* segmented look for horizontal radios in the command bar */
.st-key-win [role="radiogroup"], .st-key-units [role="radiogroup"] {{ gap:0; border:1px solid {T['line']};
  border-radius:{T['radius']}; width:max-content; }}
.st-key-win label[data-baseweb="radio"], .st-key-units label[data-baseweb="radio"] {{ margin:0; padding:4px 10px;
  border-right:1px solid {T['line']}; }}
.st-key-win label[data-baseweb="radio"] > div:first-child,
.st-key-units label[data-baseweb="radio"] > div:first-child {{ display:none; }}
.st-key-win label[data-baseweb="radio"]:has(input:checked),
.st-key-units label[data-baseweb="radio"]:has(input:checked) {{ background:{T['panel2']}; color:{T['accent']}; }}
/* components */
.q-badge {{ display:inline-block; font:500 11px/1 {T['mono']}; letter-spacing:.04em; text-transform:uppercase;
  padding:5px 8px; border:1px solid {T['warn']}; color:{T['warn']}; border-radius:3px; margin-right:6px; }}
.q-badge.win {{ border-color:{T['line']}; color:{T['muted']}; }}
.q-pill {{ display:inline-block; font:600 11px/1 {T['mono']}; padding:4px 7px; border-radius:3px; margin:2px 4px 2px 0; }}
.q-pill.ok {{ color:{T['bg']}; background:{T['ok']}; }} .q-pill.bad {{ color:{T['bg']}; background:{T['bad']}; }}
.q-pill.na {{ color:{T['muted']}; border:1px solid {T['line']}; }}
.q-banner {{ border:1px solid {T['line']}; border-left:none; background:{T['panel']}; padding:10px 14px;
  border-radius:{T['radius']}; margin:6px 0 10px 0; font-size:0.9rem; }}
.q-banner b {{ font-family:{T['mono']}; }}
.q-bento {{ display:grid; grid-template-columns:2fr 1fr 1fr 1fr; grid-auto-rows:minmax(96px,auto); gap:{T['gap']}; }}
.q-tile {{ background:{T['panel']}; border:1px solid {T['line']}; border-top:2px solid var(--tone);
  border-radius:{T['radius']}; padding:10px 12px; }}
.q-tile.hero {{ grid-row:span 2; background:linear-gradient(180deg, rgba(45,212,191,0.07), {T['panel']} 70%); }}
.q-tile .l {{ font:500 11px/1.3 {T['sans']}; color:{T['muted']}; text-transform:uppercase; letter-spacing:.05em; }}
.q-tile .v {{ font:600 22px/1.2 {T['mono']}; color:{T['ink']}; margin-top:6px; font-variant-numeric:tabular-nums; }}
.q-tile.hero .v {{ font-size:34px; }}
.q-tile .s {{ font:400 12px/1.35 {T['mono']}; color:{T['muted']}; margin-top:4px; }}
.q-find {{ counter-reset:f; list-style:none; padding:0; }}
.q-find li {{ counter-increment:f; padding:6px 0 6px 34px; position:relative; border-bottom:1px solid {T['grid']}; }}
.q-find li::before {{ content:counter(f, decimal-leading-zero); position:absolute; left:0; top:6px;
  font:600 12px/1.4 {T['mono']}; color:{T['accent']}; }}
.q-kv {{ font-family:{T['mono']}; font-size:12px; color:{T['muted']}; }}
.q-kv b {{ color:{T['ink']}; font-weight:500; }}
</style>""", unsafe_allow_html=True)


# =========================================================================================== formatters
def _na(v) -> bool:
    try:
        return v is None or bool(pd.isna(v)) or not np.isfinite(float(v))
    except (TypeError, ValueError):
        return True


def _short(v, sym):
    if _na(v):
        return "—"
    v = float(v)
    a, s = abs(v), "-" if v < 0 else ""
    for d, u in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= d:
            return f"{s}{sym}{a / d:.2f}{u}"
    return f"{s}{sym}{a:,.0f}"


def krw(v):
    return _short(v, "₩")


def usd(v):
    return _short(v, "$")


def pct(v, d=1):
    return "—" if _na(v) else f"{float(v) * 100:.{d}f}%"


def spct(v, d=1):
    return "—" if _na(v) else f"{float(v) * 100:+.{d}f}%"


def num(v, d=2):
    return "—" if _na(v) else f"{float(v):,.{d}f}"


def esc(s) -> str:
    return html.escape(str(s))


# ============================================================================================ loaders
def _mt(rel: str):
    fp = ROOT / rel
    return fp.stat().st_mtime if fp.exists() else None


@st.cache_data(show_spinner=False)
def _json(rel: str, mtime):
    return json.loads((ROOT / rel).read_text(encoding="utf-8")) if mtime else None


@st.cache_data(show_spinner=False)
def _csv(rel: str, mtime, index=False):
    if not mtime:
        return None
    df = pd.read_csv(ROOT / rel, index_col=0 if index else None, parse_dates=index)
    return df


@st.cache_data(show_spinner=False)
def _jsonl(rel: str, mtime):
    if not mtime:
        return []
    return [json.loads(x) for x in (ROOT / rel).read_text(encoding="utf-8").splitlines() if x.strip()]


def J(rel):
    return _json(rel, _mt(rel))


def C(rel, index=False):
    return _csv(rel, _mt(rel), index)


def chain_status(blocks: list[dict], pk) -> pd.DataFrame:
    """Per-block check: recomputed SHA-256 of the canonical body, prev_hash link, Ed25519 signature."""
    rows, prev = [], GENESIS_PREV
    for i, b in enumerate(blocks):
        h_ok = block_hash(b) == b.get("hash")
        l_ok = b.get("prev_hash") == prev and b.get("index") == i
        try:
            _verify_sig(pk, b)
            s_ok = True
        except (BlockError, Exception):
            s_ok = False
        rows.append({"block": i, "trading_date": b.get("trading_date"), "agent": b.get("agent_id"),
                     "hash_ok": h_ok, "link_ok": l_ok, "sig_ok": s_ok, "valid": h_ok and l_ok and s_ok,
                     "hash": (b.get("hash") or "")[:12]})
        prev = b.get("hash")
    return pd.DataFrame(rows)


LEDGERS = {"backtest_v2": "ledger/v2_backtest_ledger.jsonl", **cfg["blockchain"]["ledgers"]}
LEDGER_NAME = {"backtest_v2": "v2 test", "backtest": "v1 test", "replay": "replay", "live": "live"}


@st.cache_data(show_spinner=False)
def _ledger(mode: str, mtime):
    rel = LEDGERS[mode]
    blocks = read_blocks(ROOT / rel)
    status = chain_status(blocks, load_public_key(cfg)) if blocks else pd.DataFrame()
    return blocks, status


def ledger(mode):
    return _ledger(mode, _mt(LEDGERS[mode]))


# ---------------------------------------------------------------------------------- auto-refresh
# New live runs arrive as files pulled from GitHub (hourly scheduled `git pull`). Poll their mtimes and
# rerun the whole page when any changed, so an open browser tab picks up the new decision by itself.
WATCHED = sorted({*LEDGERS.values(), "live/history.csv", "live/state.json", "live/status.json"})


def _data_signature():
    return tuple(_mt(r) for r in WATCHED)


@st.fragment(run_every=60)
def _watch_for_new_data():
    sig = _data_signature()
    seen = st.session_state.setdefault("_data_sig", sig)
    if sig != seen:
        st.session_state["_data_sig"] = sig
        # drop saved period selections so the slider re-spans the full window, including the new session
        for k in [k for k in st.session_state if str(k).startswith("per_")]:
            del st.session_state[k]
        st.session_state["_data_updated"] = True
        st.rerun(scope="app")


_watch_for_new_data()
if st.session_state.pop("_data_updated", False):
    st.toast("New live-trading data loaded.", icon=":material/sync:")


# ================================================================================== required files
REQUIRED = ["reports/test_results.json", "reports/test_equity.csv", "reports/test_days.csv",
            "reports/test_forecasts.csv", "reports/model_comparison.csv", "reports/selection.json",
            "data/processed/features_targets.csv"]
missing = [r for r in REQUIRED if not (ROOT / r).exists()]
if missing:
    st.error("Required result files are missing — the dashboard does not invent data:\n\n"
             + "\n".join(f"- `{m}`" for m in missing))
    st.stop()

TEST_V1 = J("reports/test_results.json")
V2R = J("reports/v2/test_results.json")      # v2 = the system now used (frozen v2 rules)
V2F = J("reports/v2/frozen_v2.json") or {}
V2P = V2F.get("rules", {})
if V2R:   # v2 becomes the headline ("agents"); v1 is kept as "v1_frozen" for comparison
    TEST = {**TEST_V1, "agents": V2R["v2"], "agents_fx": V2R["v2_fx"], "v1_frozen": TEST_V1["agents"],
            "doubled_costs": {**TEST_V1["doubled_costs"], "agents": V2R["info_only"]["doubled_costs"]},
            "without_downtrend_protection_info_only": V2R["info_only"]["same_rules_without_gru"],
            "run_at_utc": V2R["run_at_utc"], "ledger": V2R["ledger"]}
else:
    TEST = TEST_V1
    NAME["agents"] = "Agents · frozen GRU h5"
SEL = J("reports/selection.json")
TARGETS = C("data/processed/features_targets.csv", index=True)
FC = C("reports/test_forecasts.csv", index=True)
MC = C("reports/model_comparison.csv")


# ============================================================================================ windows
def ledger_days(blocks: list[dict]) -> pd.DataFrame:
    """One row per trading date built from a ledger (replay window). Fills sit on their fill-date row."""
    d: dict[str, dict] = {}
    fills = []
    for b in blocks:
        t, p, a = b["trading_date"], b.get("payload") or {}, b["agent_id"]
        r = d.setdefault(t, {"date": t})
        if a == "ForecastAgent":
            r.update(close=b.get("price_krw"), predicted_return=p.get("predicted_return"),
                     signal_z=p.get("signal_z"))
        elif a == "StrategyAgent":
            r.update(signal=p.get("signal"), trend=p.get("trend_state"))
        elif a == "RiskAgent":
            r.update(risk_status=p.get("status"))
        elif a == "ExecutionAgent" and (b.get("quantity") or 0) > 0:
            fills.append((p.get("fill_date"), p.get("side"), b.get("quantity"), p.get("fill_price"),
                          b.get("costs_krw") or 0.0))
        pa = b.get("portfolio_after") or {}
        if pa.get("value_krw"):
            r.update(equity=pa["value_krw"], weight=pa["shares"] * pa["price_krw"] / pa["value_krw"])
    df = pd.DataFrame(list(d.values())).set_index("date")
    df.index = pd.to_datetime(df.index)
    for c in ("fill_side", "fill_qty", "fill_price", "costs"):
        df[c] = {"fill_side": "NONE"}.get(c, 0.0)
    for fd, side, q, px, co in fills:
        if fd and pd.Timestamp(fd) in df.index:
            df.loc[pd.Timestamp(fd), ["fill_side", "fill_qty", "fill_price", "costs"]] = [side, q, px, co]
    return df


@st.cache_data(show_spinner=False)
def load_window(key: str, _mtimes: tuple):
    """Returns dict(E: equity frame (KRW), v0, days: per-session decision frame, mode, label, status)."""
    if key == "test" and V2R:
        E = C("reports/v2/test_equity.csv", index=True).rename(columns={"v2": "agents"})
        days = C("reports/v2/test_days.csv", index=True)
        return dict(E=E, v0=float(V2R["initial_capital_krw"]), days=days, mode="backtest", ledger="backtest_v2",
                    label="Test year · v2 rules frozen on validation, run once",
                    status=f"CLOSED — v2 rules frozen at {V2F.get('frozen_at_utc', '')[:16]} UTC and simulated once at "
                           f"{V2R['run_at_utc'][:16]} UTC, {V2R['period'][0]} → {V2R['period'][1]}. "
                           f"Disclosure: v2 was designed after the v1 result on this year was known.")
    if key == "test":
        E = C("reports/test_equity.csv", index=True)
        days = C("reports/test_days.csv", index=True)
        return dict(E=E, v0=float(TEST["initial_capital_krw"]), days=days, mode="backtest",
                    label="Out-of-sample · run once, locked",
                    status=f"CLOSED — simulated once with the frozen config at {TEST['run_at_utc'][:16]} UTC, "
                           f"{TEST['period'][0]} → {TEST['period'][1]} ({TEST['sessions']} sessions).")
    if key == "replay":
        blocks, _ = ledger("replay")
        if not blocks:
            return None
        days = ledger_days(blocks)
        E = days[["equity"]].rename(columns={"equity": "agents"}).dropna()
        return dict(E=E, v0=float(blocks[0]["portfolio_before"]["value_krw"]), days=days, mode="replay",
                    label="Replay demo · re-plays recent history, not evidence",
                    status=f"DEMO — {len(E)} sessions re-played from the replay ledger "
                           f"({E.index[0].date()} → {E.index[-1].date()}). Not an evaluation."
                           + (" The replay was recorded with the v1 rules." if V2R else ""))
    hist = C("live/history.csv", index=True)
    state = J("live/state.json")
    if hist is None or not len(hist) or not state:
        return None
    E = hist[["equity"]].rename(columns={"equity": "agents"})
    return dict(E=E, v0=float(state["initial_capital_krw"]), days=hist, mode="live",
                label=f"Paper simulation · since {state['live_start']}",
                status=f"RUNNING — paper simulation since {state['live_start']}, last processed session "
                       f"{state['last_date']}. No broker, no real order, no real money.")


WIN_KEYS = ["test", "live"]           # the replay demo ledger is still listed in the decision log
WIN_LABEL = {"test": "Final test", "replay": "Replay demo", "live": "Live paper"}
SECTIONS = ["Briefing", "Strategies", "Models", "Decisions & ledger", "Method"]
ICON = {"Briefing": ":material/space_dashboard:", "Strategies": ":material/stacked_line_chart:",
        "Models": ":material/hub:", "Decisions & ledger": ":material/receipt_long:", "Method": ":material/science:"}


# ======================================================================================= plot helpers
def style(fig, h=340, title=None, legend=False):
    fig.update_layout(
        height=h, paper_bgcolor=T["panel"], plot_bgcolor=T["panel"], showlegend=legend,
        font=dict(family=T["sans"], color=T["ink"], size=12),
        title=dict(text=title, font=dict(size=13, color=T["muted"]), x=0.01, y=0.97) if title else None,
        margin=dict(l=10, r=10, t=40 if title else 14, b=10), hovermode="x unified",
        hoverlabel=dict(bgcolor=T["panel2"], bordercolor=T["line"], font=dict(family=T["mono"], color=T["ink"])),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08, x=0, font=dict(color=T["muted"])))
    fig.update_xaxes(gridcolor=T["grid"], linecolor=T["line"], zeroline=False, tickfont=dict(color=T["muted"]))
    fig.update_yaxes(gridcolor=T["grid"], linecolor=T["line"], zeroline=False,
                     tickfont=dict(family=T["mono"], color=T["muted"]))
    return fig


def end_labels(fig, ends: list[tuple[str, float, str, str]], span: float, gap_frac=0.06, row=None):
    """Direct end-of-line labels with collision avoidance: sort by end value, push apart by a min gap."""
    if not ends:
        return
    gap = max(span, 1e-9) * gap_frac
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap:
            ys[i] = ys[i - 1] + gap
    for (name, _, color, txt), y in zip(ends, ys):
        fig.add_annotation(xref="paper", x=1.005, y=y, yref="y" if row is None else f"y{row}",
                           xanchor="left", showarrow=False, align="left",
                           text=f"<span style='color:{color}'>●</span> {esc(name)} <b>{esc(txt)}</b>",
                           font=dict(family=T["mono"], size=11, color=T["ink"]))
    fig.update_layout(margin=dict(r=230))


def sparkline(s: pd.Series, color: str, w=260, h=46) -> str:
    v = s.dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    xs = np.linspace(0, w, len(v))
    ys = h - 3 - (v - lo) / (hi - lo + 1e-12) * (h - 6)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' height='{h}' preserveAspectRatio='none' style='margin-top:8px'>"
            f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='1.6'/></svg>")


def tile(label, value, sub="", tone=None, hero=False, extra=""):
    return (f"<div class='q-tile{' hero' if hero else ''}' style='--tone:{tone or T['line']}'>"
            f"<div class='l'>{esc(label)}</div><div class='v'>{esc(value)}</div>"
            f"<div class='s'>{sub}</div>{extra}</div>")


def pill(ok, txt):
    cls = "na" if ok is None else ("ok" if ok else "bad")
    return f"<span class='q-pill {cls}'>{esc(txt)}</span>"


def badges(W):
    first = ("Hypothetical backtest — not live trading" if W["mode"] != "live"
             else "Paper simulation — no broker, no real money")
    st.markdown(f"<span class='q-badge'>{first}</span><span class='q-badge win'>{esc(W['label'])}</span>",
                unsafe_allow_html=True)


# ============================================================================================ metrics
def curve_metrics(eq: pd.Series, base: float) -> dict:
    """Same formulas as src.simulation.metrics.portfolio_metrics, applied to a stored (sliced) curve."""
    e = pd.concat([pd.Series([base]), eq.reset_index(drop=True)])
    r = e.pct_change().dropna()
    n = len(eq)
    sd = r.std()
    dd = e / e.cummax() - 1
    yrs = n / NYEAR
    return {"final": float(eq.iloc[-1]), "ret": float(eq.iloc[-1] / base - 1),
            "ann": (eq.iloc[-1] / base) ** (1 / yrs) - 1 if yrs > 0 else np.nan,
            "sharpe": float((r - RF / NYEAR).mean() / sd * np.sqrt(NYEAR)) if n > 1 and sd > 0 else np.nan,
            "mdd": float(-dd.min()), "vol": float(sd * np.sqrt(NYEAR)) if n > 1 else np.nan, "n": n}


def inferred_position(eq: pd.Series, v0: float) -> pd.Series:
    """Invested (1) / cash (0) inferred from a stored equity path: cash earns nothing in the engine, so a
    change in value means shares were held. Used only for baselines whose positions were not stored."""
    prev = eq.shift(1)
    prev.iloc[0] = v0
    return ((eq - prev).abs() > 1e-6).astype(float)


def realised(dates) -> pd.Series:
    return TARGETS[f"y_{H}"].reindex(pd.DatetimeIndex(dates))


# =============================================================================================== header
left, right = st.columns([3, 1.3], vertical_alignment="top")
with left:
    st.markdown(f"<div style='font:600 20px/1.2 {T['sans']}'>Samsung Electronics <span style='color:{T['muted']};"
                f"font-family:{T['mono']};font-size:15px'>005930.KS</span></div>"
                f"<div style='color:{T['muted']};font-size:13px;margin:2px 0 6px'>Deep-learning forecasts · four "
                f"agents · signed hash-chained ledger — research dashboard (read-only)</div>",
                unsafe_allow_html=True)
with right:
    trust = st.expander("Trust panel · integrity & protocol", expanded=False)

# ---------------------------------------------------------------------------------- command bar
win_mt = tuple(_mt(r) for r in ("reports/test_equity.csv", "reports/test_days.csv", "live/history.csv",
                                "live/state.json", cfg["blockchain"]["ledgers"]["replay"],
                                "reports/v2/test_equity.csv", "reports/v2/test_days.csv"))
with st.container(key="cmdbar"):
    cb = st.columns([1.6, 4.4], vertical_alignment="bottom")
    with cb[0]:
        win = st.radio("Evaluation window", WIN_KEYS, format_func=WIN_LABEL.get, horizontal=True, key="win")
    W = load_window(win, win_mt)
    if W is None:
        st.warning(f"No data for the '{WIN_LABEL[win]}' window yet (its ledger / history file is empty).")
        st.stop()
    capital = float(W["v0"])          # 1,000,000 USD converted at the window's start FX rate
    units = "Value"
    dates = list(W["E"].index)
    with cb[1]:
        if len(dates) >= 2:
            p0, p1 = st.select_slider("Period (curves rebased to its start)", options=dates,
                                      value=(dates[0], dates[-1]), format_func=lambda d: d.strftime("%Y-%m-%d"),
                                      key=f"per_{win}")
        else:
            p0 = p1 = dates[0]
            st.caption(f"Single session ({dates[0].date()}) — no period selection.")

# ------------------------------------------------------------------------------- shared state
E_full = W["E"]
E = E_full.loc[p0:p1]
full_period = p0 == dates[0] and p1 == dates[-1]
i0 = dates.index(p0)
BASE = {c: (W["v0"] if i0 == 0 else float(E_full[c].iloc[i0 - 1])) for c in E.columns}
SCALE = capital / W["v0"]
V = pd.DataFrame({c: E[c] / BASE[c] * capital for c in E.columns})           # rebased values (KRW)
R = pd.DataFrame({c: E[c] / BASE[c] - 1 for c in E.columns})                 # returns since period start
M = {c: curve_metrics(E[c], BASE[c]) for c in E.columns}
days_all = W["days"]
days = days_all.loc[p0:p1] if days_all is not None else None
POS = pd.DataFrame(index=E.index)
for c in E.columns:
    if c == HEADLINE and days is not None and "weight" in days:
        POS[c] = days["weight"].reindex(E.index).astype(float)
    else:
        POS[c] = inferred_position(E_full[c], W["v0"]).loc[p0:p1]
noisy = len(E) < 60


def activity(c):
    """(fills, costs KRW scaled) in the period; stored full-window figures for baselines."""
    if c == HEADLINE and days is not None and "fill_qty" in days:
        f = days[days["fill_qty"].fillna(0) > 0]
        return len(f), float(f["costs"].fillna(0).sum()) * SCALE, True
    if W["mode"] == "backtest" and full_period and c in TEST:
        return int(TEST[c]["n_trades"]), float(TEST[c]["costs_total_krw"]) * SCALE, True
    return None, None, False


def da_stats(idx):
    mu = (FC["mu"] if W["mode"] == "backtest" else days_all["predicted_return"]).reindex(idx).astype(float)
    y = realised(idx)
    ok = mu.notna() & y.notna()
    if ok.sum() == 0:
        return np.nan, np.nan, 0
    return (float((np.sign(mu[ok]) == np.sign(y[ok])).mean()), float((y[ok] > 0).mean()), int(ok.sum()))


def show_vals(c):
    return V[c] if units == "Value" else R[c] * 100


def fmt_end(c):
    return krw(V[c].iloc[-1]) if units == "Value" else spct(R[c].iloc[-1])


# ----------------------------------------------------------------------------------- trust panel
with trust:
    st.markdown("<div class='q-kv'>Ledgers (hash · link · Ed25519 signature recomputed at load)</div>",
                unsafe_allow_html=True)
    pills = []
    for mode in LEDGERS:
        blocks, stt = ledger(mode)
        if not blocks:
            pills.append(pill(None, f"{LEDGER_NAME[mode].upper()} · EMPTY"))
        else:
            ok = bool(stt["valid"].all())
            pills.append(pill(ok, f"{LEDGER_NAME[mode].upper()} · {'VALID' if ok else 'BROKEN'} · {len(blocks)}"))
    st.markdown("".join(pills), unsafe_allow_html=True)
    dq = J("reports/data_quality.json") or {}
    sm = dq.get("samsung", {})
    st.markdown(
        f"<div class='q-kv' style='margin-top:8px'>"
        f"frozen config <b>{'present' if FZ else 'MISSING'}</b> · frozen at <b>{esc(FZ.get('frozen_at_utc', '—'))[:16]}</b><br>"
        f"git at freeze <b>{esc(FZ.get('git_commit_at_freeze', '—'))}</b> · selection sha256 <b>{esc(FZ.get('selection_file_sha256', '—'))}</b><br>"
        f"raw data sha256 <b>{esc(FZ.get('raw_snapshot_sha256', '—'))}</b> · rows <b>{sm.get('clean_rows', '—')}</b> · "
        f"end <b>{esc(sm.get('last_date', '—'))}</b><br><br>"
        + (f"v2 rules frozen at <b>{esc(V2F.get('frozen_at_utc', '—'))[:16]}</b> · <b>{esc(V2F.get('label', ''))}</b> · "
           f"v2 selection sha256 <b>{esc(V2F.get('selection_file_sha256', '—'))}</b><br><br>" if V2F else "") +
        f"protocol: model, horizon, hyper-parameters, strategy and risk rules chosen on train + validation "
        f"only, frozen, then the final test was simulated <b>once</b>. Decision at close of t → fill at the "
        f"open of t+1. Costs per side: commission <b>{pct(COSTS['commission_per_side'], 3)}</b>, slippage "
        f"<b>{pct(COSTS['slippage_per_side'], 2)}</b>; sell tax <b>{pct(COSTS['sell_tax'], 2)}</b>.</div>",
        unsafe_allow_html=True)

# ============================================================================================== views
COST_NOTE = (f"After costs: commission {pct(COSTS['commission_per_side'], 3)} + slippage "
             f"{pct(COSTS['slippage_per_side'], 2)} per side, sell tax {pct(COSTS['sell_tax'], 2)}; "
             f"fills at the next session's open.")


def equity_figure(cols, animate=False, h=400):
    fig = go.Figure()
    for c in cols:
        dash = None if c == HEADLINE else ("dot" if FAMILY[c] == "Rule" else "dash")
        fig.add_scatter(x=V.index, y=show_vals(c), name=NAME[c], mode="lines",
                        line=dict(color=COL[c], width=2.4 if c == HEADLINE else 1.6, dash=dash))
    ytitle = "KRW" if units == "Value" else "Return since period start (%)"
    style(fig, h=h, title="Portfolio value after all costs" if units == "Value" else "Cumulative return")
    fig.update_yaxes(title=dict(text=ytitle, font=dict(color=T["muted"], size=11)))
    lo = min(float(show_vals(c).min()) for c in cols)
    hi = max(float(show_vals(c).max()) for c in cols)
    if animate and len(V) > 3:
        steps = np.unique(np.linspace(2, len(V), min(80, len(V))).astype(int))
        fig.frames = [go.Frame(data=[go.Scatter(x=V.index[:k], y=show_vals(c).iloc[:k]) for c in cols],
                               name=str(k)) for k in steps]
        for tr in fig.data:
            tr.x, tr.y = tr.x[:2], tr.y[:2]
        fig.update_xaxes(range=[V.index[0], V.index[-1]])
        pad = (hi - lo) * 0.05 + 1e-9
        fig.update_yaxes(range=[lo - pad, hi + pad])
        fig.update_layout(showlegend=True, updatemenus=[dict(
            type="buttons", x=0, y=-0.08, xanchor="left", direction="left", bgcolor=T["panel2"],
            font=dict(color=T["ink"]),
            buttons=[dict(label="Play", method="animate",
                          args=[None, dict(frame=dict(duration=60, redraw=False), fromcurrent=True)]),
                     dict(label="Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0), mode="immediate")])])])
    else:
        end_labels(fig, [(NAME[c], float(show_vals(c).iloc[-1]), COL[c], fmt_end(c)) for c in cols], hi - lo)
    if len(V) > 120:
        fig.update_xaxes(rangeselector=dict(
            bgcolor=T["panel2"], activecolor=T["line"], font=dict(color=T["ink"]),
            buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                     dict(count=3, label="3M", step="month", stepmode="backward"),
                     dict(count=6, label="6M", step="month", stepmode="backward"),
                     dict(step="all", label="All")]))
    return fig


def dd_exposure_figure(cols, h=360):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45],
                        subplot_titles=("Drawdown from running peak (%)", "Share of equity invested"))
    for c in cols:
        e = pd.concat([pd.Series([BASE[c]], index=[V.index[0] - pd.Timedelta(days=1)]), E[c]])
        dd = (e / e.cummax() - 1).iloc[1:] * 100
        head = c == HEADLINE
        fig.add_scatter(x=dd.index, y=dd, name=NAME[c], mode="lines", row=1, col=1,
                        line=dict(color=COL[c], width=2 if head else 1.2, dash=None if head else "dot"),
                        fill="tozeroy" if head else None,
                        fillcolor="rgba(45,212,191,0.15)" if head else None)
        fig.add_scatter(x=POS.index, y=POS[c] * 100, name=NAME[c], mode="lines", row=2, col=1,
                        line=dict(color=COL[c], width=1.6, shape="hv"), showlegend=False)
    style(fig, h=h, legend=True)
    fig.update_yaxes(ticksuffix="%")
    fig.update_yaxes(range=[-3, 103], row=2, col=1)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=T["muted"])
    return fig


# ------------------------------------------------------------------------------------- A. Briefing
def view_briefing():
    badges(W)
    st.markdown(f"<div class='q-banner' style='box-shadow:inset 3px 0 0 {T['accent'] if W['mode'] != 'replay' else T['warn']}'>"
                f"{esc(W['status'])} Final value of the frozen strategy over the selected period: "
                f"<b>{krw(V[HEADLINE].iloc[-1])}</b> from <b>{krw(capital)}</b>.</div>", unsafe_allow_html=True)
    if noisy:
        st.warning(f"Only {len(E)} session(s) in this period — every statistic below is very noisy.")

    m = M[HEADLINE]
    bh = M.get("buy_and_hold")
    n_f, cost, _ = activity(HEADLINE)
    da, base_da, n_da = da_stats(E.index)
    tone_ret = T["ok"] if m["ret"] > 0 else T["bad"]
    bh_txt = f"buy & hold {spct(bh['ret'])}" if bh else "buy & hold not stored for this window"
    tiles = [
        tile("Headline · pre-registered strategy", krw(V[HEADLINE].iloc[-1]),
             f"{spct(m['ret'])} over {m['n']} sessions · {NAME[HEADLINE]}", T["accent"], hero=True,
             extra=sparkline(V[HEADLINE], T["accent"])),
        tile("Return vs buy & hold", spct(m["ret"]), bh_txt, tone_ret),
        tile("Sharpe (annualised)", num(m["sharpe"]),
             f"buy & hold {num(bh['sharpe'])}" if bh else f"rf {pct(RF)}", T["accent"]),
        tile("Max drawdown", pct(m["mdd"]), f"buy & hold {pct(bh['mdd'])}" if bh else "", T["bad"]),
        tile("Fills · total costs", f"{n_f if n_f is not None else '—'} · {krw(cost)}", COST_NOTE[:52] + "…",
             T["warn"]),
        tile(f"Directional accuracy (h={H})", pct(da),
             f"always-up baseline {pct(base_da)} · n={n_da}", T["ok"] if da > base_da else T["bad"]),
        tile("Average exposure", pct(POS[HEADLINE].mean()),
             f"in cash {pct(1 - (POS[HEADLINE] > 0).mean(), 0)} of sessions", T["line"]),
    ]
    st.markdown(f"<div class='q-bento'>{''.join(tiles)}</div>", unsafe_allow_html=True)

    st.markdown("### Equity")
    avail = list(E.columns)
    st.plotly_chart(equity_figure(avail), width="stretch", key="brief_eq")
    st.caption(COST_NOTE)

    st.markdown("### Leaderboard · returns in period")
    lb = pd.DataFrame([{"Strategy": NAME[c], "Family": FAMILY[c], "Return": M[c]["ret"] * 100,
                        "Final value": V[c].iloc[-1], "Sharpe": M[c]["sharpe"], "Max DD %": M[c]["mdd"] * 100}
                       for c in avail]).sort_values("Return", ascending=False)
    lb.insert(0, "Rank", range(1, len(lb) + 1))
    lo, hi = min(0.0, lb["Return"].min()), max(0.0, lb["Return"].max())
    st.dataframe(lb, hide_index=True, width="stretch", column_config={
        "Return": st.column_config.ProgressColumn("Return %", format="%+.1f%%", min_value=lo, max_value=hi or 1),
        "Final value": st.column_config.NumberColumn(format="₩%,.0f"),
        "Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Max DD %": st.column_config.NumberColumn(format="%.1f%%")})

    st.plotly_chart(dd_exposure_figure(avail), width="stretch", key="brief_dd")
    if any(c != HEADLINE for c in avail):
        st.caption("Baseline exposure is inferred from the stored equity path (value changes ⇒ invested); "
                   "the headline exposure is the stored portfolio weight.")

    st.markdown("### Key findings")
    st.markdown(f"<ol class='q-find'>{''.join(f'<li>{x}</li>' for x in findings())}</ol>",
                unsafe_allow_html=True)


def findings() -> list[str]:
    out, m = [], M[HEADLINE]
    if "buy_and_hold" in M:
        b = M["buy_and_hold"]
        out.append(f"The pre-registered strategy returned <b>{spct(m['ret'])}</b> against <b>{spct(b['ret'])}</b> "
                   f"for buy &amp; hold — a gap of <b>{(m['ret'] - b['ret']) * 100:+.1f} pp</b>, with a max "
                   f"drawdown of {pct(m['mdd'])} vs {pct(b['mdd'])}.")
    else:
        out.append(f"The frozen strategy returned <b>{spct(m['ret'])}</b> in this window; no buy &amp; hold curve "
                   f"is stored for it, so there is no like-for-like benchmark here.")
    inv = (POS[HEADLINE] > 0).mean()
    if inv < 0.3:
        out.append(f"It was invested on only <b>{pct(inv, 0)}</b> of sessions (average exposure "
                   f"{pct(POS[HEADLINE].mean())}): it stayed mostly in cash, so its result says little about "
                   f"forecast skill and most of the gap to buy &amp; hold is time out of the market.")
    else:
        out.append(f"It was invested on {pct(inv, 0)} of sessions (average exposure {pct(POS[HEADLINE].mean())}).")
    if days is not None and "trend" in days:
        dt = (days["trend"] == "DOWNTREND").mean()
        if dt > 0:
            out.append(f"The price was below its 200-day average on {pct(dt, 0)} of sessions"
                       + (" (v2 then holds cash unless the GRU forecasts a strong rise)." if V2P and W["mode"] != "replay"
                          else " (the downtrend filter forbids new positions while active)."))
    if V2R and W.get("ledger") == "backtest_v2" and "v1_frozen" in M:
        out.insert(0, f"v2 returned <b>{spct(m['ret'])}</b> where the first frozen version (v1) returned "
                      f"<b>{spct(M['v1_frozen']['ret'])}</b> on the same year, with the same GRU model. v2 was designed "
                      f"after v1's result was known, so this year is not a fully independent test.")
    da, bda, n = da_stats(E.index)
    if n:
        verdict = "below" if da < bda else "above"
        out.append(f"Directional accuracy of the {H}-session forecast was <b>{pct(da)}</b> (n={n}), {verdict} the "
                   f"always-up baseline of {pct(bda)} — weak or no directional skill on this window.")
    n_f, _, _ = activity(HEADLINE)
    if n_f is not None and n_f < 20:
        out.append(f"Only {n_f} fill(s): win rate and Sharpe rest on a handful of trades and cannot separate skill "
                   f"from luck.")
    if len(M) > 1:
        best = max(M, key=lambda c: M[c]["ret"])
        if best != HEADLINE:
            out.append(f"Best in period: {NAME[best]} ({spct(M[best]['ret'])}). It is reported for comparison only — "
                       f"choosing it after seeing the test would be hindsight, so it is not adopted.")
    if W["mode"] == "backtest" and full_period:
        d2 = TEST["doubled_costs"]["agents"]["total_return"]
        out.append(f"With costs doubled the headline return moves from {spct(TEST['agents']['total_return'], 2)} to "
                   f"{spct(d2, 2)}.")
    return out[:6]


# ----------------------------------------------------------------------------------- B. Strategies
def rule_text(c):
    sp = FZ.get("strategy", {})
    rk = cfg["risk"]
    if c == "agents" and V2P:
        n, zc, tr = V2P["trend_window"], V2P["z_cut"], V2P["trailing_stop"]
        return (f"Same frozen GRU ensemble as v1, simpler rules. At each close: <b>price above its {n}-day average → "
                f"invested</b> (95% cap); if the GRU forecasts a fall (centred strength z &lt; −{zc}) → only 50%. "
                f"<b>Price below the average → cash</b>, unless the GRU forecasts a strong rise (z &gt; +{zc}) → 50%. "
                f"Risk agent: <b>trailing stop {pct(tr, 0)}</b> below the highest close since entry, then "
                f"{V2P['cooldown_days']} sessions without new buys. Orders fill at the next open. Rules chosen on the "
                f"3 validation years and frozen before the test year was run.", dict(V2P))
    if c in ("agents", "v1_frozen"):
        return (f"At each close the GRU ensemble ({len(FZ.get('seeds', []))} seeds) forecasts the {H}-session "
                f"open-to-open log return; its strength z is compared to fixed levels: <b>buy (target 100%) if "
                f"z &gt; {sp.get('buy_z')}</b>, <b>sell to cash if z &lt; {sp.get('sell_z')}</b>, otherwise keep the "
                f"position. Downtrend protection: while the price is below its 200-day average no new positions "
                f"are opened and holdings are closed. Risk agent: max exposure {pct(rk['max_exposure'], 0)}, stop "
                f"loss {pct(rk['stop_loss'], 0)} below average entry ({rk['stop_cooldown_days']}-day cooldown), "
                f"portfolio drawdown stop {pct(rk['max_drawdown_stop'], 0)}. Orders fill at the next open.",
                {**{k: v for k, v in sp.items()}, **{f"risk.{k}": v for k, v in rk.items()}})
    if c == "buy_and_hold":
        return ("Buys at the open of the first session of the window and holds to the end. Same cost model. "
                "The reference every active strategy must beat.", {"entry": "first open", "exit": "none"})
    return ("Holds the stock while the 20-day simple moving average of the adjusted close is above the 50-day "
            "one (computed at the close of day t), otherwise cash; changes execute at the next open with the same "
            "cost model. Model-free rule.", {"fast": 20, "slow": 50, "price": "adjusted close"})


def view_strategies():
    badges(W)
    cols = avail = list(E.columns)

    st.markdown("### Comparison")
    rows = []
    for c in cols:
        n_f, co, _ = activity(c)
        rows.append({"Strategy": NAME[c], "Family": FAMILY[c], "Return %": M[c]["ret"] * 100,
                     "Ann. return %": M[c]["ann"] * 100, "Sharpe": M[c]["sharpe"], "Max DD %": M[c]["mdd"] * 100,
                     "Vol %": M[c]["vol"] * 100, "Fills": n_f, "Exposure %": POS[c].mean() * 100, "Costs": co})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        **{k: st.column_config.NumberColumn(format="%.1f") for k in
           ("Return %", "Ann. return %", "Max DD %", "Vol %", "Exposure %")},
        "Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "Costs": st.column_config.NumberColumn(format="₩%,.0f")})
    if not full_period:
        st.caption("Fills / costs of baselines are stored for the full window only and are blank on a sub-period.")

    st.markdown("### How each strategy decides")
    for c in avail:
        txt, _ = rule_text(c)
        st.markdown(f"<div class='q-banner' style='box-shadow:inset 3px 0 0 {COL[c]}'><b>{esc(NAME[c])}</b> · "
                    f"{FAMILY[c]}<br>{txt}</div>", unsafe_allow_html=True)

    st.markdown("### How the rules were chosen")
    if W["mode"] == "backtest":
        with st.expander("Sensitivity on the test year — doubled costs, without the GRU, USD view"):
            keys = ["final_value_krw", "total_return", "max_drawdown", "sharpe", "n_trades", "costs_total_krw"]
            d = {f"{NAME[k]} · 2× costs": TEST["doubled_costs"][k] for k in TEST["doubled_costs"]}
            d["Agents · same rules without the GRU (info only)" if V2R else
              "Agents · no DT protection (info only)"] = TEST["without_downtrend_protection_info_only"]
            st.dataframe(pd.DataFrame({k: {x: v.get(x) for x in keys} for k, v in d.items()}).T, width="stretch")
            fx = {NAME["agents"]: TEST["agents_fx"], NAME["buy_and_hold"]: TEST["buy_and_hold_fx"],
                  NAME["sma_crossover"]: TEST["sma_fx"]}
            st.dataframe(pd.DataFrame(fx).T, width="stretch")
            st.caption("USD view splits the USD result into the trading result at the start FX rate and the "
                       "KRW/USD exchange-rate effect.")
    vs = C("reports/v2/validation_summary.csv")
    if vs is not None:
        with st.expander("v2 validation search (24 rule sets, 3 validation years) — how the v2 rules were chosen"):
            st.dataframe(vs, hide_index=True, width="stretch", column_config={
                **{k: st.column_config.NumberColumn(format="%.3f") for k in vs.columns
                   if vs[k].dtype.kind == "f"},
                "profit_total_krw": st.column_config.NumberColumn(format="₩%,.0f")})
            st.caption("Eligible = uses the GRU, profitable in ≥ 2 of 3 years and in total, worst drawdown ≤ 20 %. "
                       "Highest stability score wins. The trailing stop never fired in validation, so the 15 % stop "
                       "and no-stop versions tied; the stop was kept by a manual tie-break (disclosed).")
    with st.expander("v1 validation strategy search (walk-forward, 3 yearly folds) — how v1 was chosen"):
        sg = C("reports/strategy_grid.csv")
        if sg is not None:
            top = sg.sort_values("stability_score", ascending=False).head(50)
            st.dataframe(top, hide_index=True, width="stretch", column_config={
                "stability_score": st.column_config.ProgressColumn(
                    "stability", min_value=float(top["stability_score"].min()),
                    max_value=float(top["stability_score"].max()), format="%.2f")})
        st.markdown(f"<div class='q-kv'>{esc(SEL['rule']).replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)
        bv = C("reports/benchmarks_validation.csv")
        if bv is not None:
            st.dataframe(bv[["model", "fold", "total_return", "max_drawdown", "sharpe", "n_trades"]],
                         hide_index=True, width="stretch")


# --------------------------------------------------------------------------------------- C. Models
def pipeline_svg() -> str:
    """Left-to-right pipeline: data → features → models → agents → portfolio, metric chips on nodes."""
    mc = MC[MC["horizon"] == H].set_index("model")
    base = float(mc.loc["naive", "DA"]) if "naive" in mc.index else np.nan
    feats = [c for c in TARGETS.columns if not c.startswith("y_")]
    cols_x = [20, 210, 420, 680, 880]
    wd, hh = 160, 40
    data = [("Samsung 005930", "OHLCV daily"), ("KOSPI ^KS11", "same-day close"), ("SOX ^SOX", "t-1 (US close)"),
            ("KRW=X", "FX")]
    models = list(mc.index)
    agents = [("ForecastAgent", f"{FZ.get('model', '').upper()} · h={H}"),
              ("StrategyAgent", "200-day trend + GRU z" if V2P else "z thresholds + DT"),
              ("RiskAgent", "95% cap · trailing stop" if V2P else "exposure · stops"),
              ("ExecutionAgent", "next-open fills")]
    ret = TEST["agents"]["total_return"]
    Hgt = 60 + len(models) * 50

    def ys(n):
        step = (Hgt - 40) / n
        return [20 + step * i + (step - hh) / 2 for i in range(n)]

    out = [f"<svg viewBox='0 0 1060 {Hgt}' width='100%' style='background:{T['panel']};border:1px solid {T['line']};"
           f"border-radius:{T['radius']}' font-family=\"{T['mono']}\">"]
    nodes = {}

    def node(key, x, y, title, sub, chip=None, chip_ok=None, hl=False):
        nodes[key] = (x, y)
        stroke = T["accent"] if hl else T["line"]
        out.append(f"<rect x='{x}' y='{y}' width='{wd}' height='{hh}' rx='4' fill='{T['panel2']}' stroke='{stroke}'/>"
                   f"<text x='{x + 8}' y='{y + 16}' fill='{T['ink']}' font-size='11'>{esc(title)}</text>"
                   f"<text x='{x + 8}' y='{y + 31}' fill='{T['muted']}' font-size='9.5'>{esc(sub)}</text>")
        if chip:
            c = T["faint"] if chip_ok is None else (T["ok"] if chip_ok else T["bad"])
            out.append(f"<rect x='{x + wd - 62}' y='{y + 6}' width='56' height='14' rx='2' fill='none' stroke='{c}'/>"
                       f"<text x='{x + wd - 34}' y='{y + 16.5}' fill='{c}' font-size='9' text-anchor='middle'>{esc(chip)}</text>")

    def edge(a, b, strong=False):
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        x1, y1, y2 = x1 + wd, y1 + hh / 2, y2 + hh / 2
        mx = (x1 + x2) / 2
        out.insert(1, f"<path d='M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}' fill='none' "
                      f"stroke='{T['accent'] if strong else T['line']}' stroke-width='{1.6 if strong else 1}'/>")

    for (t, s), y in zip(data, ys(len(data))):
        node(t, cols_x[0], y, t, s)
    node("features", cols_x[1], (Hgt - hh) / 2, f"{len(feats)} past-only features", "returns·trend·vol·exog")
    for mname, y in zip(models, ys(len(models))):
        da, ic = float(mc.loc[mname, "DA"]), float(mc.loc[mname, "IC"])
        node(mname, cols_x[2], y, mname.upper(), f"IC {ic:+.3f} · val folds", chip=f"DA {da:.1%}",
             chip_ok=None if mname == "naive" else da > base, hl=mname == FZ.get("model"))
    for (t, s), y in zip(agents, ys(len(agents))):
        node(t, cols_x[3], y, t, s, hl=True)
    node("portfolio", cols_x[4], (Hgt - hh) / 2, "Portfolio (test)", "signed ledger", chip=f"{ret:+.1%}",
         chip_ok=ret > TEST["buy_and_hold"]["total_return"])
    for t, _ in data:
        edge(t, "features")
    for mname in models:
        edge("features", mname, strong=mname == FZ.get("model"))
    edge(FZ.get("model", models[0]), "ForecastAgent", strong=True)
    for a, b in zip([x[0] for x in agents][:-1], [x[0] for x in agents][1:]):
        edge(a, b, strong=True)
    edge("ExecutionAgent", "portfolio", strong=True)
    out.append(f"<text x='20' y='{Hgt - 8}' fill='{T['muted']}' font-size='9.5'>chips: validation directional accuracy at "
               f"h={H}; green = above the naive model ({base:.1%}), red = not. Portfolio chip: final-test return, red = "
               f"below buy &amp; hold.</text></svg>")
    return "".join(out)


@st.cache_data(show_spinner=False)
def wf_preds(model, h, mtime):
    df = C(f"reports/predictions/wf_{model}_h{h}.csv", index=True)
    return None if df is None else df[df["is_eval"]]


def view_models():
    badges(W)
    st.markdown("### Model map")
    st.markdown(pipeline_svg(), unsafe_allow_html=True)

    st.markdown("### Accuracy vs naive baseline (validation folds)")
    hsel = st.radio("Horizon (sessions)", sorted(MC["horizon"].unique()), index=sorted(MC["horizon"].unique()).index(H),
                    horizontal=True, key="mod_h")
    mc = MC[MC["horizon"] == hsel]
    naive = float(mc.loc[mc["model"] == "naive", "DA"].iloc[0])
    fig = go.Figure()
    fig.add_bar(x=mc["model"].str.upper(), y=mc["DA"] * 100, name="directional accuracy",
                marker_color=[T["accent"] if m == FZ.get("model") and hsel == H else "#3b82a0" for m in mc["model"]],
                text=[f"{v:.1%}" for v in mc["DA"]], textposition="outside", textfont=dict(family=T["mono"]))
    fig.add_scatter(x=mc["model"].str.upper(), y=[naive * 100] * len(mc), mode="markers", name="naive model",
                    marker=dict(symbol="line-ew", size=34, line=dict(width=2.5, color=T["ink"])))
    style(fig, h=300, legend=True)
    fig.update_yaxes(range=[40, max(65, mc["DA"].max() * 100 + 4)], ticksuffix="%")
    st.plotly_chart(fig, width="stretch", key="mod_da")
    st.caption(f"Selected on validation only: {SEL['model'].upper()} at h={SEL['horizon']} with "
               f"{esc(SEL['strategy_label'])}. Validation stability score "
               f"{num(SEL['validation']['stability_score'])}, mean fold Sharpe {num(SEL['validation']['mean_sharpe'])}.")

    st.markdown(f"### Daily belief — frozen {FZ.get('model', '').upper()} on the final test")
    fc = FC.loc[p0:p1] if W["mode"] == "backtest" else FC
    y = realised(fc.index)
    right = np.sign(fc["mu"]) == np.sign(y)
    sp = FZ.get("strategy", {})
    b = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.07,
                      subplot_titles=(f"predicted {H}-session return ± seed spread (%)", "signal strength z"))
    b.add_scatter(x=fc.index, y=(fc["mu"] + fc["unc"]) * 100, line=dict(width=0), showlegend=False, row=1, col=1,
                  hoverinfo="skip")
    b.add_scatter(x=fc.index, y=(fc["mu"] - fc["unc"]) * 100, line=dict(width=0), fill="tonexty",
                  fillcolor="rgba(45,212,191,0.18)", name="± seed std", row=1, col=1, hoverinfo="skip")
    b.add_scatter(x=fc.index, y=fc["mu"] * 100, name="predicted", line=dict(color=T["accent"], width=1.6), row=1, col=1)
    for ok, col, nm in ((True, T["ok"], "sign right"), (False, T["bad"], "sign wrong")):
        k = fc.index[(right == ok) & y.notna()]
        b.add_scatter(x=k, y=fc.loc[k, "mu"] * 100, mode="markers", name=nm,
                      marker=dict(color=col, size=4), row=1, col=1)
    zcol, levels = ("zc", ((V2P["z_cut"], "v2 strong rise", ACT["BUY"]), (-V2P["z_cut"], "v2 strong fall", ACT["SELL"]))
                    ) if V2P else ("z", ((sp.get("buy_z"), "buy level", ACT["BUY"]), (sp.get("sell_z"), "sell level", ACT["SELL"])))
    b.add_scatter(x=fc.index, y=fc[zcol], name="z (centred)" if V2P else "z", line=dict(color="#a78bfa", width=1.4),
                  row=2, col=1)
    for lvl, nm, col in levels:
        if lvl is not None:
            b.add_hline(y=lvl, line=dict(color=col, dash="dot", width=1), row=2, col=1,
                        annotation_text=f"{nm} {lvl:+}", annotation_font=dict(color=col, size=10))
    style(b, h=430, legend=True)
    for a in b.layout.annotations:
        if a.text in (f"predicted {H}-session return ± seed spread (%)", "signal strength z"):
            a.font = dict(size=12, color=T["muted"])
    st.plotly_chart(b, width="stretch", key="mod_belief")
    st.caption("This is a regression model: it outputs an expected return, not class probabilities. Right/wrong = "
               "sign of the forecast vs sign of the realised target (stored in features_targets.csv).")

    with st.expander("Full metric tables and GRU hyper-parameters"):
        st.dataframe(MC, hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame({"frozen model": TEST["forecast_metrics_test"],
                                   "naive zero forecast": TEST["naive_zero_forecast_metrics_test"]}).T,
                     width="stretch")
        st.dataframe(pd.DataFrame(TEST["forecast_metrics_per_seed"]).rename_axis("seed"), width="stretch")
        hp = FZ.get("hyperparameters", {})
        st.dataframe(pd.DataFrame({"hyper-parameter": list(hp), "value": [str(v) for v in hp.values()]}),
                     hide_index=True, width="stretch")


def leakage_audit() -> pd.DataFrame:
    chk = []

    def add(name, ok, detail):
        chk.append({"check": name, "result": "N/A" if ok is None else ("✔ PASS" if ok else "✘ FAIL"), "detail": detail})

    fz_t, run_t = FZ.get("frozen_at_utc"), TEST_V1.get("run_at_utc")
    add("v1 config frozen before the v1 test was run", (fz_t < run_t) if fz_t and run_t else None, f"{fz_t} < {run_t}")
    if V2R:
        a, b = V2F.get("frozen_at_utc"), V2R.get("run_at_utc")
        add("v2 rules frozen before the v2 test was run", (a < b) if a and b else None, f"{a} < {b}")
        import hashlib as _h
        s2 = _h.sha256((ROOT / "reports/v2/selection.json").read_bytes()).hexdigest()[:16]
        add("v2 selection.json unchanged since the v2 freeze", s2 == V2F.get("selection_file_sha256"),
            f"{s2} vs {V2F.get('selection_file_sha256')}")
        add("v2 disclosure: designed after the v1 test result was known", None,
            "not a fully independent test — the live paper period is the clean check")
    folds = cfg["split"]["validation_folds"]
    ts = cfg["split"]["test_start"]
    add("Validation folds end before the test starts", all(f[1] < ts for f in folds), f"last fold end {folds[-1][1]} < {ts}")
    y_end = TARGETS[f"y_{H}_end"]
    for tgt in ("test", "live"):
        mj = J(f"models/{tgt}_model.json")
        if not mj:
            add(f"{tgt} model: last training label ends before its boundary", None, "model metadata missing")
            continue
        te, bd = pd.Timestamp(mj["train_end"]), pd.Timestamp(mj["boundary"])
        le = pd.Timestamp(y_end.loc[te]) if te in y_end.index and pd.notna(y_end.loc[te]) else None
        add(f"{tgt} model: last training label ends strictly before its boundary (purge, h={mj['horizon']})",
            None if le is None else bool(le < bd),
            f"train end {te.date()} → label end {le.date() if le is not None else '—'} < boundary {bd.date()}")
    wf = wf_preds(FZ.get("model", "gru"), H, _mt(f"reports/predictions/wf_{FZ.get('model', 'gru')}_h{H}.csv"))
    if wf is not None:
        bad = 0
        for f, g in wf.groupby("fold"):
            lo, hi = folds[int(f) - 1]
            bad += int(((g.index < pd.Timestamp(lo)) | (g.index > pd.Timestamp(hi))).sum())
        add("Walk-forward eval rows stay inside their fold", bad == 0, f"{bad} rows outside")
    add("Test forecasts start on/after test start", bool(FC.index.min() >= pd.Timestamp(ts)), str(FC.index.min().date()))
    for lm in ("backtest", "backtest_v2"):
        blocks, _ = ledger(lm)
        ex = [b for b in blocks if b["agent_id"] == "ExecutionAgent" and (b.get("quantity") or 0) > 0]
        add(f"Every {LEDGER_NAME[lm]} fill is after its decision date",
            all(b["fill_date"] > b["trading_date"] for b in ex) if ex else None, f"{len(ex)} fills checked")
    import hashlib
    sel_sha = hashlib.sha256((ROOT / "reports/selection.json").read_bytes()).hexdigest()[:16]
    add("selection.json unchanged since freeze", sel_sha == FZ.get("selection_file_sha256"),
        f"{sel_sha} vs {FZ.get('selection_file_sha256')}")
    raw = ROOT / "data/raw/samsung_raw.csv"
    if raw.exists():
        r = hashlib.sha256(raw.read_bytes()).hexdigest()[:16]
        add("Raw price snapshot unchanged since freeze", r == FZ.get("raw_snapshot_sha256"),
            f"{r} vs {FZ.get('raw_snapshot_sha256')}")
    return pd.DataFrame(chk)


# ---------------------------------------------------------------------------- D. Decisions & ledger
def view_decisions():
    badges(W)
    d = days_all
    st.markdown("### Decision inspector")
    if d is None or not len(d):
        st.info("No per-session decisions stored for this window.")
    else:
        opts = list(d.loc[p0:p1].index) or list(d.index)
        t = st.select_slider("Decision date (close)", options=opts, value=opts[-1],
                             format_func=lambda x: x.strftime("%Y-%m-%d"), key=f"insp_{win}") if len(opts) > 1 else opts[0]
        r = d.loc[t]
        pos_i = list(d.index).index(t)
        nxt = d.iloc[pos_i + 1] if pos_i + 1 < len(d) else None
        y = realised([t]).iloc[0]
        mu = float(r.get("predicted_return", np.nan))
        right = None if _na(y) or _na(mu) else bool(np.sign(mu) == np.sign(y))
        k1, k2, k3 = st.columns(3)
        k1.markdown(tile("Forecast at close", spct(mu, 2), f"z = {num(r.get('signal_z'))} · trend {esc(r.get('trend', '—'))}",
                         T["accent"]), unsafe_allow_html=True)
        k2.markdown(tile("Decision", f"{r.get('signal', '—')} · {r.get('risk_status', '—')}",
                         f"weight after {pct(r.get('weight'))} · equity {krw(float(r.get('equity', np.nan)) * SCALE)}",
                         ACT.get(str(r.get("signal")), T["line"])), unsafe_allow_html=True)
        if nxt is not None:
            fill = (f"{nxt['fill_side']} {int(nxt['fill_qty'])} @ ₩{nxt['fill_price']:,.0f}"
                    if (nxt.get("fill_qty") or 0) > 0 else "no fill")
            nret = nxt["open"] / r["open"] - 1 if "open" in d and not _na(r.get("open")) else np.nan
        else:
            fill, nret = "pending — executes at the next open", np.nan
        k3.markdown(tile("What happened next", fill,
                         f"next-session open/open {spct(nret, 2)} · realised {H}-session target {spct(y, 2)} · call "
                         f"{'—' if right is None else ('right' if right else 'wrong')}",
                         T["line"] if right is None else (T["ok"] if right else T["bad"])), unsafe_allow_html=True)

    st.markdown("### Latest signal")
    state = J("live/state.json")
    hist = C("live/history.csv", index=True)
    if state and hist is not None and len(hist):
        last = hist.iloc[-1]
        pend = state["engine"].get("pending") or {}
        sp = FZ.get("strategy", {})
        if state.get("system") == "v2" and V2P:      # live runs the v2 rules: gauge shows the ±z_cut levels
            sp = {"sell_z": -V2P["z_cut"], "buy_z": V2P["z_cut"]}
        g1, g2 = st.columns([1.3, 1])
        with g1:
            o = pend.get("order", {})
            st.markdown(tile(f"Decision at the close of {pend.get('decision_date', '—')} → executes at next open",
                             f"{last.get('signal', '—')} · {o.get('status', '—')}",
                             f"predicted {H}-session return {spct(last['predicted_return'], 2)} · z {num(last['signal_z'])}"
                             f" · trend {esc(last.get('trend'))}<br>{esc(o.get('reason', ''))}",
                             ACT.get(str(last.get("signal")), T["line"]), hero=False), unsafe_allow_html=True)
            st.dataframe(hist[["close", "predicted_return", "signal_z", "signal", "trend", "risk_status", "equity"]]
                         .sort_index(ascending=False), width="stretch", height=180)
            st.caption(f"Paper-simulation signal history since {state['live_start']} ({len(hist)} session(s)) — "
                       "very noisy; not evidence of skill.")
        with g2:
            gz = go.Figure(go.Indicator(
                mode="gauge+number", value=float(last["signal_z"]), number=dict(font=dict(family=T["mono"]), valueformat="+.2f"),
                title=dict(text="signal strength z", font=dict(color=T["muted"], size=12)),
                gauge=dict(axis=dict(range=[-3, 3], tickcolor=T["muted"]), bar=dict(color=T["ink"], thickness=0.25),
                           bgcolor=T["panel2"], borderwidth=0,
                           steps=[dict(range=[-3, sp.get("sell_z", -0.5)], color="rgba(248,113,113,0.35)"),
                                  dict(range=[sp.get("sell_z", -0.5), sp.get("buy_z", 1.0)], color=T["panel2"]),
                                  dict(range=[sp.get("buy_z", 1.0), 3], color="rgba(52,211,153,0.35)")])))
            style(gz, h=250)
            st.plotly_chart(gz, width="stretch", key="live_gauge")
    else:
        st.info("No live paper session processed yet.")

    st.markdown("### Executions")
    if d is not None and "close" in d:
        dd_ = d.loc[p0:p1]
        ef = go.Figure()
        ef.add_scatter(x=dd_.index, y=dd_["close"], name="close", line=dict(color=T["muted"], width=1.3))
        fl = dd_[dd_["fill_qty"].fillna(0) > 0]
        for side in ("BUY", "SELL"):
            s = fl[fl["fill_side"] == side]
            stop = s["risk_status"].astype(str).str.contains("STOP", na=False) if "risk_status" in s else False
            ef.add_scatter(x=s.index, y=s["fill_price"], mode="markers", name=f"{side} fill",
                           marker=dict(color=ACT["STOP"] if side == "SELL" and np.any(stop) else ACT[side], size=11,
                                       symbol="triangle-up" if side == "BUY" else "triangle-down",
                                       line=dict(color=T["bg"], width=1)))
        style(ef, h=300, title="Close with fills (fill price at the open after the decision)", legend=True)
        st.plotly_chart(ef, width="stretch", key="exec_px")

    st.markdown("### Decision log")
    lopts = [k for k in LEDGERS if k != "backtest_v2" or V2R]
    lmode = st.radio("Ledger", lopts, index=lopts.index(W.get("ledger", W["mode"])), format_func=LEDGER_NAME.get,
                     horizontal=True, key="led_mode")
    blocks, stt = ledger(lmode)
    if not blocks:
        st.info("Empty ledger.")
        return
    v = view_frame(blocks)
    f1, f2, f3 = st.columns(3)
    ag = f1.multiselect("Agent", sorted(v["agent"].unique()), key="led_ag")
    act = f2.text_input("Action contains", key="led_act")
    only_fills = f3.toggle("Only fills", key="led_fills")
    if ag:
        v = v[v["agent"].isin(ag)]
    if act:
        v = v[v["action"].str.contains(act, case=False, na=False)]
    if only_fills:
        v = v[v["quantity"].fillna(0) > 0]
    st.dataframe(v, hide_index=True, width="stretch", height=320)
    st.download_button("Download filtered log (CSV)", v.to_csv(index=False).encode("utf-8"),
                       file_name=f"{lmode}_decision_log.csv", mime="text/csv", key="led_dl")

    st.markdown("### Hash chain")
    ok = bool(stt["valid"].all())
    st.markdown(pill(ok, f"{lmode.upper()} · {'VALID' if ok else 'BROKEN'} · {len(blocks)} blocks") +
                f"<span class='q-kv'> head <b>{esc(blocks[-1]['hash'][:16])}…</b></span>", unsafe_allow_html=True)
    st.plotly_chart(chain_bar(stt, f"{lmode} ledger — one bar per block"), width="stretch", key="chain_bar")
    with st.expander("Tamper demo (in memory only — nothing is written)"):
        k = st.number_input("Block to modify", 0, len(blocks) - 1, value=min(5, len(blocks) - 1), key="tam_k")
        how = st.radio("Attacker", ["edits content only", "edits content and recomputes hashes forward"],
                       horizontal=True, key="tam_how")
        tb = copy.deepcopy(blocks)
        tb[k]["reason"] = (tb[k].get("reason") or "") + " [tampered]"
        if how.startswith("edits content and"):
            for i in range(k, len(tb)):
                if i > 0:
                    tb[i]["prev_hash"] = tb[i - 1]["hash"]
                tb[i]["hash"] = block_hash(tb[i])
        ts_ = chain_status(tb, load_public_key(cfg))
        first = int(ts_.loc[~ts_["valid"], "block"].min()) if (~ts_["valid"]).any() else None
        st.plotly_chart(chain_bar(ts_, "after tampering"), width="stretch", key="tam_bar")
        st.markdown(f"Broken from block **{first}** onward: {int((~ts_['valid']).sum())} invalid block(s). "
                    + ("The content hash no longer matches." if how == "edits content only" else
                       "Re-hashing keeps the links consistent, but the Ed25519 signatures no longer match the hashes "
                       "and the private key is not available to re-sign."))
    st.caption("The chain proves the records were not modified afterwards. It does not prove that the forecasts "
               "are accurate or that the strategy is profitable.")


def chain_bar(stt: pd.DataFrame, title: str):
    col = np.where(stt["valid"], T["ok"], T["bad"])
    f = go.Figure(go.Bar(x=stt["block"], y=[1] * len(stt), marker_color=col, marker_line_width=0,
                         customdata=np.stack([stt["agent"], stt["trading_date"], stt["hash"],
                                              stt["hash_ok"], stt["link_ok"], stt["sig_ok"]], axis=1),
                         hovertemplate="block %{x} · %{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}<br>"
                                       "hash %{customdata[3]} · link %{customdata[4]} · sig %{customdata[5]}<extra></extra>"))
    style(f, h=150, title=title)
    f.update_layout(bargap=0.05, hovermode="closest")
    f.update_yaxes(visible=False)
    return f


# -------------------------------------------------------------------------------------- E. Method
def view_method():
    badges(W)
    st.markdown("### Research timeline")
    sp = cfg["split"]
    state = J("live/state.json") or {}
    first = str(TARGETS.index.min().date())
    rows = [("Train (expanding)", first, sp["validation_start"], T["faint"])]
    for i, (a, b) in enumerate(sp["validation_folds"], 1):
        rows.append((f"Validation fold {i}", a, b, "#a78bfa"))
    rows.append(("Freeze", FZ.get("frozen_at_utc", "")[:10] or TEST["period"][1],
                 FZ.get("frozen_at_utc", "")[:10] or TEST["period"][1], T["warn"]))
    rows.append(("Final test (once)", TEST["period"][0], TEST["period"][1], T["accent"]))
    if V2F:
        rows.append(("v2 freeze → v2 test", V2F["frozen_at_utc"][:10], V2F["frozen_at_utc"][:10], T["warn"]))
    if state.get("live_start"):
        rows.append(("Live paper", state["live_start"], state.get("last_date", state["live_start"]), T["ok"]))
    g = go.Figure()
    for name, a, b, c in rows:
        a_, b_ = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=4)
        g.add_bar(y=[name], x=[(b_ - a_).total_seconds() * 1000], base=[a_], orientation="h", marker_color=c,
                  hovertemplate=f"{name}: {a} → {b}<extra></extra>", showlegend=False)
    style(g, h=300)
    g.update_xaxes(type="date")
    g.update_yaxes(autorange="reversed", tickfont=dict(family=T["sans"], color=T["ink"]))
    g.update_layout(hovermode="closest")
    st.plotly_chart(g, width="stretch", key="meth_tl")
    st.caption("Train window shown from the first labelled row; each validation fold is trained on everything "
               "before it (purged). The x-axis is compressed visually by the long train span — hover for dates.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Leakage controls")
        st.markdown(f"""
- Features at date *t* use data available at the close of *t*; SOX (US close) enters with a one-day lag.
- Targets: forward **open-to-open** log return; the label for *t* ends at the open of *t+1+h* (stored `y_h_end`).
- Training rows are eligible for a fold only if their label ends before the fold starts (purging).
- Scalers and learned transforms are fitted on the training partition only; Optuna tuning on validation folds only.
- Model, horizon, hyper-parameters, strategy and risk rules frozen in `config.yaml` **before** the test; the test
  was simulated once.
""")
        st.markdown("### Execution & cost model")
        st.markdown(f"""
- Decision at the close of *t* → order filled at the **open of t+1**; whole shares, long only, no leverage.
- Commission **{pct(COSTS['commission_per_side'], 3)}** per side · slippage **{pct(COSTS['slippage_per_side'], 2)}**
  per side · sell tax **{pct(COSTS['sell_tax'], 2)}** — identical for every strategy and benchmark.
- v2 (used now): max exposure 95%; trailing stop {pct(V2P.get('trailing_stop'), 0)} from the highest close since
  entry. v1: max exposure {pct(cfg['risk']['max_exposure'], 0)}; stop-loss {pct(cfg['risk']['stop_loss'], 0)};
  portfolio drawdown stop {pct(cfg['risk']['max_drawdown_stop'], 0)}. Risk-free rate for Sharpe {pct(RF)}.
""")
    with c2:
        st.markdown("### Glossary")
        st.markdown("""
- **z (signal strength)** — the ensemble forecast scaled by the size of its recent forecasts; compared to fixed buy/sell levels.
- **DA** — directional accuracy: share of sessions where the forecast sign equals the realised sign.
- **IC** — information coefficient: correlation between forecast and realised return.
- **Always-up baseline** — DA of predicting "up" every session (share of up outcomes).
- **DT protection** — downtrend filter: no new positions while price is below its 200-day average.
- **Stability score** — mean fold Sharpe − 0.5 × std of fold Sharpe (validation selection criterion).
- **Rebased** — every curve starts at the starting capital on the first day of the selected period.
""")
    st.markdown("### Leakage and freeze checks (recomputed now from stored files)")
    st.dataframe(leakage_audit(), hide_index=True, width="stretch")
    st.caption(f"Yahoo Finance daily snapshot up to {cfg['data']['snapshot_end']} · raw Samsung snapshot sha256 "
               f"prefix {FZ.get('raw_snapshot_sha256', '—')}.")


# ================================================================================== layout: rail + main
rail, main = st.columns([1, 6.2], gap="medium")
with rail:
    with st.container(key="rail"):
        section = st.radio("Section", SECTIONS, format_func=lambda s: f"{ICON[s]} {s}", key="nav",
                           label_visibility="collapsed")
        st.markdown(f"<div class='q-kv' style='margin-top:14px'>window<br><b>{esc(WIN_LABEL[win])}</b><br>"
                    f"{p0.date()} → {p1.date()}<br>{len(E)} sessions</div>", unsafe_allow_html=True)
with main:
    {"Briefing": view_briefing, "Strategies": view_strategies, "Models": view_models,
     "Decisions & ledger": view_decisions, "Method": view_method}[section]()
