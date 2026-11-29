"""Interactive shock dashboard: apply a shock to a savings circle and watch each structure recover."""
import dataclasses
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import store
from rosca import engine, metrics, params as params_mod
from rosca.contracts import PRESETS, SHOCK_KINDS, ShockEvent
from rosca.params import POPULATIONS, STRUCTURE_LABELS, STRUCTURES, SimParams

st.set_page_config(page_title="Wave Lab · Wavebreak", page_icon="🌊", layout="wide")

# Status quo is a neutral baseline; the three structures take validated categorical slots in fixed order.
COLORS = {"no_pool": "#8a8984", "rigid": "#eb6834", "variable_payout": "#2a78d6", "reserve_staking": "#1baf7a"}
SHOCK_COLS = ["kind", "start_week", "duration_weeks", "share_hit", "magnitude", "label"]
MEMBER_STEPS = [100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


VERSION = store.model_version()


@st.cache_resource
def _open_store() -> store.Store:
    return store.Store.open()


def get_store() -> store.Store:
    db = _open_store()
    if db.retry:  # Snowflake failed: use local for this run, try Snowflake again on the next one
        _open_store.clear()
    return db


def params_from(d: dict) -> SimParams:
    return SimParams(weeks=d["weeks"], **{k: getattr(params_mod, type(getattr(SimParams(), k)).__name__)(**v)
                                          for k, v in d.items() if k != "weeks"})


def run_batch(p: SimParams, structures: list, events: list, n_runs: int, seed: int):
    """Seeds [seed, seed + n_runs). Returns (long weekly df, summary df)."""
    n = p.population.cohort_size
    results = engine.run_many(p, structures, events, n_runs, seed)
    frames = []
    for r in results:
        w = r.weekly[["week", "members_in_payday_debt", "reserve", "active_members"]].copy()
        w["health"] = metrics.health_index(r.weekly, p.pool, n).to_numpy().astype("float32")
        w["structure"], w["seed"] = r.structure, r.seed
        frames.append(w)
    calm = engine.run_many(p, structures, [], n_runs, seed) if events else None
    return pd.concat(frames, ignore_index=True), metrics.summarize_many(results, p.pool, n, calm)


@st.cache_data(show_spinner="Running Monte Carlo…", max_entries=20)
def simulate(config_json: str, n_runs: int):
    """Load every stored run for this config, running and saving only the seeds still missing."""
    d, key, db = json.loads(config_json), store.config_key(config_json), get_store()
    have = db.total_runs(key, VERSION)
    if have < n_runs:
        events = [ShockEvent(*s) for s in d["shocks"]]
        long, summ = run_batch(params_from(d["params"]), d["structures"], events, n_runs - have, have)
        db.add(key, VERSION, config_json, have, n_runs - have, summ, long)
        everything.clear()
    return db.load(key, VERSION)


@st.cache_data(ttl=60, show_spinner=False)
def everything():
    return get_store().everything(VERSION)


def bands(long: pd.DataFrame, col: str) -> pd.DataFrame:
    """p10 / median / p90 per structure × week."""
    q = long.groupby(["structure", "week"])[col].quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = ["p10", "p50", "p90"]
    return q.reset_index()


def shade_shocks(fig, events, weeks):
    for i, e in enumerate(events):
        x1 = min(e.start_week + max(e.duration_weeks, 1), weeks - 1)
        fig.add_vrect(x0=e.start_week, x1=x1, fillcolor="#9aa0a6", opacity=0.13, line_width=0,
                      annotation_text=e.label or e.kind, annotation_position="top left" if i % 2 == 0 else "bottom left",
                      annotation_font_size=11, annotation_font_color="#5f6368")


def fan_chart(long, col, title, structures, events, weeks, recovery, yfmt=None):
    b = bands(long, col)
    fig = go.Figure()
    for s in structures:
        d = b[b.structure == s]
        if d.empty:
            continue
        c = COLORS[s]
        fig.add_trace(go.Scatter(x=np.r_[d.week, d.week[::-1]], y=np.r_[d.p90, d.p10[::-1]], fill="toself",
                                 fillcolor=rgba(c, 0.15), line=dict(width=0), hoverinfo="skip",
                                 legendgroup=s, showlegend=False))
        fig.add_trace(go.Scatter(x=d.week, y=d.p50, name=STRUCTURE_LABELS[s], legendgroup=s,
                                 line=dict(color=c, width=2),
                                 customdata=np.c_[d.p10, d.p90],
                                 hovertemplate="%{y:.2f} (p10 %{customdata[0]:.2f} – p90 %{customdata[1]:.2f})"))
        if s in recovery:
            fig.add_vline(x=recovery[s], line=dict(color=c, width=1.5, dash="dot"))
    shade_shocks(fig, events, weeks)
    fig.update_layout(title=dict(text=title, font_size=15), height=330, margin=dict(l=10, r=10, t=50, b=10),
                      hovermode="x unified", template="plotly_white",
                      legend=dict(orientation="h", y=-0.2, font_size=11), xaxis_title="Week")
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    return fig


def replay_chart(long, structures, events, weeks):
    """Median health path animated week by week (Play button + slider)."""
    b = bands(long, "health")
    paths = {s: b[b.structure == s] for s in structures}
    step = max(1, weeks // 52)  # keep ≤ ~52 frames

    def traces(k):
        return [go.Scatter(x=paths[s].week[: k + 1], y=paths[s].p50[: k + 1], name=STRUCTURE_LABELS[s],
                           line=dict(color=COLORS[s], width=2.5)) for s in structures]

    ks = list(range(0, weeks, step)) + ([weeks - 1] if (weeks - 1) % step else [])
    fig = go.Figure(data=traces(weeks - 1), frames=[go.Frame(data=traces(k), name=str(k)) for k in ks])
    shade_shocks(fig, events, weeks)
    fig.update_layout(
        title=dict(text="Replay: median health index, week by week", font_size=15), height=380,
        template="plotly_white", margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(range=[0, weeks - 1], title="Week"), yaxis=dict(range=[0, 1.02], title="Health (0–1)"),
        legend=dict(orientation="h", y=1.12, font_size=11),
        updatemenus=[dict(type="buttons", x=0, y=-0.18, xanchor="left", showactive=False, buttons=[
            dict(label="▶ Play", method="animate",
                 args=[None, dict(frame=dict(duration=120, redraw=False), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="❚❚ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(x=0.18, y=-0.12, len=0.82, currentvalue=dict(prefix="Week ", font=dict(color="#1f2a2e")),
                     font=dict(color="rgba(0,0,0,0)"), steps=[
            dict(label=str(k), method="animate",
                 args=[[str(k)], dict(frame=dict(duration=0, redraw=False), mode="immediate")]) for k in ks])],
    )
    return fig


def param_table(p: SimParams) -> pd.DataFrame:
    """Every field in rosca/params.py with its current value and the source comment from the file."""
    src = inspect.getsource(params_mod)
    group_of = {type(getattr(p, f.name)).__name__: f.name for f in dataclasses.fields(p) if f.name != "weeks"}
    rows, cls = [], None
    for line in src.splitlines():
        if m := re.match(r"class (\w+)", line):
            cls = m.group(1)
        elif cls and (m := re.match(r"\s+(\w+): [^=]+=[^#]*(?:#\s*(.*))?$", line)):
            name, note = m.group(1), (m.group(2) or "").strip()
            if cls == "SimParams":
                if name != "weeks":
                    continue
                val, group = p.weeks, "simulation"
            elif cls in group_of:
                group = group_of[cls]
                val = getattr(getattr(p, group), name)
            else:
                continue
            rows.append(dict(group=group, parameter=name, value=str(val), source=note or "—"))
    return pd.DataFrame(rows)


def events_from_editor(df: pd.DataFrame, weeks: int) -> list[ShockEvent]:
    out = []
    for r in df.to_dict("records"):
        if r.get("kind") not in SHOCK_KINDS or pd.isna(r.get("start_week")):
            continue
        num = lambda k, d: d if pd.isna(r.get(k)) else r[k]  # noqa: E731
        out.append(ShockEvent(r["kind"], int(np.clip(r["start_week"], 0, weeks - 1)),
                              int(max(num("duration_weeks", 1), 1)), float(np.clip(num("share_hit", 0.25), 0, 1)),
                              float(max(num("magnitude", 0.3), 0)), str(r.get("label") or "")))
    return out


def money(x: float) -> str:
    sign = "-" if x < 0 else ""  # leading "-" so st.metric deltas point the right way
    return f"{sign}${abs(x):,.0f}" if abs(x) < 1e6 else f"{sign}${abs(x) / 1e6:,.2f}M"

# ------------------------------------------------------------------ header
st.title("Wave Lab")
st.caption("by **Wavebreak** · savings circles that keep working families afloat")
st.markdown("Send a wave (a layoff, an hours cut, a surprise bill) at a savings circle and see whether the "
            "wavebreak keeps members out of **469% APR payday loans** (Utah average, 2025). "
            "Watch each structure recover, or fail.")

# ------------------------------------------------------------------ settings <-> widgets
base = SimParams()
DEFAULTS = dict(  # widget key: default. Keys let the randomizer and leaderboard set the sidebar.
    w_pop=list(POPULATIONS)[0], w_structs=list(STRUCTURES), w_cohort=base.population.cohort_size,
    w_contrib=int(base.pool.contribution_weekly), w_miss=base.pool.miss_policy, w_fund="pooled", w_beta=0.25,
    w_alpha=base.pool.reserve_frac, w_cap=int(base.pool.draw_cap), w_potadv=False,
    w_yld=base.pool.staking_yield_apr, w_stake=base.pool.stake_prob, w_seedliq=int(base.pool.seed_liquidity),
    w_weeks=52, w_runs=50, preset="Perfect storm")
SPACE = {  # design settings the randomizer explores: (low, high, step) or options
    "w_cohort": (6, 30, 1), "w_contrib": (10, 150, 5), "w_miss": ["demote", "expel"], "w_beta": (0.0, 0.5, 0.05),
    "w_alpha": (0.0, 0.5, 0.05), "w_cap": (250, 3000, 250), "w_potadv": [False, True], "w_yld": (0.0, 0.08, 0.005),
    "w_stake": (0.0, 1.0, 0.05), "w_seedliq": (0, 5000, 250)}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def fund_of(beta: float, alpha: float) -> str:
    return {(True, True): "both", (True, False): "personal", (False, True): "pooled"}.get((beta > 0, alpha > 0), "none")


def design_of(cfg: dict) -> dict:
    """Stored config -> sidebar widget values."""
    pop, pool = cfg["params"]["population"], cfg["params"]["pool"]
    d = dict(w_cohort=pop["cohort_size"], w_contrib=int(pool["contribution_weekly"]), w_miss=pool["miss_policy"],
             w_beta=pool["personal_share_frac"], w_alpha=pool["reserve_frac"], w_cap=int(pool["draw_cap"]),
             w_potadv=pool["pot_advance"], w_yld=pool["staking_yield_apr"], w_stake=pool["stake_prob"],
             w_seedliq=int(pool["seed_liquidity"]))
    return d | dict(w_fund=fund_of(d["w_beta"], d["w_alpha"]))


def pop_of(cfg: dict) -> str:
    return next((k for k, (_, _, o) in POPULATIONS.items()
                 if all(cfg["params"]["population"][f] == v for f, v in o.items())), "custom")


def preset_of(cfg: dict) -> str | None:
    return next((k for k, ev in PRESETS.items() if [list(dataclasses.astuple(e)) for e in ev] == cfg["shocks"]), None)


def vec(d: dict) -> np.ndarray:
    """Design settings scaled to 0–1 so distances between designs are comparable."""
    return np.array([float(d[k] == sp[1]) if isinstance(sp, list) else (d[k] - sp[0]) / (sp[1] - sp[0])
                     for k, sp in SPACE.items()])


def untried_design(tried: list[dict], rng: np.random.Generator, n_candidates: int = 500) -> dict:
    """Random design farthest from every design already tried (max of the min distance)."""
    def draw():
        d = {}
        for k, sp in SPACE.items():
            if isinstance(sp, list):
                d[k] = sp[rng.integers(len(sp))]
            else:
                lo, hi, step = sp
                x = lo + step * rng.integers(0, round((hi - lo) / step) + 1)
                d[k] = int(x) if isinstance(step, int) else round(float(x), 3)
        return d
    cands = [draw() for _ in range(n_candidates)]
    if not tried:
        best = cands[0]
    else:
        t = np.array([vec(d) for d in tried])
        best = max(cands, key=lambda c: np.linalg.norm(t - vec(c), axis=1).min())
    return best | dict(w_fund=fund_of(best["w_beta"], best["w_alpha"]))


def apply(values: dict) -> None:
    """Callback: set widgets before they render, then run."""
    st.session_state.update(values)
    st.session_state.autorun = True


def randomize() -> None:
    configs, _ = everything()
    tried = [design_of(c) for c in configs.values() if pop_of(c) == st.session_state.w_pop]
    apply(untried_design(tried, np.random.default_rng()))
    st.session_state.randomized = len(tried)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.button("🎲 Try an untested design", on_click=randomize, width="stretch",
              help="Picks random design settings as far as possible from every design anyone has already run "
                   "for this population, then runs it.")
    if "randomized" in st.session_state:
        st.caption(f"Picked the design farthest from {st.session_state.pop('randomized')} already tried.")
    st.header("Scenario")
    pop_key = st.selectbox("Worker population", list(POPULATIONS), format_func=lambda k: POPULATIONS[k][0], key="w_pop")
    st.caption(POPULATIONS[pop_key][1])
    structures = st.multiselect("Structures to compare", STRUCTURES, format_func=STRUCTURE_LABELS.get, key="w_structs")
    with st.expander("Cohort", expanded=True):
        cohort = st.slider("Members per circle", 6, 30, key="w_cohort")
        contrib = st.slider("Weekly contribution ($)", 10, 150, step=5, key="w_contrib")
        miss = st.radio("When a member misses payments", ["demote", "expel"], horizontal=True, key="w_miss",
                        help="demote: moved to the back of the payout order · expel: removed after repeated misses")
    with st.expander("Emergency fund", expanded=True):
        fund = st.radio("Type", ["pooled", "personal", "both", "none"], horizontal=True, key="w_fund",
                        help="pooled: shared reserve any member can borrow from, repaid interest-free (B and C only) · "
                             "personal: each member's own savings, withdrawable any time (A, B and C)")
        beta = st.slider("Personal share of each payment", 0.0, 0.5, step=0.05, format="%.2f", key="w_beta") \
            if fund in ("personal", "both") else 0.0
        alpha = st.slider("Pooled share of each payment", 0.0, 0.5, step=0.05, format="%.2f", key="w_alpha",
                          help="Applied after the personal share. Structure A has no pooled reserve.") \
            if fund in ("pooled", "both") else 0.0
        draw_cap = st.slider("Max pooled draw per member ($)", 250, 3000, step=250, key="w_cap",
                             help="Biggest emergency loan a member can have outstanding from the pooled reserve") \
            if fund in ("pooled", "both") else base.pool.draw_cap
        pot_adv = st.checkbox("Then advance from the payout pot (B, C)", key="w_potadv",
                              help="Last tier before payday loans: a member draws an advance on their own upcoming "
                                   "lump sum (deducted when they're paid), or borrows from the pot if already paid. "
                                   "Draw order: personal fund → pooled reserve → payout pot → payday loan.")
    with st.expander("Structure B/C"):
        yld = st.slider("Staking yield (APR)", 0.0, 0.08, step=0.005, format="%.3f", key="w_yld")
        stake_p = st.slider("Stake probability", 0.0, 1.0, step=0.05, key="w_stake",
                            help="Chance a member with no shortfall leaves their payout staked (C only)")
    with st.expander("Sponsor"):
        seed_liq = st.number_input("Seed liquidity per circle ($)", 0, 20_000, step=250, key="w_seedliq",
                                   help="Credit-union backstop available to each circle")
    with st.expander("Simulation"):
        weeks = st.select_slider("Horizon (weeks)", [52, 78, 104], key="w_weeks")
        n_runs = st.slider("Monte Carlo runs (at least)", 10, 500, step=10, key="w_runs",
                           help="Every run anyone has stored for these exact settings is included, so you may see more.")

params = dataclasses.replace(
    base, weeks=weeks,
    population=dataclasses.replace(base.population, cohort_size=cohort, **POPULATIONS[pop_key][2]),
    pool=dataclasses.replace(base.pool, contribution_weekly=float(contrib), reserve_frac=float(alpha),
                             personal_share_frac=float(beta), draw_cap=float(draw_cap), pot_advance=pot_adv,
                             staking_yield_apr=float(yld), stake_prob=float(stake_p), seed_liquidity=float(seed_liq),
                             miss_policy=miss))

# ------------------------------------------------------------------ shock builder
st.subheader("1 · Send a wave")
left, right = st.columns([3, 2], gap="large")
with left:
    preset = st.selectbox("Start from a preset", list(PRESETS), key="preset")
    preset_df = pd.DataFrame([dataclasses.asdict(e) for e in PRESETS[preset]], columns=SHOCK_COLS)
    edited = st.data_editor(
        preset_df, key=f"shocks_{preset}", num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "kind": st.column_config.SelectboxColumn("Kind", options=list(SHOCK_KINDS), required=True),
            "start_week": st.column_config.NumberColumn("Start week", min_value=0, max_value=103, step=1),
            "duration_weeks": st.column_config.NumberColumn("Weeks", min_value=1, max_value=52, step=1),
            "share_hit": st.column_config.NumberColumn("Share hit", min_value=0.0, max_value=1.0, step=0.05),
            "magnitude": st.column_config.NumberColumn("Magnitude", min_value=0.0, step=0.05),
            "label": st.column_config.TextColumn("Label"),
        })
with right:
    st.markdown("**What “magnitude” means**")
    doc = ShockEvent.__doc__.split("by kind:", 1)[1]
    st.markdown("\n".join(f"- **{k}** — {v.strip()}" for k, v in re.findall(r"(\w+)\s+—\s+(.+)", doc)))
    st.caption("Share hit = fraction of members affected. The same members and shocks hit every structure.")

events = events_from_editor(edited, weeks)
config_json = json.dumps(dict(params=dataclasses.asdict(params), structures=[s for s in STRUCTURES if s in structures],
                              shocks=[list(dataclasses.astuple(e)) for e in events]), sort_keys=True)
db = get_store()
b1, b2, b3 = st.columns([1, 1, 3], vertical_alignment="center")
run_clicked = b1.button("Run simulation", type="primary", key="run")
more_clicked = b2.button(f"Add {n_runs} more runs", key="more",
                         help="Runs new random seeds for the current results and merges them in.")
if run_clicked or st.session_state.pop("autorun", False) or "cfg" not in st.session_state:
    st.session_state.cfg = config_json
elif st.session_state.cfg != config_json:
    b3.caption("Settings changed — press **Run simulation** to update the results.")

run_cfg = json.loads(st.session_state.cfg)
run_structs, run_weeks = run_cfg["structures"], run_cfg["params"]["weeks"]
run_cohort = run_cfg["params"]["population"]["cohort_size"]
if not run_structs:
    st.info("Select at least one structure in the sidebar.")
    st.stop()
run_key = store.config_key(st.session_state.cfg)
stored = db.total_runs(run_key, VERSION)
target = max(n_runs, stored) + (n_runs if more_clicked else 0)
long, summary = simulate(st.session_state.cfg, target)
run_n = summary.seed.nunique()
run_events = [ShockEvent(*s) for s in run_cfg["shocks"]]
summary.attrs.update(cohort_size=run_cohort, weeks=run_weeks)  # economics() reads these
where = "shared Snowflake store" if db.backend == "snowflake" else "local store (not shared)"
b3.caption(f"**{run_n} runs** for these settings in the {where}.")
structs = [s for s in STRUCTURES if s in run_structs]

# ------------------------------------------------------------------ tabs
st.subheader("2 · Does the wavebreak hold?")
tab_shock, tab_econ, tab_lead, tab_assump, tab_sens = st.tabs(
    ["Shock & recovery", "Impact & economics", "Leaderboard", "Assumptions", "Sensitivity"])

g = summary.groupby("structure")
shock_start = min((e.start_week for e in run_events), default=None)
mttr_med = g.member_mttr_weeks.median()
pool_mttr_med = g.mttr_weeks.median()
recovery = {s: shock_start + mttr_med[s] for s in structs} if shock_start is not None else {}
fees_pm = g.payday_fees.mean() / run_cohort

with tab_shock:
    st.caption(f"{run_n} Monte Carlo runs per structure · bands show the middle 80% of runs (p10–p90), line is the median · "
               "grey bands mark shock windows · dotted lines mark each structure's median recovery week.")
    for s in structs:
        rec_rate = g.member_recovered.mean()[s]
        never = 1 - rec_rate
        st.markdown(f"<span style='color:{COLORS[s]};font-size:1.2em'>●</span> **{STRUCTURE_LABELS[s]}**",
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Members recover in (median)", "—" if shock_start is None else f"{mttr_med[s]:.0f} wks",
                  help="Weeks from the first shock until the share of members in payday debt or missing bills is "
                       "back within 5% of the same run without the shock, for 4 straight weeks. Comparable across "
                       "all structures.")
        c1.caption("no shock applied" if shock_start is None else
                   f"{never:.0%} never recovered" + ("" if s == "no_pool" else
                   f" · pool health recovers in {pool_mttr_med[s]:.0f} wks"))
        c2.metric("Survival rate", "n/a" if s == "no_pool" else f"{g.survived.mean()[s]:.0%}",
                  help="Share of runs with no collapse and frozen (unable to pay a payout or draw) in at most "
                       "10% of weeks.")
        base_fee = fees_pm.get("no_pool")
        c3.metric("Payday fees per member", money(fees_pm[s]),
                  delta=None if base_fee is None or s == "no_pool" else f"{money(fees_pm[s] - base_fee)} vs status quo",
                  delta_color="inverse", help=f"Mean payday-loan fees per member over {run_weeks} weeks.")
        c4.metric("Self-coverage rate", f"{g.self_coverage_rate.mean()[s]:.0%}",
                  help="Share of expense shocks covered without a payday loan or missed bill.")

    pool_structs = [s for s in structs if s != "no_pool"]
    charts = [("health", "Pool health index (0–1)", structs, ".0%"),
              ("members_in_payday_debt", "Members in payday debt", structs, None),
              ("reserve", "Pool reserve ($)", [s for s in pool_structs if s != "rigid"], "$,.0f"),
              ("active_members", "Active members", pool_structs, None)]
    for row in (charts[:2], charts[2:]):
        cols = st.columns(2)
        for col, (c, title, ss, fmt) in zip(cols, row):
            with col:
                if ss:
                    st.plotly_chart(fan_chart(long, c, title, ss, run_events, run_weeks, recovery, fmt),
                                    width="stretch")
    st.plotly_chart(replay_chart(long, structs, run_events, run_weeks), width="stretch")

with tab_econ:
    st.markdown("#### What this looks like at scale")
    members = st.select_slider("Members enrolled", MEMBER_STEPS, value=10_000, format_func=lambda v: f"{v:,}")
    econ = metrics.economics(summary, params.econ, members)
    choices = [s for s in structs if s != "no_pool" and s in econ.index]
    if not choices:
        st.info("Select at least one savings-circle structure to compare against the status quo.")
    else:
        pick = st.radio("Structure", choices, index=len(choices) - 1, format_func=STRUCTURE_LABELS.get, horizontal=True)
        e = econ.loc[pick]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Payday fees avoided / yr", money(e.payday_fees_avoided))
        k1.caption("Status-quo payday fees per member minus this structure's, × members.")
        k2.metric("Sponsor capital at risk (P95)", money(e.sponsor_capital_at_risk))
        k2.caption("95th-percentile peak seed liquidity drawn per circle × number of circles.")
        k3.metric("Float revenue / yr", money(e.float_revenue))
        k3.caption(f"Average pooled balance × {params.econ.tbill_yield:.0%} T-bill yield.")
        k4.metric("Net / yr", money(e.net))
        k4.caption(f"Float + fees (\\${params.econ.pepm_fee:.0f} PEPM) − opex (\\${params.econ.opex_per_member_month:.0f}/member/mo).")

        cols = ["payday_fees_avoided", "float_revenue", "net", "sponsor_capital_at_risk"]
        nice = {"payday_fees_avoided": "Fees avoided", "float_revenue": "Float revenue", "net": "Net",
                "sponsor_capital_at_risk": "Capital at risk (P95)"}
        fig = go.Figure()
        for s in choices:
            fig.add_trace(go.Bar(x=[nice[c] for c in cols], y=[econ.loc[s, c] for c in cols], name=STRUCTURE_LABELS[s],
                                 marker_color=COLORS[s], marker_line=dict(color="#ffffff", width=2),
                                 hovertemplate="%{x}: $%{y:,.0f}<extra>" + STRUCTURE_LABELS[s] + "</extra>"))
        fig.update_layout(barmode="group", template="plotly_white", height=380, margin=dict(l=10, r=10, t=40, b=10),
                          title=dict(text=f"Annual economics at {members:,} members", font_size=15),
                          yaxis_tickformat="$,.2s", legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        with st.expander("Full table"):
            st.dataframe(econ.rename(index=STRUCTURE_LABELS).style.format("${:,.0f}"), width="stretch")

LEAD_METRICS = {  # column: (label, higher_is_better)
    "fees_avoided": ("Payday fees avoided vs status quo", True), "survival": ("Pool survival rate", True),
    "recover_wks": ("Weeks for members to recover (median)", False), "self_cover": ("Shocks covered without payday", True)}


def leaderboard(configs: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """One row per stored design × structure (no status quo), scored against that design's own status-quo runs."""
    rows = []
    for key, d in runs.groupby("config_key"):
        cfg, g = configs[key], d.groupby("structure")
        base_fee = g.payday_fees.mean().get("no_pool", np.nan)
        dz = design_of(cfg)
        for s, x in g:
            if s == "no_pool":
                continue
            rows.append(dict(
                key=key, population=pop_of(cfg), shock=preset_of(cfg) or f"Custom ({len(cfg['shocks'])} events)",
                weeks=cfg["params"]["weeks"], structure=STRUCTURE_LABELS[s], runs=len(x),
                fees_avoided=1 - x.payday_fees.mean() / base_fee if base_fee > 0 else np.nan,
                survival=x.survived.mean(), recover_wks=x.member_mttr_weeks.median(),
                self_cover=x.self_coverage_rate.mean(),
                members=dz["w_cohort"], contribution=dz["w_contrib"], personal=dz["w_beta"], pooled=dz["w_alpha"],
                draw_cap=dz["w_cap"], pot_advance=dz["w_potadv"], stake_prob=dz["w_stake"], seed=dz["w_seedliq"],
                misses=dz["w_miss"]))
    return pd.DataFrame(rows)


def load_design(cfg: dict) -> None:
    v = design_of(cfg) | dict(w_pop=pop_of(cfg), w_weeks=cfg["params"]["weeks"], w_structs=cfg["structures"])
    if preset_of(cfg):
        v["preset"] = preset_of(cfg)
    apply(v)


with tab_lead:
    configs, runs = everything()
    if runs.empty:
        st.info("No stored results yet. Run a simulation or press 🎲 to start the leaderboard.")
    else:
        lb = leaderboard(configs, runs)
        n_total = len(runs[["config_key", "seed"]].drop_duplicates())
        st.markdown(f"**Best designs found so far.** {len(configs)} designs, {n_total:,} runs from everyone who "
                    "has used this lab. Each design is scored against the status quo run on the same seeds.")
        c1, c2, c3 = st.columns(3)
        pops = [p for p in POPULATIONS if p in set(lb.population)] or sorted(set(lb.population))
        f_pop = c1.selectbox("Population", pops, format_func=lambda k: POPULATIONS.get(k, (k,))[0], key="lb_pop")
        f_shock = c2.selectbox("Shock", sorted(set(lb.shock[lb.population == f_pop])), key="lb_shock")
        rank_by = c3.selectbox("Rank by", list(LEAD_METRICS), format_func=lambda k: LEAD_METRICS[k][0], key="lb_rank")
        view = (lb[(lb.population == f_pop) & (lb.shock == f_shock)]
                .sort_values(rank_by, ascending=not LEAD_METRICS[rank_by][1], na_position="last")
                .reset_index(drop=True))
        pick = st.dataframe(
            view.drop(columns=["key", "population", "shock"]), hide_index=True, width="stretch",
            on_select="rerun", selection_mode="single-row", key="lb_table",
            column_config={
                "fees_avoided": st.column_config.NumberColumn("Fees avoided", format="percent"),
                "survival": st.column_config.NumberColumn("Survival", format="percent"),
                "recover_wks": st.column_config.NumberColumn("Recover (wks)", format="%.0f"),
                "self_cover": st.column_config.NumberColumn("Self-covered", format="percent"),
                "personal": st.column_config.NumberColumn("Personal %", format="percent"),
                "pooled": st.column_config.NumberColumn("Pooled %", format="percent"),
                "contribution": st.column_config.NumberColumn("$/wk", format="$%d"),
                "draw_cap": st.column_config.NumberColumn("Draw cap", format="$%d"),
                "seed": st.column_config.NumberColumn("Seed $", format="$%d"),
                "stake_prob": st.column_config.NumberColumn("Stake prob", format="percent")})
        sel = pick.selection.rows
        if sel:
            row = view.iloc[sel[0]]
            st.button(f"Load this design ({row.structure}) into the lab", on_click=load_design,
                      args=(configs[row.key],), type="primary", key="lb_load")
        else:
            st.caption("Select a row to load that design into the sidebar and rerun it.")

with tab_assump:
    st.markdown("Every parameter in use, with the source note from `rosca/params.py`. "
                "Full citations are in `docs/parameters.md`. **ASSUMPTION** marks values still to be calibrated.")
    st.dataframe(param_table(params), hide_index=True, width="stretch",
                 column_config={"source": st.column_config.TextColumn("source", width="large")})

SENS_OUTCOMES = {  # column: (label, format, higher_is_better)
    "fee_reduction": ("Payday fees avoided vs status quo", ".0%", True),
    "survival": ("Pool survival rate", ".0%", True),
    "member_mttr": ("Weeks for members to recover", ".0f", False),
    "member_recovered": ("Share of runs where members recover", ".0%", True),
    "pool_mttr": ("Weeks for pool health to recover", ".0f", False),
}
FACTOR_LABELS = {
    "contribution_weekly": "Weekly contribution", "cohort_size": "Members per circle",
    "personal_share_frac": "Personal fund share", "reserve_frac": "Pooled reserve share",
    "pot_advance": "Payout-pot advances on", "draw_cap": "Max pooled draw", "seed_liquidity": "Sponsor seed money",
    "payout_floor": "B: minimum payout", "stake_prob": "C: staking probability",
    "expense_rate_per_year": "Expense shocks per year", "job_loss_rate_per_year": "Job-loss rate",
    "buffer_median": "Members' starting savings", "margin_mean": "Members' monthly surplus",
    "payday_propensity": "Tendency to use payday loans",
}

with tab_sens:
    res = Path(__file__).parent / "results"
    if not (res / "sensitivity.parquet").exists():
        st.info("Run `python3 -m experiments.sensitivity` to generate the factor analysis.")
    else:
        raw, eff = pd.read_parquet(res / "sensitivity.parquet"), pd.read_parquet(res / "sensitivity_effects.parquet")
        n_samp = raw["sample"].nunique()
        horizon = int(raw["weeks"].iloc[0]) if "weeks" in raw else 52
        st.markdown(f"**What drives shock resistance and recovery?** {n_samp} randomly sampled scenarios "
                    "(Latin hypercube over every factor below, timing-mismatch population, plant-layoff shock), each "
                    f"run for {horizon} weeks on the same seeds for every structure, with and without the shock.")
        c1, c2 = st.columns(2)
        outcome = c1.selectbox("Outcome", list(SENS_OUTCOMES), format_func=lambda k: SENS_OUTCOMES[k][0])
        sens_struct = c2.selectbox("Structure", [s for s in STRUCTURES if s != "no_pool"],
                                   index=2, format_func=STRUCTURE_LABELS.get)
        label, fmt, up = SENS_OUTCOMES[outcome]
        e = eff[(eff.structure == sens_struct) & (eff.outcome == outcome)].dropna(subset=["rho"])
        e = e.assign(good=e.rho * (1 if up else -1)).sort_values("rho", key=abs)
        fig = go.Figure(go.Bar(
            x=e.good, y=[FACTOR_LABELS.get(f, f) for f in e.factor], orientation="h",
            marker_color=["#1baf7a" if v > 0 else "#d6452a" for v in e.good],
            marker_pattern_shape=["" if g == "design" else "/" for g in e.group],
            hovertemplate="%{y}: rank correlation %{customdata:.2f}<extra></extra>", customdata=e.rho))
        fig.update_layout(height=60 + 28 * len(e), margin=dict(l=10, r=10, t=40, b=30),
                          title=f"Effect on: {label}", xaxis=dict(range=[-1, 1], title="← hurts · helps →"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Bar length = Spearman rank correlation between the factor and the outcome across scenarios "
                   "(green helps, red hurts). Solid bars are design choices a sponsor controls; hatched bars are "
                   "the environment (members' finances and shocks).")

        factor = st.selectbox("Look closer at one factor", list(e.factor[::-1]), format_func=lambda f: FACTOR_LABELS.get(f, f))
        fig2 = go.Figure()
        for s in [s for s in STRUCTURES if s != "no_pool"]:
            d = raw[raw.structure == s]
            fig2.add_trace(go.Scatter(x=d[factor].astype(float), y=d[outcome], mode="markers", name=STRUCTURE_LABELS[s],
                                      marker=dict(color=COLORS[s], size=5, opacity=0.35), legendgroup=s, showlegend=False))
            bins = pd.qcut(d[factor].astype(float).rank(method="first"), 8, labels=False)
            m = d.groupby(bins).agg(x=(factor, lambda v: v.astype(float).median()), y=(outcome, "median"))
            fig2.add_trace(go.Scatter(x=m.x, y=m.y, mode="lines+markers", name=STRUCTURE_LABELS[s], legendgroup=s,
                                      line=dict(color=COLORS[s], width=3)))
        fig2.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=40), xaxis_title=FACTOR_LABELS.get(factor, factor),
                           yaxis=dict(title=label, tickformat=fmt if "%" in fmt else None),
                           legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig2, width="stretch")
        st.caption("Dots are individual scenarios; lines are the median within eight equal-size bins of the factor.")
