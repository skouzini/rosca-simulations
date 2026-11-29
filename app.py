"""Wave Lab: build a savings-circle design (a wavebreak), send a wave at it, compare with payday loans alone."""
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
from experiments.fill_leaderboard import WAVES
from rosca import engine, metrics, params as params_mod
from rosca.contracts import PRESETS, SHOCK_KINDS, ShockEvent
from rosca.params import POPULATIONS, STRUCTURE_LABELS, STRUCTURES, SimParams

st.set_page_config(page_title="Wave Lab · Wavebreak", page_icon="🌊", layout="wide")

# Status quo is a neutral baseline; the three structures take validated categorical slots in fixed order.
COLORS = {"no_pool": "#8a8984", "rigid": "#eb6834", "variable_payout": "#2a78d6", "reserve_staking": "#1baf7a"}
# Results compare one design against payday-only: neutral grey baseline vs the brand teal.
NAMES = {"no_pool": "Payday loans only", "rigid": "Your wavebreak", "wavebreak": "Your wavebreak"}
TONES = {"no_pool": "#8a8984", "rigid": "#1a7f64", "wavebreak": "#1a7f64"}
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


@st.cache_data(show_spinner="Running Monte Carlo…", max_entries=20)
def simulate(config_json: str, n_runs: int):
    """Load every stored run for this config, running and saving only the seeds still missing."""
    db = get_store()
    if store.ensure_runs(db, config_json, n_runs):
        everything.clear()
    return db.load(store.config_key(config_json), VERSION)


@st.cache_data(ttl=60, show_spinner=False)
def everything():
    return get_store().everything(VERSION)


SMOOTH_WEEKS = 4  # two biweekly pay cycles: cancels the borrow-before-payday, repay-on-payday rhythm


def bands(long: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per structure × week: average and p10/p90 across runs of each run's trailing 4-week average."""
    x = long.sort_values("week").groupby(["structure", "seed"])[col].transform(
        lambda v: v.rolling(SMOOTH_WEEKS, min_periods=1).mean())
    g = long.assign(x=x).groupby(["structure", "week"]).x
    return pd.DataFrame({"p10": g.quantile(0.1), "avg": g.mean(), "p90": g.quantile(0.9)}).reset_index()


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
        c = TONES[s]
        fig.add_trace(go.Scatter(x=np.r_[d.week, d.week[::-1]], y=np.r_[d.p90, d.p10[::-1]], fill="toself",
                                 fillcolor=rgba(c, 0.15), line=dict(width=0), hoverinfo="skip",
                                 legendgroup=s, showlegend=False))
        fig.add_trace(go.Scatter(x=d.week, y=d.avg, name=NAMES[s], legendgroup=s,
                                 line=dict(color=c, width=2),
                                 customdata=np.c_[d.p10, d.p90],
                                 hovertemplate="avg %{y:.2f} (middle 80%: %{customdata[0]:.2f}–%{customdata[1]:.2f})"))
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
        return [go.Scatter(x=paths[s].week[: k + 1], y=paths[s].avg[: k + 1], name=NAMES[s],
                           line=dict(color=TONES[s], width=2.5)) for s in structures]

    ks = list(range(0, weeks, step)) + ([weeks - 1] if (weeks - 1) % step else [])
    fig = go.Figure(data=traces(weeks - 1), frames=[go.Frame(data=traces(k), name=str(k)) for k in ks])
    shade_shocks(fig, events, weeks)
    fig.update_layout(
        title=dict(text="Replay: average financial health, week by week", font_size=15), height=380,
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


def md_money(x: float) -> str:
    return money(x).replace("$", "\\$")  # markdown reads a pair of $ as LaTeX


def money(x: float) -> str:
    sign = "-" if x < 0 else ""  # leading "-" so st.metric deltas point the right way
    return f"{sign}${abs(x):,.0f}" if abs(x) < 1e6 else f"{sign}${abs(x) / 1e6:,.2f}M"

# ------------------------------------------------------------------ header
st.title("🌊 Wave Lab")
st.markdown("**by Wavebreak.** Build a savings circle, send a wave at it (a layoff, an hours cut, a surprise "
            "bill), and see whether your wavebreak keeps members out of **469% APR payday loans** "
            "(Utah average, 2025).")
st.caption("① Build your wavebreak in the sidebar  ·  ② pick a wave below  ·  ③ press **Run** and compare it "
           "with payday loans alone.")

# ------------------------------------------------------------------ settings <-> widgets
base = SimParams()
DEFAULTS = dict(  # widget key: default. Keys let templates, the randomizer and the leaderboard set the sidebar.
    w_pop=list(POPULATIONS)[0], w_cohort=base.population.cohort_size, w_contrib=int(base.pool.contribution_weekly),
    w_miss=base.pool.miss_policy, w_personal=False, w_beta=0.25, w_reserve=True, w_alpha=base.pool.reserve_frac,
    w_cap=int(base.pool.draw_cap), w_variable=True, w_floor=base.pool.payout_floor, w_staking=False,
    w_stake=base.pool.stake_prob, w_yld=base.pool.staking_yield_apr, w_potadv=False,
    w_seedliq=int(base.pool.seed_liquidity), w_weeks=52, w_runs=50, preset="Plant layoff")
TEMPLATES = {  # label: (what it is, switches it sets)
    "Classic circle": ("The traditional savings circle: fixed payments, fixed payouts, no shared reserve.",
                dict(w_reserve=False, w_variable=False, w_staking=False, w_potadv=False)),
    "Flexible payouts": ("A shared reserve for emergencies; payouts shrink a little when the reserve runs low.",
                 dict(w_reserve=True, w_variable=True, w_staking=False, w_potadv=False)),
    "Staking reserve": ("A shared reserve, and members can leave their payout in the pool to earn interest.",
                dict(w_reserve=True, w_variable=False, w_staking=True, w_potadv=False)),
}
SPACE = {  # design settings the randomizer explores: (low, high, step) or options
    "w_cohort": (6, 30, 1), "w_contrib": (10, 150, 5), "w_miss": ["demote", "expel"],
    "w_personal": [False, True], "w_beta": (0.05, 0.5, 0.05), "w_reserve": [False, True],
    "w_alpha": (0.05, 0.5, 0.05), "w_cap": (250, 3000, 250), "w_variable": [False, True],
    "w_floor": (0.5, 0.95, 0.05), "w_staking": [False, True], "w_stake": (0.05, 1.0, 0.05),
    "w_yld": (0.0, 0.08, 0.005), "w_potadv": [False, True], "w_seedliq": (0, 5000, 250)}
MISS_LABELS = {"demote": "Move them to the back of the line", "expel": "Remove them after 2 misses"}
for k, v in DEFAULTS.items():  # re-save each run so sliders hidden behind a switch keep their value
    st.session_state[k] = st.session_state.get(k, v)


def design_of(cfg: dict) -> dict:
    """Stored config -> sidebar widget values (features that are off keep their default sliders)."""
    pop, pool = cfg["params"]["population"], cfg["params"]["pool"]
    on = "wavebreak" in cfg["structures"]
    beta, floor, stake = pool["personal_share_frac"], pool["payout_floor"], pool["stake_prob"]
    return dict(
        w_cohort=pop["cohort_size"], w_contrib=int(pool["contribution_weekly"]), w_miss=pool["miss_policy"],
        w_personal=beta > 0, w_beta=beta or DEFAULTS["w_beta"], w_reserve=on,
        w_alpha=pool["reserve_frac"] if on else DEFAULTS["w_alpha"], w_cap=int(pool["draw_cap"]),
        w_variable=on and floor < 1, w_floor=floor if floor < 1 else DEFAULTS["w_floor"],
        w_staking=on and stake > 0, w_stake=stake or DEFAULTS["w_stake"], w_yld=pool["staking_yield_apr"],
        w_potadv=pool["pot_advance"], w_seedliq=int(pool["seed_liquidity"]))


def features_of(d: dict) -> str:
    f = [n for n, k in [("Personal savings", "w_personal"), ("Shared reserve", "w_reserve")] if d[k]]
    if d["w_reserve"]:
        f += [n for n, k in [("Flexible payouts", "w_variable"), ("Staking", "w_staking"),
                             ("Payout advances", "w_potadv")] if d[k]]
    return " · ".join(f) or "Classic circle"


pop_of = store.pop_of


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
        return cands[0]
    t = np.array([vec(d) for d in tried])
    return max(cands, key=lambda c: np.linalg.norm(t - vec(c), axis=1).min())


def apply(values: dict) -> None:
    """Callback: set widgets before they render, then run."""
    st.session_state.update(values)
    st.session_state.autorun = True


def randomize() -> None:
    configs, _ = everything()
    tried = [design_of(c) for c in configs.values() if pop_of(c) == st.session_state.w_pop]
    apply(untried_design(tried, np.random.default_rng()))
    st.session_state.randomized = len(tried)


def describe(e: ShockEvent) -> str:
    """One wave event in plain words."""
    who = f"{e.share_hit:.0%} of members"
    return {
        "job_loss": f"{who} lose their job for {e.duration_weeks} weeks, starting week {e.start_week}",
        "hours_cut": f"{who} lose {e.magnitude:.0%} of their hours for {e.duration_weeks} weeks, from week {e.start_week}",
        "expense_spike": f"{who} get a ${e.magnitude:,.0f} surprise bill in week {e.start_week}",
        "member_exit": f"{who} quit the circle in week {e.start_week}",
        "reserve_loss": f"the circle loses {e.magnitude:.0%} of its reserve in week {e.start_week}",
    }.get(e.kind, e.kind)


# ------------------------------------------------------------------ sidebar: build your wavebreak
with st.sidebar:
    st.header("Build your wavebreak")
    st.caption("Start from a template, then switch features on and off.")
    for name, (desc, vals) in TEMPLATES.items():
        st.button(name, on_click=apply, args=(vals,), width="stretch", help=desc, key=f"tpl_{name}")
    st.button("🎲 Surprise me: try an untested design", on_click=randomize, width="stretch", key="dice",
              help="Picks settings as different as possible from every design anyone has already run, then runs it.")
    if "randomized" in st.session_state:
        st.caption(f"Picked the design farthest from the {st.session_state.pop('randomized')} already tried.")

    st.subheader("The circle")
    cohort = st.slider("Members", 6, 30, key="w_cohort")
    contrib = st.slider("Each member pays per week ($)", 10, 150, step=5, key="w_contrib")
    miss = st.radio("If someone misses a payment", list(MISS_LABELS), format_func=MISS_LABELS.get, key="w_miss")

    st.subheader("Safety features")
    personal = st.toggle("Personal emergency savings", key="w_personal",
                         help="Part of each payment goes into the member's own savings, which they can use any time.")
    beta = st.slider("Share of each payment saved", 0.05, 0.5, step=0.05, format="%.2f", key="w_beta") \
        if personal else 0.0
    reserve = st.toggle("Shared reserve", key="w_reserve",
                        help="Part of each payment builds a shared fund members can borrow from interest-free "
                             "in an emergency, repaid over 8 weeks.")
    if reserve:
        alpha = st.slider("Share of each payment to the reserve", 0.05, 0.5, step=0.05, format="%.2f", key="w_alpha")
        draw_cap = st.slider("Most one member can borrow ($)", 250, 3000, step=250, key="w_cap")
    else:
        alpha, draw_cap = 0.0, base.pool.draw_cap
        st.caption("Turn on the shared reserve to unlock flexible payouts, staking and payout advances.")
    variable = st.toggle("Flexible payouts", key="w_variable", disabled=not reserve,
                         help="When the reserve runs low, payouts shrink a little; members get the difference back "
                              "at the end of the cycle.")
    floor = st.slider("Smallest payout, when the reserve is empty", 0.5, 0.95, step=0.05, format="%.2f",
                      key="w_floor") if reserve and variable else 1.0
    staking = st.toggle("Staking", key="w_staking", disabled=not reserve,
                        help="Members who don't need their payout can leave it in the pool to earn interest. "
                             "It strengthens the reserve.")
    if reserve and staking:
        stake_p = st.slider("Share of members who stake", 0.05, 1.0, step=0.05, format="%.2f", key="w_stake")
        yld = st.slider("Interest paid on stakes (APR)", 0.0, 0.08, step=0.005, format="%.3f", key="w_yld")
    else:
        stake_p, yld = 0.0, base.pool.staking_yield_apr
    pot_adv = st.toggle("Payout advances", key="w_potadv", disabled=not reserve,
                        help="If the reserve can't cover an emergency, a member can take an advance on their own "
                             "upcoming payout.") and reserve
    seed_liq = st.number_input("Sponsor backstop per circle ($)", 0, 20_000, step=250, key="w_seedliq",
                               help="Money a credit union puts in to cover the circle if it runs short.")
    pot = cohort * contrib * base.pool.round_weeks * (1 - beta) * (1 - alpha)
    st.info(f"Every {base.pool.round_weeks} weeks one member gets **${pot:,.0f}**. "
            f"Everyone has had a turn after {cohort * base.pool.round_weeks} weeks.")

    with st.expander("Simulation settings"):
        pop_key = st.selectbox("Who joins", list(POPULATIONS), format_func=lambda k: POPULATIONS[k][0], key="w_pop")
        st.caption(POPULATIONS[pop_key][1])
        weeks = st.select_slider("Weeks to simulate", [52, 78, 104], key="w_weeks")
        n_runs = st.slider("Simulated circles (at least)", 10, 500, step=10, key="w_runs",
                           help="Each run is one circle living through the wave with different luck. Runs anyone has "
                                "already stored for these exact settings are included, so you may see more.")



# ------------------------------------------------------------------ the wave
st.subheader("Pick a wave")
preset = st.radio("Wave", list(PRESETS), key="preset", horizontal=True, label_visibility="collapsed")
preset_df = pd.DataFrame([dataclasses.asdict(e) for e in PRESETS[preset]], columns=SHOCK_COLS)
with st.expander("Customize the wave"):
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
    doc = ShockEvent.__doc__.split("by kind:", 1)[1]
    st.caption("**Magnitude** by kind: " + " · ".join(f"**{k}**: {v.strip()}"
                                                      for k, v in re.findall(r"(\w+)\s+—\s+(.+)", doc))
               + ". **Share hit** = fraction of members affected.")
events = events_from_editor(edited, weeks)
if events:
    st.markdown("\n".join(f"- {describe(e)[0].upper() + describe(e)[1:]}." for e in events))
else:
    st.markdown("- No wave: a normal year, with everyday surprise bills and job losses only.")
st.caption("Everyday surprise bills and job losses also happen in every run. The same people get hit "
           "with or without the wavebreak, so the comparison is fair.")

config_json = store.config_json({k: st.session_state[k] for k in DEFAULTS if k.startswith("w_")}, events)
params = store.params_from(json.loads(config_json)["params"])
db = get_store()
b1, b2, b3 = st.columns([1, 1, 3], vertical_alignment="center")
run_clicked = b1.button("▶ Run", type="primary", key="run", width="stretch")
more_clicked = b2.button(f"+{n_runs} more runs", key="more", width="stretch",
                         help="Simulates more circles with new luck and merges them in, for steadier numbers.")
if run_clicked or st.session_state.pop("autorun", False) or "cfg" not in st.session_state:
    st.session_state.cfg = config_json
stale = st.session_state.cfg != config_json

run_cfg = json.loads(st.session_state.cfg)
run_structs, run_weeks = run_cfg["structures"], run_cfg["params"]["weeks"]
run_cohort = run_cfg["params"]["population"]["cohort_size"]
run_design = run_structs[1]
run_key = store.config_key(st.session_state.cfg)
stored = db.total_runs(run_key, VERSION)
target = max(n_runs, stored) + (n_runs if more_clicked else 0)
long, summary = simulate(st.session_state.cfg, target)
run_n = summary.seed.nunique()
run_events = [ShockEvent(*s) for s in run_cfg["shocks"]]
summary.attrs.update(cohort_size=run_cohort, weeks=run_weeks)  # economics() reads these
where = "shared Snowflake store" if db.backend == "snowflake" else "local store (not shared)"
b3.caption(("⚠️ You changed settings: press **Run** to update.  \n" if stale else "")
           + f"{run_n} simulated circles · saved in the {where}.")
structs = ["no_pool", run_design]

# ------------------------------------------------------------------ results
st.subheader("Does the wavebreak hold?")
tab_shock, tab_econ, tab_lead, tab_assump, tab_sens = st.tabs(
    ["Results", "Business case", "Leaderboard", "Assumptions", "Factor study"])

g = summary.groupby("structure")
shock_start = min((e.start_week for e in run_events), default=None)
mttr_med = g.member_mttr_weeks.median()
recovery = {s: shock_start + mttr_med[s] for s in structs} if shock_start is not None else {}
fees_pm = g.payday_fees.mean() / run_cohort

with tab_shock:
    fee_d, fee_b = fees_pm[run_design], fees_pm["no_pool"]
    cut = 1 - fee_d / fee_b if fee_b > 0 else 0.0
    surv = g.survived.mean()[run_design]
    faster = mttr_med["no_pool"] - mttr_med[run_design] if shock_start is not None else np.nan
    lines = [f"Members paid **{cut:.0%} {'less' if cut >= 0 else 'more'}** in payday-loan fees "
             f"({money(abs(fee_b - fee_d))} per member)"]
    if not np.isnan(faster):
        lines.append(f"recovered **{abs(faster):.0f} weeks {'sooner' if faster >= 0 else 'later'}**"
                     if abs(faster) >= 1 else "recovered at about the same pace")
    verdict = " and ".join(lines) + f". The circle survived **{surv:.0%}** of simulated runs."
    nv = store.score(summary, run_cfg).loc[run_design]
    good = bool(nv.safe) and nv.net_value_pm > 0
    (st.success if good else st.warning)(
        ("🌊 The wavebreak held. " if good else "⚠️ The wavebreak struggled. ") + verdict
        + ("" if nv.safe else f" That's below the {nv.bar:.0%} safety bar: try a bigger shared "
                              "reserve, a higher weekly payment, or a sponsor backstop."))

    n1, n2 = st.columns([1, 3], vertical_alignment="center")
    n1.metric("Net value per member / year", money(nv.net_value_pm) if nv.safe else "Not safe",
              help="The overall score. Payday fees avoided minus sponsor backstop money not recovered by the end, "
                   f"per member per year. Only counted if the circle survives at least {nv.bar:.0%} of runs "
                   "(90% for the target group, 85% for the stress test).")
    n2.markdown(f"**{md_money(nv.fees_avoided_pm)}** payday fees avoided − **{md_money(nv.sponsor_loss_pm)}** sponsor "
                "backstop not recovered" + (f" = **{md_money(nv.net_value_pm)}** of value per member each year."
                                            if nv.safe else f", but the circle survives only {nv.survival:.0%} "
                                                            f"of runs (bar: {nv.bar:.0%})."))
    n2.caption("Backstop still on loan at the end is counted as lost, so this errs on the low side.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Payday fees per member", money(fee_d), delta=f"{money(fee_d - fee_b)} vs payday only",
              delta_color="inverse", help=f"Average payday-loan fees per member over {run_weeks} weeks. "
                                          f"Payday only: {money(fee_b)}.")
    c2.metric("Back on their feet in", "—" if shock_start is None else f"{mttr_med[run_design]:.0f} wks",
              delta=None if np.isnan(faster) else f"{int(round(-faster)):+d} wks vs payday only", delta_color="inverse",
              help="Median weeks from the wave until members' payday debt and missed bills are back to normal.")
    c3.metric("Circle survival", f"{surv:.0%}",
              help="Share of runs where the circle never collapsed and could pay out on time in 90%+ of weeks.")
    cov_d, cov_b = g.self_coverage_rate.mean()[run_design], g.self_coverage_rate.mean()["no_pool"]
    c4.metric("Emergencies covered without payday", f"{cov_d:.0%}", delta=f"{(cov_d - cov_b) * 100:+.0f} pts",
              help="Share of surprise expenses members covered without a payday loan or a missed bill.")

    st.caption(f"Based on {run_n} simulated circles, each smoothed to a 4-week average so the every-other-week "
               "payday rhythm doesn't hide the trend. Lines show the average circle; shaded bands show the middle 80% "
               "of circles. Grey areas mark the wave; dotted lines mark when members are back on their feet.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(fan_chart(long, "members_in_payday_debt", "Members stuck in payday debt", structs,
                                  run_events, run_weeks, recovery), width="stretch")
    with right:
        st.plotly_chart(fan_chart(long, "health", "Financial health (1 = fine, 0 = in crisis)", structs,
                                  run_events, run_weeks, recovery, ".0%"), width="stretch")
    with st.expander("More charts: reserve, membership, week-by-week replay"):
        left, right = st.columns(2)
        with left:
            if run_design == "wavebreak":
                st.plotly_chart(fan_chart(long, "reserve", "Shared reserve ($)", [run_design], run_events,
                                          run_weeks, recovery, "$,.0f"), width="stretch")
            else:
                st.info("No shared reserve in this design.")
        with right:
            st.plotly_chart(fan_chart(long, "active_members", "Members still in the circle", [run_design],
                                      run_events, run_weeks, recovery), width="stretch")
        st.plotly_chart(replay_chart(long, structs, run_events, run_weeks), width="stretch")

with tab_econ:
    st.markdown("#### What this looks like at scale")
    members = st.select_slider("Members enrolled", MEMBER_STEPS, value=10_000, format_func=lambda v: f"{v:,}")
    e = metrics.economics(summary, params.econ, members).loc[run_design]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Payday fees avoided / yr", money(e.payday_fees_avoided))
    k1.caption("Money that stays in members' pockets instead of going to payday lenders.")
    k2.metric("Sponsor capital at risk (P95)", money(e.sponsor_capital_at_risk))
    k2.caption("Backstop money drawn in a bad (95th-percentile) year, across all circles.")
    k3.metric("Float revenue / yr", money(e.float_revenue))
    k3.caption(f"Average pooled balance × {params.econ.tbill_yield:.0%} T-bill yield.")
    k4.metric("Net / yr", money(e.net))
    k4.caption(f"Float + fees (\\${params.econ.pepm_fee:.0f} per employee per month) − operating cost "
               f"(\\${params.econ.opex_per_member_month:.0f}/member/month).")
    nice = {"payday_fees_avoided": "Fees avoided", "float_revenue": "Float revenue", "net": "Net",
            "sponsor_capital_at_risk": "Capital at risk (P95)"}
    fig = go.Figure(go.Bar(x=list(nice.values()), y=[e[c] for c in nice], marker_color=TONES[run_design],
                           hovertemplate="%{x}: $%{y:,.0f}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=40, b=10),
                      title=dict(text=f"Annual economics at {members:,} members", font_size=15),
                      yaxis_tickformat="$,.2s")
    st.plotly_chart(fig, width="stretch")

LEAD_METRICS = {  # column: (label, higher_is_better)
    "net_value": ("Net value per member / yr", True), "fees_avoided": ("Payday fees avoided", True),
    "survival": ("Circle survival", True), "recover_wks": ("Weeks to get back on their feet", False),
    "self_cover": ("Emergencies covered", True)}


def leaderboard(configs: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """One row per stored design × condition, scored against the payday-only runs on the same seeds."""
    rows = []
    for key, d in runs.groupby("config_key"):
        cfg, g = configs[key], d.groupby("structure")
        base_fee = g.payday_fees.mean().get("no_pool", np.nan)
        nv = store.score(d, cfg)
        dz = design_of(cfg)
        for s, x in g:
            if s == "no_pool":
                continue
            rows.append(dict(
                key=key, design=json.dumps(dz | dict(weeks=cfg["params"]["weeks"]), sort_keys=True),
                population=pop_of(cfg), shock=preset_of(cfg) or f"Custom ({len(cfg['shocks'])} events)",
                features=features_of(dz), safe=bool(nv.loc[s, "safe"]), net_value=nv.loc[s, "net_value_pm"],
                fees_saved=nv.loc[s, "fees_avoided_pm"], sponsor_loss=nv.loc[s, "sponsor_loss_pm"],
                fees_avoided=1 - x.payday_fees.mean() / base_fee if base_fee > 0 else np.nan,
                survival=x.survived.mean(), recover_wks=x.member_mttr_weeks.median(),
                self_cover=x.self_coverage_rate.mean(), runs=len(x), members=dz["w_cohort"],
                contribution=dz["w_contrib"], backstop=dz["w_seedliq"], weeks=cfg["params"]["weeks"]))
    return pd.DataFrame(rows)


def worst_case(lb: pd.DataFrame) -> pd.DataFrame:
    """One row per design tested in every condition on the board: its weakest condition decides the rank."""
    lb = lb[lb.shock.isin(WAVES)]  # judge on the sweep's standard waves, so one ad-hoc wave doesn't empty the view
    cells = lb[["population", "shock"]].drop_duplicates().shape[0]
    g = lb.groupby("design")
    out = g.agg(features=("features", "first"), conditions=("key", "size"), worst_net=("net_value", "min"),
                avg_net=("net_value", "mean"), worst_survival=("survival", "min"), all_safe=("safe", "all"),
                members=("members", "first"), contribution=("contribution", "first"),
                backstop=("backstop", "first"), key=("key", "first"))
    out = out[out.conditions == cells]
    out.loc[~out.all_safe, ["worst_net", "avg_net"]] = np.nan  # fails the safety bar somewhere: no score
    return out.reset_index(drop=True)


def load_design(cfg: dict) -> None:
    v = design_of(cfg) | dict(w_pop=pop_of(cfg), w_weeks=cfg["params"]["weeks"])
    if preset_of(cfg):
        v["preset"] = preset_of(cfg)
    apply(v)


def grey_unsafe(df: pd.DataFrame, safe: pd.Series):
    return df.style.apply(lambda r: ["color: #9aa0a6" if not safe[r.name] else ""] * len(r), axis=1)


MONEY_COL = lambda label: st.column_config.NumberColumn(label, format="$%.0f")  # noqa: E731
COMMON_COLS = {
    "features": st.column_config.TextColumn("Features", width="large"),
    "members": st.column_config.NumberColumn("Members"), "contribution": st.column_config.NumberColumn("$/wk", format="$%d"),
    "backstop": st.column_config.NumberColumn("Backstop", format="$%d")}

with tab_lead:
    configs, runs = everything()
    if runs.empty:
        st.info("No stored results yet. Press **Run** or 🎲 to start the leaderboard.")
    else:
        lb = leaderboard(configs, runs)
        n_total = len(runs[["config_key", "seed"]].drop_duplicates())
        st.markdown(f"**Best wavebreaks found so far:** {len(configs)} designs and {n_total:,} simulated circles "
                    "from everyone who has used Wave Lab. The score is **net value per member per year**: payday fees "
                    "avoided minus sponsor backstop not recovered, counted only if the circle survives at least 90% "
                    "of runs (85% for the stress-test population). Designs below the bar are greyed out.")
        mode = st.radio("View", ["One condition", "Worst case across all conditions"], horizontal=True,
                        key="lb_mode", label_visibility="collapsed")
        if mode == "Worst case across all conditions":
            view = worst_case(lb).sort_values(["worst_net", "worst_survival"], ascending=False,
                                              na_position="last").reset_index(drop=True)
            st.caption("Each design is scored by its **weakest** condition (both populations × the " + " and ".join(WAVES) + " waves), "
                       "so the top row is the setup that holds up everywhere.")
            if view.empty:
                st.info("No design has been tested in every condition yet.")
                pick = None
            else:
                pick = st.dataframe(
                    grey_unsafe(view.drop(columns=["key", "all_safe", "conditions"]), view.all_safe),
                    hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="lb_worst",
                    column_config=COMMON_COLS | {
                        "worst_net": MONEY_COL("Net value, worst"), "avg_net": MONEY_COL("Net value, average"),
                        "worst_survival": st.column_config.NumberColumn("Survival, worst", format="percent")})
        else:
            c1, c2, c3 = st.columns(3)
            pops = [p for p in POPULATIONS if p in set(lb.population)] or sorted(set(lb.population))
            f_pop = c1.selectbox("Who joins", pops, format_func=lambda k: POPULATIONS.get(k, (k,))[0], key="lb_pop")
            waves = set(lb.shock[lb.population == f_pop])  # standard waves first, so the default isn't a one-off run
            f_shock = c2.selectbox("Wave", [w for w in WAVES if w in waves] + sorted(waves - set(WAVES)), key="lb_shock")
            rank_by = c3.selectbox("Rank by", list(LEAD_METRICS), format_func=lambda k: LEAD_METRICS[k][0],
                                   key="lb_rank")
            view = (lb[(lb.population == f_pop) & (lb.shock == f_shock)]
                    .sort_values(rank_by, ascending=not LEAD_METRICS[rank_by][1], na_position="last")
                    .reset_index(drop=True))
            pick = st.dataframe(
                grey_unsafe(view.drop(columns=["key", "design", "population", "shock", "safe", "weeks"]), view.safe),
                hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="lb_table",
                column_config=COMMON_COLS | {
                    "net_value": MONEY_COL("Net value / member / yr"), "fees_saved": MONEY_COL("Fees saved"),
                    "sponsor_loss": MONEY_COL("Backstop lost"),
                    "fees_avoided": st.column_config.NumberColumn("Fees avoided", format="percent"),
                    "survival": st.column_config.NumberColumn("Survival", format="percent"),
                    "recover_wks": st.column_config.NumberColumn("Recover (wks)", format="%.0f"),
                    "self_cover": st.column_config.NumberColumn("Covered", format="percent"),
                    "runs": st.column_config.NumberColumn("Runs")})
        sel = pick.selection.rows if pick is not None else []
        if sel:
            row = view.iloc[sel[0]]
            st.button("Load this wavebreak into the builder", on_click=load_design, args=(configs[row.key],),
                      type="primary", key="lb_load")
        else:
            st.caption("Select a row to load that design into the builder and rerun it.")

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
        st.markdown("_This study ran before the wavebreak builder, on the three original designs: "
                    "Classic (A), Flexible (B) and Staking (C)._")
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
