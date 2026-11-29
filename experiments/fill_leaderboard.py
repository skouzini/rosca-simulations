"""Run a grid of promising wavebreak designs against both populations and save them to the shared store,
so they show up on the Wave Lab leaderboard.

The grid centres on what the factor study found helps: staking, a bigger reserve, a sponsor backstop and
higher weekly payments (survival), a higher draw cap (fees, balanced by reserve size) and smaller circles
(recovery). Payout advances slightly hurt survival, so they stay off. The three templates are included
as reference points.

    python3 -m experiments.fill_leaderboard [n_runs=50] [workers=8]
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import store
from rosca.contracts import PRESETS
from rosca.params import POPULATIONS

WAVES = ["Plant layoff", "Perfect storm"]
BASE = dict(w_miss="demote", w_potadv=False, w_yld=0.04, w_weeks=52, w_beta=0.25, w_alpha=0.2, w_cap=500,
            w_floor=0.7, w_stake=0.5, w_cohort=12, w_contrib=25, w_seedliq=0, w_personal=False)
TEMPLATES = [
    dict(w_reserve=False, w_variable=False, w_staking=False),  # Classic circle
    dict(w_reserve=True, w_variable=True, w_staking=False),    # Flexible payouts
    dict(w_reserve=True, w_variable=False, w_staking=True),    # Staking reserve
]
GRID = dict(w_cohort=[8, 12], w_contrib=[25, 40], w_alpha=[0.25, 0.4], w_cap=[750, 1500], w_seedliq=[0, 2500],
            w_variable=[False, True], w_staking=[False, True], w_personal=[False, True])
GRID_FIXED = dict(w_reserve=True, w_floor=0.8, w_stake=0.75, w_beta=0.15)


def designs() -> list[dict]:
    out = [BASE | t for t in TEMPLATES]
    out += [BASE | GRID_FIXED | dict(zip(GRID, combo)) for combo in itertools.product(*GRID.values())]
    return out


_db = None


def work(cfg: str, n_runs: int) -> bool:
    global _db
    if _db is None:  # one connection per worker process
        _db = store.Store.open()
    return store.ensure_runs(_db, cfg, n_runs)


def main(n_runs: int = 50, workers: int = 8) -> None:
    cfgs = [store.config_json(d | dict(w_pop=pop), PRESETS[wave])
            for pop in POPULATIONS for wave in WAVES for d in designs()]
    print(f"{len(cfgs)} configs ({len(designs())} designs × {len(POPULATIONS)} populations × {len(WAVES)} waves), "
          f"{n_runs} runs each", flush=True)
    ran = done = 0
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(work, c, n_runs) for c in cfgs]):
            ran += f.result()
            done += 1
            if done % 50 == 0 or done == len(cfgs):
                print(f"{done}/{len(cfgs)} done, {ran} newly simulated", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
