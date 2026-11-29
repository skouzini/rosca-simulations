"""Rerun the leaderboard's best designs with more runs so their numbers are steady enough for slides.

Picks, from everything stored under the current model version:
  - the top designs per population × wave by payday fees avoided, among those surviving ≥ 90% of runs
  - the designs with the best worst-case fee cut across all population × wave cells (each cell rerun)
  - the three templates
and tops each up to n_runs in the shared store.

    python3 -m experiments.rerun_top [n_runs=500] [top=5] [workers=8]
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import store
from experiments.fill_leaderboard import BASE, TEMPLATES, work
from rosca.contracts import PRESETS


def scores() -> pd.DataFrame:
    configs, runs = store.Store.open().everything(store.model_version())
    rows = []
    for key, d in runs.groupby("config_key"):
        c = configs[key]
        x, b = d[d.structure == c["structures"][1]], d[d.structure == "no_pool"]
        design = dict(c["params"]["pool"], cohort=c["params"]["population"]["cohort_size"],
                      structure=c["structures"][1])
        rows.append(dict(key=key, cfg=c, design=str(sorted(design.items())),
                         cell=(c["params"]["population"]["budget_mode"], str(c["shocks"])),
                         fees_avoided=1 - x.payday_fees.mean() / b.payday_fees.mean(), survival=x.survived.mean()))
    return pd.DataFrame(rows)


def pick(df: pd.DataFrame, top: int) -> set[str]:
    keys = set()
    for _, d in df.groupby("cell"):
        keys |= set(d[d.survival >= 0.9].nlargest(top, "fees_avoided").key)
    cells = df.cell.nunique()
    w = df.groupby("design").agg(n=("cell", "nunique"), worst=("fees_avoided", "min"), surv=("survival", "min"))
    robust = w[(w.n == cells) & (w.surv >= 0.85)].nlargest(top, "worst").index
    keys |= set(df[df.design.isin(robust)].key)
    return keys


def main(n_runs: int = 500, top: int = 5, workers: int = 8) -> None:
    df = scores()
    keys = pick(df, top)
    cfgs = [store.json.dumps(c, sort_keys=True) for c in df[df.key.isin(keys)].cfg]
    cfgs += [store.config_json(BASE | t | dict(w_pop=pop), PRESETS[w])  # templates in every cell
             for t in TEMPLATES for pop in ["timing_mismatch", "payday_calibrated"] for w in ["Plant layoff", "Perfect storm"]]
    cfgs = sorted(set(cfgs))
    print(f"topping up {len(cfgs)} configs to {n_runs} runs", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(work, c, n_runs) for c in cfgs]), 1):
            f.result()
            if i % 10 == 0 or i == len(cfgs):
                print(f"{i}/{len(cfgs)} done", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:4]))
