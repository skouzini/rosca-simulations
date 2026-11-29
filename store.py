"""Shared results store: every Monte Carlo batch anyone runs is saved, keyed by its settings.

A batch = runs with seeds [seed_start, seed_start + n_runs) for one config (params + structures + shocks).
Batches for the same config and model version merge by concatenation, so each visit adds runs.

Backend: Snowflake when `[connections.snowflake]` is in Streamlit secrets, else a local SQLite file.
If Snowflake fails, we fall back to SQLite so a live demo never breaks.
"""
import hashlib
import io
import json
import os
import sqlite3
from pathlib import Path

import dataclasses
import pandas as pd

from rosca import engine, metrics, params as params_mod
from rosca.contracts import ShockEvent
from rosca.params import POPULATIONS, SimParams

ROOT = Path(__file__).resolve().parent
LOCAL_DB = Path(os.environ.get("ROSCA_CACHE_DB", ROOT / "results" / "cache.sqlite"))
TABLE = "SIM_BATCHES"
DDL = (f"CREATE TABLE IF NOT EXISTS {TABLE} (config_key VARCHAR, model_version VARCHAR, config VARCHAR, "
       "seed_start INTEGER, n_runs INTEGER, summary BINARY, weekly BINARY)")


# Minimum circle survival for a design to get a net value score, per population. Kept here, outside rosca/,
# because changing a bar must not change model_version() and wipe the stored results.
SAFETY_BAR = {"timing_mismatch": 0.90, "payday_calibrated": 0.85}


def pop_of(cfg: dict) -> str:
    return next((k for k, (_, _, o) in POPULATIONS.items()
                 if all(cfg["params"]["population"][f] == v for f, v in o.items())), "custom")


def score(summary: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """metrics.net_value with the population's safety bar applied; adds a `bar` column."""
    nv = metrics.net_value(summary, cfg["params"]["population"]["cohort_size"], cfg["params"]["weeks"])
    nv["bar"] = SAFETY_BAR.get(pop_of(cfg), metrics.SAFE_SURVIVAL)
    nv["safe"] = nv.survival >= nv.bar
    nv["net_value_pm"] = (nv.fees_avoided_pm - nv.sponsor_loss_pm).where(nv.safe)
    return nv


def config_json(v: dict, events: list) -> str:
    """Builder values (the app's w_* widget keys) + wave events -> the canonical config the store keys on.
    Settings of switched-off features are normalised so they never split one design into several keys."""
    base = SimParams()
    on = v["w_reserve"]
    staking = on and v["w_staking"]
    pool = dataclasses.replace(
        base.pool, contribution_weekly=float(v["w_contrib"]), miss_policy=v["w_miss"],
        personal_share_frac=float(v["w_beta"]) if v["w_personal"] else 0.0,
        reserve_frac=float(v["w_alpha"]) if on else 0.0,
        draw_cap=float(v["w_cap"]) if on else base.pool.draw_cap,
        payout_floor=float(v["w_floor"]) if on and v["w_variable"] else 1.0,
        stake_prob=float(v["w_stake"]) if staking else 0.0,
        staking_yield_apr=float(v["w_yld"]) if staking else base.pool.staking_yield_apr,
        pot_advance=bool(v["w_potadv"] and on), seed_liquidity=float(v["w_seedliq"]))
    p = dataclasses.replace(base, weeks=int(v["w_weeks"]), pool=pool, population=dataclasses.replace(
        base.population, cohort_size=int(v["w_cohort"]), **POPULATIONS[v["w_pop"]][2]))
    return json.dumps(dict(params=dataclasses.asdict(p), structures=["no_pool", "wavebreak" if on else "rigid"],
                           shocks=[list(dataclasses.astuple(e)) for e in events]), sort_keys=True)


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


def ensure_runs(db: "Store", cfg: str, n_runs: int) -> bool:
    """Run and store whatever seeds this config is missing up to n_runs. True if anything ran."""
    key, version = config_key(cfg), model_version()
    have = db.total_runs(key, version)
    if have >= n_runs:
        return False
    d = json.loads(cfg)
    long, summ = run_batch(params_from(d["params"]), d["structures"], [ShockEvent(*s) for s in d["shocks"]],
                           n_runs - have, have)
    db.add(key, version, cfg, have, n_runs - have, summ, long)
    return True


def model_version() -> str:
    """Hash of the simulation source: any change to rosca/*.py starts a fresh set of results."""
    h = hashlib.sha256()
    for f in sorted((ROOT / "rosca").glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def config_key(config_json: str) -> str:
    return hashlib.sha256(config_json.encode()).hexdigest()[:16]


def pem_to_der(pem: str) -> bytes:
    """Key-pair auth: the connector wants DER bytes, secrets hold the PEM text of an unencrypted PKCS#8 key."""
    from cryptography.hazmat.primitives import serialization
    key = serialization.load_pem_private_key(pem.encode(), password=None)
    return key.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def _pack(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, compression="zstd", index=False)
    return buf.getvalue()


def _unpack(b) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(bytes(b)))


class Store:
    retry = False

    def __init__(self, conn, backend: str):
        self.conn, self.backend = conn, backend
        if backend == "local":  # in Snowflake an admin creates the table; the app's role can only read and insert
            self._exec(DDL)

    @classmethod
    def local(cls, path: Path = LOCAL_DB) -> "Store":
        path.parent.mkdir(parents=True, exist_ok=True)
        return cls(sqlite3.connect(path, check_same_thread=False), "local")

    @classmethod
    def open(cls) -> "Store":
        import streamlit as st
        try:
            # an explicit ROSCA_CACHE_DB (tests set one) always means local, even with Snowflake secrets present
            wanted = "ROSCA_CACHE_DB" not in os.environ and "snowflake" in st.secrets.get("connections", {})
        except Exception:  # no secrets file: local mode
            wanted = False
        if wanted:
            try:  # st.connection sets qmark binding, the same "?" placeholders SQLite uses
                pem = st.secrets.connections.snowflake.get("private_key", "")
                kw = dict(private_key=pem_to_der(pem)) if "BEGIN" in pem else {}
                return cls(st.connection("snowflake", **kw).raw_connection, "snowflake")
            except Exception as e:  # bad credentials, network: fall back rather than crash the demo
                print(f"store: Snowflake unavailable, using local SQLite ({e!r})")
                fallback = cls.local()
                fallback.retry = True  # caller should try Snowflake again instead of keeping this
                return fallback
        return cls.local()

    def _exec(self, sql: str, args=()):
        cur = self.conn.cursor()
        cur.execute(sql, args)
        rows = cur.fetchall() if cur.description else []
        self.conn.commit()
        return rows

    def total_runs(self, key: str, version: str) -> int:
        """Contiguous seeds stored so far (seed_start of the next batch)."""
        rows = self._exec(f"SELECT MAX(seed_start + n_runs) FROM {TABLE} WHERE config_key = ? AND model_version = ?",
                          (key, version))
        return int(rows[0][0] or 0)

    def load(self, key: str, version: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        rows = self._exec(f"SELECT summary, weekly FROM {TABLE} WHERE config_key = ? AND model_version = ?",
                          (key, version))
        if not rows:
            return None
        # two visitors running the same seeds at once store them twice: keep one copy per seed
        summ = pd.concat([_unpack(s) for s, _ in rows], ignore_index=True).drop_duplicates(["structure", "seed"])
        week = pd.concat([_unpack(w) for _, w in rows], ignore_index=True).drop_duplicates(["structure", "seed", "week"])
        return week.reset_index(drop=True), summ.sort_values(["structure", "seed"]).reset_index(drop=True)

    def add(self, key: str, version: str, config_json: str, seed_start: int, n_runs: int,
            summary: pd.DataFrame, weekly: pd.DataFrame) -> None:
        self._exec(f"INSERT INTO {TABLE} (config_key, model_version, config, seed_start, n_runs, summary, weekly) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (key, version, config_json, seed_start, n_runs, _pack(summary), _pack(weekly)))

    def everything(self, version: str) -> tuple[dict[str, dict], pd.DataFrame]:
        """All configs tried under this model version: ({key: config}, per-run summary rows with config_key)."""
        rows = self._exec(f"SELECT config_key, config, summary FROM {TABLE} WHERE model_version = ?",
                          (version,))
        configs, frames = {}, []
        for key, cfg, s in rows:
            configs[key] = json.loads(cfg)
            frames.append(_unpack(s).assign(config_key=key))
        if not frames:
            return configs, pd.DataFrame()
        return configs, pd.concat(frames, ignore_index=True).drop_duplicates(["config_key", "structure", "seed"])
