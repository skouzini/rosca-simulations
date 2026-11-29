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

import pandas as pd

ROOT = Path(__file__).resolve().parent
LOCAL_DB = Path(os.environ.get("ROSCA_CACHE_DB", ROOT / "results" / "cache.sqlite"))
TABLE = "SIM_BATCHES"
DDL = (f"CREATE TABLE IF NOT EXISTS {TABLE} (config_key VARCHAR, model_version VARCHAR, config VARCHAR, "
       "seed_start INTEGER, n_runs INTEGER, summary BINARY, weekly BINARY)")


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
