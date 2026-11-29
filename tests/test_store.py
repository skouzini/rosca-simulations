import pandas as pd

from store import Store


def frames(seeds):
    s = pd.DataFrame(dict(structure="rigid", seed=seeds, payday_fees=[1.0] * len(seeds)))
    w = pd.DataFrame(dict(structure="rigid", seed=seeds, week=0, health=0.5))
    return s, w


def test_batches_merge_and_dedupe(tmp_path):
    db = Store.local(tmp_path / "c.sqlite")
    assert db.total_runs("k", "v") == 0 and db.load("k", "v") is None
    db.add("k", "v", '{"a": 1}', 0, 3, *frames([0, 1, 2]))
    db.add("k", "v", '{"a": 1}', 3, 2, *frames([3, 4]))
    db.add("k", "v", '{"a": 1}', 3, 2, *frames([3, 4]))  # same batch stored twice by two visitors
    db.add("k", "old", '{"a": 1}', 0, 9, *frames(list(range(9))))  # other model version is ignored
    assert db.total_runs("k", "v") == 5
    week, summ = db.load("k", "v")
    assert list(summ.seed) == [0, 1, 2, 3, 4] and len(week) == 5
    configs, runs = db.everything("v")
    assert configs == {"k": {"a": 1}} and len(runs) == 5


def test_pem_to_der_round_trip():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from store import pem_to_der
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    der = pem_to_der(pem)
    assert serialization.load_der_private_key(der, None).private_numbers() == key.private_numbers()


def test_tests_never_use_snowflake():
    import store
    assert store.Store.open().backend == "local"


def test_failed_snowflake_marks_retry(monkeypatch):
    import streamlit as st

    import store
    monkeypatch.delenv("ROSCA_CACHE_DB")
    monkeypatch.setattr(st, "secrets", {"connections": {"snowflake": {"account": "x"}}})
    monkeypatch.setattr(st, "connection", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    db = store.Store.open()
    assert db.backend == "local" and db.retry


def test_score_uses_population_bar():
    import json

    from rosca.contracts import PRESETS
    from store import config_json, score
    v = dict(w_cohort=12, w_contrib=25, w_miss="demote", w_personal=False, w_beta=0.25, w_reserve=True, w_alpha=0.2,
             w_cap=500, w_variable=False, w_floor=0.7, w_staking=False, w_stake=0.5, w_yld=0.04, w_potadv=False,
             w_seedliq=0, w_weeks=52)
    rows = ([dict(structure="no_pool", payday_fees=120.0, seed_drawn_end=0.0, survived=True)] * 20
            + [dict(structure="wavebreak", payday_fees=60.0, seed_drawn_end=0.0, survived=i < 17) for i in range(20)])
    df = pd.DataFrame(rows)  # 85% survival
    target = score(df, json.loads(config_json(v | dict(w_pop="timing_mismatch"), PRESETS["Plant layoff"])))
    stress = score(df, json.loads(config_json(v | dict(w_pop="payday_calibrated"), PRESETS["Plant layoff"])))
    assert not target.loc["wavebreak", "safe"] and stress.loc["wavebreak", "safe"]
    assert stress.loc["wavebreak", "net_value_pm"] == 5.0
