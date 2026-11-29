# Wavebreak · Wave Lab

**Wavebreak** is a savings-circle program that keeps hourly workers out of payday loans when life sends a wave.
**Wave Lab** (this repo) sends simulated waves (layoffs, hours cuts, surprise bills) at each circle design to test
which wavebreak keeps people afloat.

Agent-based Monte Carlo simulations comparing savings-circle (ROSCA) structures against the payday-loan
status quo for hourly-wage workers in Utah. Each structure is scored on **max shock absorption** and
**mean time to baseline recovery**, plus payday, pool and sponsor-economics metrics.

Structures: payday only (baseline) · A. Rigid ROSCA · B. Variable payout by reserve health · C. Emergency reserve + deferred-payout staking.

## Run
```bash
pip install -r requirements.txt
pytest
streamlit run app.py
```

## Layout
- `rosca/params.py` — all parameters with sources (details in `docs/parameters.md`)
- `rosca/contracts.py` — shared data types and the weekly output schema
- `rosca/engine.py` — weekly tick loop and shortfall waterfall
- `rosca/pools.py` — pool structures
- `rosca/metrics.py` — recovery, absorption, economics
- `app.py` — interactive shock dashboard

## Shared results (leaderboard, 🎲 randomizer, "Add more runs")
Every batch of runs is saved by its exact settings and the simulation code version (`store.py`), so a repeat
visit loads instantly and "Add more runs" merges new seeds in. Changing anything in `rosca/` starts fresh results.

- **Local (default):** `results/cache.sqlite`, not shared.
- **Shared (Snowflake):** run [docs/snowflake_setup.sql](docs/snowflake_setup.sql) once as an admin, then put this in
  `.streamlit/secrets.toml` locally or in the Streamlit Cloud secrets box. The app's role can only read and
  append to one table. If Snowflake can't be reached, the app falls back to the local store.
  ```toml
  [connections.snowflake]
  account = "ORGNAME-ACCOUNTNAME"
  user = "WAVE_LAB_SVC"
  role = "WAVE_LAB_APP"
  warehouse = "WAVE_LAB_WH"
  database = "WAVEBREAK"
  schema = "WAVE_LAB"
  private_key = """-----BEGIN PRIVATE KEY-----
  ...contents of rsa_key.p8...
  -----END PRIVATE KEY-----"""
  ```
