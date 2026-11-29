from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_runs_with_defaults():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5


def test_app_runs_with_preset_and_rerun():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="preset").set_value("Plant layoff").run()
    at.button(key="run").click().run()
    assert not at.exception
    at.radio(key="preset").set_value("None").run()
    at.button(key="run").click().run()
    assert not at.exception


def test_randomizer_and_leaderboard():
    at = AppTest.from_file(APP, default_timeout=180).run()
    before = at.session_state.w_cohort, at.session_state.w_contrib, at.session_state.w_cap
    at.button(key="dice").click().run()
    assert not at.exception
    assert (at.session_state.w_cohort, at.session_state.w_contrib, at.session_state.w_cap) != before
    assert any("Best wavebreaks found" in m.value for m in at.markdown)


def test_templates_and_reserve_switch():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.button(key="tpl_Classic circle").click().run()
    assert not at.exception and at.session_state.w_reserve is False
    at.button(key="tpl_Staking reserve").click().run()
    assert not at.exception and at.session_state.w_staking and not at.session_state.w_variable
    at.toggle(key="w_variable").set_value(True).run()   # flexible payouts + staking together
    at.button(key="run").click().run()
    assert not at.exception


def test_hidden_sliders_keep_their_values():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.toggle(key="w_staking").set_value(False).run()
    at.toggle(key="w_staking").set_value(True).run()
    assert at.slider(key="w_stake").value == 0.5 and at.slider(key="w_yld").value == 0.04


def test_leaderboard_worst_case_view():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.radio(key="lb_mode").set_value("Worst case across all conditions").run()
    assert not at.exception
