"""ESPN BPI predictor parsing and the live benchmark score (no network)."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from nbadash import espn, benchmark


def summ(home_id="1", away_id="2", ph="61.4", pa="38.6", swap=False):
    pr = {"homeTeam": {"id": home_id, "gameProjection": ph}, "awayTeam": {"id": away_id, "gameProjection": pa}}
    if swap:
        pr = {"homeTeam": {"id": away_id, "gameProjection": pa}, "awayTeam": {"id": home_id, "gameProjection": ph}}
    comps = [{"homeAway": "home", "team": {"id": home_id}}, {"homeAway": "away", "team": {"id": away_id}}]
    return {"predictor": pr, "header": {"competitions": [{"competitors": comps}]}}


def test_parse():
    assert espn.parse_predictor(summ()) == 0.614
    assert espn.parse_predictor(summ(swap=True)) == 0.614          # block labelled the wrong way round
    assert espn.parse_predictor({"header": {}}) is None             # no predictor (e.g. game started)
    assert espn.parse_predictor(summ(ph="", pa="")) is None
    print("ok test_parse")


def test_score():
    with tempfile.TemporaryDirectory() as t:
        h = Path(t)
        (h / "2026-12-21.json").write_text(json.dumps({"games": {"9": {"p_home": 0.9, "bpi_p_home": 0.9, "margin": 9}}}))
        (h / "2026-12-22.json").write_text(json.dumps({"games": {"1": {"p_home": 0.7, "bpi_p_home": 0.6, "margin": 5},
                                                                 "2": {"p_home": 0.4, "bpi_p_home": 0.55, "margin": -2},
                                                                 "3": {"p_home": 0.5}}}))
        g = pd.DataFrame({"game_id": [1, 2, 3, 9], "h_team_score": [110, 100, 99, 120], "a_team_score": [100, 104, 90, 100]})
        r = benchmark.score(h, g)
        assert r["games"] == 2, r                                  # before START and no-BPI games are left out
        assert r["brier_model"] == round(((0.7 - 1) ** 2 + (0.4 - 0) ** 2) / 2, 4)
        assert r["winners_model"] == 100.0 and r["winners_bpi"] == 50.0
        assert r["margin_miss_model"] == round((abs(10 - 5) + abs(-4 + 2)) / 2, 2)
    print("ok test_score")


if __name__ == "__main__":
    test_parse(); test_score(); print("2 tests passed")
