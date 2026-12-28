"""Paper trader: rule triggers, fee rounding, one bet per game, closing value and swap handling (no network)."""
import sys, tempfile
from pathlib import Path
import pandas as pd
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nbadash import paper


def test_all():
    assert paper.order_fee(0.5, 19) == 0.34          # 0.07*19*.25 = 0.3325 -> rounds up to 0.34
    assert paper.contracts_for(0.5) == 19            # 10 / (0.5 + 0.0175) = 19.3
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        now = 1_800_000_000
        rows = pd.DataFrame(dict(game_id=[1, 2, 3, 4], tip_ts=[now + 7200, now + 7200, now + 300, now + 7200],
                                 p_home=[0.68, 0.52, 0.80, 0.95], ask_home=[0.55, 0.52, 0.50, 0.60],
                                 ask_away=[0.47, 0.50, 0.52, 0.42], home_id=[10, 20, 30, 40]))
        n = paper.record(rows, now, out)
        b = pd.read_csv(out / "bets.csv")
        # game 1: kalshi 0.54, model 0.68 -> R2 (0.645) buys home; R1 (0.575) edge 0.575-0.55-0.018 < 2c
        assert set(zip(b.game_id, b.rule)) == {(1, "R2_model")}, b
        assert 3 not in set(b.game_id)                     # inside 10 minutes of tip
        assert 4 not in set(b.game_id)                     # model 0.95 vs kalshi 0.59: gap > 15 pts
        assert paper.record(rows, now + 60, out) == 0      # no second bet for the same game and rule
        # a later snapshot moves the price toward the model: closing value is positive
        later = rows.assign(ask_home=[0.62, 0.52, 0.5, 0.6], ask_away=[0.40, 0.50, 0.52, 0.42])
        paper.record(later, now + 3600, out)
        res = pd.DataFrame(dict(game_id=[1], home_won=[0], res_home_id=[99]))   # result feed swapped home/away
        s = paper.score(out, res, now=now + 8000)["by_rule"]["R2_model"]
        assert s["settled"] == 1 and s["win_rate"] == 1.0, s   # swap undone: logged home team won
        assert s["closing_value_c"] > 0, s
    # true close from mocked Kalshi candles: home market mid 0.60, away market mid 0.41 -> home 0.595
    with tempfile.TemporaryDirectory() as t2:
        out = Path(t2)
        now = 1_800_000_000
        rows = pd.DataFrame(dict(game_id=[7], tip_ts=[now + 7200], p_home=[0.66], ask_home=[0.54], ask_away=[0.48],
                                 home_ticker=["KXNBAGAME-27JAN15AAABBB-BBB"], away_ticker=["KXNBAGAME-27JAN15AAABBB-AAA"]))
        paper.record(rows, now, out)
        def fake_get(path, params):
            mid = 0.60 if path.endswith("BBB/candlesticks") else 0.41
            assert params["end_ts"] == now + 7200
            return {"candlesticks": [
                {"end_period_ts": now + 7140, "yes_bid": {"close_dollars": f"{mid-0.01:.2f}"}, "yes_ask": {"close_dollars": f"{mid+0.01:.2f}"}},
                {"end_period_ts": now + 7260, "yes_bid": {"close": 1}, "yes_ask": {"close": 99}}]}   # after tip: ignored
        assert paper.fetch_closes(out, now + 8000, get=fake_get) == 1
        c = pd.read_csv(out / "closes.csv")
        assert abs(c.p_close_home.iloc[0] - 0.595) < 1e-9, c
        assert paper.fetch_closes(out, now + 9000, get=fake_get) == 0          # not fetched twice
        s = paper.score(out, pd.DataFrame(dict(game_id=[7], home_won=[1])), now=now + 9000)
        a = s["all_games_model_side"]
        assert a["games"] == 1 and abs(a["before_fee_c"] - (59.5 - 54)) < 1e-6, a
    # games logged before tickers existed use the lookup
    with tempfile.TemporaryDirectory() as t3:
        out = Path(t3)
        now = 1_800_000_000
        paper.record(pd.DataFrame(dict(game_id=[8], tip_ts=[now + 7200], p_home=[0.5], ask_home=[0.5], ask_away=[0.51])), now, out)
        got = []
        n = paper.fetch_closes(out, now + 8000, get=lambda path, params: got.append(path) or {"candlesticks": []},
                               lookup=lambda g: ("KXNBAGAME-X-HOME", "KXNBAGAME-X-AWAY"))
        assert n == 1 and any("X-HOME" in g for g in got), got
    # a day's log written before the ticker columns existed is rewritten, not corrupted
    with tempfile.TemporaryDirectory() as t4:
        out = Path(t4)
        now = 1_800_000_000
        day = datetime.fromtimestamp(now, timezone.utc).astimezone(paper.ET).date()
        old = pd.DataFrame(dict(game_id=[9], home_id=[""], tip_ts=[now + 9000], ask_home=[0.5], ask_away=[0.51],
                                p_kalshi=[0.495], p_home=[0.5], label=[""], captured_ts=[now - 60], captured_at=["x"]))
        old.to_csv(out / f"kalshi_ml_{day}.csv", index=False)
        paper.record(pd.DataFrame(dict(game_id=[9], tip_ts=[now + 9000], p_home=[0.5], ask_home=[0.5], ask_away=[0.51],
                                       home_ticker=["T-H"], away_ticker=["T-A"])), now, out)
        d = pd.read_csv(out / f"kalshi_ml_{day}.csv")
        assert len(d) == 2 and d.home_ticker.iloc[1] == "T-H", d
    print("paper tests passed")


if __name__ == "__main__":
    test_all()
