"""Paper trader: rule triggers, fee rounding, one bet per game, closing value and swap handling (no network)."""
import sys, tempfile
from pathlib import Path
import pandas as pd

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
        s = paper.score(out, res)["by_rule"]["R2_model"]
        assert s["settled"] == 1 and s["win_rate"] == 1.0, s   # swap undone: logged home team won
        assert s["closing_value_c"] > 0, s
    print("paper tests passed")


if __name__ == "__main__":
    test_all()
