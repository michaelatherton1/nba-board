"""Paper trading of the frozen step-10 rules on live Kalshi moneyline asks. Logs only: it never places an order
and needs no API key.

Rules frozen 2026-12-23, before any forward data (plan step 10.1). Step 9 found no edge after costs in either
league, so this is a forward check that can confirm or overturn that, not a strategy expected to profit.
  R1_plan   estimate = 25% model + 75% Kalshi price      (the plan's starting weight)
  R2_model  estimate = 75% model + 25% Kalshi price
  Both: buy the side where estimate - ask - fee >= 2c; ask between 20c and 95c; model and Kalshi within 15 points;
  first time a rule triggers at least 10 minutes before tip; one bet per game per rule; $10 notional
  (contracts = floor(10 / (ask + fee per contract))); Kalshi taker fee 0.07 x C x P x (1-P), rounded up to the
  cent per order.
Kalshi price (home) = (best home ask + 1 - best away ask) / 2.
Closing value = last logged Kalshi price for the same side before tip - ask - fee per contract.
The plan's gate: ~100 settled bets to read closing value (1c), ~300 before any talk of live trading.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RULES = {"R1_plan": 0.25, "R2_model": 0.75}
MIN_EDGE, FLOOR, CAP, MAX_GAP, STOP_MIN, NOTIONAL, FEE = 0.02, 0.20, 0.95, 0.15, 10, 10.0, 0.07
ET = ZoneInfo("America/New_York")
BET_COLS = ["placed_at", "rule", "game_id", "home_id", "side", "ask", "contracts", "fee", "p_model", "p_kalshi",
            "p_est", "edge", "tip_ts", "label"]


def order_fee(q: float, c: int) -> float:
    return math.ceil(round(FEE * c * q * (1 - q) * 100, 6)) / 100


def contracts_for(q: float) -> int:
    return int(NOTIONAL // (q + FEE * q * (1 - q)))


def record(rows: pd.DataFrame, now: float, out_dir: Path) -> int:
    """rows: game_id, tip_ts (epoch s), p_home (model), ask_home, ask_away, optional home_id, label.
    Appends a timestamped price log and any new paper bets. Returns the number of new bets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = rows.dropna(subset=["ask_home", "ask_away", "p_home", "tip_ts"]).copy()
    r = r[(r.tip_ts - now) >= STOP_MIN * 60]
    if not len(r):
        return 0
    r["p_kalshi"] = (r.ask_home + 1 - r.ask_away) / 2
    when = datetime.fromtimestamp(now, timezone.utc)
    if "home_id" not in r:
        r["home_id"] = np.nan
    if "label" not in r:
        r["label"] = ""
    log = r[["game_id", "home_id", "tip_ts", "ask_home", "ask_away", "p_kalshi", "p_home", "label"]].assign(
        captured_ts=int(now), captured_at=when.isoformat(timespec="minutes"))
    lp = out_dir / f"kalshi_ml_{when.astimezone(ET).date()}.csv"
    log.to_csv(lp, mode="a", header=not lp.exists(), index=False)

    bp = out_dir / "bets.csv"
    have = set()
    if bp.exists():
        old = pd.read_csv(bp)
        have = set(zip(old.game_id.astype(int), old.rule))
    new = []
    for x in r.itertuples(index=False):
        for rule, w in RULES.items():
            if (int(x.game_id), rule) in have:
                continue
            if abs(x.p_home - x.p_kalshi) > MAX_GAP:
                continue
            best = None
            for side in ("home", "away"):
                pm = x.p_home if side == "home" else 1 - x.p_home
                pk = x.p_kalshi if side == "home" else 1 - x.p_kalshi
                q = float(x.ask_home if side == "home" else x.ask_away)
                if not (FLOOR <= q <= CAP):
                    continue
                c = contracts_for(q)
                if c < 1:
                    continue
                fee = order_fee(q, c)
                pe = w * pm + (1 - w) * pk
                edge = pe - q - fee / c
                if edge >= MIN_EDGE and (best is None or edge > best["edge"]):
                    best = dict(placed_at=when.isoformat(timespec="minutes"), rule=rule, game_id=int(x.game_id),
                                home_id=x.home_id, side=side, ask=q, contracts=c, fee=fee, p_model=round(pm, 4),
                                p_kalshi=round(pk, 4), p_est=round(pe, 4), edge=round(edge, 4), tip_ts=int(x.tip_ts),
                                label=x.label)
            if best:
                new.append(best)
    if new:
        pd.DataFrame(new)[BET_COLS].to_csv(bp, mode="a", header=not bp.exists(), index=False)
    return len(new)


def score(out_dir: Path, results: pd.DataFrame) -> dict | None:
    """results: game_id, home_won (1/0) from the result's home side, optional res_home_id (to undo a home/away swap).
    Writes scoreboard.json beside the logs. Never edits bets.csv."""
    out_dir = Path(out_dir)
    bp = out_dir / "bets.csv"
    if not bp.exists():
        return None
    bets = pd.read_csv(bp)
    logs = [pd.read_csv(f) for f in sorted(out_dir.glob("kalshi_ml_*.csv"))]
    logs = pd.concat(logs) if logs else pd.DataFrame(columns=["game_id", "captured_ts", "tip_ts", "p_kalshi"])
    pre = logs[logs.captured_ts < logs.tip_ts].sort_values("captured_ts")
    close = pre.groupby("game_id").p_kalshi.last()
    x = bets.merge(results, on="game_id", how="inner")
    if "res_home_id" in x and x.home_id.notna().any():
        swapped = x.home_id.notna() & x.res_home_id.notna() & (x.home_id.astype(float) != x.res_home_id.astype(float))
        x.loc[swapped, "home_won"] = 1 - x.loc[swapped, "home_won"]
    out = dict(updated=datetime.now(timezone.utc).isoformat(timespec="minutes"), bets_logged=int(len(bets)),
               rules={k: f"{int(v * 100)}% model" for k, v in RULES.items()}, by_rule={},
               note="Paper only. Step 9 found no edge after costs; ~100 settled bets are needed to read closing value.")
    for rule, g in x.groupby("rule"):
        win = np.where(g.side == "home", g.home_won, 1 - g.home_won)
        stake = g.contracts * g.ask + g.fee
        pnl = g.contracts * (win - g.ask) - g.fee
        cl = g.game_id.map(close)
        cl = np.where(g.side == "home", cl, 1 - cl)
        cv = cl - g.ask - g.fee / g.contracts
        res = dict(settled=int(len(g)), win_rate=round(float(win.mean()), 3), avg_price=round(float(g.ask.mean()), 3),
                   staked=round(float(stake.sum()), 2), pnl=round(float(pnl.sum()), 2),
                   roi=round(float(pnl.sum() / stake.sum()), 4), avg_expected_edge_c=round(100 * float(g.edge.mean()), 2))
        ok = ~np.isnan(cv)
        if ok.sum():
            v = cv[ok]
            rng = np.random.default_rng(0)
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)] if len(v) > 1 else [v.mean()]
            res.update(closing_value_c=round(100 * float(v.mean()), 2),
                       closing_value_ci_c=[round(100 * float(np.percentile(bs, 2.5)), 2),
                                           round(100 * float(np.percentile(bs, 97.5)), 2)])
        out["by_rule"][rule] = res
    (out_dir / "scoreboard.json").write_text(json.dumps(out, indent=1))
    return out
