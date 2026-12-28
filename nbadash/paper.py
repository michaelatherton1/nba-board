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
Closing value = Kalshi's true closing price for the same side - ask - fee per contract. The true close is the mid of
the last 1-minute Kalshi candle before tip, pulled from Kalshi's public price history once the game starts (no key);
if that is unavailable, the last price this job logged before tip is used and the scoreboard says so.
The plan's gate: ~100 settled bets to read closing value (1c), ~300 before any talk of live trading.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RULES = {"R1_plan": 0.25, "R2_model": 0.75}
MIN_EDGE, FLOOR, CAP, MAX_GAP, STOP_MIN, NOTIONAL, FEE = 0.02, 0.20, 0.95, 0.15, 10, 10.0, 0.07
ET = ZoneInfo("America/New_York")
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
BET_COLS = ["placed_at", "rule", "game_id", "home_id", "side", "ask", "contracts", "fee", "p_model", "p_kalshi",
            "p_est", "edge", "tip_ts", "label"]


def _append(path: Path, df: pd.DataFrame) -> None:
    """Append rows; if the file's columns differ (a field was added), rewrite it with the union of columns."""
    if path.exists():
        with open(path) as f:
            head = f.readline().strip().split(",")
        if head != list(df.columns):
            pd.concat([pd.read_csv(path), df], ignore_index=True).to_csv(path, index=False)
            return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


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
    for c in ("home_ticker", "away_ticker"):
        if c not in r:
            r[c] = ""
    log = r[["game_id", "home_id", "tip_ts", "ask_home", "ask_away", "p_kalshi", "p_home", "label",
             "home_ticker", "away_ticker"]].assign(
        captured_ts=int(now), captured_at=when.isoformat(timespec="minutes"))
    lp = out_dir / f"kalshi_ml_{when.astimezone(ET).date()}.csv"
    _append(lp, log)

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
        _append(bp, pd.DataFrame(new)[BET_COLS])
    return len(new)


def _px(side: dict | None) -> float | None:
    if not side:
        return None
    v = side.get("close_dollars")
    if v not in (None, ""):
        return float(v)
    v = side.get("close")
    return None if v in (None, "") else float(v) / 100


def _http_get(path: str, params: dict) -> dict | None:
    import requests
    for a in range(3):
        try:
            r = requests.get(KALSHI + path, params=params, timeout=20)
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(2 + 2 * a)
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(1 + a)
    raise RuntimeError(f"Kalshi request failed: {path}")


def market_close(ticker: str, tip: int, get=_http_get) -> float | None:
    """Mid of the last Kalshi candle ending at or before tip for this market's YES side (1-minute candles, then
    hourly). Returns None if Kalshi has no two-sided candle before tip."""
    series = ticker.split("-")[0]
    for interval, back in ((1, 3600), (60, 86400)):
        params = dict(start_ts=tip - back, end_ts=tip, period_interval=interval)
        d = get(f"/series/{series}/markets/{ticker}/candlesticks", params)
        if d is None:
            d = get(f"/historical/markets/{ticker}/candlesticks", params)
        best = None
        for c in (d or {}).get("candlesticks") or []:
            ts = c.get("end_period_ts")
            b, a = _px(c.get("yes_bid")), _px(c.get("yes_ask"))
            if ts is None or ts > tip or b is None or a is None or not (0 < b <= a < 1):
                continue
            if best is None or ts > best[0]:
                best = (ts, (a + b) / 2)
        if best:
            return best[1]
    return None


def fetch_closes(out_dir: Path, now: float, get=_http_get, max_games: int = 75, lookup=None) -> int:
    """Kalshi's true pre-tip close for logged games that have started (bets first). Appends closes.csv.
    lookup(game_id) -> (home_ticker, away_ticker) fills in games logged before tickers were recorded."""
    out_dir = Path(out_dir)
    logs = [pd.read_csv(f) for f in sorted(out_dir.glob("kalshi_ml_*.csv"))]
    if not logs:
        return 0
    L = pd.concat(logs)
    for c in ("home_ticker", "away_ticker"):
        if c not in L:
            L[c] = ""
    L = L[(L.tip_ts < now - 300) & (L.tip_ts > now - 5 * 86400)].sort_values("captured_ts")
    cp = out_dir / "closes.csv"
    done = set(pd.read_csv(cp).game_id.astype(int)) if cp.exists() else set()
    bets = set(pd.read_csv(out_dir / "bets.csv").game_id.astype(int)) if (out_dir / "bets.csv").exists() else set()
    last = L.groupby("game_id").last()
    todo = [g for g in last.index if int(g) not in done]
    todo.sort(key=lambda g: (int(g) not in bets, last.loc[g, "tip_ts"]))
    rows, fails = [], 0
    for g in todo[:max_games]:
        if fails >= 3:
            break                          # Kalshi unreachable: stop for this run, try again next run
        x = last.loc[g]
        ht, at = (str(x.get(k) or "") for k in ("home_ticker", "away_ticker"))
        ht, at = ("" if t == "nan" else t for t in (ht, at))
        if not ht and not at and lookup is not None:
            ht, at = lookup(int(g)) or ("", "")
        if not ht and not at:
            continue
        try:
            mh = market_close(ht, int(x.tip_ts), get) if ht else None
            ma = market_close(at, int(x.tip_ts), get) if at else None
        except RuntimeError:
            fails += 1
            continue                       # network trouble: try again next run
        fails = 0
        p = (mh + 1 - ma) / 2 if mh is not None and ma is not None else mh if mh is not None else (
            1 - ma if ma is not None else np.nan)
        rows.append(dict(game_id=int(g), p_close_home=None if p != p else round(p, 4), tip_ts=int(x.tip_ts),
                         markets=int(mh is not None) + int(ma is not None),
                         fetched_at=datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="minutes")))
    if rows:
        pd.DataFrame(rows).to_csv(cp, mode="a", header=not cp.exists(), index=False)
    return len(rows)


def _boot_ci(v: np.ndarray) -> list[float]:
    rng = np.random.default_rng(0)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)] if len(v) > 1 else [v.mean()]
    return [round(100 * float(np.percentile(bs, 2.5)), 2), round(100 * float(np.percentile(bs, 97.5)), 2)]


def score(out_dir: Path, results: pd.DataFrame, now: float | None = None) -> dict | None:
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
    snap_close = pre.groupby("game_id").p_kalshi.last()
    cp = out_dir / "closes.csv"
    true_close = (pd.read_csv(cp).dropna(subset=["p_close_home"]).drop_duplicates("game_id", keep="last")
                  .set_index("game_id").p_close_home) if cp.exists() else pd.Series(dtype=float)
    close = snap_close.copy()
    close.update(true_close)
    x = bets.merge(results, on="game_id", how="inner")
    if "res_home_id" in x and x.home_id.notna().any():
        swapped = x.home_id.notna() & x.res_home_id.notna() & (x.home_id.astype(float) != x.res_home_id.astype(float))
        x.loc[swapped, "home_won"] = 1 - x.loc[swapped, "home_won"]
    out = dict(updated=datetime.now(timezone.utc).isoformat(timespec="minutes"), bets_logged=int(len(bets)),
               rules={k: f"{int(v * 100)}% model" for k, v in RULES.items()}, by_rule={},
               note="Paper only. Step 9 found no edge after costs; ~100 settled bets are needed to read closing value. "
                    "all_games_model_side buys the model's side at the first logged ask in every game with a true close.")
    # closing value needs only a pre-tip close, not a final score: count every bet that has one
    now = time.time() if now is None else now
    cvb = bets[bets.game_id.isin(close.dropna().index) & (bets.tip_ts < now)].copy()
    if len(cvb):
        c2 = cvb.game_id.map(close)
        cvb["cv"] = np.where(cvb.side == "home", c2, 1 - c2) - cvb.ask - cvb.fee / cvb.contracts
    for rule in sorted(set(bets.rule)):
        g = x[x.rule == rule]
        res = dict(settled=int(len(g)))
        if len(g):
            win = np.where(g.side == "home", g.home_won, 1 - g.home_won)
            stake = g.contracts * g.ask + g.fee
            pnl = g.contracts * (win - g.ask) - g.fee
            res.update(win_rate=round(float(win.mean()), 3), avg_price=round(float(g.ask.mean()), 3),
                       staked=round(float(stake.sum()), 2), pnl=round(float(pnl.sum()), 2),
                       roi=round(float(pnl.sum() / stake.sum()), 4), avg_expected_edge_c=round(100 * float(g.edge.mean()), 2))
        h = cvb[cvb.rule == rule] if len(cvb) else cvb
        v = h["cv"].to_numpy() if len(h) else np.array([])
        if len(v):
            res.update(bets_with_close=int(len(v)), closing_value_c=round(100 * float(v.mean()), 2),
                       closing_value_ci_c=_boot_ci(v), closes_from_kalshi_history=int(h.game_id.isin(true_close.index).sum()))
        out["by_rule"][rule] = res
    # every logged game that has a true close: buy the model's side at the first logged ask (no rule filter)
    first = pre.groupby("game_id").first()
    first = first[first.index.isin(true_close.index)]
    if len(first):
        home = first.p_home >= first.p_kalshi
        q = np.where(home, first.ask_home, first.ask_away)
        pc = np.where(home, true_close.reindex(first.index), 1 - true_close.reindex(first.index))
        fee = FEE * q * (1 - q)
        v = pc - q - fee
        gap = np.abs(first.p_home - first.p_kalshi).to_numpy()
        allg = dict(games=int(len(v)), closing_value_c=round(100 * float(v.mean()), 2), closing_value_ci_c=_boot_ci(v),
                    before_fee_c=round(100 * float((pc - q).mean()), 2),
                    price_moved_toward_model=int(((pc - np.where(home, first.p_kalshi, 1 - first.p_kalshi)) > 0).sum()))
        for lo, hi in ((0, 0.03), (0.03, 0.07), (0.07, 1.0)):
            m = (gap >= lo) & (gap < hi)
            if m.sum():
                allg[f"gap_{int(lo * 100)}_{int(hi * 100)}pts"] = dict(games=int(m.sum()), closing_value_c=round(100 * float(v[m].mean()), 2))
        out["all_games_model_side"] = allg
    (out_dir / "scoreboard.json").write_text(json.dumps(out, indent=1))
    return out
