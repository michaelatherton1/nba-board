"""Live head-to-head: our win chances vs ESPN BPI's, on finished games logged before tip-off since START.
BPI is an outside benchmark only; it never feeds the model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

START = "2026-12-22"


def score(hist_dir: Path, games: pd.DataFrame) -> dict | None:
    rows = []
    for f in sorted(Path(hist_dir).glob("*.json")):
        if f.stem < START:
            continue
        for gid, e in (json.loads(f.read_text()).get("games") or {}).items():
            if e.get("p_home") is not None and e.get("bpi_p_home") is not None:
                rows.append(dict(game_id=int(gid), p=e["p_home"], bpi=e["bpi_p_home"], margin_proj=e.get("margin")))
    if not rows:
        return None
    x = pd.DataFrame(rows).drop_duplicates("game_id", keep="last")
    res = games[["game_id", "h_team_score", "a_team_score"]].dropna()
    x = x.merge(res, on="game_id")
    if not len(x):
        return dict(games=0, since=START)
    m = x.h_team_score - x.a_team_score
    w = (m > 0).astype(float)
    b = lambda p: round(float(((p - w) ** 2).mean()), 4)
    hits = lambda p: round(100 * float(((p > 0.5) == (w == 1)).mean()), 1)
    return dict(since=START, games=int(len(x)), brier_model=b(x.p), brier_bpi=b(x.bpi),
                winners_model=hits(x.p), winners_bpi=hits(x.bpi),
                margin_miss_model=round(float((m - x.margin_proj).abs().mean()), 2) if x.margin_proj.notna().all() else None)
