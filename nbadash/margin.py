"""Margin (home minus away) and home-win probability.

Plan steps 3-7 for the NBA, 2026-12-22 (pre-registered; see the plan doc's "NBA margin model" tab):
  base     rating-based margin: expected pace x (home offense vs away defense - away offense vs home defense),
           with the league home edge (model.build_ratings), not fitted
  MORNING  ridge fit of the miss from the base on rest, schedule, component-rating margins and morning-of
           player availability (who missed the team's last game). Always available before tip.
  REPORT   same with availability from the day's injury report (trained on who actually played).
  win      normal distribution around the projected margin; spread = training misses.

Average margin miss (points), walk-forward:
                      2017-18..22-23   2023-24 (Gate 2)   2024-25 + 2025-26 (sealed, Gate 3)
  margin Elo baseline     10.57            11.17               11.37
  morning model           10.42            10.93               11.18   (67.4% winners, Brier 0.206)
  report mode (bound)     10.33            10.91               11.01
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REST = ["h_rest", "a_rest", "h_b2b", "a_b2b", "h_g4", "a_g4", "altitude", "playoff", "early"]
AVK = ["pts", "gs", "usg", "dfn", "onoff", "miss"]
BASE = ["sm1", "sm1f"] + REST + ["sm_c", "sm_s"]
F_MORNING = BASE + [f"d_{k}_mor" for k in AVK]
F_REPORT = BASE + [f"d_{k}_tip" for k in AVK]
RATINGS_ONLY_SIGMA = 12.9   # spread used when only the base margin is available (model v2 failed)


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["sm1"] = d.exp_pace * (d.exp_ortg_h - d.exp_ortg_a) / 100
    d["sm1f"] = d.exp_pace_f * ((d.h_off_f + d.a_def_f + d.lg_hca / 2) - (d.a_off_f + d.h_def_f - d.lg_hca / 2)) / 100
    for k in AVK:
        for t in ("mor", "tip"):
            h, a = f"h_{k}_{t}", f"a_{k}_{t}"
            if h in d and a in d:
                d[f"d_{k}_{t}"] = d[h].fillna(0.0) - d[a].fillna(0.0)
    return d


def ratings_only(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    m = (d.exp_pace * (d.exp_ortg_h - d.exp_ortg_a) / 100).to_numpy()
    return m, norm.cdf(m / RATINGS_ONLY_SIGMA)


class MarginModel:
    def fit(self, train: pd.DataFrame) -> "MarginModel":
        t = add_features(train)
        t = t.assign(margin=t.h_team_score - t.a_team_score)
        self.m, self.sig = {}, {}
        for name, F in (("morning", F_MORNING), ("report", F_REPORT)):
            tr = t.dropna(subset=F + ["margin"])
            m = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
            m.fit(tr[F], tr.margin - tr.sm1)
            self.m[name] = m
            self.sig[name] = float(np.std(tr.margin - (tr.sm1 + m.predict(tr[F]))))
        return self

    def predict(self, d: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
        F = F_MORNING if name == "morning" else F_REPORT
        x = add_features(d)
        mg = x.sm1.to_numpy() + self.m[name].predict(x[F].fillna(0.0))
        return mg, norm.cdf(mg / self.sig[name])
