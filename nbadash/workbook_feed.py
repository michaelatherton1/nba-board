"""Tables for Michael's NBA workbook, refreshed every run and published with the board at /wb/.

The workbook's "Update NBA data" button (NBA_Update.bas) downloads these files and pastes them into:
  players.tsv   -> '2-6'!A1:AE   per-game player stats, current regular season (from ESPN box scores)
  ratings.tsv   -> '2-6'!AH2:AV  team ratings, raw and opponent-adjusted (from ESPN box scores; 30 teams)
  pace.tsv      -> '2-6'!BH2:BO  TeamRankings possessions per game (row 2 headers, 30 teams)
  schedule.tsv  -> 'Over Calc'!R2:AC  schedule for the current month, ET (from ESPN's schedule)
Until 2026-12-22 players / ratings / schedule were copied from Basketball-Reference, whose terms bar that use; the
ESPN versions keep the same columns, team names and abbreviations. Known gaps: Age and LOG are blank, positions are
ESPN's (G/F/C style), and only NBA Cup knockout games carry the "NBA Cup" note.
  meta.tsv      key/value lines: when each table was fetched, season, month, row counts, errors

Tab-separated, UTF-8, header row first, blanks as empty fields. A source that fails keeps the last good file
(they're committed to the repo), and meta.tsv records the failure so the button can say so.
"""

from __future__ import annotations

import argparse
import io
import logging
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]


def season_end_year(d) -> int:
    return d.year + 1 if d.month >= 8 else d.year


def _get(url: str) -> str:
    r = requests.get(url, headers=UA, timeout=45)
    r.raise_for_status()
    return r.content.decode("utf-8", "replace").replace("<!--", "").replace("-->", "")


def _table(html: str, table_id: str | None = None) -> pd.DataFrame:
    kw = {"attrs": {"id": table_id}} if table_id else {}
    return pd.read_html(io.StringIO(html), **kw)[0]


def pace() -> pd.DataFrame:
    t = _table(_get("https://www.teamrankings.com/nba/stat/possessions-per-game"))
    if len(t) != 30 or list(t.columns[:2]) != ["Rank", "Team"] or t.shape[1] != 8:
        raise ValueError(f"unexpected TeamRankings table {t.shape} {list(t.columns)}")
    return t


# ---- ESPN-derived tables (2026-12-22). They replace the Basketball-Reference pages, whose terms bar this kind of
# reuse. Same columns and order as before, so the workbook's paste ranges still line up. Built from the ESPN box
# scores and schedule the model already downloads (SportsDataverse releases in data/raw).
ABBR = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "BKN": "BRK",
        "CHA": "CHO", "PHX": "PHO"}                      # ESPN -> the abbreviations the workbook already uses
NAMES = {"LA Clippers": "Los Angeles Clippers"}
DIVS = {("E", "A"): "BOS BRK NYK PHI TOR", ("E", "C"): "CHI CLE DET IND MIL", ("E", "SE"): "ATL CHO MIA ORL WAS",
        ("W", "NW"): "DEN MIN OKC POR UTA", ("W", "P"): "GSW LAC LAL PHO SAC", ("W", "SW"): "DAL HOU MEM NOP SAS"}
CONF_DIV = {t: cd for cd, ts in DIVS.items() for t in ts.split()}     # labels as Basketball-Reference printed them


def _abbr(a):
    return ABBR.get(a, a)


def _excluded(data_dir: Path, yr: int) -> set:
    """Game ids that don't count in season stats: the NBA Cup championship."""
    s = pd.read_parquet(data_dir / f"sched_{yr}.parquet", columns=["game_id", "notes_headline"])
    return set(s.loc[s.notes_headline.fillna("").str.contains("Championship"), "game_id"])


def _team_games(data_dir: Path, yr: int) -> pd.DataFrame:
    t = pd.read_parquet(data_dir / f"team_box_{yr}.parquet")
    t = t[(t.season_type == 2) & ~t.game_id.isin(_excluded(data_dir, yr)) & t.team_score.notna()].copy()
    o = t[["game_id", "team_id", "field_goals_made", "field_goals_attempted", "free_throws_attempted",
           "offensive_rebounds", "defensive_rebounds", "total_turnovers"]].add_prefix("o_")
    t = t.merge(o, left_on=["game_id", "opponent_team_id"], right_on=["o_game_id", "o_team_id"])
    def poss(fga, fta, orb, opp_drb, fg, tov):    # Basketball-Reference / Dean Oliver team possessions
        return fga + 0.4 * fta - 1.07 * (orb / (orb + opp_drb)) * (fga - fg) + tov
    t["poss"] = 0.5 * (poss(t.field_goals_attempted, t.free_throws_attempted, t.offensive_rebounds,
                            t.o_defensive_rebounds, t.field_goals_made, t.total_turnovers)
                       + poss(t.o_field_goals_attempted, t.o_free_throws_attempted, t.o_offensive_rebounds,
                              t.defensive_rebounds, t.o_field_goals_made, t.o_total_turnovers))
    t["abbr"] = t.team_abbreviation.map(_abbr)
    t["opp"] = t.opponent_team_abbreviation.map(_abbr)
    t["home"] = np.where(t.team_home_away == "home", 1.0, -1.0)
    t["margin"] = t.team_score - t.opponent_team_score
    t["ortg"] = 100 * t.team_score / t.poss
    return t


def _adjust(t: pd.DataFrame, y: str, teams: list, opp_sign: float) -> np.ndarray:
    """Least-squares team effects for y = league + a_team + opp_sign * b_opp + h * home (sum of effects 0)."""
    ix = {k: i for i, k in enumerate(teams)}
    n, T = len(t), len(teams)
    X = np.zeros((n, 2 * T + 2))
    X[np.arange(n), t.abbr.map(ix)] = 1.0
    X[np.arange(n), T + t.opp.map(ix).to_numpy()] = opp_sign
    X[:, 2 * T] = 1.0
    X[:, 2 * T + 1] = t.home.to_numpy()
    c = np.zeros((2, 2 * T + 2)); c[0, :T] = 1; c[1, T:2 * T] = 1     # identify: effects sum to 0
    A = np.r_[X, 1e3 * c]; b = np.r_[t[y].to_numpy(), 0, 0]
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    return beta[:T], beta[T:2 * T], beta[2 * T]


def ratings(data_dir: Path, yr: int) -> pd.DataFrame:
    t = _team_games(data_dir, yr)
    teams = sorted(t.abbr.unique())
    if len(teams) != 30 or len(t) < 60:
        raise ValueError(f"ESPN team box {yr}: {len(teams)} teams, {len(t)} team-games")
    g = t.groupby("abbr")
    mov_a, _, _ = _adjust(t, "margin", teams, -1.0)          # margin = a_team - a_opp (+ home)
    t["drtg_game"] = 100 * t.opponent_team_score / t.poss
    o_eff, d_eff, lg = _adjust(t, "ortg", teams, 1.0)        # ortg = lg + off_team + def_opp (+ home)
    f = pd.DataFrame({"abbr": teams})
    f["Team"] = f.abbr.map(g.team_display_name.last()).replace(NAMES)
    f["Conf"] = f.abbr.map(lambda a: CONF_DIV[a][0])
    f["Div"] = f.abbr.map(lambda a: CONF_DIV[a][1])
    f["W"] = f.abbr.map(g.team_winner.sum()).astype(int)
    f["L"] = f.abbr.map(g.size()).astype(int) - f.W
    f["W/L%"] = (f.W / (f.W + f.L)).round(3)
    f["MOV"] = f.abbr.map(g.margin.mean()).round(2)
    f["ORtg"] = f.abbr.map(100 * g.team_score.sum() / g.poss.sum()).round(2)
    f["DRtg"] = f.abbr.map(100 * g.opponent_team_score.sum() / g.poss.sum()).round(2)
    f["NRtg"] = (f.ORtg - f.DRtg).round(2)
    f["MOV/A"] = np.round(mov_a, 2)
    f["ORtg/A"] = np.round(lg + o_eff, 2)
    f["DRtg/A"] = np.round(lg + d_eff, 2)
    f["NRtg/A"] = (f["ORtg/A"] - f["DRtg/A"]).round(2)
    f = f.sort_values("NRtg/A", ascending=False).reset_index(drop=True)
    f.insert(0, "Rk", np.arange(1, 31))
    return f.drop(columns="abbr")


PLAYER_COLS = ["Rk", "Player", "Age", "Team", "Pos", "G", "GS", "MP", "FG", "FGA", "FG%", "3P", "3PA", "3P%", "2P",
               "2PA", "2P%", "eFG%", "FT", "FTA", "FT%", "ORB", "DRB", "TRB", "AST", "STL", "BLK", "TOV", "PF",
               "PTS", "Awards"]


def _per_game(x: pd.DataFrame) -> dict:
    s = x[["minutes", "field_goals_made", "field_goals_attempted", "three_point_field_goals_made",
           "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted", "offensive_rebounds",
           "defensive_rebounds", "rebounds", "assists", "steals", "blocks", "turnovers", "fouls", "points"]].sum()
    G = len(x)
    pct = lambda a, b: round(a / b, 3) if b else None
    fg, fga, tp, tpa = s.field_goals_made, s.field_goals_attempted, s.three_point_field_goals_made, s.three_point_field_goals_attempted
    pg = lambda v: round(v / G, 1)
    return {"G": G, "GS": int(x.starter.sum()), "MP": pg(s.minutes), "FG": pg(fg), "FGA": pg(fga), "FG%": pct(fg, fga),
            "3P": pg(tp), "3PA": pg(tpa), "3P%": pct(tp, tpa), "2P": pg(fg - tp), "2PA": pg(fga - tpa),
            "2P%": pct(fg - tp, fga - tpa), "eFG%": pct(fg + 0.5 * tp, fga), "FT": pg(s.free_throws_made),
            "FTA": pg(s.free_throws_attempted), "FT%": pct(s.free_throws_made, s.free_throws_attempted),
            "ORB": pg(s.offensive_rebounds), "DRB": pg(s.defensive_rebounds), "TRB": pg(s.rebounds),
            "AST": pg(s.assists), "STL": pg(s.steals), "BLK": pg(s.blocks), "TOV": pg(s.turnovers),
            "PF": pg(s.fouls), "PTS": pg(s.points)}


def players(data_dir: Path, yr: int) -> pd.DataFrame:
    """Per-game stats, regular season. Age is blank (not in ESPN box scores); positions are ESPN's labels."""
    p = pd.read_parquet(data_dir / "players" / f"player_box_{yr}.parquet")
    p = p[(p.season_type == 2) & ~p.game_id.isin(_excluded(data_dir, yr)) & ~p.did_not_play.fillna(False).astype(bool)
          & (p.minutes.fillna(0) > 0)].copy()
    p["abbr"] = p.team_abbreviation.map(_abbr)
    p = p.sort_values(["game_date_time", "game_id"])
    rows = []
    for pid, x in p.groupby("athlete_id", sort=False):
        name, pos = x.athlete_display_name.iloc[-1], x.athlete_position_abbreviation.iloc[-1]
        teams = list(dict.fromkeys(x.abbr))
        base = {"Player": name, "Age": None, "Pos": pos, "Awards": None}
        grp = [dict(base, Team=f"{len(teams)}TM", **_per_game(x))] if len(teams) > 1 else []
        grp += [dict(base, Team=tm, **_per_game(x[x.abbr == tm])) for tm in teams]
        rows.append((grp[0]["PTS"], grp))
    if len(rows) < 100:
        raise ValueError(f"ESPN player box {yr}: only {len(rows)} players")
    out = []
    for rk, (_, grp) in enumerate(sorted(rows, key=lambda r: -r[0]), start=1):
        out += [dict(g, Rk=rk) for g in grp]
    f = pd.DataFrame(out)[PLAYER_COLS]
    tot = p[["field_goals_made", "field_goals_attempted", "three_point_field_goals_made",
             "three_point_field_goals_attempted", "free_throws_made", "free_throws_attempted"]].sum()
    avg = {c: None for c in PLAYER_COLS}
    fg, fga, tp, tpa = tot.iloc[0], tot.iloc[1], tot.iloc[2], tot.iloc[3]
    avg.update({"Player": "League Average", "FG%": round(fg / fga, 3), "3P%": round(tp / tpa, 3),
                "2P%": round((fg - tp) / (fga - tpa), 3), "eFG%": round((fg + 0.5 * tp) / fga, 3),
                "FT%": round(tot.iloc[4] / tot.iloc[5], 3)})
    return pd.concat([f, pd.DataFrame([avg])], ignore_index=True)


SCHED_COLS = ["Date", "Start (ET)", "Visitor/Neutral", "PTS", "Home/Neutral", "PTS", "", "", "Attend.", "LOG",
              "Arena", "Notes"]


def schedule(data_dir: Path, yr: int, now: datetime) -> pd.DataFrame:
    """This month's games (ET). Game length (LOG) is blank: ESPN's schedule doesn't carry it. Notes mark NBA Cup
    knockout games only (ESPN doesn't label group-stage nights)."""
    s = pd.read_parquet(data_dir / f"sched_{yr}.parquet")
    dt = pd.to_datetime(s.game_date_time)
    dt = dt.dt.tz_convert(ET) if dt.dt.tz is not None else dt.dt.tz_localize("UTC").dt.tz_convert(ET)
    s = s.assign(dt=dt)
    s = s[(s.dt.dt.year == now.year) & (s.dt.dt.month == now.month) & s.season_type.isin([2, 3, 5])].sort_values(["dt", "game_id"])
    if not len(s):
        raise ValueError(f"no ESPN schedule rows for {now:%B %Y}")
    done = s.status_type_completed.fillna(False).astype(bool)
    per = s.status_period.fillna(0).astype(int)
    rows = []
    for r, d, pr in zip(s.itertuples(index=False), done, per):
        hr = r.dt.hour % 12 or 12
        rows.append([f"{r.dt:%a, %b} {r.dt.day}, {r.dt.year}", f"{hr}:{r.dt:%M}{'p' if r.dt.hour >= 12 else 'a'}",
                     NAMES.get(r.away_display_name, r.away_display_name), int(r.away_score) if d else None,
                     NAMES.get(r.home_display_name, r.home_display_name), int(r.home_score) if d else None,
                     "Box Score" if d else None,
                     ("OT" if pr == 5 else f"{pr - 4}OT") if d and pr > 4 else None,
                     int(r.attendance) if d and r.attendance and r.attendance > 0 else None, None,
                     r.venue_full_name, "NBA Cup" if "NBA Cup" in str(r.notes_headline or "") else None])
    return pd.DataFrame(rows, columns=SCHED_COLS)


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        if v.is_integer():
            return str(int(v))
        return repr(v)
    s = str(v)
    return "" if s.lower() == "nan" else s.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    lines = ["\t".join(_cell(c) for c in df.columns)]
    for row in df.itertuples(index=False):
        lines.append("\t".join(_cell(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(out: Path, now: datetime | None = None, data_dir: Path = Path("data/raw")) -> dict:
    now = (now or datetime.now(ET)).astimezone(ET)
    yr, month = season_end_year(now), MONTHS[now.month - 1]
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.tsv"
    meta = {}
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("\t")
            meta[k] = v
    meta.update(season=f"{yr - 1}-{str(yr)[2:]}", month=f"{month.title()} {now.year}",
                last_run=now.strftime("%Y-%m-%d %I:%M %p ET"))
    jobs = [("pace", pace), ("ratings", lambda: ratings(data_dir, yr)), ("players", lambda: players(data_dir, yr)),
            ("schedule", lambda: schedule(data_dir, yr, now))]
    meta["source"] = "ESPN box scores and schedule (SportsDataverse); pace from TeamRankings"
    for name, fn in jobs:
        try:
            df = fn()
            write_tsv(df, out / f"{name}.tsv")
            meta[f"{name}_rows"] = str(len(df))
            meta[f"{name}_updated"] = now.strftime("%Y-%m-%d %I:%M %p ET")
            meta[f"{name}_error"] = ""
            log.info("workbook feed: %s %d rows", name, len(df))
        except Exception as e:
            meta[f"{name}_error"] = f"{type(e).__name__}: {e}"[:200].replace("\t", " ").replace("\n", " ")
            log.warning("workbook feed: %s failed: %s (keeping last good file)", name, e)
    meta_path.write_text("".join(f"{k}\t{v}\n" for k, v in meta.items()), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site/wb")
    ap.add_argument("--data-dir", default="data/raw")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build(Path(a.out), data_dir=Path(a.data_dir))


if __name__ == "__main__":
    main()
