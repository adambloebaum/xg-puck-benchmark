from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Iterable
from zipfile import ZipFile

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests

from xg_benchmark.config import ProjectConfig


VALID_LAST_EVENT_CATEGORIES = {
    "FAC",
    "SHOT",
    "HIT",
    "BLOCK",
    "GIVE",
    "MISS",
    "TAKE",
    "STOP",
    "PENL",
    "DELPEN",
    "GOAL",
    "CHL",
}


@dataclass(slots=True)
class PreparedData:
    shots: pd.DataFrame
    metadata: dict[str, object]


def _season_from_path(path: Path) -> int | None:
    match = re.search(r"(20\d{2})[-_]?20\d{2}", path.name)
    if match:
        return int(match.group(1))
    match = re.search(r"(20\d{2})", path.name)
    return int(match.group(1)) if match else None


def discover_shot_assets(catalog_url: str, season_starts: Iterable[int]) -> tuple[dict[int, str], dict[str, str]]:
    response = requests.get(catalog_url, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    links: dict[int, str] = {}
    bundles: dict[str, str] = {}
    target_seasons = set(season_starts)
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        text = anchor.get_text(" ", strip=True).lower()
        href_lower = href.lower()
        if ".csv" not in href_lower and ".zip" not in href_lower:
            continue
        if "shot" not in href_lower and "shot" not in text:
            continue
        season = _season_from_path(Path(href))
        if season in target_seasons:
            links[season] = requests.compat.urljoin(catalog_url, href)
        if ".zip" in href_lower:
            key = "recent_bundle" if "recent" in text else "all_bundle"
            bundles[key] = requests.compat.urljoin(catalog_url, href)
    return links, bundles


def _extract_matching_csvs(content: bytes, raw_dir: Path, seasons: set[int]) -> list[Path]:
    extracted: list[Path] = []
    with ZipFile(BytesIO(content)) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".csv"):
                continue
            season = _season_from_path(Path(member))
            if season not in seasons:
                continue
            destination = raw_dir / Path(member).name
            if destination.exists():
                extracted.append(destination)
                continue
            destination.write_bytes(archive.read(member))
            extracted.append(destination)
    return extracted


def download_season_csvs(config: ProjectConfig) -> list[Path]:
    config.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    seasons = set(config.data.season_starts)
    discovered, bundles = discover_shot_assets(config.catalog_url, config.data.season_starts)
    downloaded: list[Path] = []
    missing: list[int] = []
    for season in seasons:
        url = discovered.get(season)
        if not url:
            missing.append(season)
            continue
        destination = config.paths.raw_dir / Path(url).name
        if destination.exists():
            downloaded.append(destination)
            continue
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        if destination.suffix.lower() == ".zip":
            downloaded.extend(_extract_matching_csvs(response.content, config.paths.raw_dir, {season}))
        else:
            destination.write_bytes(response.content)
            downloaded.append(destination)
    if missing:
        bundle_url = bundles.get("recent_bundle") or bundles.get("all_bundle")
        if bundle_url:
            response = requests.get(bundle_url, timeout=240)
            response.raise_for_status()
            downloaded.extend(_extract_matching_csvs(response.content, config.paths.raw_dir, set(missing)))
    return downloaded


def _safe_numeric(frame: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in frame.columns:
        return pd.to_numeric(frame[col], errors="coerce").fillna(default)
    return pd.Series(default, index=frame.index, dtype=float)


def _safe_str(frame: pd.DataFrame, col: str, default: str = "Unknown") -> pd.Series:
    if col in frame.columns:
        out = frame[col].fillna(default).astype(str).str.strip()
        return out.replace("", default)
    return pd.Series(default, index=frame.index, dtype=object)


def _first_present(frame: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in frame.columns:
            return col
    return None


def _filter_regular_non_empty(raw: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    df = raw
    if "isPlayoffGame" in df.columns:
        df = df[pd.to_numeric(df["isPlayoffGame"], errors="coerce").fillna(0) == 0]
    elif "seasonType" in df.columns:
        vals = df["seasonType"].astype(str).str.strip().str.lower()
        df = df[vals.isin(config.data.regular_season_values)]

    if "shotOnEmptyNet" in df.columns:
        df = df[pd.to_numeric(df["shotOnEmptyNet"], errors="coerce").fillna(0) == 0]
    elif "emptyNet" in df.columns:
        vals = df["emptyNet"].astype(str).str.strip().str.lower()
        df = df[vals.isin(config.data.empty_net_false_values)]
    elif "homeEmptyNet" in df.columns and "awayEmptyNet" in df.columns:
        df = df[
            (pd.to_numeric(df["homeEmptyNet"], errors="coerce").fillna(0) == 0)
            & (pd.to_numeric(df["awayEmptyNet"], errors="coerce").fillna(0) == 0)
        ]
    return df


def _extract_standardized_coords(raw: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (x, y) oriented so every offensive shot attacks the +x net at (89, 0).

    MoneyPuck's ``arenaAdjustedXCord`` and ``arenaAdjustedYCord`` are signed for the raw
    rink half (-100..+100). Flipping ``arenaAdjustedYCord`` whenever ``arenaAdjustedXCord < 0``
    preserves true left/right handedness geometry (matching ``yCordAdjusted``).
    """
    if "arenaAdjustedXCord" in raw.columns and "arenaAdjustedYCord" in raw.columns:
        x_signed = pd.to_numeric(raw["arenaAdjustedXCord"], errors="coerce")
        if "arenaAdjustedXCordABS" in raw.columns:
            x = pd.to_numeric(raw["arenaAdjustedXCordABS"], errors="coerce").fillna(x_signed.abs())
        else:
            x = x_signed.abs()
        y_raw = pd.to_numeric(raw["arenaAdjustedYCord"], errors="coerce")
        signs = np.where(x_signed < 0, -1.0, 1.0)
        y = y_raw * signs
        return x, y

    x_col = _first_present(raw, ("xCordAdjusted", "xCoordAdjusted", "xCord", "x"))
    y_col = _first_present(raw, ("yCordAdjusted", "yCoordAdjusted", "yCord", "y"))
    if x_col is None or y_col is None:
        raise KeyError("Could not locate shot coordinate columns in raw shot CSV.")

    x_signed = pd.to_numeric(raw[x_col], errors="coerce")
    y_raw = pd.to_numeric(raw[y_col], errors="coerce")
    signs = np.where(x_signed < 0, -1.0, 1.0)
    return x_signed.abs(), y_raw * signs


def _configured_seasons(config: ProjectConfig) -> set[int]:
    if config.data.include_current_season_for_app:
        return set(config.data.season_starts)
    return {s for s in config.data.season_starts if s <= config.splits.test}


def prepare_shots(config: ProjectConfig) -> PreparedData:
    allowed_seasons = _configured_seasons(config)
    frames: list[pd.DataFrame] = []

    for csv_path in sorted(config.paths.raw_dir.glob("*.csv")):
        season = _season_from_path(csv_path)
        if season not in allowed_seasons:
            continue
        raw = pd.read_csv(csv_path, low_memory=False)
        raw = _filter_regular_non_empty(raw, config)

        goal_col = _first_present(raw, ("goal", "isGoal", "is_goal"))
        if goal_col is None:
            raise KeyError(f"Could not locate target goal column in {csv_path.name}")

        x, y = _extract_standardized_coords(raw)
        is_goal_raw = pd.to_numeric(raw[goal_col], errors="coerce")
        valid_mask = x.notna() & y.notna() & is_goal_raw.notna()
        raw = raw.loc[valid_mask]
        x = x.loc[valid_mask]
        y = y.loc[valid_mask]
        is_goal = is_goal_raw.loc[valid_mask].astype(int)

        if raw.empty:
            continue

        # Core geometry: true distance and exact 0..180 deg angle (including behind-the-net shots)
        distance = np.sqrt((89.0 - x) ** 2 + y ** 2)
        angle = np.degrees(np.arctan2(y.abs(), 89.0 - x))
        is_behind_net = (x > 89.0).astype(int)

        # Team codes (actual NHL abbreviations, not HOME/AWAY)
        is_home = _safe_numeric(raw, "isHomeTeam", 0.0)
        team_code = _safe_str(raw, "teamCode")
        home_code = _safe_str(raw, "homeTeamCode")
        away_code = _safe_str(raw, "awayTeamCode")
        opponent = pd.Series(np.where(is_home == 1, away_code, home_code), index=raw.index)

        # Pre-shot score differential from shooting team's perspective (verified pre-goal in MoneyPuck)
        if "homeTeamGoals" in raw.columns and "awayTeamGoals" in raw.columns:
            home_goals = _safe_numeric(raw, "homeTeamGoals", 0.0)
            away_goals = _safe_numeric(raw, "awayTeamGoals", 0.0)
            score_diff = pd.Series(
                np.where(is_home == 1, home_goals - away_goals, away_goals - home_goals),
                index=raw.index,
            )
        else:
            score_diff = _safe_numeric(raw, "scoreDifferential", 0.0)

        # Manpower & strength state
        if "homeSkatersOnIce" in raw.columns and "awaySkatersOnIce" in raw.columns:
            off_skaters = pd.Series(
                np.where(
                    is_home == 1,
                    _safe_numeric(raw, "homeSkatersOnIce", 5),
                    _safe_numeric(raw, "awaySkatersOnIce", 5),
                ),
                index=raw.index,
            ).astype(int)
            def_skaters = pd.Series(
                np.where(
                    is_home == 1,
                    _safe_numeric(raw, "awaySkatersOnIce", 5),
                    _safe_numeric(raw, "homeSkatersOnIce", 5),
                ),
                index=raw.index,
            ).astype(int)
            strength_state = pd.Series(
                np.where(off_skaters > def_skaters, "PP", np.where(off_skaters < def_skaters, "SH", "EV")),
                index=raw.index,
            )
        else:
            off_skaters = pd.Series(5, index=raw.index, dtype=int)
            def_skaters = pd.Series(5, index=raw.index, dtype=int)
            strength_state = _safe_str(raw, "strengthState", "EV")

        # Note: MoneyPuck's homePenalty1TimeLeft / awayPenalty1TimeLeft are deliberately
        # excluded because a power-play goal ends the minor penalty on the same row,
        # zeroing out penalty time left on ~50.6% of PP goals vs. ~13.9% of non-goals (post-shot leak).

        # Game clock
        period = _safe_numeric(raw, "period", 1).astype(int)
        game_seconds = _safe_numeric(raw, "time", 0.0)
        period_end = np.where(period <= 3, period * 1200.0, 3900.0)
        period_seconds_remaining = pd.Series(np.clip(period_end - game_seconds, 0.0, 1200.0), index=raw.index)

        # Previous event context (clean category + team-relative ownership + spatial delta)
        raw_last_cat = _safe_str(raw, "lastEventCategory", "Unknown").str.upper()
        last_event_category = raw_last_cat.where(raw_last_cat.isin(VALID_LAST_EVENT_CATEGORIES), "Unknown")

        if "lastEventTeam" in raw.columns and "team" in raw.columns:
            last_event_same_team = (
                raw["lastEventTeam"].fillna("").astype(str).str.strip().str.upper()
                == raw["team"].fillna("").astype(str).str.strip().str.upper()
            ).astype(int)
        else:
            last_event_same_team = pd.Series(0, index=raw.index, dtype=int)

        last_event_x = _safe_numeric(raw, "lastEventxCord_adjusted", 0.0)
        last_event_y = _safe_numeric(raw, "lastEventyCord_adjusted", 0.0)
        dx_from_last_event = x - last_event_x
        dy_from_last_event = (y - last_event_y).abs()
        cross_ice_last_event = ((y * last_event_y) < 0).astype(int)

        # Shot mechanic (never event outcome)
        shot_type = _safe_str(raw, "shotType", "Unknown").str.upper()
        shot_type = shot_type.replace({"UNKNOWN": "Unknown"})

        # Stable player & goalie IDs for accurate aggregation
        player_name = _safe_str(raw, "shooterName")
        goalie_name = _safe_str(raw, "goalieNameForShot")
        player_id = (
            _safe_numeric(raw, "shooterPlayerId", -1).astype(int).astype(str)
            if "shooterPlayerId" in raw.columns
            else player_name
        )
        goalie_id = (
            _safe_numeric(raw, "goalieIdForShot", -1).astype(int).astype(str)
            if "goalieIdForShot" in raw.columns
            else goalie_name
        )

        out = pd.DataFrame({
            "season_start": season,
            "game_id": _safe_str(raw, "game_id"),
            "team": team_code,
            "opponent": opponent,
            "player_id": player_id,
            "player_name": player_name,
            "goalie_id": goalie_id,
            "goalie_name": goalie_name,
            "shot_type": shot_type,
            "strength_state": strength_state,
            "period": period,
            "game_seconds": game_seconds,
            "period_seconds_remaining": period_seconds_remaining,
            "score_diff": score_diff,
            "x": x,
            "y": y,
            "distance": distance,
            "angle": angle,
            "is_behind_net": is_behind_net,
            "is_goal": is_goal,
            # Shot context
            "is_rebound": _safe_numeric(raw, "shotRebound", 0).astype(int),
            "is_rush": _safe_numeric(raw, "shotRush", 0).astype(int),
            "off_wing": _safe_numeric(raw, "offWing", 0).astype(int),
            # Rebound quality
            "shot_angle_plus_rebound": _safe_numeric(raw, "shotAnglePlusRebound", 0.0),
            "shot_angle_rebound_royal_road": _safe_numeric(raw, "shotAngleReboundRoyalRoad", 0.0),
            "shot_angle_rebound_speed": _safe_numeric(raw, "shotAnglePlusReboundSpeed", 0.0),
            # Pre-shot event context
            "distance_from_last_event": _safe_numeric(raw, "distanceFromLastEvent", 0.0),
            "time_since_last_event": _safe_numeric(raw, "timeSinceLastEvent", 0.0),
            "speed_from_last_event": _safe_numeric(raw, "speedFromLastEvent", 0.0),
            "last_event_category": last_event_category,
            "last_event_same_team": last_event_same_team,
            "last_event_x": last_event_x,
            "last_event_y": last_event_y,
            "dx_from_last_event": dx_from_last_event,
            "dy_from_last_event": dy_from_last_event,
            "cross_ice_last_event": cross_ice_last_event,
            "last_event_shot_angle": _safe_numeric(raw, "lastEventShotAngle", 0.0),
            "last_event_shot_distance": _safe_numeric(raw, "lastEventShotDistance", 0.0),
            # Shooter context
            "player_position": _safe_str(raw, "playerPositionThatDidEvent", "Unknown"),
            "shooter_left_right": _safe_str(raw, "shooterLeftRight", "Unknown"),
            # Fatigue & timing
            "shooter_time_on_ice": _safe_numeric(raw, "shooterTimeOnIce", 0.0),
            "time_since_faceoff": _safe_numeric(raw, "timeSinceFaceoff", 0.0),
            "shooter_time_on_ice_since_faceoff": _safe_numeric(raw, "shooterTimeOnIceSinceFaceoff", 0.0),
            "time_since_change": _safe_numeric(raw, "timeDifferenceSinceChange", 0.0),
            "average_rest_difference": _safe_numeric(raw, "averageRestDifference", 0.0),
            # On-ice personnel & defender fatigue
            "off_skaters": off_skaters,
            "def_skaters": def_skaters,
            "shooting_team_forwards": _safe_numeric(raw, "shootingTeamForwardsOnIce", 3).astype(int),
            "defending_team_forwards": _safe_numeric(raw, "defendingTeamForwardsOnIce", 3).astype(int),
            "shooting_team_avg_toi": _safe_numeric(raw, "shootingTeamAverageTimeOnIce", 0.0),
            "defending_team_avg_toi": _safe_numeric(raw, "defendingTeamAverageTimeOnIce", 0.0),
            "shooting_team_max_toi": _safe_numeric(raw, "shootingTeamMaxTimeOnIce", 0.0),
            "defending_team_max_toi": _safe_numeric(raw, "defendingTeamMaxTimeOnIce", 0.0),
            "defending_team_min_toi": _safe_numeric(raw, "defendingTeamMinTimeOnIce", 0.0),
            "defending_team_def_avg_toi": _safe_numeric(raw, "defendingTeamAverageTimeOnIceOfDefencemen", 0.0),
            "shooting_team_fwd_avg_toi": _safe_numeric(raw, "shootingTeamAverageTimeOnIceOfForwards", 0.0),
            "is_home": is_home.astype(int),
            # External benchmark
            "benchmark_xg": _safe_numeric(raw, "xGoal", np.nan),
            "source_file": csv_path.name,
        })
        frames.append(out)

    if not frames:
        raise FileNotFoundError(f"No shot CSVs found in {config.paths.raw_dir} for seasons {sorted(allowed_seasons)}")

    shots = pd.concat(frames, ignore_index=True).reset_index(drop=True)
    benchmark_mask = shots["season_start"].between(config.splits.train_start, config.splits.test)

    metadata = {
        "rows": int(len(shots)),
        "benchmark_rows": int(benchmark_mask.sum()),
        "seasons": sorted(int(s) for s in shots["season_start"].unique()),
        "benchmark_seasons": sorted(int(s) for s in shots.loc[benchmark_mask, "season_start"].unique()),
        "goal_rate": float(shots["is_goal"].mean()),
        "benchmark_goal_rate": float(shots.loc[benchmark_mask, "is_goal"].mean()) if benchmark_mask.any() else 0.0,
    }
    return PreparedData(shots=shots, metadata=metadata)


def save_prepared_data(prepared: PreparedData, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "shots.parquet"
    prepared.shots.to_parquet(path, index=False)
    pd.Series(prepared.metadata).to_json(output_dir / "shots_metadata.json", indent=2)
    return path
